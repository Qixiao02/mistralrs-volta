//! SM70 tensor-parallel and expert-parallel pre-quantized MoE loaders (NVFP4 and blockwise FP8).

use std::sync::Arc;

use candle_core::{DType, Result, Tensor};

use super::{CheckpointExpertLoad, PreQuantizedExperts};
use crate::{
    blockwise_fp8::blockwise_fp8_moe,
    distributed::Comm,
    fp8_config::{CheckpointLinearSpec, Fp8ActivationMode, Fp8WeightScaleLayout},
    Fp8ActivationScheme, QuantMethod, QuantizedConfig, Shard, ShardedVarBuilder,
};

fn resolve_fp8_expert_params(
    config: &QuantizedConfig,
    experts_vb: &ShardedVarBuilder,
    expert_base: usize,
) -> Result<([usize; 2], Option<Fp8ActivationScheme>)> {
    match config {
        QuantizedConfig::Fp8 {
            weight_block_size: Some(block),
            activation_scheme,
            ..
        } => {
            if block.len() != 2 || block[0] == 0 || block[1] == 0 {
                candle_core::bail!(
                    "Blockwise FP8 experts require positive 2D weight_block_size, got {block:?}"
                );
            }
            Ok(([block[0], block[1]], *activation_scheme))
        }
        QuantizedConfig::ModelOpt { .. } | QuantizedConfig::CompressedTensors { .. } => {
            let probe = if experts_vb.contains_tensor("gate_up_proj") {
                experts_vb.pp("gate_up_proj").prefix()
            } else {
                experts_vb.pp(expert_base).pp("gate_proj").prefix()
            };
            let Some(CheckpointLinearSpec::Fp8(spec)) = config.resolve_checkpoint(&probe)? else {
                candle_core::bail!("FP8 TP/EP checkpoint experts at `{probe}` must be FP8");
            };
            let Fp8WeightScaleLayout::Block(block) = spec.weight_scale else {
                candle_core::bail!(
                    "FP8 TP/EP checkpoint experts at `{probe}` require blockwise scales"
                );
            };
            let act = match spec.activation {
                Fp8ActivationMode::None => None,
                Fp8ActivationMode::DynamicBlock(_) => Some(Fp8ActivationScheme::Dynamic),
                other => candle_core::bail!(
                    "FP8 TP/EP checkpoint experts at `{probe}` do not support {other:?} activation"
                ),
            };
            Ok((block, act))
        }
        other => candle_core::bail!("Unsupported config for FP8 TP/EP experts: {other:?}"),
    }
}

fn fp8_expert_scale_shard(
    logical_dim: usize,
    block_size: usize,
    dim: usize,
    offset: usize,
    len: usize,
) -> Result<Shard> {
    if block_size == 0 || len == 0 {
        candle_core::bail!("FP8 block size and shard length must be positive");
    }
    let end = offset
        .checked_add(len)
        .ok_or_else(|| candle_core::Error::msg("FP8 shard range overflow"))?;
    if end > logical_dim {
        candle_core::bail!("FP8 shard {offset}..{end} exceeds dimension {logical_dim}");
    }
    // Valid if block-aligned OR wholly inside one scale block (e.g. TP8 with inter=512, len=64).
    let aligned =
        offset.is_multiple_of(block_size) && (end == logical_dim || end.is_multiple_of(block_size));
    let single_block = offset / block_size == (end - 1) / block_size;
    if !aligned && !single_block {
        candle_core::bail!("FP8 shard {offset}..{end} crosses block size {block_size} boundary");
    }
    let scale_offset = offset / block_size;
    let scale_end = end.div_ceil(block_size);
    Ok(Shard::Offset {
        dim,
        offset: scale_offset,
        len: scale_end - scale_offset,
    })
}

fn pick_scale_name<'a>(
    vb: &ShardedVarBuilder,
    candidates: &[&'a str],
    context: &str,
) -> Result<&'a str> {
    candidates
        .iter()
        .copied()
        .find(|name| vb.contains_tensor(name))
        .ok_or_else(|| {
            candle_core::Error::msg(format!(
                "missing FP8 {context} scale at `{}`; tried {}",
                vb.prefix(),
                candidates.join(", ")
            ))
        })
}

struct StackedFp8Load<'a> {
    experts_vb: &'a ShardedVarBuilder,
    hidden_size: usize,
    inter: usize,
    expert_base: usize,
    local_experts: usize,
    total_experts: usize,
    tp_rank: usize,
    tp_world: usize,
    block: [usize; 2],
    activation_scheme: Option<Fp8ActivationScheme>,
    dequant_dtype: DType,
}

fn load_stacked_fp8_ep_tp(p: StackedFp8Load<'_>) -> Result<PreQuantizedExperts> {
    let StackedFp8Load {
        experts_vb,
        hidden_size,
        inter,
        expert_base,
        local_experts,
        total_experts,
        tp_rank,
        tp_world,
        block,
        activation_scheme,
        dequant_dtype,
    } = p;
    let [by, bx] = block;
    let inter_local = inter / tp_world;
    let tp_off = tp_rank * inter_local;
    let gu_scale_name = pick_scale_name(
        experts_vb,
        &["gate_up_proj.weight_scale_inv", "gate_up_proj_scale_inv"],
        "gate_up_proj",
    )?;
    let down_scale_name = pick_scale_name(
        experts_vb,
        &["down_proj.weight_scale_inv", "down_proj_scale_inv"],
        "down_proj",
    )?;

    let full_ep = expert_base == 0 && local_experts == total_experts;
    let ep_shard = Shard::Offset {
        dim: 0,
        offset: expert_base,
        len: local_experts,
    };

    let enk_layout = experts_vb
        .tensor_shape("gate_up_proj")
        .is_some_and(|s| s == [total_experts, inter * 2, hidden_size]);

    let (gate_w, gate_s, up_w, up_s, down_w, down_s, out_block) = if enk_layout {
        let gu_shape = (total_experts, inter * 2, hidden_size);
        let gu_s_shape = (
            total_experts,
            (inter * 2).div_ceil(by),
            hidden_size.div_ceil(bx),
        );
        let down_shape = (total_experts, hidden_size, inter);
        let down_s_shape = (total_experts, hidden_size.div_ceil(by), inter.div_ceil(bx));

        let gate_s_shard = fp8_expert_scale_shard(inter * 2, by, 1, tp_off, inter_local)?;
        let up_s_shard = fp8_expert_scale_shard(inter * 2, by, 1, inter + tp_off, inter_local)?;
        let down_s_shard = fp8_expert_scale_shard(inter, bx, 2, tp_off, inter_local)?;

        if full_ep {
            let gate_w = experts_vb.get_with_hints_dtype(
                gu_shape,
                "gate_up_proj",
                Shard::Offset {
                    dim: 1,
                    offset: tp_off,
                    len: inter_local,
                },
                DType::F8E4M3,
            )?;
            let gate_s = experts_vb.get_with_hints_dtype(
                gu_s_shape,
                gu_scale_name,
                gate_s_shard,
                DType::F32,
            )?;
            let up_w = experts_vb.get_with_hints_dtype(
                gu_shape,
                "gate_up_proj",
                Shard::Offset {
                    dim: 1,
                    offset: inter + tp_off,
                    len: inter_local,
                },
                DType::F8E4M3,
            )?;
            let up_s = experts_vb.get_with_hints_dtype(
                gu_s_shape,
                gu_scale_name,
                up_s_shard,
                DType::F32,
            )?;
            let down_w = experts_vb.get_with_hints_dtype(
                down_shape,
                "down_proj",
                Shard::Offset {
                    dim: 2,
                    offset: tp_off,
                    len: inter_local,
                },
                DType::F8E4M3,
            )?;
            let down_s = experts_vb.get_with_hints_dtype(
                down_s_shape,
                down_scale_name,
                down_s_shard,
                DType::F32,
            )?;
            (gate_w, gate_s, up_w, up_s, down_w, down_s, vec![by, bx])
        } else {
            let gu_w = experts_vb.get_with_hints_dtype(
                gu_shape,
                "gate_up_proj",
                ep_shard,
                DType::F8E4M3,
            )?;
            let gu_s =
                experts_vb.get_with_hints_dtype(gu_s_shape, gu_scale_name, ep_shard, DType::F32)?;
            let gate_w = gu_w.narrow(1, tp_off, inter_local)?.contiguous()?;
            let up_w = gu_w.narrow(1, inter + tp_off, inter_local)?.contiguous()?;
            let gate_s = gate_s_shard.apply_to(&gu_s)?.contiguous()?;
            let up_s = up_s_shard.apply_to(&gu_s)?.contiguous()?;
            drop(gu_w);
            drop(gu_s);

            let dw_full = experts_vb.get_with_hints_dtype(
                down_shape,
                "down_proj",
                ep_shard,
                DType::F8E4M3,
            )?;
            let ds_full = experts_vb.get_with_hints_dtype(
                down_s_shape,
                down_scale_name,
                ep_shard,
                DType::F32,
            )?;
            let down_w = dw_full.narrow(2, tp_off, inter_local)?.contiguous()?;
            let down_s = down_s_shard.apply_to(&ds_full)?.contiguous()?;
            (gate_w, gate_s, up_w, up_s, down_w, down_s, vec![by, bx])
        }
    } else {
        // Transposed stacked layout: gate_up [E, H, 2*I], down [E, I, H].
        let gu_shape = (total_experts, hidden_size, inter * 2);
        let gu_s_shape = (
            total_experts,
            hidden_size.div_ceil(by),
            (inter * 2).div_ceil(bx),
        );
        let down_shape = (total_experts, inter, hidden_size);
        let down_s_shape = (total_experts, inter.div_ceil(by), hidden_size.div_ceil(bx));

        let gate_s_shard = fp8_expert_scale_shard(inter * 2, bx, 2, tp_off, inter_local)?;
        let up_s_shard = fp8_expert_scale_shard(inter * 2, bx, 2, inter + tp_off, inter_local)?;
        let down_s_shard = fp8_expert_scale_shard(inter, by, 1, tp_off, inter_local)?;

        let (gate_t, gate_st, up_t, up_st, down_t, down_st) = if full_ep {
            (
                experts_vb.get_with_hints_dtype(
                    gu_shape,
                    "gate_up_proj",
                    Shard::Offset {
                        dim: 2,
                        offset: tp_off,
                        len: inter_local,
                    },
                    DType::F8E4M3,
                )?,
                experts_vb.get_with_hints_dtype(
                    gu_s_shape,
                    gu_scale_name,
                    gate_s_shard,
                    DType::F32,
                )?,
                experts_vb.get_with_hints_dtype(
                    gu_shape,
                    "gate_up_proj",
                    Shard::Offset {
                        dim: 2,
                        offset: inter + tp_off,
                        len: inter_local,
                    },
                    DType::F8E4M3,
                )?,
                experts_vb.get_with_hints_dtype(
                    gu_s_shape,
                    gu_scale_name,
                    up_s_shard,
                    DType::F32,
                )?,
                experts_vb.get_with_hints_dtype(
                    down_shape,
                    "down_proj",
                    Shard::Offset {
                        dim: 1,
                        offset: tp_off,
                        len: inter_local,
                    },
                    DType::F8E4M3,
                )?,
                experts_vb.get_with_hints_dtype(
                    down_s_shape,
                    down_scale_name,
                    down_s_shard,
                    DType::F32,
                )?,
            )
        } else {
            let gu_w = experts_vb.get_with_hints_dtype(
                gu_shape,
                "gate_up_proj",
                ep_shard,
                DType::F8E4M3,
            )?;
            let gu_s =
                experts_vb.get_with_hints_dtype(gu_s_shape, gu_scale_name, ep_shard, DType::F32)?;
            let gate_t = gu_w.narrow(2, tp_off, inter_local)?;
            let up_t = gu_w.narrow(2, inter + tp_off, inter_local)?;
            let gate_st = gate_s_shard.apply_to(&gu_s)?;
            let up_st = up_s_shard.apply_to(&gu_s)?;

            let dw_full = experts_vb.get_with_hints_dtype(
                down_shape,
                "down_proj",
                ep_shard,
                DType::F8E4M3,
            )?;
            let ds_full = experts_vb.get_with_hints_dtype(
                down_s_shape,
                down_scale_name,
                ep_shard,
                DType::F32,
            )?;
            let down_t = dw_full.narrow(1, tp_off, inter_local)?;
            let down_st = down_s_shard.apply_to(&ds_full)?;
            (gate_t, gate_st, up_t, up_st, down_t, down_st)
        };
        (
            gate_t.transpose(1, 2)?.contiguous()?,
            gate_st.transpose(1, 2)?.contiguous()?,
            up_t.transpose(1, 2)?.contiguous()?,
            up_st.transpose(1, 2)?.contiguous()?,
            down_t.transpose(1, 2)?.contiguous()?,
            down_st.transpose(1, 2)?.contiguous()?,
            vec![bx, by],
        )
    };

    Ok(PreQuantizedExperts {
        fused_gate_proj: blockwise_fp8_moe(
            gate_w,
            gate_s,
            out_block.clone(),
            activation_scheme,
            dequant_dtype,
        )?,
        fused_up_proj: blockwise_fp8_moe(
            up_w,
            up_s,
            out_block.clone(),
            activation_scheme,
            dequant_dtype,
        )?,
        fused_down_proj: blockwise_fp8_moe(
            down_w,
            down_s,
            out_block,
            activation_scheme,
            dequant_dtype,
        )?,
    })
}

impl CheckpointExpertLoad<'_> {
    /// Per-expert NVFP4 projection with every expert loaded through the same tensor-parallel shard.
    fn nvfp4_projection_sharded(
        &self,
        in_dim: usize,
        out_dim: usize,
        name: &str,
        shard: Shard,
    ) -> Result<Arc<dyn QuantMethod>> {
        let layers = (0..self.num_experts)
            .map(|expert| {
                let vb = self.experts_vb.pp(expert).pp(name);
                let Some(CheckpointLinearSpec::Nvfp4(spec)) =
                    self.config.resolve_checkpoint(&vb.prefix())?
                else {
                    candle_core::bail!(
                        "tensor-parallel checkpoint experts at `{}` must be NVFP4",
                        vb.prefix()
                    );
                };
                crate::nvfp4::Nvfp4Layer::load(in_dim, out_dim, spec, false, shard, vb)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Arc::new(crate::nvfp4::Nvfp4Layer::stack(layers)?))
    }
}

impl PreQuantizedExperts {
    /// ModelOpt NVFP4 experts split over the intermediate dimension: gate/up by output rows and down by
    /// input columns, so each rank's down projection yields a partial sum.
    pub fn new_tp_nvfp4(
        hidden_size: usize,
        moe_intermediate_size: usize,
        num_experts: usize,
        quantization_config: &QuantizedConfig,
        vb: ShardedVarBuilder,
        comm: &Arc<Comm>,
    ) -> Result<Self> {
        let experts_vb = vb.pp("experts");
        let loader = CheckpointExpertLoad {
            config: quantization_config,
            experts_vb: &experts_vb,
            num_experts,
        };
        let (rank, world_size) = (comm.rank(), comm.world_size());
        let rows = Shard::Simple {
            dim: 0,
            rank,
            world_size,
        };
        let cols = Shard::Simple {
            dim: 1,
            rank,
            world_size,
        };
        Ok(Self {
            fused_gate_proj: loader.nvfp4_projection_sharded(
                hidden_size,
                moe_intermediate_size,
                "gate_proj",
                rows,
            )?,
            fused_up_proj: loader.nvfp4_projection_sharded(
                hidden_size,
                moe_intermediate_size,
                "up_proj",
                rows,
            )?,
            fused_down_proj: loader.nvfp4_projection_sharded(
                moe_intermediate_size,
                hidden_size,
                "down_proj",
                cols,
            )?,
        })
    }

    /// Blockwise FP8 experts sharded over the intermediate dimension across tensor-parallel ranks.
    pub fn new_tp_fp8(
        hidden_size: usize,
        moe_intermediate_size: usize,
        num_experts: usize,
        quantization_config: &QuantizedConfig,
        vb: ShardedVarBuilder,
        comm: &Arc<Comm>,
    ) -> Result<Self> {
        Self::new_ep_tp_fp8(
            hidden_size,
            moe_intermediate_size,
            0,
            num_experts,
            num_experts,
            quantization_config,
            vb,
            comm.rank(),
            comm.world_size(),
        )
    }

    /// Blockwise FP8 experts sharded by EP range `[expert_base..expert_base + local_experts)` and TP `(tp_rank, tp_world)`.
    #[allow(clippy::too_many_arguments)]
    pub fn new_ep_tp_fp8(
        hidden_size: usize,
        moe_intermediate_size: usize,
        expert_base: usize,
        local_experts: usize,
        total_experts: usize,
        quantization_config: &QuantizedConfig,
        vb: ShardedVarBuilder,
        tp_rank: usize,
        tp_world: usize,
    ) -> Result<Self> {
        if tp_world == 0 || tp_rank >= tp_world {
            candle_core::bail!("Invalid FP8 TP rank {tp_rank} for world size {tp_world}");
        }
        if !moe_intermediate_size.is_multiple_of(tp_world) {
            candle_core::bail!(
                "FP8 moe_intermediate_size {moe_intermediate_size} not divisible by TP world {tp_world}"
            );
        }
        if local_experts == 0 || expert_base + local_experts > total_experts {
            candle_core::bail!(
                "Invalid FP8 EP range {expert_base}..{} for {total_experts} experts",
                expert_base + local_experts
            );
        }

        let experts_vb = vb.pp("experts");
        let (block, activation_scheme) =
            resolve_fp8_expert_params(quantization_config, &experts_vb, expert_base)?;
        let dequant_dtype = match vb.dtype() {
            DType::F16 | DType::BF16 | DType::F32 => vb.dtype(),
            _ => DType::F16,
        };

        if experts_vb.contains_tensor("gate_up_proj") {
            return load_stacked_fp8_ep_tp(StackedFp8Load {
                experts_vb: &experts_vb,
                hidden_size,
                inter: moe_intermediate_size,
                expert_base,
                local_experts,
                total_experts,
                tp_rank,
                tp_world,
                block,
                activation_scheme,
                dequant_dtype,
            });
        }

        let [by, bx] = block;
        let inter_local = moe_intermediate_size / tp_world;
        let tp_off = tp_rank * inter_local;
        let gu_w_shard = Shard::Offset {
            dim: 0,
            offset: tp_off,
            len: inter_local,
        };
        let gu_s_shard = fp8_expert_scale_shard(moe_intermediate_size, by, 0, tp_off, inter_local)?;
        let down_w_shard = Shard::Offset {
            dim: 1,
            offset: tp_off,
            len: inter_local,
        };
        let down_s_shard =
            fp8_expert_scale_shard(moe_intermediate_size, bx, 1, tp_off, inter_local)?;

        let gu_scale_shape = (moe_intermediate_size.div_ceil(by), hidden_size.div_ceil(bx));
        let down_scale_shape = (hidden_size.div_ceil(by), moe_intermediate_size.div_ceil(bx));

        let mut gate_w = Vec::with_capacity(local_experts);
        let mut gate_s = Vec::with_capacity(local_experts);
        let mut up_w = Vec::with_capacity(local_experts);
        let mut up_s = Vec::with_capacity(local_experts);
        let mut down_w = Vec::with_capacity(local_experts);
        let mut down_s = Vec::with_capacity(local_experts);

        let first_vb = experts_vb.pp(expert_base);
        let gate_s_name = pick_scale_name(
            &first_vb.pp("gate_proj"),
            &["weight_scale_inv", "weight_scale"],
            "gate_proj",
        )?;
        let up_s_name = pick_scale_name(
            &first_vb.pp("up_proj"),
            &["weight_scale_inv", "weight_scale"],
            "up_proj",
        )?;
        let down_s_name = pick_scale_name(
            &first_vb.pp("down_proj"),
            &["weight_scale_inv", "weight_scale"],
            "down_proj",
        )?;

        for e in expert_base..expert_base + local_experts {
            let evb = experts_vb.pp(e);
            let gvb = evb.pp("gate_proj");
            let uvb = evb.pp("up_proj");
            let dvb = evb.pp("down_proj");

            gate_w.push(gvb.get_with_hints_dtype(
                (moe_intermediate_size, hidden_size),
                "weight",
                gu_w_shard,
                DType::F8E4M3,
            )?);
            gate_s.push(gvb.get_with_hints_dtype(
                gu_scale_shape,
                gate_s_name,
                gu_s_shard,
                DType::F32,
            )?);

            up_w.push(uvb.get_with_hints_dtype(
                (moe_intermediate_size, hidden_size),
                "weight",
                gu_w_shard,
                DType::F8E4M3,
            )?);
            up_s.push(uvb.get_with_hints_dtype(
                gu_scale_shape,
                up_s_name,
                gu_s_shard,
                DType::F32,
            )?);

            down_w.push(dvb.get_with_hints_dtype(
                (hidden_size, moe_intermediate_size),
                "weight",
                down_w_shard,
                DType::F8E4M3,
            )?);
            down_s.push(dvb.get_with_hints_dtype(
                down_scale_shape,
                down_s_name,
                down_s_shard,
                DType::F32,
            )?);
        }

        let block_vec = block.to_vec();
        Ok(Self {
            fused_gate_proj: blockwise_fp8_moe(
                Tensor::stack(&gate_w, 0)?,
                Tensor::stack(&gate_s, 0)?,
                block_vec.clone(),
                activation_scheme,
                dequant_dtype,
            )?,
            fused_up_proj: blockwise_fp8_moe(
                Tensor::stack(&up_w, 0)?,
                Tensor::stack(&up_s, 0)?,
                block_vec.clone(),
                activation_scheme,
                dequant_dtype,
            )?,
            fused_down_proj: blockwise_fp8_moe(
                Tensor::stack(&down_w, 0)?,
                Tensor::stack(&down_s, 0)?,
                block_vec,
                activation_scheme,
                dequant_dtype,
            )?,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use candle_core::{DType, Device, Result, Tensor};
    use float8::F8E4M3;

    use super::{fp8_expert_scale_shard, PreQuantizedExperts};
    use crate::{Fp8ActivationScheme, QuantizedConfig, Shard, ShardedSafeTensors};

    #[test]
    fn fp8_scale_shard_supports_tp1_tp2_tp4_tp8_and_rejects_cross_block() -> Result<()> {
        assert_eq!(
            fp8_expert_scale_shard(512, 128, 0, 0, 512)?,
            Shard::Offset {
                dim: 0,
                offset: 0,
                len: 4
            }
        );
        assert_eq!(
            fp8_expert_scale_shard(512, 128, 0, 256, 256)?,
            Shard::Offset {
                dim: 0,
                offset: 2,
                len: 2
            }
        );
        for rank in 0..4 {
            assert_eq!(
                fp8_expert_scale_shard(512, 128, 0, rank * 128, 128)?,
                Shard::Offset {
                    dim: 0,
                    offset: rank,
                    len: 1
                }
            );
        }
        // TP8: each 64-row shard sits inside a single 128-row scale block.
        for rank in 0..8 {
            assert_eq!(
                fp8_expert_scale_shard(512, 128, 1, rank * 64, 64)?,
                Shard::Offset {
                    dim: 1,
                    offset: rank / 2,
                    len: 1
                }
            );
        }
        assert!(fp8_expert_scale_shard(512, 128, 0, 64, 128).is_err());
        Ok(())
    }

    #[test]
    fn fp8_ep_tp_loader_shards_split_and_fused_3d_weights_exactly() -> Result<()> {
        const EXPERTS: usize = 4;
        const HIDDEN: usize = 256;
        const INTER: usize = 512;

        let mut map = HashMap::new();
        for e in 0..EXPERTS {
            let gw = Tensor::full(
                F8E4M3::from_f32((e + 1) as f32 * 0.5),
                (INTER, HIDDEN),
                &Device::Cpu,
            )?;
            let gs = Tensor::from_vec(
                (0..4 * 2)
                    .map(|i| (e * 10 + i + 1) as f32 * 0.1)
                    .collect::<Vec<_>>(),
                (4, 2),
                &Device::Cpu,
            )?;
            let dw = Tensor::full(
                F8E4M3::from_f32((e + 2) as f32 * 0.25),
                (HIDDEN, INTER),
                &Device::Cpu,
            )?;
            let ds = Tensor::from_vec(
                (0..2 * 4)
                    .map(|i| (e * 10 + i + 1) as f32 * 0.05)
                    .collect::<Vec<_>>(),
                (2, 4),
                &Device::Cpu,
            )?;
            map.insert(format!("experts.{e}.gate_proj.weight"), gw.clone());
            map.insert(
                format!("experts.{e}.gate_proj.weight_scale_inv"),
                gs.clone(),
            );
            map.insert(format!("experts.{e}.up_proj.weight"), gw);
            map.insert(format!("experts.{e}.up_proj.weight_scale_inv"), gs);
            map.insert(format!("experts.{e}.down_proj.weight"), dw);
            map.insert(format!("experts.{e}.down_proj.weight_scale_inv"), ds);
        }

        let vb = ShardedSafeTensors::wrap(map, DType::F32, Device::Cpu);
        let qcfg = QuantizedConfig::Fp8 {
            weight_block_size: Some(vec![128, 128]),
            activation_scheme: Some(Fp8ActivationScheme::Dynamic),
            modules_to_not_convert: vec![],
            fmt: None,
        };

        let full = PreQuantizedExperts::new_ep_tp_fp8(
            HIDDEN,
            INTER,
            0,
            EXPERTS,
            EXPERTS,
            &qcfg,
            vb.clone(),
            0,
            1,
        )?;
        let full_gate = full.fused_gate_proj.dequantize_w()?;
        let full_down = full.fused_down_proj.dequantize_w()?;

        // EP2+TP4: expert_base=2, local=2, tp_rank=3, tp_world=4.
        let shard = PreQuantizedExperts::new_ep_tp_fp8(
            HIDDEN,
            INTER,
            2,
            2,
            EXPERTS,
            &qcfg,
            vb.clone(),
            3,
            4,
        )?;
        let shard_gate = shard.fused_gate_proj.dequantize_w()?;
        let shard_down = shard.fused_down_proj.dequantize_w()?;
        assert_eq!(shard_gate.dims(), &[2, 128, HIDDEN]);
        assert_eq!(shard_down.dims(), &[2, HIDDEN, 128]);
        let exp_gate = full_gate.narrow(0, 2, 2)?.narrow(1, 3 * 128, 128)?;
        let exp_down = full_down.narrow(0, 2, 2)?.narrow(2, 3 * 128, 128)?;
        assert_eq!(
            shard_gate.flatten_all()?.to_vec1::<f32>()?,
            exp_gate.flatten_all()?.to_vec1::<f32>()?
        );
        assert_eq!(
            shard_down.flatten_all()?.to_vec1::<f32>()?,
            exp_down.flatten_all()?.to_vec1::<f32>()?
        );

        // TP8 on inter=512 (64 rows/rank within a 128-row scale block).
        let tp8 = PreQuantizedExperts::new_ep_tp_fp8(
            HIDDEN, INTER, 0, EXPERTS, EXPERTS, &qcfg, vb, 5, 8,
        )?;
        let tp8_gate = tp8.fused_gate_proj.dequantize_w()?;
        assert_eq!(tp8_gate.dims(), &[EXPERTS, 64, HIDDEN]);
        assert_eq!(
            tp8_gate.flatten_all()?.to_vec1::<f32>()?,
            full_gate
                .narrow(1, 5 * 64, 64)?
                .flatten_all()?
                .to_vec1::<f32>()?
        );

        // Fused 3D [E, 2*I, H] with `_scale_inv` suffix under EP2+TP4.
        let mut fused_map = HashMap::new();
        let gu_w = Tensor::full(
            F8E4M3::from_f32(1.5),
            (EXPERTS, INTER * 2, HIDDEN),
            &Device::Cpu,
        )?;
        let gu_s = Tensor::from_vec(
            (0..EXPERTS * 8 * 2)
                .map(|i| (i + 1) as f32 * 0.05)
                .collect::<Vec<_>>(),
            (EXPERTS, 8, 2),
            &Device::Cpu,
        )?;
        let dn_w = Tensor::full(
            F8E4M3::from_f32(0.5),
            (EXPERTS, HIDDEN, INTER),
            &Device::Cpu,
        )?;
        let dn_s = Tensor::from_vec(
            (0..EXPERTS * 2 * 4)
                .map(|i| (i + 1) as f32 * 0.02)
                .collect::<Vec<_>>(),
            (EXPERTS, 2, 4),
            &Device::Cpu,
        )?;
        fused_map.insert("experts.gate_up_proj".to_string(), gu_w);
        fused_map.insert("experts.gate_up_proj_scale_inv".to_string(), gu_s);
        fused_map.insert("experts.down_proj".to_string(), dn_w);
        fused_map.insert("experts.down_proj_scale_inv".to_string(), dn_s);
        let fused_vb = ShardedSafeTensors::wrap(fused_map, DType::F32, Device::Cpu);
        let fused_full = PreQuantizedExperts::new_ep_tp_fp8(
            HIDDEN,
            INTER,
            0,
            EXPERTS,
            EXPERTS,
            &qcfg,
            fused_vb.clone(),
            0,
            1,
        )?;
        let fused_shard = PreQuantizedExperts::new_ep_tp_fp8(
            HIDDEN, INTER, 2, 2, EXPERTS, &qcfg, fused_vb, 1, 4,
        )?;
        let full_up = fused_full.fused_up_proj.dequantize_w()?;
        let shard_up = fused_shard.fused_up_proj.dequantize_w()?;
        assert_eq!(shard_up.dims(), &[2, 128, HIDDEN]);
        assert_eq!(
            shard_up.flatten_all()?.to_vec1::<f32>()?,
            full_up
                .narrow(0, 2, 2)?
                .narrow(1, 128, 128)?
                .flatten_all()?
                .to_vec1::<f32>()?
        );
        Ok(())
    }
}
