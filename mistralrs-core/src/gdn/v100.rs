//! Head-sharded GDN weights for tensor parallelism: each rank keeps whole key/value heads with their conv
//! channels, so the recurrence and its state stay rank-local and only out_proj's row split is summed.

use std::ops::Range;
use std::sync::OnceLock;

use candle_core::{DType, Result, Tensor};
use mistralrs_quant::{RowParallelLayer, Shard, ShardedVarBuilder};

use crate::ops::MergedDenseProjection;

use super::config::{GdnDims, GdnHeadShard, GdnVHeadLayout};
use super::norm::RmsNormGated;
use super::projection::GdnInputProjection;
use super::weights::{
    load_split_input_shard, quantized_split_inputs_support_row_shards,
    split_inputs_are_unquantized, GdnInputProjectionKind, GdnWeightLoadCtx, GdnWeights,
};

const GDN_QUANT_TP_ENV: &str = "MISTRALRS_V100_GDN_QUANT_TP";

fn quant_tp_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var(GDN_QUANT_TP_ENV).as_deref() == Ok("1"))
}

/// How many ways a GDN layer's heads are split: the tensor-parallel world size when split projections let every
/// rank own whole key heads with their value heads, else 1.
pub(crate) fn v100_head_shards(
    num_k_heads: usize,
    num_v_heads: usize,
    kind: GdnInputProjectionKind,
    world_size: usize,
) -> usize {
    let whole_heads =
        num_k_heads.is_multiple_of(world_size) && num_v_heads.is_multiple_of(world_size);
    if crate::v100::enabled()
        && world_size > 1
        && whole_heads
        && kind == GdnInputProjectionKind::Split
    {
        world_size
    } else {
        1
    }
}

fn offset(range: &Range<usize>) -> Shard {
    Shard::Offset {
        dim: 0,
        offset: range.start,
        len: range.len(),
    }
}

/// `ranges` of a plain tensor's first axis, joined in order.
fn tensor_rows(
    vb: &ShardedVarBuilder,
    shape: &[usize],
    name: &str,
    ranges: &[Range<usize>],
) -> Result<Tensor> {
    let parts = ranges
        .iter()
        .map(|range| vb.get_with_hints(shape, name, offset(range)))
        .collect::<Result<Vec<_>>>()?;
    Tensor::cat(&parts, 0)
}

/// The conv channels, gates and norm of a head shard, which every weight format stores as plain tensors.
struct ShardTensors {
    conv1d_weight: Tensor,
    dt_bias: Tensor,
    a_log: Tensor,
    norm: RmsNormGated,
}

impl ShardTensors {
    fn load(
        vb_la: &ShardedVarBuilder,
        ctx: &GdnWeightLoadCtx<'_>,
        shard: &GdnHeadShard,
    ) -> Result<Self> {
        let dims = ctx.dims;
        // The recurrence consumes these in f32 every step; A_log is f32 in the checkpoint anyway
        let vb_f32 = vb_la.clone().set_dtype(DType::F32);
        Ok(Self {
            conv1d_weight: tensor_rows(
                vb_la,
                &[dims.conv_dim, 1, dims.conv_kernel_size],
                "conv1d.weight",
                &shard.qkv,
            )?,
            dt_bias: tensor_rows(&vb_f32, &[dims.num_v_heads], "dt_bias", &shard.heads)?,
            a_log: tensor_rows(&vb_f32, &[dims.num_v_heads], "A_log", &shard.heads)?,
            norm: RmsNormGated::new(
                dims.head_v_dim,
                ctx.cfg.rms_norm_eps(),
                ctx.cfg.output_gate_activation(),
                vb_la.pp("norm"),
                None,
            )?,
        })
    }
}

/// This rank's head shard of a supported split-projection GDN layer, with its per-rank dims; `None`
/// when the heads are not split (see [`v100_head_shards`]).
pub(super) fn load(
    vb: ShardedVarBuilder,
    ctx: &GdnWeightLoadCtx<'_>,
) -> Result<Option<(GdnWeights, GdnDims)>> {
    let dims = ctx.dims;
    let (rank, world) = (ctx.comm.rank(), ctx.comm.world_size());
    let shards = v100_head_shards(
        dims.num_k_heads,
        dims.num_v_heads,
        ctx.input_projection_kind,
        world,
    );
    let Some(shard) = (shards > 1).then(|| dims.head_shard(rank, world)).flatten() else {
        return Ok(None);
    };
    let vb_la = ctx
        .mapper
        .set_device(ctx.layer_idx, vb.pp("linear_attn"), false);
    if vb_la.lora_registry().is_some() {
        return Ok(None);
    }
    if let Some(weights) = load_packed(&vb_la, ctx, &shard)? {
        report_shard(&vb_la, rank, world, &shard.dims, "packed");
        return Ok(Some((weights, shard.dims)));
    }
    // Only a source that cuts packed rows and columns can serve tiled value heads; others stay replicated.
    if dims.v_head_layout == GdnVHeadLayout::Tiled {
        return Ok(None);
    }
    let unquantized = split_inputs_are_unquantized(&vb_la.prefix(), ctx.cfg.quantization_config())?;
    let quantized_tp = !unquantized
        && quant_tp_enabled()
        && !ctx.loading_isq
        && quantized_split_inputs_support_row_shards(&vb_la, dims, ctx.cfg.quantization_config())?;
    if !unquantized && !quantized_tp {
        if quant_tp_enabled() {
            static REPORTED: OnceLock<()> = OnceLock::new();
            REPORTED.get_or_init(|| {
                tracing::info!(
                    "[v100] GDN quantized TP declined; replicated inputs at {} cuda_graphs={}",
                    vb_la.prefix(),
                    crate::perf_flags::cuda_graphs_enabled()
                );
            });
        }
        return Ok(None);
    }
    let local = shard.dims;
    let input_weight = |name: &str, out_dim: usize, ranges: &[Range<usize>]| -> Result<Tensor> {
        let projection = vb_la.pp(name);
        let parts = ranges
            .iter()
            .map(|range| {
                if quantized_tp {
                    load_split_input_shard(
                        projection.clone(),
                        [out_dim, dims.hidden_size],
                        ctx.cfg.quantization_config(),
                        ctx.comm,
                        offset(range),
                    )
                } else {
                    projection.get_with_hints((out_dim, dims.hidden_size), "weight", offset(range))
                }
            })
            .collect::<Result<Vec<_>>>()?;
        Tensor::cat(&parts, 0)
    };
    // qkv, z, b and a all read the same input: one GEMV
    let merged = MergedDenseProjection::from_weight(
        Tensor::cat(
            &[
                input_weight("in_proj_qkv", dims.conv_dim, &shard.qkv)?,
                input_weight("in_proj_z", dims.value_dim, &shard.value)?,
                input_weight("in_proj_b", dims.num_v_heads, &shard.heads)?,
                input_weight("in_proj_a", dims.num_v_heads, &shard.heads)?,
            ],
            0,
        )?,
        vec![
            local.conv_dim,
            local.value_dim,
            local.num_v_heads,
            local.num_v_heads,
        ],
    )?;
    let tensors = ShardTensors::load(&vb_la, ctx, &shard)?;
    let out_vb = vb_la.pp("out_proj");
    let out_unquantized = match ctx.cfg.quantization_config() {
        Some(q) => q.resolve_checkpoint(&out_vb.prefix())?.is_none(),
        None => true,
    };
    let out_proj = if out_unquantized
        && !ctx.loading_isq
        && mistralrs_quant::get_immediate_isq().is_none()
        && mistralrs_quant::v100_w8_enabled()
        && out_vb.contains_tensor("weight")
    {
        let w = out_vb.get_with_hints(
            (dims.hidden_size, dims.value_dim),
            "weight",
            Shard::Simple {
                dim: 1,
                rank,
                world_size: world,
            },
        )?;
        let lin = std::sync::Arc::new(
            <mistralrs_quant::UnquantLinear as mistralrs_quant::QuantMethod>::new(
                mistralrs_quant::QuantMethodConfig::Unquantized(candle_nn::Linear::new(w, None)),
            )?,
        ) as std::sync::Arc<dyn mistralrs_quant::QuantMethod>;
        RowParallelLayer::from_rank_weight(mistralrs_quant::v100_quantize_linear_w8(lin)?, ctx.comm)
    } else {
        RowParallelLayer::new(
            dims.value_dim,
            dims.hidden_size,
            ctx.cfg.quantization_config(),
            false,
            ctx.comm,
            out_vb,
        )?
    };
    let weights = GdnWeights {
        input_proj: GdnInputProjection::Split {
            in_proj_qkv: merged.constituent(0),
            in_proj_z: merged.constituent(1),
            in_proj_b: merged.constituent(2),
            in_proj_a: merged.constituent(3),
            merged_qkv_z: None,
            merged_b_a: None,
            merged_qkvz_ba: Some(merged),
        },
        conv1d_weight: tensors.conv1d_weight,
        dt_bias: tensors.dt_bias,
        a_log: tensors.a_log,
        norm: tensors.norm,
        out_proj,
    };
    if quantized_tp {
        report_shard(&vb_la, rank, world, &local, "quantized F16");
    }
    Ok(Some((weights, local)))
}

/// The head shard of a layer whose qkv, z and out_proj come packed from a weight source that cuts their rows and
/// input columns losslessly, as GGUF does; `None` when the source can't. b and a are small plain tensors, merged
/// into one GEMV.
fn load_packed(
    vb_la: &ShardedVarBuilder,
    ctx: &GdnWeightLoadCtx<'_>,
    shard: &GdnHeadShard,
) -> Result<Option<GdnWeights>> {
    let Some(source) = vb_la.weight_source() else {
        return Ok(None);
    };
    let device = mistralrs_quant::weight_source_load_device(vb_la);
    let ranged = |name: &str, dim: usize, ranges: &[Range<usize>]| {
        source.load_linear_ranges(&vb_la.pp(name).prefix(), &device, dim, ranges)
    };
    let Some(in_proj_qkv) = ranged("in_proj_qkv", 0, &shard.qkv)? else {
        return Ok(None);
    };
    let Some(in_proj_z) = ranged("in_proj_z", 0, &shard.value)? else {
        return Ok(None);
    };
    let Some(out_proj) = ranged("out_proj", 1, &shard.value)? else {
        return Ok(None);
    };
    let dims = ctx.dims;
    let head_rows = |name: &str| {
        tensor_rows(
            &vb_la.pp(name),
            &[dims.num_v_heads, dims.hidden_size],
            "weight",
            &shard.heads,
        )
    };
    let local_heads = shard.dims.num_v_heads;
    let merged_b_a = MergedDenseProjection::from_weight(
        Tensor::cat(&[head_rows("in_proj_b")?, head_rows("in_proj_a")?], 0)?,
        vec![local_heads, local_heads],
    )?;
    let tensors = ShardTensors::load(vb_la, ctx, shard)?;
    Ok(Some(GdnWeights {
        input_proj: GdnInputProjection::Split {
            in_proj_qkv,
            in_proj_z,
            in_proj_b: merged_b_a.constituent(0),
            in_proj_a: merged_b_a.constituent(1),
            merged_qkv_z: None,
            merged_b_a: Some(merged_b_a),
            merged_qkvz_ba: None,
        },
        conv1d_weight: tensors.conv1d_weight,
        dt_bias: tensors.dt_bias,
        a_log: tensors.a_log,
        norm: tensors.norm,
        out_proj: RowParallelLayer::from_rank_weight(out_proj, ctx.comm),
    }))
}

fn report_shard(
    vb_la: &ShardedVarBuilder,
    rank: usize,
    world: usize,
    local: &GdnDims,
    weights: &str,
) {
    static REPORTED: OnceLock<()> = OnceLock::new();
    REPORTED.get_or_init(|| {
        tracing::info!(
            "[v100] GDN heads split across ranks: rank={rank}/{world} prefix={} local_k_heads={} local_v_heads={} local_input_rows={} layout={:?} weights={weights}",
            vb_la.prefix(),
            local.num_k_heads,
            local.num_v_heads,
            local.conv_dim + local.value_dim + 2 * local.num_v_heads,
            local.v_head_layout,
        );
    });
}

const FAST_RING_HEAD_DIM: usize = 128;
const FAST_RING_MAX_CONV_WIDTH: usize = 4;

impl super::layer::GatedDeltaNet {
    pub(crate) fn v100_fast_ring_dims(
        &self,
        pool: Option<&crate::kv_cache::RecurrentStatePool>,
        activation_dtype: DType,
    ) -> Option<(usize, usize, usize, usize)> {
        if !crate::v100::enabled()
            || !self.a_log.device().is_cuda()
            || self.is_dynamic_lora_active()
            || !matches!(activation_dtype, DType::F16 | DType::BF16)
            || self.norm.weight.dtype() != activation_dtype
            || self.norm.weight.dims() != [FAST_RING_HEAD_DIM]
        {
            return None;
        }
        let &[conv_dim, one, conv_width] = self.conv1d_weight.dims() else {
            return None;
        };
        if one != 1 || conv_width == 0 || conv_width > FAST_RING_MAX_CONV_WIDTH {
            return None;
        }
        let num_v_heads = self.a_log.dim(0).ok()?;
        if num_v_heads == 0 || self.dt_bias.dims() != [num_v_heads] {
            return None;
        }
        let value_dim = num_v_heads.checked_mul(FAST_RING_HEAD_DIM)?;
        let two_key = conv_dim.checked_sub(value_dim)?;
        let key_pair_dim = 2 * FAST_RING_HEAD_DIM;
        if two_key == 0 || !two_key.is_multiple_of(key_pair_dim) {
            return None;
        }
        let num_k_heads = two_key / key_pair_dim;
        if num_k_heads == 0 || !num_v_heads.is_multiple_of(num_k_heads) {
            return None;
        }
        if let Some(pool) = pool {
            if !pool.device().is_cuda()
                || pool.state_layout() != crate::kv_cache::RecurrentStateLayout::GdnKeyMajor
                || pool.recurrent_dtype() != DType::F32
                || pool.conv_dtype() != activation_dtype
                || pool.recurrent_state.dims().get(1..)
                    != Some(&[num_v_heads, FAST_RING_HEAD_DIM, FAST_RING_HEAD_DIM])
                || pool.conv_state.dims().get(1..) != Some(&[conv_dim, conv_width])
            {
                return None;
            }
        }
        Some((num_k_heads, num_v_heads, conv_dim, conv_width))
    }

    pub(crate) fn v100_fast_ring_forward(
        &self,
        exec: &crate::v100::qwen4_spec::GdnFastRingExec<'_>,
    ) -> Result<Tensor> {
        let (batch_size, seq_len, hidden_size) = exec.x.dims3()?;
        let projected = self.project(exec.x, batch_size, seq_len, exec.batch_kind)?;
        let dims = GdnDims {
            hidden_size,
            num_k_heads: exec.num_k_heads,
            num_v_heads: exec.num_v_heads,
            head_k_dim: FAST_RING_HEAD_DIM,
            head_v_dim: FAST_RING_HEAD_DIM,
            conv_kernel_size: exec.conv_width,
            key_dim: exec.num_k_heads * FAST_RING_HEAD_DIM,
            value_dim: exec.num_v_heads * FAST_RING_HEAD_DIM,
            conv_dim: exec.conv_dim,
            v_per_group: exec.num_v_heads / exec.num_k_heads,
            v_head_layout: if self.is_tiled_v_heads() {
                GdnVHeadLayout::Tiled
            } else {
                GdnVHeadLayout::Grouped
            },
        };
        let mixed_qkv = projected.conv_input(&dims, batch_size, seq_len)?;
        let conv_weight = self.conv1d_weight.squeeze(1)?;
        let y = crate::v100::qwen4_spec::gdn_fast_ring_step(
            crate::v100::qwen4_spec::GdnFastRingStepArgs {
                mixed_qkv: &mixed_qkv,
                conv_weight: &conv_weight,
                conv_ring: exec.conv_ring,
                b_gate: &projected.b,
                a_gate: &projected.a,
                a_log: &self.a_log,
                dt_bias: &self.dt_bias,
                z_gate: &projected.z,
                norm_weight: &self.norm.weight,
                rec_ring: exec.rec_ring,
                ring_cursor: exec.ring_cursor,
                active_slots: exec.active_slots,
                num_k_heads: exec.num_k_heads,
                num_v_heads: exec.num_v_heads,
                ring_lanes: exec.ring_lanes,
                tiled_v_heads: self.is_tiled_v_heads(),
                sigmoid_gate: self.norm.activation() == super::config::GdnGateActivation::Sigmoid,
                rms_eps: self.norm.eps(),
            },
        )?;
        Self::record_activation_audit(&y, 1, "gdn_norm_gate")?;
        if exec.defer_output_reduce {
            self.out_proj.forward_no_reduce(&y)
        } else {
            self.out_proj.forward(&y)
        }
    }
}
