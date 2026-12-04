use candle_core::{DType, Device, Result, Tensor};
#[cfg(any(feature = "v100", test))]
use mistralrs_quant::{
    CheckpointLinearSpec, ColumnParallelLayer, Fp8WeightScaleLayout, QuantizedConfig,
    NVFP4_BLOCK_SIZE,
};
use mistralrs_quant::{
    Comm, LoraLinearSpec, QuantMethod, ReplicatedLayer, RowParallelLayer, Shard, ShardedVarBuilder,
};
use std::sync::Arc;

use crate::device_map::DeviceMapper;

use super::config::{GdnConfig, GdnDims, GdnVHeadLayout};
use super::norm::RmsNormGated;
use super::projection::GdnInputProjection;

#[cfg(any(feature = "v100", test))]
const SPLIT_INPUT_PROJECTIONS: [&str; 4] = ["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"];

#[cfg(any(feature = "v100", test))]
pub(super) fn split_inputs_are_unquantized(
    prefix: &str,
    config: &Option<QuantizedConfig>,
) -> Result<bool> {
    let Some(config) = config else {
        return Ok(true);
    };
    match config {
        QuantizedConfig::Fp8 { .. }
        | QuantizedConfig::CompressedTensors { .. }
        | QuantizedConfig::ModelOpt { .. } => {
            for projection in SPLIT_INPUT_PROJECTIONS {
                if config
                    .resolve_checkpoint(&format!("{prefix}.{projection}"))?
                    .is_some()
                {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        _ => Ok(false),
    }
}

#[cfg(any(feature = "v100", test))]
pub(super) fn quantized_split_inputs_support_row_shards(
    vb: &ShardedVarBuilder,
    dims: &GdnDims,
    config: &Option<QuantizedConfig>,
) -> Result<bool> {
    let Some(config) = config else {
        return Ok(false);
    };
    if vb.dtype() != DType::F16 {
        return Ok(false);
    }
    let output_rows = [
        dims.conv_dim,
        dims.value_dim,
        dims.num_v_heads,
        dims.num_v_heads,
    ];
    let mut quantized = false;
    for (name, out_dim) in SPLIT_INPUT_PROJECTIONS.into_iter().zip(output_rows) {
        let projection = vb.pp(name);
        let Some(spec) = config.resolve_checkpoint(&projection.prefix())? else {
            continue;
        };
        match spec {
            CheckpointLinearSpec::Fp8(spec) => {
                let Ok(scale_name) = spec.scale_names.weight_name(&projection) else {
                    return Ok(false);
                };
                let Some(shape) = projection.tensor_shape(scale_name) else {
                    return Ok(false);
                };
                let supported = match spec.weight_scale {
                    Fp8WeightScaleLayout::Tensor => shape.is_empty() || shape == [1],
                    Fp8WeightScaleLayout::Channel => shape == [out_dim] || shape == [out_dim, 1],
                    Fp8WeightScaleLayout::Block(_) => false,
                };
                if !supported {
                    return Ok(false);
                }
            }
            CheckpointLinearSpec::Nvfp4(spec) => {
                if !dims.hidden_size.is_multiple_of(NVFP4_BLOCK_SIZE) {
                    return Ok(false);
                }
                let packed_k = dims.hidden_size / 2;
                let scale_k = dims.hidden_size / NVFP4_BLOCK_SIZE;
                let weight_ok = projection
                    .tensor_shape(spec.scale_names.weight)
                    .is_some_and(|shape| shape == [out_dim, packed_k]);
                let block_ok = projection
                    .tensor_shape(spec.scale_names.block_scale)
                    .is_some_and(|shape| shape == [out_dim, scale_k]);
                let global_ok = projection
                    .tensor_shape(spec.scale_names.global_scale)
                    .is_some_and(|shape| {
                        let count: usize = shape.iter().product();
                        count > 0 && out_dim.is_multiple_of(count)
                    });
                if !weight_ok || !block_ok || !global_ok {
                    return Ok(false);
                }
            }
        }
        quantized = true;
    }
    Ok(quantized)
}

#[cfg(any(feature = "v100", test))]
pub(super) fn load_split_input_shard(
    vb: ShardedVarBuilder,
    shape: [usize; 2],
    config: &Option<QuantizedConfig>,
    comm: &Arc<Comm>,
    shard: Shard,
) -> Result<Tensor> {
    ColumnParallelLayer::new_with_shard(shape[1], shape[0], config, false, comm, shard, vb)?
        .dequantize_w()?
        .to_dtype(DType::F16)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GdnInputProjectionKind {
    Grouped,
    Split,
    SplitQkvzGroupedBa,
}

struct SplitGdnLoraMaps {
    qkv: Arc<[usize]>,
    value: Arc<[usize]>,
    heads: Arc<[usize]>,
}

fn tiled_v_runtime_to_canonical(dims: &GdnDims, head_dim: usize) -> Result<Vec<usize>> {
    let expected_heads = dims
        .num_k_heads
        .checked_mul(dims.v_per_group)
        .ok_or_else(|| candle_core::Error::msg("GDN value head count overflow"))?;
    if dims.num_k_heads == 0 || dims.num_v_heads != expected_heads {
        candle_core::bail!(
            "GDN has incompatible tiled head counts: {} key heads, {} value heads, {} values per key",
            dims.num_k_heads,
            dims.num_v_heads,
            dims.v_per_group
        );
    }
    let feature_count = dims
        .num_v_heads
        .checked_mul(head_dim)
        .ok_or_else(|| candle_core::Error::msg("GDN value feature count overflow"))?;
    let mut runtime_to_canonical = Vec::with_capacity(feature_count);
    for runtime_head in 0..dims.num_v_heads {
        let key_head = runtime_head % dims.num_k_heads;
        let within_group = runtime_head / dims.num_k_heads;
        let canonical_head = key_head
            .checked_mul(dims.v_per_group)
            .and_then(|head| head.checked_add(within_group))
            .ok_or_else(|| candle_core::Error::msg("GDN value head index overflow"))?;
        let canonical_start = canonical_head
            .checked_mul(head_dim)
            .ok_or_else(|| candle_core::Error::msg("GDN value feature index overflow"))?;
        for feature in 0..head_dim {
            runtime_to_canonical.push(canonical_start + feature);
        }
    }
    Ok(runtime_to_canonical)
}

fn split_gdn_lora_maps(dims: &GdnDims) -> Result<Option<SplitGdnLoraMaps>> {
    if dims.v_head_layout == GdnVHeadLayout::Grouped {
        return Ok(None);
    }
    let value: Arc<[usize]> = tiled_v_runtime_to_canonical(dims, dims.head_v_dim)?.into();
    let heads: Arc<[usize]> = tiled_v_runtime_to_canonical(dims, 1)?.into();
    let qk_dim = dims
        .key_dim
        .checked_mul(2)
        .ok_or_else(|| candle_core::Error::msg("GDN QK feature count overflow"))?;
    let mut qkv = (0..qk_dim).collect::<Vec<_>>();
    qkv.reserve(value.len());
    for &canonical in value.iter() {
        qkv.push(
            qk_dim
                .checked_add(canonical)
                .ok_or_else(|| candle_core::Error::msg("GDN QKV feature index overflow"))?,
        );
    }
    if qkv.len() != dims.conv_dim {
        candle_core::bail!(
            "GDN tiled QKV map has length {}, expected {}",
            qkv.len(),
            dims.conv_dim
        );
    }
    Ok(Some(SplitGdnLoraMaps {
        qkv: qkv.into(),
        value,
        heads,
    }))
}

fn validate_projection_layout(
    layout: GdnVHeadLayout,
    input_projection_kind: GdnInputProjectionKind,
) -> Result<()> {
    if layout == GdnVHeadLayout::Tiled && input_projection_kind != GdnInputProjectionKind::Split {
        candle_core::bail!(
            "tiled GDN value-head layout requires split QKV/Z/B/A projections, got {input_projection_kind:?}"
        );
    }
    Ok(())
}

fn replicated_output_lora_spec(
    in_features: usize,
    out_features: usize,
    runtime_to_canonical: Option<Arc<[usize]>>,
) -> Result<LoraLinearSpec> {
    let spec = LoraLinearSpec::replicated(in_features, out_features);
    match runtime_to_canonical {
        Some(runtime_to_canonical) => spec.with_output_runtime_to_canonical(runtime_to_canonical),
        None => Ok(spec),
    }
}

fn row_input_lora_spec(
    in_features: usize,
    out_features: usize,
    comm: &Comm,
    runtime_to_canonical: Option<Arc<[usize]>>,
) -> Result<LoraLinearSpec> {
    let spec = LoraLinearSpec::row(
        in_features,
        out_features,
        Shard::Simple {
            dim: 1,
            rank: comm.rank(),
            world_size: comm.world_size(),
        },
    );
    match runtime_to_canonical {
        Some(runtime_to_canonical) => spec.with_input_runtime_to_canonical(runtime_to_canonical),
        None => Ok(spec),
    }
}

pub struct GdnWeights {
    pub input_proj: GdnInputProjection,
    pub conv1d_weight: Tensor,
    pub dt_bias: Tensor,
    pub a_log: Tensor,
    pub norm: RmsNormGated,
    pub out_proj: Arc<dyn QuantMethod>,
}

pub struct GdnWeightLoadCtx<'a> {
    pub cfg: &'a dyn GdnConfig,
    pub dims: &'a GdnDims,
    pub mapper: &'a dyn DeviceMapper,
    pub layer_idx: usize,
    pub loading_isq: bool,
    pub comm: &'a Arc<Comm>,
    pub input_projection_kind: GdnInputProjectionKind,
}

impl GdnWeights {
    pub fn load(vb: ShardedVarBuilder, ctx: GdnWeightLoadCtx<'_>) -> Result<Self> {
        let GdnWeightLoadCtx {
            cfg,
            dims,
            mapper,
            layer_idx,
            loading_isq,
            comm,
            input_projection_kind,
        } = ctx;
        validate_projection_layout(dims.v_head_layout, input_projection_kind)?;
        let isq_target_device = if loading_isq {
            mapper.device_for(layer_idx, false).cloned()
        } else {
            None
        };
        let vb_la = mapper.set_device(layer_idx, vb.pp("linear_attn"), loading_isq);
        let split_lora_maps = if vb_la.lora_registry().is_some() {
            split_gdn_lora_maps(dims)?
        } else {
            None
        };

        let input_proj = match input_projection_kind {
            GdnInputProjectionKind::Grouped => GdnInputProjection::Grouped {
                in_proj_qkvz: ReplicatedLayer::new(
                    dims.hidden_size,
                    dims.qkvz_out_dim(),
                    cfg.quantization_config(),
                    false,
                    vb_la.pp("in_proj_qkvz"),
                )?,
                in_proj_ba: ReplicatedLayer::new(
                    dims.hidden_size,
                    dims.ba_out_dim(),
                    cfg.quantization_config(),
                    false,
                    vb_la.pp("in_proj_ba"),
                )?,
            },
            GdnInputProjectionKind::Split => {
                let qkv_spec = replicated_output_lora_spec(
                    dims.hidden_size,
                    dims.conv_dim,
                    split_lora_maps.as_ref().map(|maps| maps.qkv.clone()),
                )?;
                let z_spec = replicated_output_lora_spec(
                    dims.hidden_size,
                    dims.value_dim,
                    split_lora_maps.as_ref().map(|maps| maps.value.clone()),
                )?;
                let b_spec = replicated_output_lora_spec(
                    dims.hidden_size,
                    dims.num_v_heads,
                    split_lora_maps.as_ref().map(|maps| maps.heads.clone()),
                )?;
                let a_spec = replicated_output_lora_spec(
                    dims.hidden_size,
                    dims.num_v_heads,
                    split_lora_maps.as_ref().map(|maps| maps.heads.clone()),
                )?;
                let packed_qkv_z = ReplicatedLayer::new_packed(
                    &[qkv_spec.clone(), z_spec.clone()],
                    &["in_proj_qkv", "in_proj_z"],
                    cfg.quantization_config(),
                    false,
                    vb_la.clone(),
                )?;
                let (in_proj_qkv, in_proj_z, merged_qkv_z) = match &packed_qkv_z {
                    Some(group) => (
                        group.constituents[0].clone(),
                        group.constituents[1].clone(),
                        Some(crate::ops::MergedDenseProjection::from_packed(group)),
                    ),
                    None => (
                        ReplicatedLayer::new_with_lora_spec(
                            qkv_spec,
                            cfg.quantization_config(),
                            false,
                            vb_la.pp("in_proj_qkv"),
                        )?,
                        ReplicatedLayer::new_with_lora_spec(
                            z_spec,
                            cfg.quantization_config(),
                            false,
                            vb_la.pp("in_proj_z"),
                        )?,
                        None,
                    ),
                };
                let packed_b_a = ReplicatedLayer::new_packed(
                    &[b_spec.clone(), a_spec.clone()],
                    &["in_proj_b", "in_proj_a"],
                    cfg.quantization_config(),
                    false,
                    vb_la.clone(),
                )?;
                let (in_proj_b, in_proj_a, merged_b_a) = match &packed_b_a {
                    Some(group) => (
                        group.constituents[0].clone(),
                        group.constituents[1].clone(),
                        Some(crate::ops::MergedDenseProjection::from_packed(group)),
                    ),
                    None => (
                        ReplicatedLayer::new_with_lora_spec(
                            b_spec,
                            cfg.quantization_config(),
                            false,
                            vb_la.pp("in_proj_b"),
                        )?,
                        ReplicatedLayer::new_with_lora_spec(
                            a_spec,
                            cfg.quantization_config(),
                            false,
                            vb_la.pp("in_proj_a"),
                        )?,
                        None,
                    ),
                };
                GdnInputProjection::Split {
                    in_proj_qkv,
                    in_proj_z,
                    in_proj_b,
                    in_proj_a,
                    merged_qkv_z,
                    merged_b_a,
                    #[cfg(feature = "v100")]
                    merged_qkvz_ba: None,
                }
            }
            GdnInputProjectionKind::SplitQkvzGroupedBa => {
                let qkv_spec = LoraLinearSpec::replicated(dims.hidden_size, dims.conv_dim);
                let z_spec = LoraLinearSpec::replicated(dims.hidden_size, dims.value_dim);
                let packed_qkv_z = ReplicatedLayer::new_packed(
                    &[qkv_spec, z_spec],
                    &["in_proj_qkv", "in_proj_z"],
                    cfg.quantization_config(),
                    false,
                    vb_la.clone(),
                )?;
                let (in_proj_qkv, in_proj_z, merged_qkv_z) = match &packed_qkv_z {
                    Some(group) => (
                        group.constituents[0].clone(),
                        group.constituents[1].clone(),
                        Some(crate::ops::MergedDenseProjection::from_packed(group)),
                    ),
                    None => (
                        ReplicatedLayer::new(
                            dims.hidden_size,
                            dims.conv_dim,
                            cfg.quantization_config(),
                            false,
                            vb_la.pp("in_proj_qkv"),
                        )?,
                        ReplicatedLayer::new(
                            dims.hidden_size,
                            dims.value_dim,
                            cfg.quantization_config(),
                            false,
                            vb_la.pp("in_proj_z"),
                        )?,
                        None,
                    ),
                };
                GdnInputProjection::SplitQkvzGroupedBa {
                    in_proj_qkv,
                    in_proj_z,
                    in_proj_ba: ReplicatedLayer::new(
                        dims.hidden_size,
                        dims.ba_out_dim(),
                        cfg.quantization_config(),
                        false,
                        vb_la.pp("in_proj_ba"),
                    )?,
                    merged_qkv_z,
                }
            }
        };
        let conv1d_weight = move_to_target(
            vb_la.get((dims.conv_dim, 1, dims.conv_kernel_size), "conv1d.weight")?,
            isq_target_device.as_ref(),
        )?;
        // The recurrence consumes these in f32 every step; A_log is f32 in the checkpoint anyway
        let vb_f32 = vb_la.clone().set_dtype(DType::F32);
        let dt_bias = move_to_target(
            vb_f32.get(dims.num_v_heads, "dt_bias")?,
            isq_target_device.as_ref(),
        )?;
        let a_log = move_to_target(
            vb_f32.get(dims.num_v_heads, "A_log")?,
            isq_target_device.as_ref(),
        )?;

        let norm = RmsNormGated::new(
            dims.head_v_dim,
            cfg.rms_norm_eps(),
            cfg.output_gate_activation(),
            vb_la.pp("norm"),
            isq_target_device.as_ref(),
        )?;
        let out_spec = row_input_lora_spec(
            dims.value_dim,
            dims.hidden_size,
            comm,
            split_lora_maps.as_ref().map(|maps| maps.value.clone()),
        )?;
        let out_proj = RowParallelLayer::new_with_lora_spec(
            out_spec,
            cfg.quantization_config(),
            false,
            comm,
            vb_la.pp("out_proj"),
        )?;
        #[cfg(feature = "v100")]
        let out_proj = if !loading_isq && vb_la.lora_registry().is_none() && comm.world_size() == 1
        {
            super::v100::maybe_wrap_out_proj_w8(out_proj, comm)?
        } else {
            out_proj
        };

        Ok(Self {
            input_proj,
            conv1d_weight,
            dt_bias,
            a_log,
            norm,
            out_proj,
        })
    }
}

fn move_to_target(tensor: Tensor, target_device: Option<&Device>) -> Result<Tensor> {
    if let Some(target_device) = target_device {
        tensor.to_device(target_device)
    } else {
        Ok(tensor)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use mistralrs_quant::{distributed::Id, linear_no_bias, ShardedSafeTensors};

    use super::*;

    const TEST_TP_WORLD_SIZE: usize = 2;
    const INPUT_SHARD_ASSERT_EPS: f32 = 1e-6;

    fn split_fp8_fixture(
        algorithm: &str,
    ) -> Result<(GdnDims, ShardedVarBuilder, Option<QuantizedConfig>)> {
        let dims = dims(GdnVHeadLayout::Grouped);
        let config = Some(
            serde_json::from_value(serde_json::json!({
                "quant_method": "modelopt",
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {
                    "linear_attn.in_proj_qkv": {"quant_algo": algorithm},
                    "linear_attn.in_proj_z": {"quant_algo": algorithm},
                },
            }))
            .unwrap(),
        );
        let mut tensors = HashMap::new();
        let output_rows = [
            dims.conv_dim,
            dims.value_dim,
            dims.num_v_heads,
            dims.num_v_heads,
        ];
        for (idx, (name, rows)) in SPLIT_INPUT_PROJECTIONS
            .into_iter()
            .zip(output_rows)
            .enumerate()
        {
            let prefix = format!("linear_attn.{name}");
            let values = (0..rows * dims.hidden_size)
                .map(|index| (((index * 7 + idx) % 17) as f32 - 8.) * 0.125)
                .collect::<Vec<_>>();
            let dtype = if idx < 2 { DType::F8E4M3 } else { DType::F16 };
            tensors.insert(
                format!("{prefix}.weight"),
                Tensor::from_vec(values, (rows, dims.hidden_size), &Device::Cpu)?
                    .to_dtype(dtype)?,
            );
            if idx < 2 {
                let scale = if algorithm == "FP8_PER_CHANNEL_PER_TOKEN" {
                    Tensor::from_vec(
                        (0..rows)
                            .map(|row| (row + 1) as f32 * 0.03125)
                            .collect::<Vec<_>>(),
                        rows,
                        &Device::Cpu,
                    )?
                } else {
                    Tensor::new(0.375f32, &Device::Cpu)?
                };
                tensors.insert(format!("{prefix}.weight_scale"), scale);
                tensors.insert(
                    format!("{prefix}.input_scale"),
                    Tensor::new(0.5f32, &Device::Cpu)?,
                );
            }
        }
        let vb = ShardedSafeTensors::wrap(tensors, DType::F16, Device::Cpu).pp("linear_attn");
        Ok((dims, vb, config))
    }

    #[test]
    fn quantized_gdn_row_shards_preserve_fp8_scales_and_projection_outputs() -> Result<()> {
        let comm = Arc::new(Comm::from_device(
            Id::new(),
            &Device::Cpu,
            0,
            TEST_TP_WORLD_SIZE,
        )?);
        for algorithm in ["FP8", "FP8_PER_CHANNEL_PER_TOKEN"] {
            let (dims, vb, config) = split_fp8_fixture(algorithm)?;
            assert!(quantized_split_inputs_support_row_shards(
                &vb, &dims, &config
            )?);
            let output_rows = [
                dims.conv_dim,
                dims.value_dim,
                dims.num_v_heads,
                dims.num_v_heads,
            ];
            let input = Tensor::from_vec(
                (0..3 * dims.hidden_size)
                    .map(|index| ((index % 13) as f32 - 6.) * 0.125)
                    .collect::<Vec<_>>(),
                (3, dims.hidden_size),
                &Device::Cpu,
            )?;
            for rank in 0..TEST_TP_WORLD_SIZE {
                let mut local_weights = Vec::new();
                let mut expected_outputs = Vec::new();
                for (name, rows) in SPLIT_INPUT_PROJECTIONS.into_iter().zip(output_rows) {
                    let projection = vb.pp(name);
                    let full = linear_no_bias(dims.hidden_size, rows, &config, projection.clone())?
                        .dequantize_w()?
                        .to_dtype(DType::F32)?;
                    let ranges = if name == "in_proj_qkv" {
                        let key_rows = dims.key_dim / TEST_TP_WORLD_SIZE;
                        let value_rows = dims.value_dim / TEST_TP_WORLD_SIZE;
                        vec![
                            (rank * key_rows, key_rows),
                            (dims.key_dim + rank * key_rows, key_rows),
                            (2 * dims.key_dim + rank * value_rows, value_rows),
                        ]
                    } else {
                        vec![(
                            rank * (rows / TEST_TP_WORLD_SIZE),
                            rows / TEST_TP_WORLD_SIZE,
                        )]
                    };
                    let mut pieces = Vec::new();
                    let mut expected_weights = Vec::new();
                    let full_output = input.matmul(&full.t()?)?;
                    let mut output_pieces = Vec::new();
                    for (offset, len) in ranges {
                        let weight = load_split_input_shard(
                            projection.clone(),
                            [rows, dims.hidden_size],
                            &config,
                            &comm,
                            Shard::Offset {
                                dim: 0,
                                offset,
                                len,
                            },
                        )?;
                        assert_eq!(weight.dtype(), DType::F16);
                        pieces.push(weight.to_dtype(DType::F32)?);
                        expected_weights.push(full.narrow(0, offset, len)?);
                        output_pieces.push(full_output.narrow(1, offset, len)?);
                    }
                    let local = Tensor::cat(&pieces, 0)?;
                    assert_eq!(
                        local.to_vec2::<f32>()?,
                        Tensor::cat(&expected_weights, 0)?.to_vec2::<f32>()?,
                    );
                    local_weights.push(local);
                    expected_outputs.push(Tensor::cat(&output_pieces, 1)?);
                }
                let actual = input.matmul(&Tensor::cat(&local_weights, 0)?.t()?)?;
                let expected = Tensor::cat(&expected_outputs, 1)?;
                let error = actual
                    .flatten_all()?
                    .to_vec1::<f32>()?
                    .iter()
                    .zip(expected.flatten_all()?.to_vec1::<f32>()?)
                    .map(|(actual, expected)| (actual - expected).abs())
                    .fold(0f32, f32::max);
                assert!(
                    error <= INPUT_SHARD_ASSERT_EPS,
                    "{algorithm} rank={rank} error={error}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn quantized_gdn_row_shards_preserve_nvfp4_scales_and_projection_outputs() -> Result<()> {
        let mut d = dims(GdnVHeadLayout::Grouped);
        d.hidden_size = NVFP4_BLOCK_SIZE;
        let comm = Arc::new(Comm::from_device(
            Id::new(),
            &Device::Cpu,
            0,
            TEST_TP_WORLD_SIZE,
        )?);
        let config = Some(
            serde_json::from_value(serde_json::json!({
                "quant_method": "modelopt",
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {
                    "linear_attn.in_proj_qkv": {"quant_algo": "W4A16_NVFP4"},
                    "linear_attn.in_proj_z": {"quant_algo": "W4A16_NVFP4"},
                },
            }))
            .unwrap(),
        );
        let mut tensors = HashMap::new();
        let output_rows = [d.conv_dim, d.value_dim, d.num_v_heads, d.num_v_heads];
        for (idx, (name, rows)) in SPLIT_INPUT_PROJECTIONS
            .into_iter()
            .zip(output_rows)
            .enumerate()
        {
            let prefix = format!("linear_attn.{name}");
            if idx < 2 {
                let packed: Vec<u8> = (0..rows * (d.hidden_size / 2))
                    .map(|i| (((i * 5 + idx) & 0x0f) | (((i * 3 + 1) & 0x0f) << 4)) as u8)
                    .collect();
                let scales: Vec<f32> = (0..rows * (d.hidden_size / NVFP4_BLOCK_SIZE))
                    .map(|i| (i % 7 + 1) as f32 * 0.25)
                    .collect();
                tensors.insert(
                    format!("{prefix}.weight"),
                    Tensor::from_vec(packed, (rows, d.hidden_size / 2), &Device::Cpu)?,
                );
                tensors.insert(
                    format!("{prefix}.weight_scale"),
                    Tensor::from_vec(
                        scales,
                        (rows, d.hidden_size / NVFP4_BLOCK_SIZE),
                        &Device::Cpu,
                    )?
                    .to_dtype(DType::F8E4M3)?,
                );
                tensors.insert(
                    format!("{prefix}.weight_scale_2"),
                    Tensor::new(0.125f32, &Device::Cpu)?,
                );
            } else {
                let values = (0..rows * d.hidden_size)
                    .map(|i| (((i * 7 + idx) % 13) as f32 - 6.) * 0.125)
                    .collect::<Vec<_>>();
                tensors.insert(
                    format!("{prefix}.weight"),
                    Tensor::from_vec(values, (rows, d.hidden_size), &Device::Cpu)?
                        .to_dtype(DType::F16)?,
                );
            }
        }
        let vb = ShardedSafeTensors::wrap(tensors, DType::F16, Device::Cpu).pp("linear_attn");
        assert!(quantized_split_inputs_support_row_shards(&vb, &d, &config)?);
        let input = Tensor::from_vec(
            (0..3 * d.hidden_size)
                .map(|i| ((i % 11) as f32 - 5.) * 0.125)
                .collect::<Vec<_>>(),
            (3, d.hidden_size),
            &Device::Cpu,
        )?;
        for rank in 0..TEST_TP_WORLD_SIZE {
            let mut local_weights = Vec::new();
            let mut expected_outputs = Vec::new();
            for (name, rows) in SPLIT_INPUT_PROJECTIONS.into_iter().zip(output_rows) {
                let projection = vb.pp(name);
                let full = linear_no_bias(d.hidden_size, rows, &config, projection.clone())?
                    .dequantize_w()?
                    .to_dtype(DType::F32)?;
                let ranges = if name == "in_proj_qkv" {
                    let key_rows = d.key_dim / TEST_TP_WORLD_SIZE;
                    let value_rows = d.value_dim / TEST_TP_WORLD_SIZE;
                    vec![
                        (rank * key_rows, key_rows),
                        (d.key_dim + rank * key_rows, key_rows),
                        (2 * d.key_dim + rank * value_rows, value_rows),
                    ]
                } else {
                    vec![(
                        rank * (rows / TEST_TP_WORLD_SIZE),
                        rows / TEST_TP_WORLD_SIZE,
                    )]
                };
                let full_output = input.matmul(&full.t()?)?;
                let mut pieces = Vec::new();
                let mut output_pieces = Vec::new();
                for (offset, len) in ranges {
                    let weight = load_split_input_shard(
                        projection.clone(),
                        [rows, d.hidden_size],
                        &config,
                        &comm,
                        Shard::Offset {
                            dim: 0,
                            offset,
                            len,
                        },
                    )?;
                    assert_eq!(weight.dtype(), DType::F16);
                    pieces.push(weight.to_dtype(DType::F32)?);
                    output_pieces.push(full_output.narrow(1, offset, len)?);
                }
                local_weights.push(Tensor::cat(&pieces, 0)?);
                expected_outputs.push(Tensor::cat(&output_pieces, 1)?);
            }
            let actual = input.matmul(&Tensor::cat(&local_weights, 0)?.t()?)?;
            let expected = Tensor::cat(&expected_outputs, 1)?;
            let error = actual
                .flatten_all()?
                .to_vec1::<f32>()?
                .iter()
                .zip(expected.flatten_all()?.to_vec1::<f32>()?)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(
                error <= INPUT_SHARD_ASSERT_EPS,
                "nvfp4 rank={rank} error={error}"
            );
        }
        Ok(())
    }

    #[test]
    fn quantized_gdn_tp_declines_unsupported_formats_and_scale_layouts() -> Result<()> {
        let (dims, vb, _) = split_fp8_fixture("FP8")?;
        for raw in [
            serde_json::json!({"quant_method": "fp8", "weight_block_size": [2, 2]}),
            serde_json::json!({"quant_method": "modelopt", "quant_algo": "W4A16_NVFP4"}),
            serde_json::json!({
                "quant_method": "modelopt", "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {
                    "linear_attn.in_proj_qkv": {"quant_algo": "FP8"},
                    "linear_attn.in_proj_z": {"quant_algo": "W4A16_NVFP4"},
                }
            }),
        ] {
            let config = Some(serde_json::from_value(raw).unwrap());
            assert!(!quantized_split_inputs_support_row_shards(
                &vb, &dims, &config
            )?);
        }
        let config =
            Some(serde_json::from_value(serde_json::json!({"quant_method": "fp8"})).unwrap());
        let vb = ShardedSafeTensors::wrap(
            HashMap::from([(
                "in_proj_qkv.weight_scale".to_string(),
                Tensor::new(&[1f32, 2., 3.], &Device::Cpu)?,
            )]),
            DType::F16,
            Device::Cpu,
        );
        assert!(!quantized_split_inputs_support_row_shards(
            &vb, &dims, &config
        )?);
        assert!(!quantized_split_inputs_support_row_shards(
            &vb, &dims, &None
        )?);
        Ok(())
    }

    #[test]
    fn split_gdn_input_quantization_checks_every_projection() -> Result<()> {
        let prefix = "model.language_model.layers.0.linear_attn";
        for projection in SPLIT_INPUT_PROJECTIONS {
            for algorithm in ["FP8", "W4A16_NVFP4"] {
                let mut quantized_layers = serde_json::Map::new();
                quantized_layers.insert(
                    format!("{prefix}.{projection}"),
                    serde_json::json!({"quant_algo": algorithm}),
                );
                let config = serde_json::from_value(serde_json::json!({
                    "quant_method": "modelopt",
                    "quant_algo": "MIXED_PRECISION",
                    "quantized_layers": quantized_layers,
                }))
                .unwrap();
                assert!(!split_inputs_are_unquantized(prefix, &Some(config))?);
            }
        }
        Ok(())
    }

    #[test]
    fn split_gdn_unquantized_inputs_allow_quantized_output() -> Result<()> {
        let prefix = "model.language_model.layers.0.linear_attn";
        let config = serde_json::from_value(serde_json::json!({
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {
                format!("{prefix}.out_proj"): {"quant_algo": "FP8"},
            },
        }))
        .unwrap();
        assert!(split_inputs_are_unquantized(prefix, &Some(config))?);
        let config = serde_json::from_value(serde_json::json!({
            "quant_method": "fp8",
            "modules_to_not_convert": SPLIT_INPUT_PROJECTIONS
                .map(|projection| format!("{prefix}.{projection}")),
        }))
        .unwrap();
        assert!(split_inputs_are_unquantized(prefix, &Some(config))?);
        assert!(split_inputs_are_unquantized(prefix, &None)?);
        Ok(())
    }

    #[test]
    fn split_gdn_other_quantization_never_reads_raw_weights() -> Result<()> {
        let config = serde_json::from_value(serde_json::json!({
            "quant_method": "gptq",
            "bits": 4,
            "group_size": 128,
        }))
        .unwrap();
        assert!(!split_inputs_are_unquantized(
            "model.layers.0.linear_attn",
            &Some(config)
        )?);
        Ok(())
    }

    fn dims(layout: GdnVHeadLayout) -> GdnDims {
        GdnDims {
            hidden_size: 8,
            num_k_heads: 2,
            num_v_heads: 4,
            head_k_dim: 2,
            head_v_dim: 2,
            conv_kernel_size: 3,
            key_dim: 4,
            value_dim: 8,
            conv_dim: 16,
            v_per_group: 2,
            v_head_layout: layout,
        }
    }

    #[test]
    fn tiled_split_lora_maps_runtime_features_to_grouped_adapter_features() -> Result<()> {
        let maps =
            split_gdn_lora_maps(&dims(GdnVHeadLayout::Tiled))?.expect("tiled layout has LoRA maps");
        assert_eq!(&*maps.heads, &[0, 2, 1, 3]);
        assert_eq!(&*maps.value, &[0, 1, 4, 5, 2, 3, 6, 7]);
        assert_eq!(
            &*maps.qkv,
            &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15]
        );
        assert!(split_gdn_lora_maps(&dims(GdnVHeadLayout::Grouped))?.is_none());
        Ok(())
    }

    #[test]
    fn tiled_layout_rejects_non_split_projection_shapes() {
        assert!(
            validate_projection_layout(GdnVHeadLayout::Tiled, GdnInputProjectionKind::Split)
                .is_ok()
        );
        for kind in [
            GdnInputProjectionKind::Grouped,
            GdnInputProjectionKind::SplitQkvzGroupedBa,
        ] {
            let error = validate_projection_layout(GdnVHeadLayout::Tiled, kind)
                .unwrap_err()
                .to_string();
            assert!(error.contains("requires split QKV/Z/B/A"), "{error}");
        }
        for kind in [
            GdnInputProjectionKind::Grouped,
            GdnInputProjectionKind::Split,
            GdnInputProjectionKind::SplitQkvzGroupedBa,
        ] {
            assert!(validate_projection_layout(GdnVHeadLayout::Grouped, kind).is_ok());
        }
    }
}
