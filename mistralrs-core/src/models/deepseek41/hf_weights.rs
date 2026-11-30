//! HF DeepSeek-V4.1 tensor mapping, TP slicing, FP8 [32,32] dequant, W8 dense wrapping, and SM70 MXFP4 packing.

use std::{
    ops::Range,
    path::{Path, PathBuf},
    sync::Arc,
};

use anyhow::{bail, ensure, Context, Result};
use candle_core::{DType, Device, Tensor};
use candle_nn::Linear;
#[cfg(feature = "v100")]
use mistralrs_quant::{v100_w8_enabled, V100W8Linear};
use mistralrs_quant::{QuantMethod, QuantMethodConfig, Shard, UnquantLinear};

use super::{
    config::{split_units, Deepseek41Config, ExpertTpPolicy, TpPlan, SUPERBLOCK},
    mxfp4::{
        dequant_fp8_e8m0_block32_to_f32, pack_mxfp4_matrix_sm70, try_fold_nvfp4_to_mxfp4,
        Mxfp4PackedTile, FP8_BLOCK32, MXFP4_BLOCK, NVFP4_GROUP,
    },
    shard_reader::{decode_f32_slice, Cut, Located, ShardDtype, ShardReader},
};

const WEIGHT_SUFFIX: &str = ".weight";
const SCALE_SUFFIX: &str = ".scale";
const NVFP4_SCALE_SUFFIX: &str = ".weight_scale";
const NVFP4_GLOBAL_SCALE_SUFFIX: &str = ".weight_scale_2";
const ENGRAM_EMBED_PREFIX: &str = "layers.";
const ENGRAM_EMBED_MID: &str = ".engram.embed.weight";
const V100_W8_K_ALIGN: usize = 8;
const PACKED_NIBBLES_PER_BYTE: usize = 2;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct EngramShardRef {
    pub layer: usize,
    pub weight_name: String,
    pub weight: Located,
    pub scale_name: Option<String>,
    pub scale: Option<Located>,
    pub file_path: PathBuf,
    pub scale_file_path: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExpertProj {
    W1,
    W2,
    W3,
}

impl ExpertProj {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::W1 => "w1",
            Self::W2 => "w2",
            Self::W3 => "w3",
        }
    }
}

pub(crate) struct DenseCutSpec<'a> {
    pub prefix: &'a str,
    pub expected_shape: (usize, usize),
    pub shard: Shard,
    pub dtype: DType,
}

pub(crate) struct DenseLinearSpec<'a> {
    pub prefix: &'a str,
    pub expected_shape: (usize, usize),
    pub shard: Shard,
    pub act: DType,
    pub allow_v100_w8: bool,
}

pub(crate) fn scan_engram_refs(reader: &ShardReader) -> Result<Vec<EngramShardRef>> {
    let mut refs = Vec::new();
    for name in reader.names() {
        let Some(rest) = name.strip_prefix(ENGRAM_EMBED_PREFIX) else {
            continue;
        };
        let Some(layer_str) = rest.strip_suffix(ENGRAM_EMBED_MID) else {
            continue;
        };
        let Ok(layer) = layer_str.parse::<usize>() else {
            continue;
        };
        let weight = reader
            .get(name)
            .with_context(|| format!("missing indexed engram tensor {name}"))?
            .clone();
        let scale_key = format!("layers.{layer}.engram.embed.scale");
        let (scale_name, scale) = match reader.get(&scale_key) {
            Some(loc) => (Some(scale_key), Some(loc.clone())),
            None => (None, None),
        };
        let file_path = reader
            .file_path(weight.file)
            .map(Path::to_path_buf)
            .with_context(|| format!("missing shard path for {name}"))?;
        let scale_file_path = scale
            .as_ref()
            .and_then(|s| reader.file_path(s.file))
            .map(Path::to_path_buf);
        refs.push(EngramShardRef {
            layer,
            weight_name: name.to_string(),
            weight,
            scale_name,
            scale,
            file_path,
            scale_file_path,
        });
    }
    refs.sort_by_key(|r| r.layer);
    Ok(refs)
}

pub(crate) fn even_shard(dim: usize, tp: TpPlan) -> Shard {
    if tp.world == 1 {
        Shard::default()
    } else {
        Shard::Simple {
            dim,
            rank: tp.rank,
            world_size: tp.world,
        }
    }
}

pub(crate) fn island_even_shard(dim: usize, tp: TpPlan) -> Shard {
    if tp.island_world == 1 {
        Shard::default()
    } else {
        Shard::Simple {
            dim,
            rank: tp.island_rank,
            world_size: tp.island_world,
        }
    }
}

pub(crate) fn range_shard(dim: usize, range: &Range<usize>) -> Shard {
    Shard::Offset {
        dim,
        offset: range.start,
        len: range.len(),
    }
}

pub(crate) fn hf_expert_width(
    cfg: &Deepseek41Config,
    tp: TpPlan,
    layer: usize,
) -> Result<Range<usize>> {
    if tp.world == 1 {
        return Ok(0..cfg.moe_intermediate_size);
    }
    if tp.hierarchical_tp8 {
        return Ok(tp.routed_expert_width(cfg, layer));
    }
    if tp.expert_policy == ExpertTpPolicy::BalancedRows
        || cfg.moe_intermediate_size.is_multiple_of(SUPERBLOCK)
    {
        return Ok(tp.expert_width(cfg, layer));
    }
    ensure!(
        cfg.moe_intermediate_size.is_multiple_of(MXFP4_BLOCK),
        "moe_intermediate_size {} must divide by {MXFP4_BLOCK} for TP slicing",
        cfg.moe_intermediate_size
    );
    let units = cfg.moe_intermediate_size / MXFP4_BLOCK;
    let range = &split_units(units, tp.world, layer)[tp.rank];
    ensure!(
        !range.is_empty(),
        "rank {} has empty expert width for intermediate {} / world {}",
        tp.rank,
        cfg.moe_intermediate_size,
        tp.world
    );
    Ok(range.start * MXFP4_BLOCK..range.end * MXFP4_BLOCK)
}

pub(crate) fn expert_shard_cut(
    cfg: &Deepseek41Config,
    tp: TpPlan,
    layer: usize,
    proj: ExpertProj,
) -> Result<Cut> {
    let width = hf_expert_width(cfg, tp, layer)?;
    match proj {
        ExpertProj::W1 | ExpertProj::W3 => Ok(Cut {
            row0: width.start,
            rows: width.len(),
            col0: 0,
            cols: cfg.hidden_size,
        }),
        ExpertProj::W2 => {
            if tp.expert_policy == ExpertTpPolicy::BalancedRows {
                let out = tp.expert_output(cfg);
                Ok(Cut {
                    row0: out.start,
                    rows: out.len(),
                    col0: 0,
                    cols: cfg.moe_intermediate_size,
                })
            } else {
                ensure!(
                    width.start.is_multiple_of(MXFP4_BLOCK)
                        && width.len().is_multiple_of(MXFP4_BLOCK),
                    "w2 column cut {width:?} must align to {MXFP4_BLOCK}"
                );
                Ok(Cut {
                    row0: 0,
                    rows: cfg.hidden_size,
                    col0: width.start,
                    cols: width.len(),
                })
            }
        }
    }
}

pub(crate) fn wo_a_group_shards(cfg: &Deepseek41Config, tp: TpPlan) -> Vec<Shard> {
    tp.local_groups(cfg)
        .map(|group| range_shard(0, &(group * cfg.o_lora_rank..(group + 1) * cfg.o_lora_rank)))
        .collect()
}

pub(crate) fn wq_b_shard(tp: TpPlan) -> Shard {
    island_even_shard(0, tp)
}

pub(crate) fn wo_b_shard(tp: TpPlan) -> Shard {
    island_even_shard(1, tp)
}

pub(crate) fn shared_expert_shards(
    cfg: &Deepseek41Config,
    tp: TpPlan,
    layer: usize,
) -> Result<[Shard; 3]> {
    let width = if tp.hierarchical_tp8 {
        tp.shared_expert_width(cfg, layer)
    } else {
        hf_expert_width(cfg, tp, layer)?
    };
    let down = if tp.expert_policy == ExpertTpPolicy::BalancedRows {
        range_shard(0, &tp.expert_output(cfg))
    } else {
        range_shard(1, &width)
    };
    Ok([range_shard(0, &width), range_shard(0, &width), down])
}

pub(crate) fn engram_wkv_shard(cfg: &Deepseek41Config, tp: TpPlan) -> Shard {
    range_shard(0, &tp.engram_rows(cfg))
}

fn require_loc<'a>(reader: &'a ShardReader, name: &str) -> Result<&'a Located> {
    reader
        .get(name)
        .with_context(|| format!("missing tensor `{name}` in safetensors shards"))
}

pub(crate) fn read_1d_f32_vec(
    reader: &ShardReader,
    name: &str,
    expected_len: usize,
) -> Result<Vec<f32>> {
    let loc = match reader.get(name) {
        Some(loc) => loc,
        None if !name.ends_with(WEIGHT_SUFFIX) => {
            let alt = format!("{name}{WEIGHT_SUFFIX}");
            require_loc(reader, &alt)?
        }
        None => bail!("missing tensor `{name}` in safetensors shards"),
    };
    ensure!(
        loc.numel() == expected_len
            && (loc.shape == [expected_len]
                || loc.shape == [1, expected_len]
                || loc.shape == [expected_len, 1]),
        "tensor `{name}` shape {:?} does not match expected length {expected_len}",
        loc.shape
    );
    let values = reader.read_f32(loc)?;
    ensure!(
        values.len() == expected_len,
        "tensor `{name}` decoded {} values, expected {expected_len}",
        values.len()
    );
    Ok(values)
}

pub(crate) fn read_1d_f32_tensor(
    reader: &ShardReader,
    name: &str,
    expected_len: usize,
    device: &Device,
) -> Result<Tensor> {
    let values = read_1d_f32_vec(reader, name, expected_len)?;
    Ok(Tensor::from_vec(values, expected_len, &Device::Cpu)?.to_device(device)?)
}

fn normalize_matrix_locs(
    weight: &Located,
    scale: Option<&Located>,
    expected_shape: (usize, usize),
    name: &str,
) -> Result<(Located, Option<Located>)> {
    let w_norm = match weight.shape.as_slice() {
        &[r, c] if (r, c) == expected_shape => weight.clone(),
        &[g, r, c] if g * r == expected_shape.0 && c == expected_shape.1 => Located {
            shape: vec![g * r, c],
            ..weight.clone()
        },
        other => bail!("tensor `{name}` has shape {other:?}, expected {expected_shape:?}"),
    };
    let s_norm = match scale {
        None => None,
        Some(s) => {
            let exp_sr = expected_shape.0.div_ceil(FP8_BLOCK32);
            let exp_sc = expected_shape.1.div_ceil(FP8_BLOCK32);
            let loc = match s.shape.as_slice() {
                &[sr, sc] if (sr, sc) == (exp_sr, exp_sc) => s.clone(),
                &[g, sr, sc] if g * sr == exp_sr && sc == exp_sc => Located {
                    shape: vec![exp_sr, exp_sc],
                    ..s.clone()
                },
                other => {
                    bail!("scale for `{name}` has shape {other:?}, expected [{exp_sr}, {exp_sc}]")
                }
            };
            Some(loc)
        }
    };
    Ok((w_norm, s_norm))
}

fn read_fp8_block32_cut(
    reader: &ShardReader,
    weight_loc: &Located,
    scale_loc: &Located,
    cut: &Cut,
    name: &str,
) -> Result<Vec<f32>> {
    ensure!(
        weight_loc.dtype == ShardDtype::F8E4M3 && scale_loc.dtype == ShardDtype::F8E8M0,
        "tensor `{name}` with .scale expects F8_E4M3 + F8_E8M0, got {:?} + {:?}",
        weight_loc.dtype,
        scale_loc.dtype
    );
    let sr0 = cut.row0 / FP8_BLOCK32;
    let sr_end = (cut.row0 + cut.rows).div_ceil(FP8_BLOCK32);
    let sc0 = cut.col0 / FP8_BLOCK32;
    let sc_end = (cut.col0 + cut.cols).div_ceil(FP8_BLOCK32);
    let scale_cut = Cut {
        row0: sr0,
        rows: sr_end - sr0,
        col0: sc0,
        cols: sc_end - sc0,
    };
    let scales = reader.read_cut(scale_loc, &scale_cut)?;

    if cut.row0.is_multiple_of(FP8_BLOCK32) && cut.col0.is_multiple_of(FP8_BLOCK32) {
        let fp8 = reader.read_cut(weight_loc, cut)?;
        return dequant_fp8_e8m0_block32_to_f32(&fp8, &scales, cut.rows, cut.cols);
    }

    let aligned_row0 = sr0 * FP8_BLOCK32;
    let aligned_col0 = sc0 * FP8_BLOCK32;
    let aligned_cut = Cut {
        row0: aligned_row0,
        rows: cut.row0 + cut.rows - aligned_row0,
        col0: aligned_col0,
        cols: cut.col0 + cut.cols - aligned_col0,
    };
    let fp8 = reader.read_cut(weight_loc, &aligned_cut)?;
    let full = dequant_fp8_e8m0_block32_to_f32(&fp8, &scales, aligned_cut.rows, aligned_cut.cols)?;
    let row_skip = cut.row0 - aligned_row0;
    let col_skip = cut.col0 - aligned_col0;
    let mut cropped = Vec::with_capacity(cut.rows * cut.cols);
    for r in 0..cut.rows {
        let start = (row_skip + r) * aligned_cut.cols + col_skip;
        cropped.extend_from_slice(&full[start..start + cut.cols]);
    }
    Ok(cropped)
}

pub(crate) fn read_dense_matrix_cut(
    reader: &ShardReader,
    prefix: &str,
    expected_shape: (usize, usize),
    shard: Shard,
) -> Result<(Vec<f32>, usize, usize)> {
    let weight_key = format!("{prefix}{WEIGHT_SUFFIX}");
    let (weight_name, raw_weight, raw_scale) = if let Some(loc) = reader.get(&weight_key) {
        let scale_key = format!("{prefix}{SCALE_SUFFIX}");
        (weight_key, loc, reader.get(&scale_key))
    } else if let Some(loc) = reader.get(prefix) {
        let scale_key = format!("{prefix}{SCALE_SUFFIX}");
        (prefix.to_string(), loc, reader.get(&scale_key))
    } else {
        bail!("missing tensor `{weight_key}` (or `{prefix}`) in safetensors shards");
    };
    let (weight_loc, scale_loc) =
        normalize_matrix_locs(raw_weight, raw_scale, expected_shape, &weight_name)?;
    let cut = Cut::of_shard(expected_shape, shard)?;
    let values = match scale_loc {
        Some(ref scale) => read_fp8_block32_cut(reader, &weight_loc, scale, &cut, &weight_name)?,
        None => {
            ensure!(
                matches!(
                    weight_loc.dtype,
                    ShardDtype::Bf16 | ShardDtype::F16 | ShardDtype::F32
                ),
                "dense weight `{weight_name}` has dtype {:?} without .scale",
                weight_loc.dtype
            );
            let bytes = reader.read_cut(&weight_loc, &cut)?;
            decode_f32_slice(weight_loc.dtype, &bytes)?
        }
    };
    Ok((values, cut.rows, cut.cols))
}

pub(crate) fn upload_f32_matrix(
    values: Vec<f32>,
    rows: usize,
    cols: usize,
    dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    let host = Tensor::from_vec(values, (rows, cols), &Device::Cpu)?;
    let typed = if host.dtype() == dtype {
        host
    } else {
        host.to_dtype(dtype)?
    };
    Ok(typed.to_device(device)?)
}

pub(crate) fn load_dense_tensor(
    reader: &ShardReader,
    spec: &DenseCutSpec<'_>,
    device: &Device,
) -> Result<Tensor> {
    let (values, rows, cols) =
        read_dense_matrix_cut(reader, spec.prefix, spec.expected_shape, spec.shard)?;
    upload_f32_matrix(values, rows, cols, spec.dtype, device)
}

pub(crate) fn load_dense_linear(
    reader: &ShardReader,
    spec: &DenseLinearSpec<'_>,
    device: &Device,
) -> Result<Arc<dyn QuantMethod>> {
    let (values, rows, cols) =
        read_dense_matrix_cut(reader, spec.prefix, spec.expected_shape, spec.shard)?;
    #[cfg(feature = "v100")]
    if spec.allow_v100_w8
        && device.is_cuda()
        && v100_w8_enabled()
        && cols.is_multiple_of(V100_W8_K_ALIGN)
    {
        let w_f16 = upload_f32_matrix(values, rows, cols, DType::F16, device)?;
        let w8 = V100W8Linear::from_weight(&w_f16, None)?;
        return Ok(Arc::new(w8));
    }
    let weight = upload_f32_matrix(values, rows, cols, spec.act, device)?;
    Ok(Arc::new(UnquantLinear::new(
        QuantMethodConfig::Unquantized(Linear::new(weight, None)),
    )?))
}

pub(crate) fn load_routed_expert_tile(
    reader: &ShardReader,
    prefix: &str,
    expected_shape: (usize, usize),
    cut: &Cut,
) -> Result<Mxfp4PackedTile> {
    let (full_rows, full_cols) = expected_shape;
    ensure!(
        full_cols.is_multiple_of(MXFP4_BLOCK)
            && cut.row0 + cut.rows <= full_rows
            && cut.col0 + cut.cols <= full_cols
            && cut.col0.is_multiple_of(MXFP4_BLOCK)
            && cut.cols.is_multiple_of(MXFP4_BLOCK),
        "{prefix}: expert cut {cut:?} does not align to {MXFP4_BLOCK} inside {expected_shape:?}"
    );
    let weight_name = format!("{prefix}{WEIGHT_SUFFIX}");
    let weight_loc = require_loc(reader, &weight_name)?;
    ensure!(
        matches!(weight_loc.dtype, ShardDtype::U8 | ShardDtype::I8),
        "{weight_name} must be U8 or I8, got {:?}",
        weight_loc.dtype
    );
    ensure!(
        weight_loc.shape == [full_rows, full_cols / PACKED_NIBBLES_PER_BYTE],
        "{weight_name} shape {:?} does not match packed [{full_rows}, {}]",
        weight_loc.shape,
        full_cols / PACKED_NIBBLES_PER_BYTE
    );
    let code_cut = Cut {
        row0: cut.row0,
        rows: cut.rows,
        col0: cut.col0 / PACKED_NIBBLES_PER_BYTE,
        cols: cut.cols / PACKED_NIBBLES_PER_BYTE,
    };
    let raw_codes = reader.read_cut(weight_loc, &code_cut)?;

    let scale_name = format!("{prefix}{SCALE_SUFFIX}");
    let raw_e8m0 = if let Some(scale_loc) = reader.get(&scale_name) {
        ensure!(
            scale_loc.dtype == ShardDtype::F8E8M0,
            "{scale_name} must be F8_E8M0, got {:?}",
            scale_loc.dtype
        );
        ensure!(
            scale_loc.shape == [full_rows, full_cols / MXFP4_BLOCK],
            "{scale_name} shape {:?} does not match [{full_rows}, {}]",
            scale_loc.shape,
            full_cols / MXFP4_BLOCK
        );
        let scale_cut = Cut {
            row0: cut.row0,
            rows: cut.rows,
            col0: cut.col0 / MXFP4_BLOCK,
            cols: cut.cols / MXFP4_BLOCK,
        };
        reader.read_cut(scale_loc, &scale_cut)?
    } else {
        let ws_name = format!("{prefix}{NVFP4_SCALE_SUFFIX}");
        let ws2_name = format!("{prefix}{NVFP4_GLOBAL_SCALE_SUFFIX}");
        let ws_loc = require_loc(reader, &ws_name)?;
        let ws2_loc = require_loc(reader, &ws2_name)?;
        ensure!(
            ws_loc.dtype == ShardDtype::F8E4M3,
            "{ws_name} must be F8_E4M3, got {:?}",
            ws_loc.dtype
        );
        ensure!(
            ws_loc.shape == [full_rows, full_cols / NVFP4_GROUP],
            "{ws_name} shape {:?} does not match [{full_rows}, {}]",
            ws_loc.shape,
            full_cols / NVFP4_GROUP
        );
        ensure!(
            ws2_loc.numel() == 1,
            "{ws2_name} must be scalar, got shape {:?}",
            ws2_loc.shape
        );
        let ws_cut = Cut {
            row0: cut.row0,
            rows: cut.rows,
            col0: cut.col0 / NVFP4_GROUP,
            cols: cut.cols / NVFP4_GROUP,
        };
        let nvfp4_scales = reader.read_cut(ws_loc, &ws_cut)?;
        let global_scale = reader.read_f32(ws2_loc)?[0];
        try_fold_nvfp4_to_mxfp4(&nvfp4_scales, global_scale, cut.rows, cut.cols)
            .with_context(|| format!("{prefix}: NVFP4 scales cannot fold losslessly to MXFP4"))?
    };

    pack_mxfp4_matrix_sm70(&raw_codes, &raw_e8m0, cut.rows, cut.cols)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::deepseek41::mxfp4::{
        dequant_mxfp4_raw_reference, dequant_mxfp4_sm70_reference,
    };
    use float8::F8E4M3;
    use half::bf16;
    use safetensors::tensor::{Dtype as SafeDtype, TensorView};

    #[test]
    fn fp8_block32_reads_aligned_and_unaligned_cuts_accurately() -> Result<()> {
        let (rows, cols) = (48usize, 64usize);
        let s_rows = rows.div_ceil(FP8_BLOCK32);
        let s_cols = cols.div_ceil(FP8_BLOCK32);
        let fp8: Vec<u8> = (0..rows * cols)
            .map(|i| {
                let v = ((i % 7) as f32 - 3.0) * 0.5;
                F8E4M3::from_f32(v).to_bits()
            })
            .collect();
        let e8m0: Vec<u8> = (0..s_rows * s_cols).map(|i| 125 + (i as u8 * 2)).collect();
        let expected = dequant_fp8_e8m0_block32_to_f32(&fp8, &e8m0, rows, cols)?;

        let dir = tempfile::tempdir()?;
        let path = dir.path().join("model.safetensors");
        let views = vec![
            (
                "dense.weight",
                TensorView::new(SafeDtype::F8_E4M3, vec![rows, cols], &fp8)?,
            ),
            (
                "dense.scale",
                TensorView::new(SafeDtype::F8_E8M0, vec![s_rows, s_cols], &e8m0)?,
            ),
        ];
        safetensors::serialize_to_file(views, None, &path)?;
        let reader = ShardReader::open(&[path])?;

        for shard in [
            Shard::default(),
            Shard::Simple {
                dim: 1,
                rank: 1,
                world_size: 2,
            },
            Shard::Offset {
                dim: 0,
                offset: 20,
                len: 20,
            },
            Shard::Offset {
                dim: 1,
                offset: 13,
                len: 35,
            },
        ] {
            let cut = Cut::of_shard((rows, cols), shard)?;
            let (got, g_rows, g_cols) =
                read_dense_matrix_cut(&reader, "dense", (rows, cols), shard)?;
            assert_eq!((g_rows, g_cols), (cut.rows, cut.cols));
            for r in 0..cut.rows {
                for c in 0..cut.cols {
                    let want = expected[(cut.row0 + r) * cols + (cut.col0 + c)];
                    assert_eq!(got[r * cut.cols + c].to_bits(), want.to_bits());
                }
            }
        }
        Ok(())
    }

    #[test]
    fn dense_fallback_loads_bf16_without_scale() -> Result<()> {
        let (rows, cols) = (32usize, 32usize);
        let vals: Vec<f32> = (0..rows * cols)
            .map(|i| bf16::from_f32(((i % 19) as f32 - 9.0) * 0.25).to_f32())
            .collect();
        let raw_bf16: Vec<u8> = vals
            .iter()
            .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
            .collect();
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("model.safetensors");
        safetensors::serialize_to_file(
            vec![(
                "proj.weight",
                TensorView::new(SafeDtype::BF16, vec![rows, cols], &raw_bf16)?,
            )],
            None,
            &path,
        )?;
        let reader = ShardReader::open(&[path])?;
        let linear = load_dense_linear(
            &reader,
            &DenseLinearSpec {
                prefix: "proj",
                expected_shape: (rows, cols),
                shard: Shard::Simple {
                    dim: 0,
                    rank: 1,
                    world_size: 2,
                },
                act: DType::F32,
                allow_v100_w8: false,
            },
            &Device::Cpu,
        )?;
        let got = linear.dequantize_w()?.to_vec2::<f32>()?;
        assert_eq!(got.len(), 16);
        for (r, row) in got.iter().enumerate() {
            assert_eq!(row, &vals[(16 + r) * cols..(17 + r) * cols]);
        }
        Ok(())
    }

    #[test]
    fn routed_expert_packs_mxfp4_and_nvfp4_with_col_and_row_cuts() -> Result<()> {
        let (rows, cols) = (64usize, 64usize);
        let raw_codes: Vec<u8> = (0..rows * cols / 2)
            .map(|i| (((i * 3 + 1) % 16) as u8) | ((((i * 7 + 2) % 16) as u8) << 4))
            .collect();
        let raw_e8m0: Vec<u8> = (0..rows * (cols / MXFP4_BLOCK))
            .map(|i| 125 + (i % 5) as u8)
            .collect();
        let full_ref = dequant_mxfp4_raw_reference(&raw_codes, &raw_e8m0, rows, cols)?;

        let global_scale = 2.0f32;
        let nvfp4_scales: Vec<u8> = raw_e8m0
            .iter()
            .flat_map(|&e| {
                let s = 2.0f32.powi(i32::from(e) - 127) / global_scale;
                let q = F8E4M3::from_f32(s).to_bits();
                [q, q]
            })
            .collect();
        let gs_bytes = global_scale.to_le_bytes();

        let dir = tempfile::tempdir()?;
        let path = dir.path().join("model.safetensors");
        let views = vec![
            (
                "layers.0.ffn.experts.0.w1.weight",
                TensorView::new(SafeDtype::I8, vec![rows, cols / 2], &raw_codes)?,
            ),
            (
                "layers.0.ffn.experts.0.w1.scale",
                TensorView::new(SafeDtype::F8_E8M0, vec![rows, cols / 32], &raw_e8m0)?,
            ),
            (
                "layers.0.ffn.experts.0.w2.weight",
                TensorView::new(SafeDtype::U8, vec![rows, cols / 2], &raw_codes)?,
            ),
            (
                "layers.0.ffn.experts.0.w2.weight_scale",
                TensorView::new(SafeDtype::F8_E4M3, vec![rows, cols / 16], &nvfp4_scales)?,
            ),
            (
                "layers.0.ffn.experts.0.w2.weight_scale_2",
                TensorView::new(SafeDtype::F32, vec![], &gs_bytes)?,
            ),
        ];
        safetensors::serialize_to_file(views, None, &path)?;
        let reader = ShardReader::open(&[path])?;

        let row_cut = Cut {
            row0: 32,
            rows: 32,
            col0: 0,
            cols,
        };
        let tile_w1 =
            load_routed_expert_tile(&reader, "layers.0.ffn.experts.0.w1", (rows, cols), &row_cut)?;
        let got_w1 = dequant_mxfp4_sm70_reference(&tile_w1);
        assert_eq!(got_w1, full_ref[32 * cols..64 * cols]);

        let col_cut = Cut {
            row0: 0,
            rows,
            col0: 32,
            cols: 32,
        };
        let tile_w2 =
            load_routed_expert_tile(&reader, "layers.0.ffn.experts.0.w2", (rows, cols), &col_cut)?;
        let got_w2 = dequant_mxfp4_sm70_reference(&tile_w2);
        for r in 0..rows {
            assert_eq!(
                &got_w2[r * 32..(r + 1) * 32],
                &full_ref[r * cols + 32..r * cols + 64]
            );
        }
        Ok(())
    }

    #[test]
    fn scan_engram_refs_records_metadata_only() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("model.safetensors");
        let emb_w = vec![0xabu8; 16 * 16];
        let emb_s = vec![127u8; 16];
        safetensors::serialize_to_file(
            vec![
                (
                    "layers.1.engram.embed.weight",
                    TensorView::new(SafeDtype::I8, vec![16, 16], &emb_w)?,
                ),
                (
                    "layers.1.engram.embed.scale",
                    TensorView::new(SafeDtype::F8_E8M0, vec![16, 1], &emb_s)?,
                ),
            ],
            None,
            &path,
        )?;
        let reader = ShardReader::open(&[path])?;
        let refs = scan_engram_refs(&reader)?;
        assert_eq!(refs.len(), 1);
        assert_eq!(refs[0].layer, 1);
        assert_eq!(refs[0].weight.dtype, ShardDtype::I8);
        assert_eq!(refs[0].weight.shape, vec![16, 16]);
        assert_eq!(refs[0].scale.as_ref().unwrap().dtype, ShardDtype::F8E8M0);
        Ok(())
    }
}
