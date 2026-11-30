use std::collections::{BTreeMap, HashMap};

use candle_core::{quantized::gguf_file::Value, quantized::GgmlDType, Device, Result};
use half::f16;
use serde::Serialize;

use super::{
    archive::{
        qtensor_from_gguf_data, GgufArchive, GgufDType, GgufEndian, GgufHeader, GgufTensorInfo,
    },
    codecs::affine::{Q8Matrix, Q8Planes},
};

const SCHEMA_VERSION: u32 = 1;
const Q8_0_ID: u32 = 8;
const Q8_SAMPLE_BATCH_BLOCKS: usize = 128;

#[derive(Clone, Copy, Debug)]
pub struct InventoryOptions {
    pub tp_size: usize,
    pub q8_sample_blocks: usize,
}

#[derive(Debug, Serialize)]
pub struct GgufInventory {
    pub schema_version: u32,
    pub scope: &'static str,
    pub architecture: Option<String>,
    pub model_name: Option<String>,
    pub tp_size: usize,
    pub q8_sample_blocks: usize,
    pub storage_ranges_verified: bool,
    pub model_bindings_verified: bool,
    pub gpu_execution_verified: bool,
    pub known_tensor_bytes: usize,
    pub tensors_with_unknown_bytes: usize,
    pub tensors_without_candle_dtype: usize,
    pub dtypes: Vec<DtypeInventory>,
    pub tensors: Vec<TensorInventory>,
}

#[derive(Debug, Serialize)]
pub struct DtypeInventory {
    pub id: u32,
    pub name: &'static str,
    pub tensors: usize,
    pub known_bytes: usize,
    pub tensors_with_unknown_bytes: usize,
}

#[derive(Debug, Serialize)]
pub struct TensorInventory {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype_id: u32,
    pub dtype: &'static str,
    pub block_size: Option<usize>,
    pub bytes: Option<usize>,
    pub shard_index: usize,
    pub relative_offset: u64,
    pub little_endian: bool,
    pub inferred_role: TensorRole,
    pub candle_dtype_mapped: bool,
    pub tp_axis_candidates: Vec<TpAxisCandidate>,
    pub q8_sample: Option<Q8SampleCheck>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TensorRole {
    Embedding,
    PerLayerEmbedding,
    Output,
    Expert,
    SharedExpert,
    Router,
    StateSpace,
    HyperConnection,
    Attention,
    FeedForward,
    Norm,
    Other,
}

#[derive(Debug, Serialize)]
pub struct TpAxisCandidate {
    pub axis: usize,
    pub shard_len: Option<usize>,
    pub status: TpAxisStatus,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TpAxisStatus {
    BlockAligned,
    NonDivisible,
    SplitsQuantizationBlock,
    UnknownLayout,
}

#[derive(Debug, Serialize)]
pub struct Q8SampleCheck {
    pub blocks: usize,
    pub candle_f16_bits_match: bool,
    pub plane_roundtrip_bits_match: bool,
}

pub fn inspect_archive(archive: &GgufArchive, options: InventoryOptions) -> Result<GgufInventory> {
    if options.tp_size == 0 {
        candle_core::bail!("inventory TP size must be positive");
    }
    let mut infos = archive.tensors().values().collect::<Vec<_>>();
    infos.sort_by(|left, right| left.name().cmp(right.name()));
    let mut tensors = Vec::with_capacity(infos.len());
    for info in infos {
        let dtype = info.dtype();
        let bytes = info.byte_len();
        let candle_dtype_mapped = dtype.candle_dtype().is_ok();
        let little_endian = archive.shards()[info.shard_index()].endian() == GgufEndian::Little;
        let q8_sample = if dtype.raw() == Q8_0_ID && options.q8_sample_blocks > 0 && little_endian {
            Some(check_q8_sample(archive, info, options.q8_sample_blocks)?)
        } else {
            None
        };
        tensors.push(TensorInventory {
            name: info.name().to_owned(),
            shape: info.shape().to_vec(),
            dtype_id: dtype.raw(),
            dtype: dtype.name(),
            block_size: dtype.block_size(),
            bytes,
            shard_index: info.shard_index(),
            relative_offset: info.relative_offset(),
            little_endian,
            inferred_role: infer_role(info.name()),
            candle_dtype_mapped,
            tp_axis_candidates: tp_candidates(info.shape(), dtype, options.tp_size),
            q8_sample,
        });
    }
    summarize(archive.metadata(), options, tensors, true)
}

pub fn inspect_header(header: &GgufHeader, options: InventoryOptions) -> Result<GgufInventory> {
    if options.tp_size == 0 || options.q8_sample_blocks != 0 {
        candle_core::bail!(
            "header inventory requires positive TP size and zero weight sample blocks"
        );
    }
    let mut tensors = Vec::with_capacity(header.tensors().len());
    for info in header.tensors() {
        let dtype = info.dtype();
        tensors.push(TensorInventory {
            name: info.name().to_owned(),
            shape: info.shape().to_vec(),
            dtype_id: dtype.raw(),
            dtype: dtype.name(),
            block_size: dtype.block_size(),
            bytes: info.byte_len()?,
            shard_index: 0,
            relative_offset: info.relative_offset(),
            little_endian: header.endian() == GgufEndian::Little,
            inferred_role: infer_role(info.name()),
            candle_dtype_mapped: dtype.candle_dtype().is_ok(),
            tp_axis_candidates: tp_candidates(info.shape(), dtype, options.tp_size),
            q8_sample: None,
        });
    }
    summarize(header.metadata(), options, tensors, false)
}

fn summarize(
    metadata: &HashMap<String, Value>,
    options: InventoryOptions,
    mut tensors: Vec<TensorInventory>,
    storage_ranges_verified: bool,
) -> Result<GgufInventory> {
    tensors.sort_by(|left, right| left.name.cmp(&right.name));
    let mut dtypes = BTreeMap::new();
    let mut known_tensor_bytes = 0usize;
    let mut tensors_with_unknown_bytes = 0;
    let mut tensors_without_candle_dtype = 0;
    for tensor in &tensors {
        let summary = dtypes.entry(tensor.dtype_id).or_insert(DtypeInventory {
            id: tensor.dtype_id,
            name: tensor.dtype,
            tensors: 0,
            known_bytes: 0,
            tensors_with_unknown_bytes: 0,
        });
        summary.tensors += 1;
        if let Some(bytes) = tensor.bytes {
            known_tensor_bytes = add_bytes(known_tensor_bytes, bytes)?;
            summary.known_bytes = add_bytes(summary.known_bytes, bytes)?;
        } else {
            tensors_with_unknown_bytes += 1;
            summary.tensors_with_unknown_bytes += 1;
        }
        tensors_without_candle_dtype += usize::from(!tensor.candle_dtype_mapped);
    }
    let metadata_string = |key| match metadata.get(key) {
        Some(Value::String(value)) => Some(value.clone()),
        _ => None,
    };
    Ok(GgufInventory {
        schema_version: SCHEMA_VERSION,
        scope: if storage_ranges_verified {
            "static_archive_audit"
        } else {
            "header_catalog_only"
        },
        architecture: metadata_string("general.architecture"),
        model_name: metadata_string("general.name"),
        tp_size: options.tp_size,
        q8_sample_blocks: options.q8_sample_blocks,
        storage_ranges_verified,
        model_bindings_verified: false,
        gpu_execution_verified: false,
        known_tensor_bytes,
        tensors_with_unknown_bytes,
        tensors_without_candle_dtype,
        dtypes: dtypes.into_values().collect(),
        tensors,
    })
}

fn add_bytes(left: usize, right: usize) -> Result<usize> {
    left.checked_add(right)
        .ok_or_else(|| candle_core::Error::msg("GGUF inventory byte count overflow"))
}

fn check_q8_sample(
    archive: &GgufArchive,
    info: &GgufTensorInfo,
    limit: usize,
) -> Result<Q8SampleCheck> {
    let dtype = info.dtype();
    let data = archive.tensor_data(info.name())?;
    let blocks = limit.min(data.bytes().len() / dtype.type_size().unwrap());
    let bytes = &data.bytes()[..blocks * dtype.type_size().unwrap()];
    for batch in bytes.chunks(Q8_SAMPLE_BATCH_BLOCKS * dtype.type_size().unwrap()) {
        let cols = batch.len() / dtype.type_size().unwrap() * dtype.block_size().unwrap();
        let matrix = Q8Matrix::new(batch, 1, cols, GgufEndian::Little)?;
        let expected = qtensor_from_gguf_data(GgmlDType::Q8_0, batch, vec![1, cols], &Device::Cpu)?
            .dequantize(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let matches = matrix
            .decode_f16()
            .iter()
            .zip(expected)
            .all(|(actual, expected)| actual.to_bits() == f16::from_f32(expected).to_bits());
        if !matches || Q8Planes::pack(matrix)?.unpack(GgufEndian::Little) != batch {
            candle_core::bail!("GGUF Q8_0 reference check failed for `{}`", info.name());
        }
    }
    Ok(Q8SampleCheck {
        blocks,
        candle_f16_bits_match: true,
        plane_roundtrip_bits_match: true,
    })
}

fn tp_candidates(shape: &[usize], dtype: GgufDType, tp_size: usize) -> Vec<TpAxisCandidate> {
    shape
        .iter()
        .enumerate()
        .map(|(axis, &len)| {
            let shard_len = len.is_multiple_of(tp_size).then_some(len / tp_size);
            let status = match (shard_len, dtype.block_size()) {
                (None, _) => TpAxisStatus::NonDivisible,
                (Some(_), None) => TpAxisStatus::UnknownLayout,
                (Some(shard), Some(block))
                    if axis + 1 == shape.len() && !shard.is_multiple_of(block) =>
                {
                    TpAxisStatus::SplitsQuantizationBlock
                }
                _ => TpAxisStatus::BlockAligned,
            };
            TpAxisCandidate {
                axis,
                shard_len,
                status,
            }
        })
        .collect()
}

fn infer_role(name: &str) -> TensorRole {
    let parts = name.split('.').collect::<Vec<_>>();
    if parts
        .iter()
        .any(|part| *part == "ple" || part.starts_with("per_layer_"))
    {
        TensorRole::PerLayerEmbedding
    } else if parts
        .iter()
        .any(|part| part.ends_with("_embd") || *part == "embed_tokens")
    {
        TensorRole::Embedding
    } else if name == "output.weight" || name == "lm_head.weight" {
        TensorRole::Output
    } else if parts
        .iter()
        .any(|part| *part == "experts" || part.ends_with("_exps"))
    {
        TensorRole::Expert
    } else if parts
        .iter()
        .any(|part| part.starts_with("ffn_gate_inp") || *part == "router")
    {
        TensorRole::Router
    } else if parts.iter().any(|part| part.ends_with("norm")) {
        TensorRole::Norm
    } else if parts.iter().any(|part| part.starts_with("ssm_")) {
        TensorRole::StateSpace
    } else if parts
        .iter()
        .any(|part| part.starts_with("hc_") || part.starts_with("output_hc_"))
    {
        TensorRole::HyperConnection
    } else if parts.iter().any(|part| part.ends_with("_shexp")) {
        TensorRole::SharedExpert
    } else if parts
        .iter()
        .any(|part| part.starts_with("attn_") || *part == "self_attn")
    {
        TensorRole::Attention
    } else if parts
        .iter()
        .any(|part| part.starts_with("ffn_") || *part == "mlp")
    {
        TensorRole::FeedForward
    } else {
        TensorRole::Other
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;
    use tempfile::NamedTempFile;

    use super::*;

    fn fixture() -> NamedTempFile {
        let tensors = [
            ("blk.0.attn_q.weight", vec![32, 160], 8u32, vec![0; 5440]),
            (
                "blk.0.ffn_down_exps.weight",
                vec![2, 32, 256],
                21,
                vec![0; 7040],
            ),
            ("token_embd.weight", vec![32, 32], 20, vec![0; 576]),
            ("output_norm.weight", vec![32], 0, vec![0; 128]),
            ("vendor.weight", vec![1, 32], 4242, vec![0; 32]),
        ];
        let string = |bytes: &mut Vec<u8>, value: &str| {
            bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
            bytes.extend_from_slice(value.as_bytes());
        };
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        string(&mut bytes, "general.architecture");
        bytes.extend_from_slice(&8u32.to_le_bytes());
        string(&mut bytes, "llama");
        let mut offset = 0usize;
        for (name, shape, dtype, data) in &tensors {
            string(&mut bytes, name);
            bytes.extend_from_slice(&(shape.len() as u32).to_le_bytes());
            for &dim in shape.iter().rev() {
                bytes.extend_from_slice(&(dim as u64).to_le_bytes());
            }
            bytes.extend_from_slice(&dtype.to_le_bytes());
            bytes.extend_from_slice(&(offset as u64).to_le_bytes());
            offset = (offset + data.len()).div_ceil(32) * 32;
        }
        bytes.resize(bytes.len().div_ceil(32) * 32, 0);
        for (_, _, _, data) in &tensors {
            bytes.extend_from_slice(data);
            bytes.resize(bytes.len().div_ceil(32) * 32, 0);
        }
        let mut file = NamedTempFile::new().unwrap();
        file.write_all(&bytes).unwrap();
        file.flush().unwrap();
        file
    }

    #[test]
    fn inventory_reports_mixed_formats_without_claiming_gpu_support() -> Result<()> {
        let file = fixture();
        let archive = GgufArchive::open_file(file.path())?;
        let report = inspect_archive(
            &archive,
            InventoryOptions {
                tp_size: 4,
                q8_sample_blocks: 4,
            },
        )?;
        assert_eq!(report.architecture.as_deref(), Some("llama"));
        assert_eq!(report.tensors.len(), 5);
        assert_eq!(report.known_tensor_bytes, 13184);
        assert_eq!(report.tensors_with_unknown_bytes, 1);
        assert_eq!(report.tensors_without_candle_dtype, 3);
        assert!(!report.model_bindings_verified);
        assert!(!report.gpu_execution_verified);
        let q8 = &report.tensors[0];
        assert_eq!(q8.inferred_role, TensorRole::Attention);
        assert_eq!(q8.tp_axis_candidates[0].status, TpAxisStatus::BlockAligned);
        assert_eq!(
            q8.tp_axis_candidates[1].status,
            TpAxisStatus::SplitsQuantizationBlock
        );
        assert!(q8.q8_sample.as_ref().unwrap().candle_f16_bits_match);
        assert!(q8.q8_sample.as_ref().unwrap().plane_roundtrip_bits_match);
        assert_eq!(report.tensors[1].inferred_role, TensorRole::Expert);
        assert_eq!(report.tensors[4].bytes, None);
        let all_blocks = inspect_archive(
            &archive,
            InventoryOptions {
                tp_size: 4,
                q8_sample_blocks: usize::MAX,
            },
        )?;
        assert_eq!(
            all_blocks.tensors[0].q8_sample.as_ref().unwrap().blocks,
            160
        );
        assert_eq!(
            report.tensors[4].tp_axis_candidates[1].status,
            TpAxisStatus::UnknownLayout
        );
        let options = InventoryOptions {
            tp_size: 4,
            q8_sample_blocks: 4,
        };
        assert_eq!(
            serde_json::to_string(&report).unwrap(),
            serde_json::to_string(&inspect_archive(&archive, options)?).unwrap()
        );
        assert!(inspect_archive(
            &archive,
            InventoryOptions {
                tp_size: 0,
                q8_sample_blocks: 0
            }
        )
        .is_err());
        Ok(())
    }

    #[test]
    fn tp_checks_cover_quantization_boundaries() {
        let q8 = GgufDType::new(8);
        let checks = tp_candidates(&[35, 160], q8, 4);
        assert_eq!(checks[0].status, TpAxisStatus::NonDivisible);
        assert_eq!(checks[1].shard_len, Some(40));
        assert_eq!(checks[1].status, TpAxisStatus::SplitsQuantizationBlock);
        assert_eq!(
            tp_candidates(&[32, 128], q8, 4)[1].status,
            TpAxisStatus::BlockAligned
        );
        assert_eq!(
            tp_candidates(&[32, 256], GgufDType::new(21), 4)[1].status,
            TpAxisStatus::SplitsQuantizationBlock
        );
        assert_eq!(
            tp_candidates(&[32, 256], GgufDType::new(21), 1)[1].status,
            TpAxisStatus::BlockAligned
        );
    }

    #[test]
    fn header_catalog_requires_no_weight_data_and_cannot_claim_storage_validation() -> Result<()> {
        let file = fixture();
        let bytes = std::fs::read(file.path()).unwrap();
        let complete = GgufHeader::parse(&bytes)?;
        let prefix = &bytes[..complete.header_end()];
        let header = GgufHeader::parse(prefix)?;
        assert_eq!(
            header.tensor_data_offset()?,
            GgufArchive::open_file(file.path())?.shards()[0].tensor_data_offset()
        );
        let report = inspect_header(
            &header,
            InventoryOptions {
                tp_size: 4,
                q8_sample_blocks: 0,
            },
        )?;
        assert_eq!(report.scope, "header_catalog_only");
        assert!(!report.storage_ranges_verified);
        assert!(!report.gpu_execution_verified);
        assert_eq!(report.tensors.len(), 5);
        assert_eq!(report.known_tensor_bytes, 13184);
        assert_eq!(report.tensors[0].shape, vec![32, 160]);
        assert!(report
            .tensors
            .iter()
            .all(|tensor| tensor.q8_sample.is_none()));
        assert!(GgufHeader::parse(&prefix[..prefix.len() - 1]).is_err());
        assert!(inspect_header(
            &header,
            InventoryOptions {
                tp_size: 4,
                q8_sample_blocks: 1
            }
        )
        .is_err());
        assert!(inspect_header(
            &header,
            InventoryOptions {
                tp_size: 0,
                q8_sample_blocks: 0
            }
        )
        .is_err());
        let mut partial = NamedTempFile::new().unwrap();
        partial.write_all(prefix).unwrap();
        partial.flush().unwrap();
        assert!(GgufArchive::open_file(partial.path()).is_err());
        Ok(())
    }

    #[test]
    fn inferred_roles_remain_conservative() {
        for (name, role) in [
            ("blk.0.ple.weight", TensorRole::PerLayerEmbedding),
            (
                "blk.0.per_layer_token_embd.weight",
                TensorRole::PerLayerEmbedding,
            ),
            ("blk.0.ffn_gate_inp.weight", TensorRole::Router),
            ("output_norm.weight", TensorRole::Norm),
            ("output.weight", TensorRole::Output),
            ("blk.0.ffn_gate_inp_shexp.weight", TensorRole::Router),
            ("blk.47.ffn_down_shexp.weight", TensorRole::SharedExpert),
            ("blk.0.ssm_out.weight", TensorRole::StateSpace),
            ("blk.0.hc_attn_up.weight", TensorRole::HyperConnection),
            ("simple.weight", TensorRole::Other),
        ] {
            assert_eq!(infer_role(name), role);
        }
    }
}
