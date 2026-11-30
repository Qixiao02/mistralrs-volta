use std::{ops::Range, path::Path, sync::Arc};

use anyhow::{bail, ensure, Context, Result};
use candle_core::{quantized::gguf_file::Value, DType, Device, Tensor};
use float8::F8E4M3;
use mistralrs_quant::{
    distributed::AllGather, Comm, GgufArchive, GgufBindingMap, GgufExpertResidency,
    GgufTensorBinding, GgufWeightSource, MXFP4Layer, Nvfp4ActivationMode, Nvfp4Layer,
    Nvfp4LayerParts, QuantMethod, QuantizedWeightSource, Shard,
};

use super::{
    DraftAttention, DraftBlock, DraftExperts, DraftMoe, DsparkModel, HcParams, HcSettings, Reducer,
    RopeSpec, BLOCK_SIZE, MARKOV_RANK, STAGES, TARGET_LAYERS, WINDOW,
};
use crate::models::deepseek41::model::Deepseek41Model;

const MXFP4_TYPE: u32 = 39;
const MXFP4_BLOCK: usize = 32;
const MXFP4_BYTES: usize = 17;
const MXFP4_CODES: usize = 16;
const EXPERTS: usize = 128;
const TOPK: usize = 3;
const TENSOR_CORE_ENV: &str = "MISTRALRS_V100_DSV41_DSPARK_MXFP4_TC";
const E4M3_MIN_POWER: i32 = -9;
const E4M3_MAX_POWER: i32 = 8;
const E8M0_BIAS: i32 = 127;
const F32_EXP_SHIFT: u32 = 23;

struct Mxfp4Shard {
    codes: Vec<u8>,
    scales: Vec<u8>,
    shape: [usize; 3],
}

impl Mxfp4Shard {
    fn into_layer(self, device: &Device) -> Result<Arc<dyn QuantMethod>> {
        let [experts, rows, columns] = self.shape;
        let codes = Tensor::from_vec(self.codes, (experts, rows, columns / 2), device)?;
        let scales = Tensor::from_vec(self.scales, (experts, rows, columns / MXFP4_BLOCK), device)?;
        Ok(Arc::new(MXFP4Layer::from_parts(codes, scales, None)))
    }

    fn into_tensor_core(self, name: &str, device: &Device) -> Result<Arc<dyn QuantMethod>> {
        let [experts, rows, columns] = self.shape;
        let blocks = columns / MXFP4_BLOCK;
        let ranges = self
            .scales
            .chunks_exact(blocks)
            .map(|row| (*row.iter().min().unwrap(), *row.iter().max().unwrap()))
            .collect::<Vec<_>>();
        let span_limit = (E4M3_MAX_POWER - E4M3_MIN_POWER) as u8;
        let invalid = ranges
            .iter()
            .filter(|&&(min, max)| {
                min == 0 || max == u8::MAX || max <= E4M3_MAX_POWER as u8 || max - min > span_limit
            })
            .count();
        let max_span = ranges.iter().map(|&(min, max)| max - min).max().unwrap();
        tracing::info!(
            tensor = name,
            rows = ranges.len(),
            invalid_rows = invalid,
            max_span,
            "checked exact DSpark tensor-core scale encoding"
        );
        ensure!(
            invalid == 0,
            "DSpark {name} has {invalid} rows outside the lossless tensor-core scale range"
        );
        let powers = (E4M3_MIN_POWER..=E4M3_MAX_POWER)
            .map(|power| F8E4M3::from_f32(2.0f32.powi(power)))
            .collect::<Vec<_>>();
        let mut scales = Vec::with_capacity(self.scales.len() * 2);
        let mut global = Vec::with_capacity(ranges.len());
        for (row, &(_, maximum)) in self.scales.chunks_exact(blocks).zip(&ranges) {
            let exponent = maximum as i32 - E8M0_BIAS - E4M3_MAX_POWER;
            let row_scale = f32::from_bits(((exponent + E8M0_BIAS) as u32) << F32_EXP_SHIFT);
            global.push(row_scale);
            for &scale in row {
                let power = scale as i32 - maximum as i32 + E4M3_MAX_POWER;
                let encoded = powers[(power - E4M3_MIN_POWER) as usize];
                let original = f32::from_bits((scale as u32) << F32_EXP_SHIFT);
                ensure!(
                    (encoded.to_f32() * row_scale).to_bits() == original.to_bits(),
                    "DSpark {name} scale conversion changed a source value"
                );
                scales.extend([encoded; 2]);
            }
        }
        let layer = Nvfp4Layer::from_parts(Nvfp4LayerParts {
            weight: Tensor::from_vec(self.codes, (experts, rows, columns / 2), device)?,
            scales: Tensor::from_vec(scales, (experts, rows, columns / (MXFP4_BLOCK / 2)), device)?,
            global_scales: Tensor::from_vec(global, (experts, rows), device)?,
            input_scale: None,
            activation: Nvfp4ActivationMode::None,
            bias: None,
            dtype: if device.is_cpu() {
                DType::F32
            } else {
                DType::F16
            },
        })?;
        Ok(Arc::new(layer))
    }
}

fn integer(archive: &GgufArchive, key: &str) -> Result<usize> {
    match archive.metadata_value(key) {
        Some(Value::U32(value)) => Ok(*value as usize),
        Some(Value::U64(value)) => Ok(usize::try_from(*value)?),
        Some(Value::I32(value)) => Ok(usize::try_from(*value)?),
        other => bail!("DSpark metadata {key:?} must be an integer, got {other:?}"),
    }
}

fn float(archive: &GgufArchive, key: &str) -> Result<f64> {
    match archive.metadata_value(key) {
        Some(Value::F32(value)) => Ok(f64::from(*value)),
        Some(Value::F64(value)) => Ok(*value),
        other => bail!("DSpark metadata {key:?} must be a float, got {other:?}"),
    }
}

fn limit(archive: &GgufArchive, key: &str, stage: usize) -> Result<f32> {
    match archive.metadata_value(key) {
        Some(Value::Array(values)) => match values.get(stage) {
            Some(Value::F32(value)) => Ok(*value),
            Some(Value::F64(value)) => Ok(*value as f32),
            _ => bail!("DSpark metadata {key:?} is missing a float at stage {stage}"),
        },
        _ => bail!("DSpark metadata {key:?} must be a float array"),
    }
}

fn linear(
    source: &GgufWeightSource,
    name: &str,
    device: &Device,
    shard: Shard,
) -> Result<Arc<dyn QuantMethod>> {
    source
        .load_linear_resident(name, device, shard, GgufExpertResidency::DeviceOnly)?
        .with_context(|| format!("missing DSpark projection {name}"))
}

fn f32(source: &GgufWeightSource, name: &str, device: &Device) -> Result<Tensor> {
    Ok(source
        .materialize_tensor(name, device)?
        .to_dtype(DType::F32)?)
}

fn shard(dim: usize, range: Range<usize>) -> Shard {
    Shard::Offset {
        dim,
        offset: range.start,
        len: range.len(),
    }
}

fn mixer(source: &GgufWeightSource, stage: usize, kind: &str, device: &Device) -> Result<HcParams> {
    let name = |part| format!("blk.{stage}.hc_{kind}_{part}.weight");
    Ok(HcParams::new(
        f32(source, &name("fn"), device)?,
        f32(source, &name("base"), device)?,
        &f32(source, &name("scale"), device)?,
    )?)
}

fn unpack_mxfp4(
    bytes: &[u8],
    shape: &[usize],
    rows: Range<usize>,
    columns: Range<usize>,
) -> Result<Mxfp4Shard> {
    let &[experts, full_rows, full_columns] = shape else {
        bail!("DSpark MXFP4 weights must be an expert stack");
    };
    ensure!(
        rows.end <= full_rows
            && columns.end <= full_columns
            && columns.start.is_multiple_of(MXFP4_BLOCK)
            && columns.len().is_multiple_of(MXFP4_BLOCK),
        "DSpark MXFP4 shard is outside the weight or cuts a block"
    );
    let blocks_per_row = full_columns / MXFP4_BLOCK;
    ensure!(
        bytes.len() == experts * full_rows * blocks_per_row * MXFP4_BYTES,
        "invalid DSpark MXFP4 byte count"
    );
    let selected_blocks = columns.len() / MXFP4_BLOCK;
    let count = experts * rows.len() * selected_blocks;
    let mut codes = Vec::with_capacity(count * MXFP4_CODES);
    let mut scales = Vec::with_capacity(count);
    for expert in 0..experts {
        for row in rows.clone() {
            let first = ((expert * full_rows + row) * blocks_per_row + columns.start / MXFP4_BLOCK)
                * MXFP4_BYTES;
            let bytes = &bytes[first..first + selected_blocks * MXFP4_BYTES];
            for block in bytes.chunks_exact(MXFP4_BYTES) {
                scales.push(block[0]);
                // GGML stores low nibbles for columns 0..16 and high nibbles for 16..32.
                for pair in 0..MXFP4_CODES {
                    let first_column = pair * 2;
                    let low = (block[1 + first_column % MXFP4_CODES]
                        >> (first_column / MXFP4_CODES * 4))
                        & 15;
                    let second_column = first_column + 1;
                    let high = (block[1 + second_column % MXFP4_CODES]
                        >> (second_column / MXFP4_CODES * 4))
                        & 15;
                    codes.push(low | (high << 4));
                }
            }
        }
    }
    Ok(Mxfp4Shard {
        codes,
        scales,
        shape: [experts, rows.len(), columns.len()],
    })
}

fn routed(
    archive: &GgufArchive,
    stage: usize,
    width: Range<usize>,
    hidden: usize,
    device: &Device,
) -> Result<DraftExperts> {
    let load =
        |part: &str, rows: Range<usize>, columns: Range<usize>| -> Result<Arc<dyn QuantMethod>> {
            let name = format!("blk.{stage}.ffn_{part}_exps.weight");
            let data = archive.tensor_data(&name)?;
            ensure!(
                data.info().dtype().raw() == MXFP4_TYPE,
                "DSpark routed experts must retain native MXFP4"
            );
            let packed = unpack_mxfp4(data.bytes(), data.info().shape(), rows, columns)?;
            let layer = if std::env::var(TENSOR_CORE_ENV).as_deref() == Ok("1") {
                packed.into_tensor_core(&name, device)?
            } else {
                packed.into_layer(device)?
            };
            archive.release_tensor_pages(&name)?;
            Ok(layer)
        };
    Ok(DraftExperts {
        gate: load("gate", width.clone(), 0..hidden)?,
        up: load("up", width.clone(), 0..hidden)?,
        down: load("down", 0..hidden, width)?,
    })
}

fn resolve_dspark_file(path: &Path) -> Result<std::path::PathBuf> {
    if !path.is_dir() {
        return Ok(path.to_path_buf());
    }
    let mut ggufs = Vec::new();
    for entry in std::fs::read_dir(path)
        .with_context(|| format!("reading DSpark directory {}", path.display()))?
    {
        let p = entry?.path();
        if p.is_file()
            && p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        {
            ggufs.push(p);
        }
    }
    ggufs.sort();
    if let Some(dspark) = ggufs.iter().find(|p| {
        p.file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.to_ascii_lowercase().contains("dspark"))
    }) {
        return Ok(dspark.clone());
    }
    ensure!(
        ggufs.len() == 1,
        "expected a single DSpark .gguf file in {}, found {}",
        path.display(),
        ggufs.len()
    );
    Ok(ggufs.swap_remove(0))
}

pub(super) fn load(path: &Path, target: &Deepseek41Model, comm: &Arc<Comm>) -> Result<DsparkModel> {
    let resolved = resolve_dspark_file(path)?;
    let archive = Arc::new(GgufArchive::open_file(&resolved)?);
    ensure!(
        matches!(archive.metadata_value("general.architecture"), Some(Value::String(value)) if value == "dflash"),
        "DSpark requires the native dflash GGUF"
    );
    let cfg = &target.config;
    let key = |suffix: &str| format!("dflash.{suffix}");
    ensure!(
        matches!(
            archive.metadata_value(&key("expert_weights_norm")),
            Some(Value::Bool(true))
        ) && matches!(
            archive.metadata_value(&key("hyper_connection.single_pass")),
            Some(Value::Bool(true))
        ) && matches!(
            archive.metadata_value(&key("sample_from_anchor")),
            Some(Value::Bool(true))
        ) && integer(&archive, &key("expert_gating_func"))? == 4,
        "DSpark requires normalized sqrt-softplus routing and the native anchor/mHC layout"
    );
    for (suffix, expected) in [
        ("block_count", STAGES),
        ("block_size", BLOCK_SIZE),
        ("embedding_length", cfg.hidden_size),
        ("expert_feed_forward_length", cfg.moe_intermediate_size),
        ("expert_count", EXPERTS),
        ("expert_used_count", TOPK),
        ("attention.head_count", cfg.num_attention_heads),
        ("attention.head_count_kv", 1),
        ("attention.key_length", cfg.head_dim),
        ("attention.value_length", cfg.head_dim),
        ("attention.q_lora_rank", cfg.q_lora_rank),
        ("attention.output_group_count", cfg.o_groups),
        ("attention.output_lora_rank", cfg.o_lora_rank),
        ("attention.sliding_window", WINDOW),
        ("hyper_connection.count", cfg.hc_mult),
        ("rope.dimension_count", cfg.rope_head_dim),
    ] {
        ensure!(
            integer(&archive, &key(suffix))? == expected,
            "DSpark {suffix} is incompatible with the target"
        );
    }
    let expected_layers = TARGET_LAYERS
        .iter()
        .map(|&id| id as u32)
        .collect::<Vec<_>>();
    let layers = match archive.metadata_value(&key("target_layers")) {
        Some(Value::Array(values)) => values
            .iter()
            .map(|value| match value {
                Value::U32(value) => Ok(*value),
                Value::I32(value) => Ok(u32::try_from(*value)?),
                _ => bail!("DSpark target layers must be integers"),
            })
            .collect::<Result<Vec<_>>>()?,
        _ => bail!("DSpark is missing target layers"),
    };
    ensure!(
        layers == expected_layers && cfg.num_hidden_layers == TARGET_LAYERS[STAGES - 1] + 1,
        "DSpark target layers require the 1017 backbone"
    );
    ensure!(
        target.embed.is_some() && target.head.is_some(),
        "DSpark needs target embeddings and output head on each rank"
    );
    let (rank, world, draft_comm) = if target.tp.is_hierarchical_tp8() {
        let island_comm = target
            .reduce
            .island_comm()
            .cloned()
            .context("Hierarchical-TP8 DSpark requires an intra-island 4-GPU communicator")?;
        (target.tp.island_rank, target.tp.island_world, island_comm)
    } else {
        (target.tp.rank, target.tp.world, Arc::clone(comm))
    };
    ensure!(
        world == draft_comm.world_size()
            && cfg
                .moe_intermediate_size
                .is_multiple_of(world * MXFP4_BLOCK),
        "DSpark TP shards must cover complete MXFP4 blocks"
    );
    ensure!(
        cfg.num_attention_heads.is_multiple_of(world)
            && cfg.o_groups.is_multiple_of(world)
            && cfg.hidden_size.is_multiple_of(world)
            && cfg.vocab_size.is_multiple_of(world),
        "DSpark target TP geometry is incompatible"
    );
    let mut bindings = GgufBindingMap::new();
    for (name, info) in archive.tensors() {
        if info.dtype().raw() != MXFP4_TYPE {
            bindings.insert(name.clone(), GgufTensorBinding::tensor(name.clone()));
        }
    }
    let source = GgufWeightSource::new(archive.clone(), &bindings, DType::F32)?;
    let device = &target.device;
    let width = cfg.moe_intermediate_size / world;
    let width = rank * width..(rank + 1) * width;
    let groups_per_rank = cfg.o_groups / world;
    let groups = rank * groups_per_rank..(rank + 1) * groups_per_rank;
    let heads_per_rank = cfg.num_attention_heads / world;
    let heads = rank * heads_per_rank..(rank + 1) * heads_per_rank;
    let group_width = cfg.num_attention_heads * cfg.head_dim / cfg.o_groups;
    let mut blocks = Vec::with_capacity(STAGES);
    for stage in 0..STAGES {
        let name = |part: &str| format!("blk.{stage}.{part}.weight");
        let dense = |part: &str, shard| linear(&source, &name(part), device, shard);
        let wo_a = groups
            .clone()
            .map(|group| {
                dense(
                    "attn_output_a",
                    shard(0, group * cfg.o_lora_rank..(group + 1) * cfg.o_lora_rank),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        ensure!(
            archive.tensor_info(&name("attn_output_a"))?.shape()
                == [cfg.o_groups * cfg.o_lora_rank, group_width],
            "DSpark output groups have unexpected geometry"
        );
        blocks.push(DraftBlock {
            attn: DraftAttention {
                wq_a: dense("attn_q_a", Shard::default())?,
                q_norm: f32(&source, &name("attn_q_a_norm"), device)?,
                wq_b: dense(
                    "attn_q_b",
                    shard(0, heads.start * cfg.head_dim..heads.end * cfg.head_dim),
                )?,
                wkv: dense("attn_kv", Shard::default())?,
                kv_norm: f32(&source, &name("attn_kv_a_norm"), device)?,
                wo_a,
                wo_b: dense(
                    "attn_output_b",
                    shard(
                        1,
                        groups.start * cfg.o_lora_rank..groups.end * cfg.o_lora_rank,
                    ),
                )?,
                sinks: f32(&source, &name("attn_sinks"), device)?.narrow(
                    0,
                    heads.start,
                    heads.len(),
                )?,
                heads: heads_per_rank,
                head_dim: cfg.head_dim,
                output_rank: cfg.o_lora_rank,
            },
            moe: DraftMoe {
                router: f32(&source, &name("ffn_gate_inp"), device)?,
                bias: f32(&source, &format!("blk.{stage}.exp_probs_b.bias"), device)?,
                routed: routed(&archive, stage, width.clone(), cfg.hidden_size, device)?,
                shared: DraftExperts {
                    gate: dense("ffn_gate_shexp", shard(0, width.clone()))?,
                    up: dense("ffn_up_shexp", shard(0, width.clone()))?,
                    down: dense("ffn_down_shexp", shard(1, width.clone()))?,
                },
                topk: TOPK,
                scale: float(&archive, &key("expert_weights_scale"))?,
                routed_limit: limit(&archive, &key("swiglu_clamp_exp"), stage)?,
                shared_limit: limit(&archive, &key("swiglu_clamp_shexp"), stage)?,
            },
            attn_norm: f32(&source, &name("attn_norm"), device)?,
            ffn_norm: f32(&source, &name("ffn_norm"), device)?,
            attn_hc: mixer(&source, stage, "attn", device)?,
            ffn_hc: mixer(&source, stage, "ffn", device)?,
        });
        tracing::info!(rank, stage, "loaded native DSpark stage");
    }
    let vocab = cfg.vocab_size / world;
    let vocab_start = rank * vocab;
    let table = |name: &str| -> Result<Tensor> {
        let table = source.materialize_tensor(name, &Device::Cpu)?;
        ensure!(
            table.dims() == [cfg.vocab_size, MARKOV_RANK],
            "DSpark Markov head has unexpected shape"
        );
        Ok(table
            .narrow(0, vocab_start, vocab)?
            .contiguous()?
            .to_dtype(DType::BF16)?
            .to_device(device)?)
    };
    let eps = float(&archive, &key("attention.layer_norm_rms_epsilon"))?;
    let hc = HcSettings {
        streams: cfg.hc_mult,
        sinkhorn_iters: integer(&archive, &key("hyper_connection.sinkhorn_iterations"))?,
        norm_eps: cfg.rms_norm_eps,
        eps: float(&archive, &key("hyper_connection.epsilon"))?,
    };
    #[cfg(feature = "v100")]
    let fast = super::fast::DraftFast::new(&blocks, cfg.hidden_size, hc, eps, device)?;
    #[cfg(feature = "v100")]
    tracing::info!(
        rank,
        metadata_cache = fast.metadata_cache,
        fused_hc = fast.hc.is_some(),
        "native DSpark execution policy"
    );
    Ok(DsparkModel {
        blocks,
        main_proj: linear(
            &source,
            "fc.weight",
            device,
            if world == 1 {
                Shard::default()
            } else {
                let width = cfg.hidden_size / world;
                shard(0, rank * width..(rank + 1) * width)
            },
        )?,
        main_gather: (world > 1).then(|| AllGather::new(&draft_comm, 1)),
        main_norm: f32(&source, "enc.output_norm.weight", device)?,
        output_norm: f32(&source, "output_norm.weight", device)?,
        markov_embed: table("markov_w1.weight")?,
        markov_head: table("markov_w2.weight")?,
        confidence_head: f32(&source, "conf_proj.weight", device)?,
        vocab_start,
        vocab_end: vocab_start + vocab,
        hidden: cfg.hidden_size,
        eps,
        hc,
        rope: RopeSpec::new(
            cfg.rope_head_dim,
            float(&archive, &key("rope.freq_base"))?,
            None,
        ),
        reduce: Arc::new(Reducer::new(&draft_comm)),
        #[cfg(feature = "v100")]
        fast,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ggml_mxfp4_unpack_keeps_nibbles_and_tp_windows() -> Result<()> {
        let shape = [2, 3, 64];
        let mut bytes = Vec::new();
        for block in 0..12 {
            bytes.push(127);
            for column in 0..16 {
                bytes
                    .push(((block + column) % 16) as u8 | (((block + column + 7) % 16) as u8) << 4);
            }
        }
        let full = unpack_mxfp4(&bytes, &shape, 0..3, 0..64)?
            .into_layer(&Device::Cpu)?
            .dequantize_w()?
            .to_dtype(DType::F32)?;
        let cut = unpack_mxfp4(&bytes, &shape, 1..3, 32..64)?
            .into_layer(&Device::Cpu)?
            .dequantize_w()?
            .to_dtype(DType::F32)?;
        let expected = full.narrow(1, 1, 2)?.narrow(2, 32, 32)?.contiguous()?;
        assert_eq!(
            cut.flatten_all()?.to_vec1::<f32>()?,
            expected.flatten_all()?.to_vec1::<f32>()?
        );
        let values = [
            0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0,
            -6.0,
        ];
        let row = full.get(0)?.get(0)?.to_vec1::<f32>()?;
        assert_eq!(&row[..16], &values);
        for column in 0..16 {
            assert_eq!(row[column + 16], values[(column + 7) % 16]);
        }
        Ok(())
    }

    #[test]
    fn tensor_core_repack_preserves_every_weight_bit_at_the_scale_range_boundary() -> Result<()> {
        let shape = [2, 3, 64];
        let mut bytes = Vec::new();
        for block in 0..12 {
            let maximum = 120 + (block / 2 % 3) as u8;
            bytes.push(maximum - if block % 2 == 0 { 0 } else { 17 });
            for column in 0..16 {
                bytes
                    .push(((block + column) % 16) as u8 | (((block + column + 7) % 16) as u8) << 4);
            }
        }
        let original = unpack_mxfp4(&bytes, &shape, 0..3, 0..64)?
            .into_layer(&Device::Cpu)?
            .dequantize_w()?
            .to_dtype(DType::F32)?;
        let repacked = unpack_mxfp4(&bytes, &shape, 0..3, 0..64)?
            .into_tensor_core("boundary", &Device::Cpu)?
            .dequantize_w()?
            .to_dtype(DType::F32)?;
        let bits = |tensor: &Tensor| -> Result<Vec<u32>> {
            Ok(tensor
                .flatten_all()?
                .to_vec1::<f32>()?
                .into_iter()
                .map(f32::to_bits)
                .collect())
        };
        assert_eq!(bits(&original)?, bits(&repacked)?);
        let sliced = unpack_mxfp4(&bytes, &shape, 1..3, 32..64)?
            .into_tensor_core("column-shard", &Device::Cpu)?
            .dequantize_w()?
            .to_dtype(DType::F32)?;
        assert_eq!(
            bits(&original.narrow(1, 1, 2)?.narrow(2, 32, 32)?.contiguous()?)?,
            bits(&sliced)?
        );
        Ok(())
    }

    #[test]
    fn tensor_core_repack_rejects_a_scale_that_would_round_or_underflow() -> Result<()> {
        let shape = [1, 1, 64];
        let mut bytes = vec![0x22u8; 2 * MXFP4_BYTES];
        bytes[0] = 120;
        bytes[MXFP4_BYTES] = 102;
        assert!(unpack_mxfp4(&bytes, &shape, 0..1, 0..64)?
            .into_tensor_core("wide-span", &Device::Cpu)
            .is_err());
        bytes[MXFP4_BYTES] = 0;
        assert!(unpack_mxfp4(&bytes, &shape, 0..1, 0..64)?
            .into_tensor_core("zero-scale", &Device::Cpu)
            .is_err());
        bytes[MXFP4_BYTES] = u8::MAX;
        assert!(unpack_mxfp4(&bytes, &shape, 0..1, 0..64)?
            .into_tensor_core("nan-scale", &Device::Cpu)
            .is_err());
        Ok(())
    }
}
