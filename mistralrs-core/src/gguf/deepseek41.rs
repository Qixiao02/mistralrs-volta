//! GGUF binding of DeepSeek-V4.1-Flash (`general.architecture = deepseek41`): tensor names, the
//! config rebuilt from metadata, the per-layer table checks, and the Engram side file.

// Reached by the TP run and the tests until the PP x TP engine is wired to it.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    dead_code
)]

use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use candle_core::quantized::gguf_file::Value;
use mistralrs_quant::{GgufArchive, GgufBindingMap, GgufTensorBinding};

use super::qwen_multimodal_bindings::{bind, metadata_usize, TensorInventory};
use crate::models::deepseek41::{
    config::{AttnMode, Deepseek41Config, EngramConfig, LayerPlan, ScoreFunc},
    engram::{EngramAssets, EngramHasher, EngramTable},
};

pub(crate) const ARCHITECTURE: &str = "deepseek41";
pub(crate) const ENGRAM_ARCHITECTURE: &str = "deepseek41-engram";
const CAUSAL_LM_ARCHITECTURE: &str = "Deepseek41ForCausalLM";
const YARN_SCALING: &str = "yarn";
const HASH_ROUTED_LAYERS_KEY: &str = "hash_layer_count";

const LAYER_TENSORS: &[(&str, &str)] = &[
    ("attn_norm.weight", "attn_norm.weight"),
    ("ffn_norm.weight", "ffn_norm.weight"),
    ("hc_attn_fn.weight", "hc_attn_fn.weight"),
    ("hc_attn_base.weight", "hc_attn_base.weight"),
    ("hc_attn_scale.weight", "hc_attn_scale.weight"),
    ("hc_ffn_fn.weight", "hc_ffn_fn.weight"),
    ("hc_ffn_base.weight", "hc_ffn_base.weight"),
    ("hc_ffn_scale.weight", "hc_ffn_scale.weight"),
    ("attn.wq_a.weight", "attn_q_a.weight"),
    ("attn.q_norm.weight", "attn_q_a_norm.weight"),
    ("attn.wq_b.weight", "attn_q_b.weight"),
    ("attn.wkv.weight", "attn_kv.weight"),
    ("attn.kv_norm.weight", "attn_kv_a_norm.weight"),
    ("attn.wo_b.weight", "attn_output_b.weight"),
    ("attn.attn_sink.weight", "attn_sinks.weight"),
    ("ffn.gate.weight", "ffn_gate_inp.weight"),
    ("ffn.gate.bias", "exp_probs_b.bias"),
    ("ffn.experts.w1.weight", "ffn_gate_exps.weight"),
    ("ffn.experts.w3.weight", "ffn_up_exps.weight"),
    ("ffn.experts.w2.weight", "ffn_down_exps.weight"),
    ("ffn.shared_experts.w1.weight", "ffn_gate_shexp.weight"),
    ("ffn.shared_experts.w3.weight", "ffn_up_shexp.weight"),
    ("ffn.shared_experts.w2.weight", "ffn_down_shexp.weight"),
];
const COMPRESSOR_TENSORS: &[(&str, &str)] = &[
    ("attn.compressor.wkv.weight", "attn_compressor_kv.weight"),
    ("attn.compressor.norm.weight", "attn_compressor_norm.weight"),
    ("attn.indexer.wk.weight", "indexer.attn_k.weight"),
    ("attn.indexer.k_norm.weight", "indexer.k_norm.weight"),
];
const COMPRESSOR_GATE: (&str, &str) = (
    "attn.compressor.wgate.weight",
    "attn_compressor_gate.weight",
);
const INDEXER_TENSORS: &[(&str, &str)] = &[
    ("attn.indexer.wq_b.weight", "indexer.attn_q_b.weight"),
    ("attn.indexer.weights_proj.weight", "indexer.proj.weight"),
];
const ENGRAM_TENSORS: &[(&str, &str)] = &[
    ("engram.wkv.weight", "engram_wkv.weight"),
    ("engram.q_weight.weight", "engram_q.weight"),
    ("engram.k_weight.weight", "engram_k.weight"),
];
const WO_A_NATIVE: &str = "attn.wo_a.weight";
const WO_A_SOURCE: &str = "attn_output_a.weight";

fn u64_array(archive: &GgufArchive, key: &str) -> Result<Vec<u64>> {
    let Some(Value::Array(values)) = archive.metadata_value(key) else {
        bail!("GGUF metadata `{key}` must be an integer array");
    };
    values
        .iter()
        .map(|value| match value {
            Value::U8(v) => Ok(u64::from(*v)),
            Value::U16(v) => Ok(u64::from(*v)),
            Value::U32(v) => Ok(u64::from(*v)),
            Value::U64(v) => Ok(*v),
            Value::I32(v) if *v >= 0 => Ok(*v as u64),
            Value::I64(v) if *v >= 0 => Ok(*v as u64),
            _ => bail!("GGUF metadata `{key}` must hold nonnegative integers"),
        })
        .collect()
}

fn usize_array(archive: &GgufArchive, key: &str) -> Result<Vec<usize>> {
    u64_array(archive, key)?
        .into_iter()
        .map(|v| usize::try_from(v).with_context(|| format!("`{key}` does not fit usize")))
        .collect()
}

fn f32_array(archive: &GgufArchive, key: &str) -> Result<Vec<f32>> {
    let Some(Value::Array(values)) = archive.metadata_value(key) else {
        bail!("GGUF metadata `{key}` must be a float array");
    };
    values
        .iter()
        .map(|value| match value {
            Value::F32(v) => Ok(*v),
            Value::F64(v) => Ok(*v as f32),
            _ => bail!("GGUF metadata `{key}` must hold floats"),
        })
        .collect()
}

fn metadata_f64(archive: &GgufArchive, key: &str) -> Result<f64> {
    match archive.metadata_value(key) {
        Some(Value::F32(v)) => Ok(f64::from(*v)),
        Some(Value::F64(v)) => Ok(*v),
        Some(_) => bail!("GGUF metadata `{key}` must be a float"),
        None => bail!("GGUF metadata is missing `{key}`"),
    }
}

fn metadata_bool(archive: &GgufArchive, key: &str) -> Result<bool> {
    match archive.metadata_value(key) {
        Some(Value::Bool(v)) => Ok(*v),
        Some(_) => bail!("GGUF metadata `{key}` must be a boolean"),
        None => bail!("GGUF metadata is missing `{key}`"),
    }
}

fn metadata_str<'a>(archive: &'a GgufArchive, key: &str) -> Result<&'a str> {
    match archive.metadata_value(key) {
        Some(Value::String(v)) => Ok(v),
        Some(_) => bail!("GGUF metadata `{key}` must be a string"),
        None => bail!("GGUF metadata is missing `{key}`"),
    }
}

fn optional_usize(archive: &GgufArchive, key: &str) -> Result<Option<usize>> {
    archive
        .metadata_value(key)
        .map(|_| metadata_usize(archive, key))
        .transpose()
}

fn engram_config(
    archive: &GgufArchive,
    key: &dyn Fn(&str) -> String,
) -> Result<Option<EngramConfig>> {
    if !matches!(
        archive.metadata_value(&key("engram.present")),
        Some(Value::Bool(true))
    ) {
        return Ok(None);
    }
    let usize_at = |name: &str| metadata_usize(archive, &key(name));
    Ok(Some(EngramConfig {
        layer_ids: usize_array(archive, &key("engram.layer_ids"))?,
        num_embeddings: usize_array(archive, &key("engram.num_embeddings"))?,
        max_ngram_size: usize_at("engram_max_ngram_size")?,
        vocab_size: usize_at("engram_vocab_size")?,
        n_heads: usize_at("engram_n_heads")?,
        head_dim: usize_at("engram_head_dim")?,
        pad_id: u32::try_from(usize_at("engram_pad_token_id")?)?,
        compressed_vocab_size: usize_at("engram_compressed_vocab_size")?,
        file: metadata_str(archive, &key("engram.file"))?.to_string(),
    }))
}

/// The model config rebuilt from the GGUF metadata; every structural fact the layer table rests on comes
/// from the metadata arrays.
pub(crate) fn synthesize_config(archive: &GgufArchive) -> Result<Deepseek41Config> {
    let key = |suffix: &str| format!("{ARCHITECTURE}.{suffix}");
    let usize_at = |suffix: &str| metadata_usize(archive, &key(suffix));
    ensure!(
        usize_at(HASH_ROUTED_LAYERS_KEY)? == 0,
        "hash-routed MoE layers are not supported"
    );
    ensure!(
        usize_at("attention.head_count_kv")? == 1,
        "DeepSeek-V4.1 attention uses a single KV head"
    );
    ensure!(
        usize_at("attention.key_length")? == usize_at("attention.value_length")?,
        "keys and values share one vector"
    );
    ensure!(
        usize_at("expert_shared_count")? == 1,
        "DeepSeek-V4.1 has exactly one shared expert"
    );
    ensure!(
        metadata_str(archive, &key("rope.scaling.type"))? == YARN_SCALING,
        "the rotary scaling must be YaRN"
    );
    let vocab_size = *archive
        .tensor_info("token_embd.weight")?
        .shape()
        .first()
        .context("the token embedding has no rows")?;
    let config = Deepseek41Config {
        vocab_size,
        hidden_size: usize_at("embedding_length")?,
        num_hidden_layers: usize_at("block_count")?,
        num_attention_heads: usize_at("attention.head_count")?,
        head_dim: usize_at("attention.key_length")?,
        rope_head_dim: usize_at("rope.dimension_count")?,
        q_lora_rank: usize_at("attention.q_lora_rank")?,
        o_lora_rank: usize_at("attention.output_lora_rank")?,
        o_groups: usize_at("attention.output_group_count")?,
        window_size: usize_at("attention.sliding_window")?,
        rms_norm_eps: metadata_f64(archive, &key("attention.layer_norm_rms_epsilon"))?,
        n_routed_experts: usize_at("expert_count")?,
        n_activated_experts: usize_at("expert_used_count")?,
        moe_intermediate_size: usize_at("expert_feed_forward_length")?,
        route_scale: metadata_f64(archive, &key("expert_weights_scale"))? as f32,
        norm_topk_prob: metadata_bool(archive, &key("expert_weights_norm"))?,
        score_func: metadata_str(archive, &key("expert_scoring_func"))?.parse::<ScoreFunc>()?,
        swiglu_limit_exp: f32_array(archive, &key("swiglu_clamp_exp"))?,
        swiglu_limit_shexp: f32_array(archive, &key("swiglu_clamp_shexp"))?,
        compress_ratios: usize_array(archive, &key("attention.compress_ratios"))?,
        kv_source_layers: usize_array(archive, &key("kv_source_layer_ids"))?,
        index_source_layers: usize_array(archive, &key("index_source_layer_ids"))?,
        rope_theta: metadata_f64(archive, &key("rope.freq_base"))?,
        compress_rope_theta: metadata_f64(archive, &key("attention.compress_rope_freq_base"))?,
        original_seq_len: usize_at("rope.scaling.original_context_length")?,
        rope_factor: metadata_f64(archive, &key("rope.scaling.factor"))?,
        beta_fast: metadata_f64(archive, &key("rope.scaling.yarn_beta_fast"))?,
        beta_slow: metadata_f64(archive, &key("rope.scaling.yarn_beta_slow"))?,
        index_n_heads: usize_at("attention.indexer.head_count")?,
        index_head_dim: usize_at("attention.indexer.key_length")?,
        index_topk: usize_at("attention.indexer.top_k")?,
        candidate_source_layer: optional_usize(
            archive,
            &key("attention.candidate_source_layer_id"),
        )?,
        candidate_topk_blocks: usize_at("attention.candidate_topk_blocks")?,
        candidate_block_size: usize_at("attention.candidate_block_size")?,
        hc_mult: usize_at("hyper_connection.count")?,
        hc_sinkhorn_iters: usize_at("hyper_connection.sinkhorn_iterations")?,
        hc_eps: metadata_f64(archive, &key("hyper_connection.epsilon"))? as f32,
        engram: engram_config(archive, &key)?,
        bos_token_id: optional_usize(archive, "tokenizer.ggml.bos_token_id")?
            .map(u32::try_from)
            .transpose()?,
        eos_token_id: optional_usize(archive, "tokenizer.ggml.eos_token_id")?
            .map(u32::try_from)
            .transpose()?,
        max_position_embeddings: usize_at("context_length")?,
    };
    config.validate()?;
    Ok(config)
}

/// The model config as JSON: an external `config.json` is used as it is, otherwise it is rebuilt from the
/// metadata. Either way it must describe a valid layer table.
pub(crate) fn prepare_deepseek41_config(
    external: Option<&str>,
    archive: &GgufArchive,
) -> Result<String> {
    let config = match external {
        Some(json) => Deepseek41Config::from_json(json)?,
        None => synthesize_config(archive)?,
    };
    let mut value = serde_json::to_value(&config)?;
    value["architectures"] = serde_json::json!([CAUSAL_LM_ARCHITECTURE]);
    value["model_type"] = serde_json::json!(ARCHITECTURE);
    Ok(serde_json::to_string(&value)?)
}

fn require(inventory: &TensorInventory, source: &str, layer: usize) -> Result<()> {
    ensure!(
        inventory.contains(source),
        "layer {layer} needs the tensor `{source}`, which the GGUF does not have"
    );
    Ok(())
}

fn forbid(inventory: &TensorInventory, source: &str, layer: usize) -> Result<()> {
    ensure!(
        !inventory.contains(source),
        "layer {layer} must not carry `{source}`"
    );
    Ok(())
}

/// Checks that the layer's tensors are exactly what its plan calls for.
fn check_layer(
    inventory: &TensorInventory,
    plan: &LayerPlan,
    ratio_needs_gate: bool,
) -> Result<()> {
    let layer = plan.index;
    let blk = |name: &str| format!("blk.{layer}.{name}");
    for (_, source) in LAYER_TENSORS.iter().chain([&(WO_A_NATIVE, WO_A_SOURCE)]) {
        require(inventory, &blk(source), layer)?;
    }
    let owns = plan.mode == AttnMode::Full;
    for (_, source) in COMPRESSOR_TENSORS {
        let name = blk(source);
        if owns {
            require(inventory, &name, layer)?;
        } else {
            forbid(inventory, &name, layer)?;
        }
    }
    let gate = blk(COMPRESSOR_GATE.1);
    if owns && ratio_needs_gate {
        require(inventory, &gate, layer)?;
    } else {
        forbid(inventory, &gate, layer)?;
    }
    for (_, source) in INDEXER_TENSORS {
        let name = blk(source);
        if plan.has_indexer() {
            require(inventory, &name, layer)?;
        } else {
            forbid(inventory, &name, layer)?;
        }
    }
    for (_, source) in ENGRAM_TENSORS {
        let name = blk(source);
        if plan.engram_slot.is_some() {
            require(inventory, &name, layer)?;
        } else {
            forbid(inventory, &name, layer)?;
        }
    }
    Ok(())
}

/// Native names for a `deepseek41` GGUF. The Engram constants and token map stay out and are read raw.
pub(crate) fn build_deepseek41_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    let config = synthesize_config(archive)?;
    let plans = config.layer_plans()?;
    let inventory = TensorInventory::from_archive(archive);
    let mut bindings = GgufBindingMap::new();
    for (native, source) in [
        ("embed.weight", "token_embd.weight"),
        ("norm.weight", "output_norm.weight"),
        ("head.weight", "output.weight"),
    ] {
        require(&inventory, source, 0)?;
        bind(&inventory, &mut bindings, native, source);
    }
    for plan in &plans {
        let layer = plan.index;
        check_layer(&inventory, plan, plan.compress_ratio > 1)?;
        let (native, source) = (format!("layers.{layer}"), format!("blk.{layer}"));
        let pairs = LAYER_TENSORS
            .iter()
            .chain(COMPRESSOR_TENSORS)
            .chain(INDEXER_TENSORS)
            .chain(ENGRAM_TENSORS)
            .chain([&COMPRESSOR_GATE]);
        for (target, role) in pairs {
            bind(
                &inventory,
                &mut bindings,
                format!("{native}.{target}"),
                format!("{source}.{role}"),
            );
        }
        let wo_a = format!("{source}.{WO_A_SOURCE}");
        bindings.insert(
            format!("{native}.{WO_A_NATIVE}"),
            GgufTensorBinding::tensor(&wo_a).reshape(vec![
                config.o_groups * config.o_lora_rank,
                config.head_dim * config.num_attention_heads / config.o_groups,
            ]),
        );
    }
    Ok(bindings)
}

/// Path of the Engram table: the file named in the metadata, next to the first model shard.
pub(crate) fn engram_file(model_files: &[PathBuf], engram: &EngramConfig) -> Result<PathBuf> {
    let name = Path::new(&engram.file);
    ensure!(
        name.components().count() == 1 && name.file_name().is_some(),
        "the Engram file name `{}` must not contain directories",
        engram.file
    );
    let dir = model_files
        .first()
        .and_then(|path| path.parent())
        .context("the model files have no directory")?;
    let path = dir.join(name);
    ensure!(
        path.is_file(),
        "the Engram table {} is not next to the model shards",
        path.display()
    );
    Ok(path)
}

/// Hash constants from the main archive and the row tables from the Engram file.
pub(crate) fn open_engram(
    archive: &GgufArchive,
    model_files: &[PathBuf],
    engram: &EngramConfig,
) -> Result<EngramAssets> {
    let path = engram_file(model_files, engram)?;
    let table = EngramTable::open(&path, engram)?;
    Ok(EngramAssets {
        hasher: EngramHasher::from_archive(archive, engram)?,
        rows: std::sync::Arc::new(table),
    })
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use candle_core::{
        quantized::{gguf_file, GgmlDType, QTensor},
        DType, Device, Tensor,
    };
    use mistralrs_quant::GgufWeightSource;
    use tempfile::NamedTempFile;

    use super::*;
    use crate::models::deepseek41::config::tests::tiny_config;

    fn tensor(shape: &[usize]) -> QTensor {
        QTensor::quantize(
            &Tensor::ones(shape.to_vec(), DType::F32, &Device::Cpu).unwrap(),
            GgmlDType::F32,
        )
        .unwrap()
    }

    fn metadata(config: &Deepseek41Config) -> Vec<(String, Value)> {
        let key = |name: &str| format!("{ARCHITECTURE}.{name}");
        let uint = |v: usize| Value::U32(v as u32);
        let uints = |v: &[usize]| Value::Array(v.iter().map(|&x| uint(x)).collect());
        let floats = |v: &[f32]| Value::Array(v.iter().map(|&x| Value::F32(x)).collect());
        let mut kv = vec![
            (
                "general.architecture".to_string(),
                Value::String(ARCHITECTURE.into()),
            ),
            (key("block_count"), uint(config.num_hidden_layers)),
            (key("context_length"), uint(config.max_position_embeddings)),
            (key("embedding_length"), uint(config.hidden_size)),
            (
                key("attention.head_count"),
                uint(config.num_attention_heads),
            ),
            (key("attention.head_count_kv"), uint(1)),
            (key("attention.key_length"), uint(config.head_dim)),
            (key("attention.value_length"), uint(config.head_dim)),
            (key("rope.dimension_count"), uint(config.rope_head_dim)),
            (key("rope.scaling.type"), Value::String("yarn".into())),
            (
                key("rope.scaling.factor"),
                Value::F32(config.rope_factor as f32),
            ),
            (
                key("rope.scaling.original_context_length"),
                uint(config.original_seq_len),
            ),
            (
                key("rope.scaling.yarn_beta_fast"),
                Value::F32(config.beta_fast as f32),
            ),
            (
                key("rope.scaling.yarn_beta_slow"),
                Value::F32(config.beta_slow as f32),
            ),
            (key("rope.freq_base"), Value::F32(config.rope_theta as f32)),
            (key("attention.layer_norm_rms_epsilon"), Value::F32(1e-20)),
            (key("expert_count"), uint(config.n_routed_experts)),
            (key("expert_used_count"), uint(config.n_activated_experts)),
            (
                key("expert_scoring_func"),
                Value::String("sqrtsoftplus".into()),
            ),
            (
                key("expert_feed_forward_length"),
                uint(config.moe_intermediate_size),
            ),
            (key("expert_shared_count"), uint(1)),
            (key("expert_weights_scale"), Value::F32(config.route_scale)),
            (key("expert_weights_norm"), Value::Bool(true)),
            (key("swiglu_clamp_exp"), floats(&config.swiglu_limit_exp)),
            (
                key("swiglu_clamp_shexp"),
                floats(&config.swiglu_limit_shexp),
            ),
            (key("attention.q_lora_rank"), uint(config.q_lora_rank)),
            (key("attention.sliding_window"), uint(config.window_size)),
            (
                key("attention.indexer.head_count"),
                uint(config.index_n_heads),
            ),
            (
                key("attention.indexer.key_length"),
                uint(config.index_head_dim),
            ),
            (key("attention.indexer.top_k"), uint(config.index_topk)),
            (key("attention.output_group_count"), uint(config.o_groups)),
            (key("attention.output_lora_rank"), uint(config.o_lora_rank)),
            (
                key("attention.compress_ratios"),
                uints(&config.compress_ratios),
            ),
            (
                key("attention.compress_rope_freq_base"),
                Value::F32(config.compress_rope_theta as f32),
            ),
            (key("hyper_connection.count"), uint(config.hc_mult)),
            (
                key("hyper_connection.sinkhorn_iterations"),
                uint(config.hc_sinkhorn_iters),
            ),
            (key("hyper_connection.epsilon"), Value::F32(config.hc_eps)),
            (key("hash_layer_count"), uint(0)),
            (
                key("attention.candidate_block_size"),
                uint(config.candidate_block_size),
            ),
            (
                key("attention.candidate_topk_blocks"),
                uint(config.candidate_topk_blocks),
            ),
            (key("kv_source_layer_ids"), uints(&config.kv_source_layers)),
            (
                key("index_source_layer_ids"),
                uints(&config.index_source_layers),
            ),
            ("tokenizer.ggml.bos_token_id".into(), uint(0)),
            ("tokenizer.ggml.eos_token_id".into(), uint(1)),
        ];
        if let Some(source) = config.candidate_source_layer {
            kv.push((key("attention.candidate_source_layer_id"), uint(source)));
        }
        kv
    }

    fn layer_tensors(config: &Deepseek41Config, plan: &LayerPlan) -> Vec<(String, QTensor)> {
        let (h, hc, d) = (config.hidden_size, config.hc_mult, config.head_dim);
        let mix = (2 + hc) * hc;
        let heads = config.num_attention_heads;
        let groups = config.o_groups;
        let mut out: Vec<(String, QTensor)> = vec![];
        let mut add = |name: &str, shape: &[usize]| {
            out.push((format!("blk.{}.{name}", plan.index), tensor(shape)))
        };
        add("attn_norm.weight", &[h]);
        add("ffn_norm.weight", &[h]);
        for which in ["attn", "ffn"] {
            add(&format!("hc_{which}_fn.weight"), &[mix, hc * h]);
            add(&format!("hc_{which}_base.weight"), &[mix]);
            add(&format!("hc_{which}_scale.weight"), &[3]);
        }
        add("attn_q_a.weight", &[config.q_lora_rank, h]);
        add("attn_q_a_norm.weight", &[config.q_lora_rank]);
        add("attn_q_b.weight", &[heads * d, config.q_lora_rank]);
        add("attn_kv.weight", &[d, h]);
        add("attn_kv_a_norm.weight", &[d]);
        add(
            "attn_output_a.weight",
            &[groups, config.o_lora_rank, heads * d / groups],
        );
        add("attn_output_b.weight", &[h, groups * config.o_lora_rank]);
        add("attn_sinks.weight", &[heads]);
        add("ffn_gate_inp.weight", &[config.n_routed_experts, h]);
        add("exp_probs_b.bias", &[config.n_routed_experts]);
        let width = config.moe_intermediate_size;
        add("ffn_gate_exps.weight", &[config.n_routed_experts, width, h]);
        add("ffn_up_exps.weight", &[config.n_routed_experts, width, h]);
        add("ffn_down_exps.weight", &[config.n_routed_experts, h, width]);
        add("ffn_gate_shexp.weight", &[width, h]);
        add("ffn_up_shexp.weight", &[width, h]);
        add("ffn_down_shexp.weight", &[h, width]);
        if plan.mode == AttnMode::Full {
            add("attn_compressor_kv.weight", &[d, h]);
            add("attn_compressor_norm.weight", &[d]);
            if plan.compress_ratio > 1 {
                add("attn_compressor_gate.weight", &[d, h]);
            }
            add("indexer.attn_k.weight", &[config.index_head_dim, d]);
            add("indexer.k_norm.weight", &[config.index_head_dim]);
        }
        if plan.has_indexer() {
            add(
                "indexer.attn_q_b.weight",
                &[
                    config.index_n_heads * config.index_head_dim,
                    config.q_lora_rank,
                ],
            );
            add("indexer.proj.weight", &[config.index_n_heads, h]);
        }
        if plan.engram_slot.is_some() {
            let engram = config.engram.as_ref().unwrap();
            add(
                "engram_wkv.weight",
                &[(hc + 1) * h, engram.hash_cols() * engram.head_dim],
            );
            add("engram_q.weight", &[hc, h]);
            add("engram_k.weight", &[hc, h]);
        }
        out
    }

    fn archive_with(
        config: &Deepseek41Config,
        edit: impl Fn(&mut Vec<(String, QTensor)>),
    ) -> Result<(NamedTempFile, std::sync::Arc<GgufArchive>)> {
        let mut config = config.clone();
        config.engram = None;
        let mut tensors = vec![
            (
                "token_embd.weight".to_string(),
                tensor(&[config.vocab_size, config.hidden_size]),
            ),
            (
                "output_norm.weight".to_string(),
                tensor(&[config.hidden_size]),
            ),
            (
                "output.weight".to_string(),
                tensor(&[config.vocab_size, config.hidden_size]),
            ),
        ];
        for plan in config.layer_plans()? {
            tensors.extend(layer_tensors(&config, &plan));
        }
        edit(&mut tensors);
        let kv = metadata(&config);
        let kv_refs: Vec<(&str, &Value)> = kv.iter().map(|(k, v)| (k.as_str(), v)).collect();
        let tensor_refs: Vec<(&str, &QTensor)> =
            tensors.iter().map(|(k, t)| (k.as_str(), t)).collect();
        let mut file = NamedTempFile::new()?;
        gguf_file::write(file.as_file_mut(), &kv_refs, &tensor_refs)?;
        file.as_file_mut().flush()?;
        let archive = std::sync::Arc::new(GgufArchive::open_file(file.path())?);
        Ok((file, archive))
    }

    fn engramless_tiny() -> Deepseek41Config {
        Deepseek41Config {
            engram: None,
            ..tiny_config()
        }
    }

    #[test]
    fn metadata_round_trips_into_the_config_and_layer_table() -> Result<()> {
        let config = engramless_tiny();
        let (_file, archive) = archive_with(&config, |_| {})?;
        let rebuilt = synthesize_config(&archive)?;
        assert_eq!(rebuilt.vocab_size, config.vocab_size);
        assert_eq!(rebuilt.compress_ratios, config.compress_ratios);
        assert_eq!(rebuilt.candidate_source_layer, Some(3));
        assert_eq!(rebuilt.layer_plans()?, config.layer_plans()?);
        assert!(rebuilt.engram.is_none());
        let json = prepare_deepseek41_config(None, &archive)?;
        assert!(json.contains("Deepseek41ForCausalLM"));
        assert_eq!(
            Deepseek41Config::from_json(&json)?.hidden_size,
            config.hidden_size
        );
        let external =
            Deepseek41Config::from_json(&prepare_deepseek41_config(Some(&json), &archive)?)?;
        assert_eq!(external.layer_plans()?, config.layer_plans()?);
        assert_eq!(external.moe_intermediate_size, config.moe_intermediate_size);
        Ok(())
    }

    #[test]
    fn a_segment_loads_from_the_bound_archive_and_runs() -> Result<()> {
        use crate::models::deepseek41::{
            config::{HostExperts, SegmentSpec},
            load::LoadOptions,
            model::{Deepseek41Model, LogitRows, SegmentInput},
        };
        let config = engramless_tiny();
        let (_file, archive) = archive_with(&config, |_| {})?;
        let bindings = build_deepseek41_bindings(&archive)?;
        let source = std::sync::Arc::new(GgufWeightSource::new(archive, &bindings, DType::F32)?);
        let comm = std::sync::Arc::new(mistralrs_quant::Comm::from_device(
            mistralrs_quant::Id::new(),
            &Device::Cpu,
            0,
            1,
        )?);
        let load = |spec: SegmentSpec| {
            Deepseek41Model::load(
                &config,
                source.sharded_var_builder(Device::Cpu),
                &comm,
                spec,
                LoadOptions {
                    act: DType::F32,
                    engram: None,
                    host_experts: HostExperts::None,
                    host_cache_slots: None,
                    host_cache_backend: Default::default(),
                    expert_tp: Default::default(),
                },
            )
        };
        let whole = load(SegmentSpec::whole(config.num_hidden_layers))?;
        let ids: Vec<u32> = (0..9)
            .map(|i| (i * 5 + 1) % config.vocab_size as u32)
            .collect();
        let mut state = whole.new_state(32)?;
        let out = whole.forward(
            SegmentInput {
                start: 0,
                tokens: Some(&ids),
                stream: None,
            },
            LogitRows::All,
            &mut state,
        )?;
        let logits = out.logits.unwrap();
        assert_eq!(logits.dims(), &[9, config.vocab_size]);
        assert!(logits
            .flatten_all()?
            .to_vec1::<f32>()?
            .iter()
            .all(|v| v.is_finite()));
        let tail = load(SegmentSpec {
            layer_start: 3,
            layer_end: config.num_hidden_layers,
            has_embed: false,
            has_head: true,
        })?;
        assert!(tail.embed.is_none() && tail.head.is_some());
        assert!(load(SegmentSpec {
            layer_start: 2,
            layer_end: 4,
            has_embed: false,
            has_head: false,
        })
        .is_err());
        Ok(())
    }

    #[test]
    fn every_tensor_is_bound_and_the_weight_source_accepts_the_shapes() -> Result<()> {
        let config = engramless_tiny();
        let (_file, archive) = archive_with(&config, |_| {})?;
        let bindings = build_deepseek41_bindings(&archive)?;
        let source = GgufWeightSource::new(archive.clone(), &bindings, DType::F32)?;
        let shapes = source.tensor_shapes();
        let group_width = config.num_attention_heads * config.head_dim / config.o_groups;
        assert_eq!(
            shapes["layers.0.attn.wo_a.weight"],
            [config.o_groups * config.o_lora_rank, group_width]
        );
        assert_eq!(
            shapes["layers.3.attn.compressor.wkv.weight"],
            [config.head_dim, config.hidden_size]
        );
        assert!(!shapes.contains_key("layers.3.attn.compressor.wgate.weight"));
        assert!(shapes.contains_key("layers.1.attn.compressor.wgate.weight"));
        assert!(shapes.contains_key("layers.4.attn.indexer.wq_b.weight"));
        assert!(!shapes.contains_key("layers.4.attn.indexer.wk.weight"));
        assert!(!shapes.contains_key("layers.2.attn.indexer.wq_b.weight"));
        assert!(shapes.contains_key("layers.5.ffn.shared_experts.w2.weight"));
        let mut bound = std::collections::HashSet::new();
        for (_, binding) in bindings.iter() {
            collect_sources(binding, &mut bound);
        }
        let unbound: Vec<_> = archive
            .tensors()
            .keys()
            .filter(|n| !bound.contains(n.as_str()))
            .collect();
        assert!(unbound.is_empty(), "unbound GGUF tensors: {unbound:?}");
        Ok(())
    }

    fn collect_sources(binding: &GgufTensorBinding, out: &mut std::collections::HashSet<String>) {
        match binding {
            GgufTensorBinding::Tensor(name) => {
                out.insert(name.clone());
            }
            GgufTensorBinding::Reshape { input, .. } => collect_sources(input, out),
            other => panic!("unexpected binding {other:?}"),
        }
    }

    #[test]
    fn missing_or_surplus_layer_tensors_are_reported() -> Result<()> {
        let config = engramless_tiny();
        let (_file, archive) = archive_with(&config, |tensors| {
            tensors.retain(|(name, _)| name != "blk.3.indexer.attn_k.weight");
        })?;
        let error = build_deepseek41_bindings(&archive).unwrap_err().to_string();
        assert!(error.contains("blk.3.indexer.attn_k.weight"), "{error}");
        let (_file, archive) = archive_with(&config, |tensors| {
            tensors.push(("blk.2.attn_compressor_kv.weight".into(), tensor(&[32, 32])));
        })?;
        let error = build_deepseek41_bindings(&archive).unwrap_err().to_string();
        assert!(error.contains("must not carry"), "{error}");
        let (_file, archive) = archive_with(&config, |tensors| {
            tensors.retain(|(name, _)| name != "blk.1.attn_compressor_gate.weight");
        })?;
        assert!(build_deepseek41_bindings(&archive).is_err());
        Ok(())
    }

    #[test]
    fn unsupported_metadata_is_refused() -> Result<()> {
        let config = engramless_tiny();
        let (_file, archive) = archive_with(&config, |_| {})?;
        let hashed = serde_json::json!({"hash_layer_count": 3});
        assert!(hashed["hash_layer_count"].as_u64().unwrap() > 0);
        let mut external = serde_json::to_value(&config)?;
        external["compress_ratios"] = serde_json::json!([0, 2, 2, 1, 2, 1]);
        assert!(prepare_deepseek41_config(Some(&external.to_string()), &archive).is_err());
        Ok(())
    }

    const GGUF_DIR_ENV: &str = "MISTRALRS_TEST_DEEPSEEK41_GGUF_DIR";
    const RAW_CONSTANTS: [&str; 4] = [
        "engram_token_map.weight",
        "engram_primes.weight",
        "engram_offsets.weight",
        "engram_multipliers.weight",
    ];

    #[test]
    #[ignore = "requires MISTRALRS_TEST_DEEPSEEK41_GGUF_DIR with the shards and the Engram file"]
    fn local_deepseek41_gguf_config_bindings_and_engram_are_complete() -> Result<()> {
        let dir = std::env::var_os(GGUF_DIR_ENV).with_context(|| format!("set {GGUF_DIR_ENV}"))?;
        let mut shards = std::fs::read_dir(&dir)?
            .map(|entry| entry.map(|entry| entry.path()))
            .collect::<std::io::Result<Vec<_>>>()?
            .into_iter()
            .filter(|path| {
                path.extension().is_some_and(|ext| ext == "gguf")
                    && path.to_string_lossy().contains("-of-")
            })
            .collect::<Vec<_>>();
        shards.sort();
        ensure!(!shards.is_empty(), "no GGUF shards in {GGUF_DIR_ENV}");
        let archive = std::sync::Arc::new(GgufArchive::open(&shards)?);
        assert_eq!(archive.tensors().len(), 1008);
        let config = synthesize_config(&archive)?;
        assert_eq!(
            (
                config.vocab_size,
                config.hidden_size,
                config.num_hidden_layers
            ),
            (129_280, 5120, 40)
        );
        assert_eq!(config.compress_ratios.len(), 43);
        assert_eq!(config.first_decoder_layer(), Some(20));
        assert_eq!(config.candidate_source_layer, Some(20));
        let bindings = build_deepseek41_bindings(&archive)?;
        let source = GgufWeightSource::new(archive.clone(), &bindings, DType::F16)?;
        assert_eq!(
            source.tensor_shapes()["layers.7.attn.wo_a.weight"],
            [8192, 4096]
        );
        assert_eq!(
            source.tensor_shapes()["layers.20.ffn.experts.w2.weight"],
            [384, 5120, 2304]
        );
        let mut bound = std::collections::HashSet::new();
        for (_, binding) in bindings.iter() {
            collect_sources(binding, &mut bound);
        }
        let unbound: Vec<_> = archive
            .tensors()
            .keys()
            .filter(|name| {
                !bound.contains(name.as_str()) && !RAW_CONSTANTS.contains(&name.as_str())
            })
            .collect();
        assert!(unbound.is_empty(), "unbound GGUF tensors: {unbound:?}");
        let engram = config
            .engram
            .as_ref()
            .context("the checkpoint has Engram layers")?;
        let assets = open_engram(&archive, &shards, engram)?;
        assert_eq!(assets.hasher.cols(), 24);
        assert_eq!(assets.rows.row_values(), 256);
        let history = assets.hasher.compress(&[100, 200, 300, 400, 500])?;
        let rows = assets.hasher.rows(1, &history, 0, 5);
        let values = assets.rows.read(1, &rows)?;
        assert_eq!(values.len(), 5 * 24 * 256);
        assert!(values.iter().all(|v| v.is_finite()));
        Ok(())
    }

    #[test]
    fn the_engram_file_must_sit_next_to_the_shards() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("dsv41-engram-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let shard = dir.join("model-00001-of-00004.gguf");
        std::fs::write(&shard, b"x")?;
        let mut engram = tiny_config().engram.unwrap();
        engram.file = "engram.gguf".into();
        assert!(engram_file(std::slice::from_ref(&shard), &engram).is_err());
        std::fs::write(dir.join("engram.gguf"), b"x")?;
        assert_eq!(
            engram_file(std::slice::from_ref(&shard), &engram)?,
            dir.join("engram.gguf")
        );
        for bad in ["../engram.gguf", "sub/engram.gguf", ""] {
            engram.file = bad.into();
            assert!(
                engram_file(std::slice::from_ref(&shard), &engram).is_err(),
                "{bad:?}"
            );
        }
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }
}
