#![allow(dead_code)]

use std::collections::HashMap;

use anyhow::{bail, Context, Result};
use candle_core::quantized::gguf_file::Value;
use mistralrs_quant::{GgufArchive, GgufBindingMap, GgufTensorBinding};
use serde_json::json;

use crate::models::glm5_next::{Glm5NextConfig, Glm5NextLayerType};

pub trait TensorInventory {
    fn tensor_shape(&self, name: &str) -> Option<&[usize]>;

    fn contains_tensor(&self, name: &str) -> bool {
        self.tensor_shape(name).is_some()
    }
}

impl TensorInventory for GgufArchive {
    fn tensor_shape(&self, name: &str) -> Option<&[usize]> {
        self.tensor_info(name).ok().map(|info| info.shape())
    }
}

fn bind(
    map: &mut GgufBindingMap,
    native_name: impl Into<String>,
    binding: GgufTensorBinding,
) -> Result<()> {
    map.insert(native_name, binding);
    Ok(())
}

pub const GLM5_NEXT_GGUF_ARCH: &str = "glm5-next";
pub const GLM5_NEXT_ALT_GGUF_ARCH: &str = "glm5next";

const DEFAULT_LAYER_NORM_EPS: f64 = 1e-6;
const DEFAULT_MLA_HEAD_DIM: usize = 256;
const DEFAULT_KDA_GATE_LOWER_BOUND: f32 = -5.0;
const DEFAULT_SHARED_EXPERTS: usize = 1;
const DEFAULT_ROUTED_SCALING_FACTOR: f64 = 2.5;
const DEFAULT_SWIGLU_LIMIT: f32 = 10.0;
const HC_SCALE_LEN: usize = 3;

pub fn is_glm5_next_gguf_arch(arch: &str) -> bool {
    matches!(arch, GLM5_NEXT_GGUF_ARCH | GLM5_NEXT_ALT_GGUF_ARCH)
}

fn arch_prefixes(metadata: &HashMap<String, Value>) -> [&'static str; 2] {
    match metadata
        .get("general.architecture")
        .and_then(|v| v.to_string().ok())
    {
        Some(arch) if arch.as_str() == GLM5_NEXT_ALT_GGUF_ARCH => {
            [GLM5_NEXT_ALT_GGUF_ARCH, GLM5_NEXT_GGUF_ARCH]
        }
        _ => [GLM5_NEXT_GGUF_ARCH, GLM5_NEXT_ALT_GGUF_ARCH],
    }
}

fn metadata_value<'a>(
    metadata: &'a HashMap<String, Value>,
    suffix: &str,
) -> Result<(&'a Value, String)> {
    let prefixes = arch_prefixes(metadata);
    for prefix in prefixes {
        let key = format!("{prefix}.{suffix}");
        if let Some(value) = metadata.get(&key) {
            return Ok((value, key));
        }
    }
    let primary = format!("{}.{suffix}", prefixes[0]);
    bail!("missing GGUF metadata key `{primary}`")
}

fn optional_metadata_value<'a>(
    metadata: &'a HashMap<String, Value>,
    suffix: &str,
) -> Option<(&'a Value, String)> {
    for prefix in arch_prefixes(metadata) {
        let key = format!("{prefix}.{suffix}");
        if let Some(value) = metadata.get(&key) {
            return Some((value, key));
        }
    }
    None
}

fn value_to_usize(value: &Value, key: &str) -> Result<usize> {
    match value {
        Value::U8(v) => Ok(*v as usize),
        Value::I8(v) if *v >= 0 => Ok(*v as usize),
        Value::U16(v) => Ok(*v as usize),
        Value::I16(v) if *v >= 0 => Ok(*v as usize),
        Value::U32(v) => Ok(*v as usize),
        Value::I32(v) if *v >= 0 => Ok(*v as usize),
        Value::U64(v) => {
            usize::try_from(*v).with_context(|| format!("key `{key}` overflows usize"))
        }
        Value::I64(v) if *v >= 0 => {
            usize::try_from(*v as u64).with_context(|| format!("key `{key}` overflows usize"))
        }
        other => bail!("GGUF metadata key `{key}` is not a non-negative integer: {other:?}"),
    }
}

fn value_to_f64(value: &Value, key: &str) -> Result<f64> {
    match value {
        Value::F32(v) => Ok(*v as f64),
        Value::F64(v) => Ok(*v),
        other => bail!("GGUF metadata key `{key}` is not a float: {other:?}"),
    }
}

fn metadata_usize_arch(metadata: &HashMap<String, Value>, suffix: &str) -> Result<usize> {
    let (value, key) = metadata_value(metadata, suffix)?;
    value_to_usize(value, &key)
}

fn optional_metadata_usize_arch(
    metadata: &HashMap<String, Value>,
    suffix: &str,
) -> Result<Option<usize>> {
    let Some((value, key)) = optional_metadata_value(metadata, suffix) else {
        return Ok(None);
    };
    value_to_usize(value, &key).map(Some)
}

fn metadata_usize_or_first(metadata: &HashMap<String, Value>, suffix: &str) -> Result<usize> {
    let (value, key) = metadata_value(metadata, suffix)?;
    match value {
        Value::Array(items) => {
            let first = items
                .first()
                .with_context(|| format!("GGUF metadata array `{key}` is empty"))?;
            value_to_usize(first, &key)
        }
        other => value_to_usize(other, &key),
    }
}

fn metadata_f64_arch(metadata: &HashMap<String, Value>, suffix: &str) -> Result<f64> {
    let (value, key) = metadata_value(metadata, suffix)?;
    value_to_f64(value, &key)
}

fn optional_metadata_f64_arch(
    metadata: &HashMap<String, Value>,
    suffix: &str,
) -> Result<Option<f64>> {
    let Some((value, key)) = optional_metadata_value(metadata, suffix) else {
        return Ok(None);
    };
    value_to_f64(value, &key).map(Some)
}

fn optional_metadata_f32_or_first(
    metadata: &HashMap<String, Value>,
    suffix: &str,
) -> Result<Option<f32>> {
    let Some((value, key)) = optional_metadata_value(metadata, suffix) else {
        return Ok(None);
    };
    let v = match value {
        Value::Array(items) => {
            let Some(first) = items.first() else {
                return Ok(None);
            };
            value_to_f64(first, &key)?
        }
        other => value_to_f64(other, &key)?,
    };
    Ok(Some(v as f32))
}

fn optional_metadata_bool_arch(
    metadata: &HashMap<String, Value>,
    suffix: &str,
) -> Result<Option<bool>> {
    let Some((value, key)) = optional_metadata_value(metadata, suffix) else {
        return Ok(None);
    };
    value
        .to_bool()
        .with_context(|| format!("invalid bool GGUF metadata key `{key}`"))
        .map(Some)
}

fn metadata_usize_vec_arch(metadata: &HashMap<String, Value>, suffix: &str) -> Result<Vec<usize>> {
    let (value, key) = metadata_value(metadata, suffix)?;
    match value {
        Value::Array(values) => values
            .iter()
            .map(|entry| value_to_usize(entry, &key))
            .collect(),
        other => Ok(vec![value_to_usize(other, &key)?]),
    }
}

fn resolve_vocab_size(
    metadata: &HashMap<String, Value>,
    inventory: Option<&dyn TensorInventory>,
) -> Result<usize> {
    if let Some(vocab) = optional_metadata_usize_arch(metadata, "vocab_size")? {
        return Ok(vocab);
    }
    if let Some(Value::Array(tokens)) = metadata.get("tokenizer.ggml.tokens") {
        if !tokens.is_empty() {
            return Ok(tokens.len());
        }
    }
    if let Some(inv) = inventory {
        if let Some(shape) = inv.tensor_shape("token_embd.weight") {
            if let Some(&vocab) = shape.first() {
                return Ok(vocab);
            }
        }
    }
    bail!("missing `vocab_size` in GLM5-Next GGUF metadata and `token_embd.weight` shape")
}

pub fn config_from_gguf_metadata(metadata: &HashMap<String, Value>) -> Result<Glm5NextConfig> {
    config_from_gguf_metadata_with_inventory(metadata, None)
}

pub fn config_from_gguf_metadata_with_inventory(
    metadata: &HashMap<String, Value>,
    inventory: Option<&dyn TensorInventory>,
) -> Result<Glm5NextConfig> {
    let arch = metadata
        .get("general.architecture")
        .context("missing GGUF metadata key `general.architecture`")?
        .to_string()
        .context("invalid string GGUF metadata key `general.architecture`")?;
    if !is_glm5_next_gguf_arch(arch) {
        bail!(
            "expected GGUF architecture `{GLM5_NEXT_GGUF_ARCH}` or `{GLM5_NEXT_ALT_GGUF_ARCH}`, got `{arch}`"
        );
    }

    let total_blocks = metadata_usize_arch(metadata, "block_count")?;
    let nextn_predict_layers =
        optional_metadata_usize_arch(metadata, "nextn_predict_layers")?.unwrap_or(0);
    if nextn_predict_layers >= total_blocks {
        bail!(
            "GLM5-Next GGUF `nextn_predict_layers` ({nextn_predict_layers}) must be less than `block_count` ({total_blocks})"
        );
    }
    let num_hidden_layers = total_blocks - nextn_predict_layers;

    let vocab_size = resolve_vocab_size(metadata, inventory)?;
    let hidden_size = metadata_usize_arch(metadata, "embedding_length")?;
    let intermediate_size = metadata_usize_arch(metadata, "feed_forward_length")?;
    let max_position_embeddings = metadata_usize_arch(metadata, "context_length")?;
    let num_attention_heads = metadata_usize_arch(metadata, "attention.head_count")?;
    let rms_norm_eps = metadata_f64_arch(metadata, "attention.layer_norm_rms_epsilon")?;
    let layer_norm_eps = optional_metadata_f64_arch(metadata, "attention.layer_norm_epsilon")?
        .unwrap_or(DEFAULT_LAYER_NORM_EPS);

    let head_count_kv = metadata_usize_vec_arch(metadata, "attention.head_count_kv")?;
    if head_count_kv.len() < num_hidden_layers {
        bail!(
            "GLM5-Next GGUF `attention.head_count_kv` has {} entries, need at least {num_hidden_layers}",
            head_count_kv.len()
        );
    }
    let layer_types = head_count_kv
        .into_iter()
        .take(num_hidden_layers)
        .map(|kv| {
            if kv == 0 {
                Glm5NextLayerType::LinearAttention
            } else {
                Glm5NextLayerType::MlaAttention
            }
        })
        .collect::<Vec<_>>();

    let q_lora_rank = metadata_usize_arch(metadata, "attention.q_lora_rank")?;
    let kv_lora_rank = metadata_usize_arch(metadata, "attention.kv_lora_rank")?;
    let qk_rope_head_dim =
        optional_metadata_usize_arch(metadata, "rope.dimension_count")?.unwrap_or(0);
    let qk_head_dim = optional_metadata_usize_arch(metadata, "attention.key_length_mla")?
        .unwrap_or(DEFAULT_MLA_HEAD_DIM);
    let v_head_dim = optional_metadata_usize_arch(metadata, "attention.value_length_mla")?
        .unwrap_or(DEFAULT_MLA_HEAD_DIM);
    if qk_rope_head_dim > qk_head_dim {
        bail!(
            "GLM5-Next `qk_rope_head_dim` ({qk_rope_head_dim}) exceeds `qk_head_dim` ({qk_head_dim})"
        );
    }
    let qk_nope_head_dim = qk_head_dim - qk_rope_head_dim;

    let index_n_heads = metadata_usize_arch(metadata, "attention.indexer.head_count")?;
    let index_head_dim = metadata_usize_arch(metadata, "attention.indexer.key_length")?;
    let index_topk = metadata_usize_arch(metadata, "attention.indexer.top_k")?;
    let kpool_size = metadata_usize_arch(metadata, "attention.indexer.kpool")?;

    let linear_num_heads = num_attention_heads;
    let linear_head_dim = metadata_usize_arch(metadata, "kda.head_dim")?;
    let linear_conv_kernel_dim = metadata_usize_arch(metadata, "ssm.conv_kernel")?;
    let kda_gate_lower_bound = optional_metadata_f64_arch(metadata, "kda.gate_lower_bound")?
        .map(|v| v as f32)
        .unwrap_or(DEFAULT_KDA_GATE_LOWER_BOUND);

    let mhc_expansion_rate = metadata_usize_arch(metadata, "hyper_connection.count")?;
    let mhc_sinkhorn_iters = metadata_usize_arch(metadata, "hyper_connection.sinkhorn_iterations")?;
    let mhc_norm_eps = metadata_f64_arch(metadata, "hyper_connection.epsilon")?;

    let n_routed_experts = metadata_usize_arch(metadata, "expert_count")?;
    let num_experts_per_tok = metadata_usize_arch(metadata, "expert_used_count")?;
    let n_shared_experts = optional_metadata_usize_arch(metadata, "expert_shared_count")?
        .unwrap_or(DEFAULT_SHARED_EXPERTS);
    let moe_intermediate_size = metadata_usize_or_first(metadata, "expert_feed_forward_length")?;
    let first_k_dense_replace = metadata_usize_arch(metadata, "leading_dense_block_count")?;
    let routed_scaling_factor = optional_metadata_f64_arch(metadata, "expert_weights_scale")?
        .unwrap_or(DEFAULT_ROUTED_SCALING_FACTOR);
    let norm_topk_prob =
        optional_metadata_bool_arch(metadata, "expert_weights_norm")?.unwrap_or(true);
    let swiglu_limit = optional_metadata_f32_or_first(metadata, "swiglu_clamp_exp")?
        .unwrap_or(DEFAULT_SWIGLU_LIMIT);
    let shared_swiglu_limit =
        optional_metadata_f32_or_first(metadata, "swiglu_clamp_shexp")?.unwrap_or(swiglu_limit);

    let tie_word_embeddings = metadata
        .get("general.tie_word_embeddings")
        .and_then(|v| v.to_bool().ok())
        .unwrap_or(false);

    let cfg = Glm5NextConfig {
        vocab_size,
        hidden_size,
        intermediate_size,
        moe_intermediate_size,
        num_hidden_layers,
        nextn_predict_layers,
        num_attention_heads,
        n_shared_experts,
        n_routed_experts,
        routed_scaling_factor,
        num_experts_per_tok,
        first_k_dense_replace,
        norm_topk_prob,
        rms_norm_eps,
        layer_norm_eps,
        q_lora_rank,
        kv_lora_rank,
        qk_nope_head_dim,
        qk_rope_head_dim,
        v_head_dim,
        index_n_heads,
        index_head_dim,
        index_topk,
        kpool_size,
        linear_num_heads,
        linear_head_dim,
        linear_conv_kernel_dim,
        kda_gate_lower_bound,
        mhc_expansion_rate,
        mhc_sinkhorn_iters,
        mhc_norm_eps,
        swiglu_limit,
        shared_swiglu_limit,
        max_position_embeddings,
        tie_word_embeddings,
        layer_types,
    };
    cfg.validate()?;
    Ok(cfg)
}

pub fn synthesize_glm5_next_config_json_from_gguf(archive: &GgufArchive) -> Result<String> {
    let mut cfg = config_from_gguf_metadata_with_inventory(archive.metadata(), Some(archive))?;
    if !archive.contains_tensor("output.weight") {
        cfg.tie_word_embeddings = true;
    }
    let layer_types = cfg
        .layer_types
        .iter()
        .map(|t| match t {
            Glm5NextLayerType::LinearAttention => "linear_attention",
            Glm5NextLayerType::MlaAttention => "mla_attention",
        })
        .collect::<Vec<_>>();
    serde_json::to_string(&json!({
        "architectures": ["Glm5NextForCausalLM"],
        "model_type": "glm5_next_text",
        "vocab_size": cfg.vocab_size,
        "hidden_size": cfg.hidden_size,
        "intermediate_size": cfg.intermediate_size,
        "moe_intermediate_size": cfg.moe_intermediate_size,
        "num_hidden_layers": cfg.num_hidden_layers,
        "nextn_predict_layers": cfg.nextn_predict_layers,
        "num_attention_heads": cfg.num_attention_heads,
        "n_shared_experts": cfg.n_shared_experts,
        "n_routed_experts": cfg.n_routed_experts,
        "routed_scaling_factor": cfg.routed_scaling_factor,
        "num_experts_per_tok": cfg.num_experts_per_tok,
        "first_k_dense_replace": cfg.first_k_dense_replace,
        "norm_topk_prob": cfg.norm_topk_prob,
        "rms_norm_eps": cfg.rms_norm_eps,
        "layer_norm_eps": cfg.layer_norm_eps,
        "q_lora_rank": cfg.q_lora_rank,
        "kv_lora_rank": cfg.kv_lora_rank,
        "qk_nope_head_dim": cfg.qk_nope_head_dim,
        "qk_rope_head_dim": cfg.qk_rope_head_dim,
        "v_head_dim": cfg.v_head_dim,
        "index_n_heads": cfg.index_n_heads,
        "index_head_dim": cfg.index_head_dim,
        "index_topk": cfg.index_topk,
        "kpool_size": cfg.kpool_size,
        "linear_num_heads": cfg.linear_num_heads,
        "linear_head_dim": cfg.linear_head_dim,
        "linear_conv_kernel_dim": cfg.linear_conv_kernel_dim,
        "kda_gate_lower_bound": cfg.kda_gate_lower_bound,
        "mhc_expansion_rate": cfg.mhc_expansion_rate,
        "mhc_sinkhorn_iters": cfg.mhc_sinkhorn_iters,
        "mhc_norm_eps": cfg.mhc_norm_eps,
        "swiglu_limit": cfg.swiglu_limit,
        "shared_swiglu_limit": cfg.shared_swiglu_limit,
        "max_position_embeddings": cfg.max_position_embeddings,
        "tie_word_embeddings": cfg.tie_word_embeddings,
        "layer_types": layer_types,
    }))
    .context("failed to serialize GLM5-Next GGUF config JSON")
}

pub fn prepare_glm5_next_config(
    config_json: Option<&str>,
    archive: &GgufArchive,
) -> Result<Glm5NextConfig> {
    let mut cfg = match config_json {
        Some(raw) => serde_json::from_str::<Glm5NextConfig>(raw)
            .context("failed to parse GLM5-Next config JSON")?,
        None => config_from_gguf_metadata_with_inventory(archive.metadata(), Some(archive))?,
    };
    if !archive.contains_tensor("output.weight") {
        cfg.tie_word_embeddings = true;
    }
    cfg.validate()?;
    verify_glm5_next_gguf_tensors(archive, &cfg)?;
    Ok(cfg)
}

fn expect_shape(inventory: &dyn TensorInventory, name: &str, expected: &[usize]) -> Result<()> {
    let actual = inventory
        .tensor_shape(name)
        .with_context(|| format!("missing required GLM5-Next GGUF tensor `{name}`"))?;
    if actual != expected {
        bail!("GLM5-Next GGUF tensor `{name}` has shape {actual:?}, expected {expected:?}");
    }
    Ok(())
}

fn expect_conv_shape(
    inventory: &dyn TensorInventory,
    name: &str,
    d_inner: usize,
    d_conv: usize,
) -> Result<Vec<usize>> {
    let actual = inventory
        .tensor_shape(name)
        .with_context(|| format!("missing required GLM5-Next GGUF tensor `{name}`"))?;
    if actual == [d_inner, 1, d_conv] || actual == [d_inner, d_conv] {
        Ok(actual.to_vec())
    } else {
        bail!(
            "GLM5-Next GGUF tensor `{name}` has shape {actual:?}, expected [{d_inner}, 1, {d_conv}]"
        )
    }
}

pub fn verify_glm5_next_gguf_tensors(
    inventory: &dyn TensorInventory,
    cfg: &Glm5NextConfig,
) -> Result<()> {
    cfg.validate()?;

    let h = cfg.hidden_size;
    let d_inner = cfg.kda_conv_dim();
    let d_conv = cfg.linear_conv_kernel_dim;
    let kda_head = cfg.linear_head_dim;
    let mla_qk = cfg.qk_head_dim();
    let hc_dim = cfg.mhc_expansion_rate * h;
    let hc_mix = cfg.mhc_state_floats();
    let shared_inter = cfg.shared_expert_intermediate_size();

    expect_shape(inventory, "token_embd.weight", &[cfg.vocab_size, h])?;
    expect_shape(inventory, "output_norm.weight", &[h])?;
    if inventory.contains_tensor("output.weight") {
        expect_shape(inventory, "output.weight", &[cfg.vocab_size, h])?;
    } else if !cfg.tie_word_embeddings {
        bail!("missing `output.weight` in GLM5-Next GGUF when `tie_word_embeddings` is false");
    }

    for i in 0..cfg.num_hidden_layers {
        expect_shape(inventory, &format!("blk.{i}.attn_norm.weight"), &[h])?;
        expect_shape(inventory, &format!("blk.{i}.ffn_norm.weight"), &[h])?;
        expect_shape(
            inventory,
            &format!("blk.{i}.hc_attn_fn.weight"),
            &[hc_mix, hc_dim],
        )?;
        expect_shape(
            inventory,
            &format!("blk.{i}.hc_attn_base.weight"),
            &[hc_mix],
        )?;
        expect_shape(
            inventory,
            &format!("blk.{i}.hc_attn_scale.weight"),
            &[HC_SCALE_LEN],
        )?;
        expect_shape(
            inventory,
            &format!("blk.{i}.hc_ffn_fn.weight"),
            &[hc_mix, hc_dim],
        )?;
        expect_shape(inventory, &format!("blk.{i}.hc_ffn_base.weight"), &[hc_mix])?;
        expect_shape(
            inventory,
            &format!("blk.{i}.hc_ffn_scale.weight"),
            &[HC_SCALE_LEN],
        )?;

        match cfg.layer_types[i] {
            Glm5NextLayerType::LinearAttention => {
                expect_shape(inventory, &format!("blk.{i}.attn_q.weight"), &[d_inner, h])?;
                expect_shape(inventory, &format!("blk.{i}.attn_k.weight"), &[d_inner, h])?;
                expect_shape(inventory, &format!("blk.{i}.attn_v.weight"), &[d_inner, h])?;
                expect_shape(
                    inventory,
                    &format!("blk.{i}.attn_output.weight"),
                    &[h, d_inner],
                )?;
                expect_conv_shape(
                    inventory,
                    &format!("blk.{i}.ssm_conv1d_q.weight"),
                    d_inner,
                    d_conv,
                )?;
                expect_conv_shape(
                    inventory,
                    &format!("blk.{i}.ssm_conv1d_k.weight"),
                    d_inner,
                    d_conv,
                )?;
                expect_conv_shape(
                    inventory,
                    &format!("blk.{i}.ssm_conv1d_v.weight"),
                    d_inner,
                    d_conv,
                )?;
                expect_shape(
                    inventory,
                    &format!("blk.{i}.ssm_f_a.weight"),
                    &[kda_head, h],
                )?;
                expect_shape(
                    inventory,
                    &format!("blk.{i}.ssm_f_b.weight"),
                    &[d_inner, kda_head],
                )?;
                expect_shape(inventory, &format!("blk.{i}.ssm_dt.bias"), &[d_inner])?;
                expect_shape(
                    inventory,
                    &format!("blk.{i}.ssm_a"),
                    &[cfg.linear_num_heads],
                )?;
                expect_shape(
                    inventory,
                    &format!("blk.{i}.ssm_beta.weight"),
                    &[cfg.linear_num_heads, h],
                )?;
                expect_shape(
                    inventory,
                    &format!("blk.{i}.ssm_g_a.weight"),
                    &[kda_head, h],
                )?;
                expect_shape(
                    inventory,
                    &format!("blk.{i}.ssm_g_b.weight"),
                    &[d_inner, kda_head],
                )?;
                expect_shape(inventory, &format!("blk.{i}.ssm_norm.weight"), &[kda_head])?;
            }
            Glm5NextLayerType::MlaAttention => {
                expect_shape(
                    inventory,
                    &format!("blk.{i}.attn_q_a.weight"),
                    &[cfg.q_lora_rank, h],
                )?;
                expect_shape(
                    inventory,
                    &format!("blk.{i}.attn_q_a_norm.weight"),
                    &[cfg.q_lora_rank],
                )?;
                expect_shape(
                    inventory,
                    &format!("blk.{i}.attn_q_b.weight"),
                    &[cfg.num_attention_heads * mla_qk, cfg.q_lora_rank],
                )?;
                expect_shape(
                    inventory,
                    &format!("blk.{i}.attn_kv_a_mqa.weight"),
                    &[cfg.kv_lora_rank, h],
                )?;
                expect_shape(
                    inventory,
                    &format!("blk.{i}.attn_kv_a_norm.weight"),
                    &[cfg.kv_lora_rank],
                )?;
                expect_shape(
                    inventory,
                    &format!("blk.{i}.attn_k_b.weight"),
                    &[cfg.num_attention_heads, cfg.kv_lora_rank, mla_qk],
                )?;
                expect_shape(
                    inventory,
                    &format!("blk.{i}.attn_v_b.weight"),
                    &[cfg.num_attention_heads, cfg.v_head_dim, cfg.kv_lora_rank],
                )?;
                expect_shape(
                    inventory,
                    &format!("blk.{i}.attn_output.weight"),
                    &[h, cfg.num_attention_heads * cfg.v_head_dim],
                )?;
                expect_shape(
                    inventory,
                    &format!("blk.{i}.indexer.attn_q_b.weight"),
                    &[cfg.index_n_heads * cfg.index_head_dim, cfg.q_lora_rank],
                )?;
                expect_shape(
                    inventory,
                    &format!("blk.{i}.indexer.attn_k.weight"),
                    &[cfg.index_head_dim, h],
                )?;
                expect_shape(
                    inventory,
                    &format!("blk.{i}.indexer.k_norm.weight"),
                    &[cfg.index_head_dim],
                )?;
                expect_shape(
                    inventory,
                    &format!("blk.{i}.indexer.k_norm.bias"),
                    &[cfg.index_head_dim],
                )?;
                expect_shape(
                    inventory,
                    &format!("blk.{i}.indexer.proj.weight"),
                    &[cfg.index_n_heads, h],
                )?;
                expect_shape(
                    inventory,
                    &format!("blk.{i}.indexer_compressor_gate.weight"),
                    &[cfg.index_head_dim, h],
                )?;
                expect_shape(
                    inventory,
                    &format!("blk.{i}.indexer_compressor_ape.weight"),
                    &[cfg.kpool_size, cfg.index_head_dim],
                )?;
            }
        }

        if cfg.is_moe_layer(i) {
            expect_shape(
                inventory,
                &format!("blk.{i}.ffn_gate_inp.weight"),
                &[cfg.n_routed_experts, h],
            )?;
            expect_shape(
                inventory,
                &format!("blk.{i}.exp_probs_b.bias"),
                &[cfg.n_routed_experts],
            )?;
            expect_shape(
                inventory,
                &format!("blk.{i}.ffn_gate_shexp.weight"),
                &[shared_inter, h],
            )?;
            expect_shape(
                inventory,
                &format!("blk.{i}.ffn_up_shexp.weight"),
                &[shared_inter, h],
            )?;
            expect_shape(
                inventory,
                &format!("blk.{i}.ffn_down_shexp.weight"),
                &[h, shared_inter],
            )?;
            expect_shape(
                inventory,
                &format!("blk.{i}.ffn_gate_exps.weight"),
                &[cfg.n_routed_experts, cfg.moe_intermediate_size, h],
            )?;
            expect_shape(
                inventory,
                &format!("blk.{i}.ffn_up_exps.weight"),
                &[cfg.n_routed_experts, cfg.moe_intermediate_size, h],
            )?;
            expect_shape(
                inventory,
                &format!("blk.{i}.ffn_down_exps.weight"),
                &[cfg.n_routed_experts, h, cfg.moe_intermediate_size],
            )?;
        } else {
            expect_shape(
                inventory,
                &format!("blk.{i}.ffn_gate.weight"),
                &[cfg.intermediate_size, h],
            )?;
            expect_shape(
                inventory,
                &format!("blk.{i}.ffn_up.weight"),
                &[cfg.intermediate_size, h],
            )?;
            expect_shape(
                inventory,
                &format!("blk.{i}.ffn_down.weight"),
                &[h, cfg.intermediate_size],
            )?;
        }
    }

    Ok(())
}

fn bind_conv(
    map: &mut GgufBindingMap,
    inventory: &dyn TensorInventory,
    native_name: impl Into<String>,
    source_name: String,
    d_inner: usize,
    d_conv: usize,
) -> Result<()> {
    let shape = expect_conv_shape(inventory, &source_name, d_inner, d_conv)?;
    let binding = if shape.len() == 2 {
        GgufTensorBinding::tensor(source_name).reshape(vec![d_inner, 1, d_conv])
    } else {
        GgufTensorBinding::tensor(source_name)
    };
    bind(map, native_name, binding)
}

pub fn build_glm5_next_gguf_bindings(
    inventory: &dyn TensorInventory,
    cfg: &Glm5NextConfig,
) -> Result<GgufBindingMap> {
    verify_glm5_next_gguf_tensors(inventory, cfg)?;
    let mut map = GgufBindingMap::new();
    let d_inner = cfg.kda_conv_dim();
    let d_conv = cfg.linear_conv_kernel_dim;

    bind(
        &mut map,
        "model.embed_tokens.weight",
        GgufTensorBinding::tensor("token_embd.weight"),
    )?;
    bind(
        &mut map,
        "model.norm.weight",
        GgufTensorBinding::tensor("output_norm.weight"),
    )?;
    if inventory.contains_tensor("output.weight") {
        bind(
            &mut map,
            "lm_head.weight",
            GgufTensorBinding::tensor("output.weight"),
        )?;
    } else {
        bind(
            &mut map,
            "lm_head.weight",
            GgufTensorBinding::tensor("token_embd.weight"),
        )?;
    }

    for i in 0..cfg.num_hidden_layers {
        let lp = format!("model.layers.{i}");
        bind(
            &mut map,
            format!("{lp}.input_layernorm.weight"),
            GgufTensorBinding::tensor(format!("blk.{i}.attn_norm.weight")),
        )?;
        bind(
            &mut map,
            format!("{lp}.post_attention_layernorm.weight"),
            GgufTensorBinding::tensor(format!("blk.{i}.ffn_norm.weight")),
        )?;
        bind(
            &mut map,
            format!("{lp}.hc_attn.fn.weight"),
            GgufTensorBinding::tensor(format!("blk.{i}.hc_attn_fn.weight")),
        )?;
        bind(
            &mut map,
            format!("{lp}.hc_attn.base.weight"),
            GgufTensorBinding::tensor(format!("blk.{i}.hc_attn_base.weight")),
        )?;
        bind(
            &mut map,
            format!("{lp}.hc_attn.scale.weight"),
            GgufTensorBinding::tensor(format!("blk.{i}.hc_attn_scale.weight")),
        )?;
        bind(
            &mut map,
            format!("{lp}.hc_ffn.fn.weight"),
            GgufTensorBinding::tensor(format!("blk.{i}.hc_ffn_fn.weight")),
        )?;
        bind(
            &mut map,
            format!("{lp}.hc_ffn.base.weight"),
            GgufTensorBinding::tensor(format!("blk.{i}.hc_ffn_base.weight")),
        )?;
        bind(
            &mut map,
            format!("{lp}.hc_ffn.scale.weight"),
            GgufTensorBinding::tensor(format!("blk.{i}.hc_ffn_scale.weight")),
        )?;

        match cfg.layer_types[i] {
            Glm5NextLayerType::LinearAttention => {
                let kp = format!("{lp}.linear_attn");
                bind(
                    &mut map,
                    format!("{kp}.q_proj.weight"),
                    GgufTensorBinding::tensor(format!("blk.{i}.attn_q.weight")),
                )?;
                bind(
                    &mut map,
                    format!("{kp}.k_proj.weight"),
                    GgufTensorBinding::tensor(format!("blk.{i}.attn_k.weight")),
                )?;
                bind(
                    &mut map,
                    format!("{kp}.v_proj.weight"),
                    GgufTensorBinding::tensor(format!("blk.{i}.attn_v.weight")),
                )?;
                bind(
                    &mut map,
                    format!("{kp}.o_proj.weight"),
                    GgufTensorBinding::tensor(format!("blk.{i}.attn_output.weight")),
                )?;
                bind_conv(
                    &mut map,
                    inventory,
                    format!("{kp}.conv1d_q.weight"),
                    format!("blk.{i}.ssm_conv1d_q.weight"),
                    d_inner,
                    d_conv,
                )?;
                bind_conv(
                    &mut map,
                    inventory,
                    format!("{kp}.conv1d_k.weight"),
                    format!("blk.{i}.ssm_conv1d_k.weight"),
                    d_inner,
                    d_conv,
                )?;
                bind_conv(
                    &mut map,
                    inventory,
                    format!("{kp}.conv1d_v.weight"),
                    format!("blk.{i}.ssm_conv1d_v.weight"),
                    d_inner,
                    d_conv,
                )?;
                bind(
                    &mut map,
                    format!("{kp}.f_a_proj.weight"),
                    GgufTensorBinding::tensor(format!("blk.{i}.ssm_f_a.weight")),
                )?;
                bind(
                    &mut map,
                    format!("{kp}.f_b_proj.weight"),
                    GgufTensorBinding::tensor(format!("blk.{i}.ssm_f_b.weight")),
                )?;
                bind(
                    &mut map,
                    format!("{kp}.dt_bias"),
                    GgufTensorBinding::tensor(format!("blk.{i}.ssm_dt.bias")),
                )?;
                bind(
                    &mut map,
                    format!("{kp}.ssm_a"),
                    GgufTensorBinding::tensor(format!("blk.{i}.ssm_a")),
                )?;
                bind(
                    &mut map,
                    format!("{kp}.b_proj.weight"),
                    GgufTensorBinding::tensor(format!("blk.{i}.ssm_beta.weight")),
                )?;
                bind(
                    &mut map,
                    format!("{kp}.g_a_proj.weight"),
                    GgufTensorBinding::tensor(format!("blk.{i}.ssm_g_a.weight")),
                )?;
                bind(
                    &mut map,
                    format!("{kp}.g_b_proj.weight"),
                    GgufTensorBinding::tensor(format!("blk.{i}.ssm_g_b.weight")),
                )?;
                bind(
                    &mut map,
                    format!("{kp}.norm.weight"),
                    GgufTensorBinding::tensor(format!("blk.{i}.ssm_norm.weight")),
                )?;
            }
            Glm5NextLayerType::MlaAttention => {
                let ap = format!("{lp}.self_attn");
                bind(
                    &mut map,
                    format!("{ap}.q_a_proj.weight"),
                    GgufTensorBinding::tensor(format!("blk.{i}.attn_q_a.weight")),
                )?;
                bind(
                    &mut map,
                    format!("{ap}.q_a_layernorm.weight"),
                    GgufTensorBinding::tensor(format!("blk.{i}.attn_q_a_norm.weight")),
                )?;
                bind(
                    &mut map,
                    format!("{ap}.q_b_proj.weight"),
                    GgufTensorBinding::tensor(format!("blk.{i}.attn_q_b.weight")),
                )?;
                bind(
                    &mut map,
                    format!("{ap}.kv_a_proj_with_mqa.weight"),
                    GgufTensorBinding::tensor(format!("blk.{i}.attn_kv_a_mqa.weight")),
                )?;
                bind(
                    &mut map,
                    format!("{ap}.kv_a_layernorm.weight"),
                    GgufTensorBinding::tensor(format!("blk.{i}.attn_kv_a_norm.weight")),
                )?;
                bind(
                    &mut map,
                    format!("{ap}.attn_k_b.weight"),
                    GgufTensorBinding::tensor(format!("blk.{i}.attn_k_b.weight")),
                )?;
                bind(
                    &mut map,
                    format!("{ap}.attn_v_b.weight"),
                    GgufTensorBinding::tensor(format!("blk.{i}.attn_v_b.weight")),
                )?;
                bind(
                    &mut map,
                    format!("{ap}.o_proj.weight"),
                    GgufTensorBinding::tensor(format!("blk.{i}.attn_output.weight")),
                )?;
                bind(
                    &mut map,
                    format!("{ap}.indexer.wq_b.weight"),
                    GgufTensorBinding::tensor(format!("blk.{i}.indexer.attn_q_b.weight")),
                )?;
                bind(
                    &mut map,
                    format!("{ap}.indexer.wk.weight"),
                    GgufTensorBinding::tensor(format!("blk.{i}.indexer.attn_k.weight")),
                )?;
                bind(
                    &mut map,
                    format!("{ap}.indexer.k_norm.weight"),
                    GgufTensorBinding::tensor(format!("blk.{i}.indexer.k_norm.weight")),
                )?;
                bind(
                    &mut map,
                    format!("{ap}.indexer.k_norm.bias"),
                    GgufTensorBinding::tensor(format!("blk.{i}.indexer.k_norm.bias")),
                )?;
                bind(
                    &mut map,
                    format!("{ap}.indexer.weights_proj.weight"),
                    GgufTensorBinding::tensor(format!("blk.{i}.indexer.proj.weight")),
                )?;
                bind(
                    &mut map,
                    format!("{ap}.indexer.k_pool.gate.weight"),
                    GgufTensorBinding::tensor(format!("blk.{i}.indexer_compressor_gate.weight")),
                )?;
                bind(
                    &mut map,
                    format!("{ap}.indexer.k_pool.ape"),
                    GgufTensorBinding::tensor(format!("blk.{i}.indexer_compressor_ape.weight")),
                )?;
            }
        }

        if cfg.is_moe_layer(i) {
            let mp = format!("{lp}.mlp");
            bind(
                &mut map,
                format!("{mp}.gate.weight"),
                GgufTensorBinding::tensor(format!("blk.{i}.ffn_gate_inp.weight")),
            )?;
            bind(
                &mut map,
                format!("{mp}.gate.e_score_correction_bias"),
                GgufTensorBinding::tensor(format!("blk.{i}.exp_probs_b.bias")),
            )?;
            bind(
                &mut map,
                format!("{mp}.shared_experts.gate_proj.weight"),
                GgufTensorBinding::tensor(format!("blk.{i}.ffn_gate_shexp.weight")),
            )?;
            bind(
                &mut map,
                format!("{mp}.shared_experts.up_proj.weight"),
                GgufTensorBinding::tensor(format!("blk.{i}.ffn_up_shexp.weight")),
            )?;
            bind(
                &mut map,
                format!("{mp}.shared_experts.down_proj.weight"),
                GgufTensorBinding::tensor(format!("blk.{i}.ffn_down_shexp.weight")),
            )?;
            bind(
                &mut map,
                format!("{mp}.experts.gate_exps.weight"),
                GgufTensorBinding::tensor(format!("blk.{i}.ffn_gate_exps.weight")),
            )?;
            bind(
                &mut map,
                format!("{mp}.experts.up_exps.weight"),
                GgufTensorBinding::tensor(format!("blk.{i}.ffn_up_exps.weight")),
            )?;
            bind(
                &mut map,
                format!("{mp}.experts.down_exps.weight"),
                GgufTensorBinding::tensor(format!("blk.{i}.ffn_down_exps.weight")),
            )?;
        } else {
            let mp = format!("{lp}.mlp");
            bind(
                &mut map,
                format!("{mp}.gate_proj.weight"),
                GgufTensorBinding::tensor(format!("blk.{i}.ffn_gate.weight")),
            )?;
            bind(
                &mut map,
                format!("{mp}.up_proj.weight"),
                GgufTensorBinding::tensor(format!("blk.{i}.ffn_up.weight")),
            )?;
            bind(
                &mut map,
                format!("{mp}.down_proj.weight"),
                GgufTensorBinding::tensor(format!("blk.{i}.ffn_down.weight")),
            )?;
        }
    }

    Ok(map)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct ShapeInventory {
        shapes: HashMap<String, Vec<usize>>,
    }

    impl ShapeInventory {
        fn new() -> Self {
            Self::default()
        }

        fn insert(&mut self, name: impl Into<String>, shape: Vec<usize>) {
            self.shapes.insert(name.into(), shape);
        }
    }

    impl TensorInventory for ShapeInventory {
        fn tensor_shape(&self, name: &str) -> Option<&[usize]> {
            self.shapes.get(name).map(Vec::as_slice)
        }
    }

    fn sample_metadata(arch: &str) -> HashMap<String, Value> {
        let mut md = HashMap::new();
        md.insert(
            "general.architecture".to_string(),
            Value::String(arch.to_string()),
        );
        md.insert(format!("{arch}.block_count"), Value::U32(46));
        md.insert(format!("{arch}.nextn_predict_layers"), Value::U32(1));
        md.insert(format!("{arch}.vocab_size"), Value::U32(154_880));
        md.insert(format!("{arch}.embedding_length"), Value::U32(4096));
        md.insert(format!("{arch}.feed_forward_length"), Value::U32(12_288));
        md.insert(format!("{arch}.context_length"), Value::U32(1_048_576));
        md.insert(format!("{arch}.attention.head_count"), Value::U32(64));
        md.insert(
            format!("{arch}.attention.layer_norm_rms_epsilon"),
            Value::F32(1e-5),
        );
        md.insert(
            format!("{arch}.attention.layer_norm_epsilon"),
            Value::F32(1e-6),
        );
        let mut kv_heads = Vec::with_capacity(46);
        for i in 0..46 {
            let v = if i % 4 == 3 || i == 44 || i == 45 {
                1
            } else {
                0
            };
            kv_heads.push(Value::U32(v));
        }
        md.insert(
            format!("{arch}.attention.head_count_kv"),
            Value::Array(kv_heads),
        );
        md.insert(format!("{arch}.attention.q_lora_rank"), Value::U32(1536));
        md.insert(format!("{arch}.attention.kv_lora_rank"), Value::U32(512));
        md.insert(format!("{arch}.rope.dimension_count"), Value::U32(0));
        md.insert(format!("{arch}.attention.key_length_mla"), Value::U32(256));
        md.insert(
            format!("{arch}.attention.value_length_mla"),
            Value::U32(256),
        );
        md.insert(
            format!("{arch}.attention.indexer.head_count"),
            Value::U32(32),
        );
        md.insert(
            format!("{arch}.attention.indexer.key_length"),
            Value::U32(128),
        );
        md.insert(format!("{arch}.attention.indexer.top_k"), Value::U32(2048));
        md.insert(format!("{arch}.attention.indexer.kpool"), Value::U32(4));
        md.insert(format!("{arch}.kda.head_dim"), Value::U32(128));
        md.insert(format!("{arch}.ssm.conv_kernel"), Value::U32(4));
        md.insert(format!("{arch}.kda.gate_lower_bound"), Value::F32(-5.0));
        md.insert(format!("{arch}.hyper_connection.count"), Value::U32(4));
        md.insert(
            format!("{arch}.hyper_connection.sinkhorn_iterations"),
            Value::U32(20),
        );
        md.insert(format!("{arch}.hyper_connection.epsilon"), Value::F32(1e-6));
        md.insert(format!("{arch}.expert_count"), Value::U32(288));
        md.insert(format!("{arch}.expert_used_count"), Value::U32(8));
        md.insert(format!("{arch}.expert_shared_count"), Value::U32(1));
        md.insert(
            format!("{arch}.expert_feed_forward_length"),
            Value::U32(2048),
        );
        md.insert(format!("{arch}.leading_dense_block_count"), Value::U32(3));
        md.insert(format!("{arch}.expert_weights_scale"), Value::F32(2.5));
        md.insert(format!("{arch}.expert_weights_norm"), Value::Bool(true));
        md.insert(
            format!("{arch}.swiglu_clamp_exp"),
            Value::Array(vec![Value::F32(10.0); 46]),
        );
        md.insert(
            format!("{arch}.swiglu_clamp_shexp"),
            Value::Array(vec![Value::F32(10.0); 46]),
        );
        md
    }

    #[test]
    fn metadata_synthesis_supports_both_arch_names() -> Result<()> {
        for arch in [GLM5_NEXT_GGUF_ARCH, GLM5_NEXT_ALT_GGUF_ARCH] {
            let md = sample_metadata(arch);
            let cfg = config_from_gguf_metadata(&md)?;
            assert_eq!(cfg.num_hidden_layers, 45);
            assert_eq!(cfg.nextn_predict_layers, 1);
            assert_eq!(cfg.layer_types.len(), 45);
            assert_eq!(cfg.qk_rope_head_dim, 0);
            assert_eq!(cfg.qk_nope_head_dim, 256);
            assert_eq!(cfg.n_routed_experts, 288);
            assert_eq!(cfg.num_experts_per_tok, 8);
            assert_eq!(cfg.swiglu_limit, 10.0);
        }
        Ok(())
    }

    #[test]
    fn tensor_bindings_cover_kda_mla_dense_and_moe_and_ignore_nextn() -> Result<()> {
        let mut md = sample_metadata(GLM5_NEXT_GGUF_ARCH);
        md.insert("glm5-next.block_count".to_string(), Value::U32(3));
        md.insert("glm5-next.nextn_predict_layers".to_string(), Value::U32(1));
        md.insert(
            "glm5-next.leading_dense_block_count".to_string(),
            Value::U32(1),
        );
        md.insert(
            "glm5-next.attention.head_count_kv".to_string(),
            Value::Array(vec![Value::U32(0), Value::U32(1), Value::U32(1)]),
        );
        let cfg = config_from_gguf_metadata(&md)?;
        assert_eq!(cfg.num_hidden_layers, 2);

        let mut inv = ShapeInventory::new();
        inv.insert("token_embd.weight", vec![154_880, 4096]);
        inv.insert("output_norm.weight", vec![4096]);
        inv.insert("output.weight", vec![154_880, 4096]);

        for i in 0..2 {
            inv.insert(format!("blk.{i}.attn_norm.weight"), vec![4096]);
            inv.insert(format!("blk.{i}.ffn_norm.weight"), vec![4096]);
            inv.insert(format!("blk.{i}.hc_attn_fn.weight"), vec![24, 16384]);
            inv.insert(format!("blk.{i}.hc_attn_base.weight"), vec![24]);
            inv.insert(format!("blk.{i}.hc_attn_scale.weight"), vec![3]);
            inv.insert(format!("blk.{i}.hc_ffn_fn.weight"), vec![24, 16384]);
            inv.insert(format!("blk.{i}.hc_ffn_base.weight"), vec![24]);
            inv.insert(format!("blk.{i}.hc_ffn_scale.weight"), vec![3]);
        }

        inv.insert("blk.0.attn_q.weight", vec![8192, 4096]);
        inv.insert("blk.0.attn_k.weight", vec![8192, 4096]);
        inv.insert("blk.0.attn_v.weight", vec![8192, 4096]);
        inv.insert("blk.0.attn_output.weight", vec![4096, 8192]);
        inv.insert("blk.0.ssm_conv1d_q.weight", vec![8192, 1, 4]);
        inv.insert("blk.0.ssm_conv1d_k.weight", vec![8192, 1, 4]);
        inv.insert("blk.0.ssm_conv1d_v.weight", vec![8192, 1, 4]);
        inv.insert("blk.0.ssm_f_a.weight", vec![128, 4096]);
        inv.insert("blk.0.ssm_f_b.weight", vec![8192, 128]);
        inv.insert("blk.0.ssm_dt.bias", vec![8192]);
        inv.insert("blk.0.ssm_a", vec![64]);
        inv.insert("blk.0.ssm_beta.weight", vec![64, 4096]);
        inv.insert("blk.0.ssm_g_a.weight", vec![128, 4096]);
        inv.insert("blk.0.ssm_g_b.weight", vec![8192, 128]);
        inv.insert("blk.0.ssm_norm.weight", vec![128]);
        inv.insert("blk.0.ffn_gate.weight", vec![12_288, 4096]);
        inv.insert("blk.0.ffn_up.weight", vec![12_288, 4096]);
        inv.insert("blk.0.ffn_down.weight", vec![4096, 12_288]);

        inv.insert("blk.1.attn_q_a.weight", vec![1536, 4096]);
        inv.insert("blk.1.attn_q_a_norm.weight", vec![1536]);
        inv.insert("blk.1.attn_q_b.weight", vec![16384, 1536]);
        inv.insert("blk.1.attn_kv_a_mqa.weight", vec![512, 4096]);
        inv.insert("blk.1.attn_kv_a_norm.weight", vec![512]);
        inv.insert("blk.1.attn_k_b.weight", vec![64, 512, 256]);
        inv.insert("blk.1.attn_v_b.weight", vec![64, 256, 512]);
        inv.insert("blk.1.attn_output.weight", vec![4096, 16384]);
        inv.insert("blk.1.indexer.attn_q_b.weight", vec![4096, 1536]);
        inv.insert("blk.1.indexer.attn_k.weight", vec![128, 4096]);
        inv.insert("blk.1.indexer.k_norm.weight", vec![128]);
        inv.insert("blk.1.indexer.k_norm.bias", vec![128]);
        inv.insert("blk.1.indexer.proj.weight", vec![32, 4096]);
        inv.insert("blk.1.indexer_compressor_gate.weight", vec![128, 4096]);
        inv.insert("blk.1.indexer_compressor_ape.weight", vec![4, 128]);
        inv.insert("blk.1.ffn_gate_inp.weight", vec![288, 4096]);
        inv.insert("blk.1.exp_probs_b.bias", vec![288]);
        inv.insert("blk.1.ffn_gate_shexp.weight", vec![2048, 4096]);
        inv.insert("blk.1.ffn_up_shexp.weight", vec![2048, 4096]);
        inv.insert("blk.1.ffn_down_shexp.weight", vec![4096, 2048]);
        inv.insert("blk.1.ffn_gate_exps.weight", vec![288, 2048, 4096]);
        inv.insert("blk.1.ffn_up_exps.weight", vec![288, 2048, 4096]);
        inv.insert("blk.1.ffn_down_exps.weight", vec![288, 4096, 2048]);

        let bindings = build_glm5_next_gguf_bindings(&inv, &cfg)?;
        assert!(bindings.get("model.layers.0.linear_attn.ssm_a").is_some());
        assert!(bindings
            .get("model.layers.1.self_attn.indexer.k_pool.ape")
            .is_some());
        assert!(bindings
            .get("model.layers.1.mlp.experts.down_exps.weight")
            .is_some());
        assert!(bindings
            .get("model.layers.2.input_layernorm.weight")
            .is_none());
        Ok(())
    }
}
