use std::{ops::Range, str::FromStr};

use anyhow::{bail, ensure, Context, Result};
use mistralrs_quant::GgufExpertResidency;
use serde::{Deserialize, Serialize};

pub const SUPERBLOCK: usize = 256;
const EXPERT_ROW_TILE: usize = 32;
const BALANCED_TP_ENV: &str = "MISTRALRS_V100_DSV41_BALANCED_TP";
pub const DSV41_HIERARCHICAL_TP8_ENV: &str = "DSV41_HIERARCHICAL_TP8";
pub const HTP8_DCP_ENV: &str = "DSV41_HTP8_DCP";
const HTP8_DEFAULT_DCP_SIZE: usize = 1;
const HTP8_DCP_ISLAND_ARG: &str = "2";
pub const HTP8_WORLD: usize = 8;
pub const HTP8_ISLANDS: usize = 2;
pub const HTP8_ISLAND_WORLD: usize = 4;
pub const DCP_CAND_BLOCK: usize = 8;

pub(crate) fn parse_htp8_dcp_size(raw: Option<&str>) -> usize {
    if raw.map(str::trim) == Some(HTP8_DCP_ISLAND_ARG) {
        HTP8_ISLANDS
    } else {
        HTP8_DEFAULT_DCP_SIZE
    }
}

pub fn hierarchical_tp8_dcp_size() -> usize {
    let raw = std::env::var(HTP8_DCP_ENV).ok();
    parse_htp8_dcp_size(raw.as_deref())
}

pub fn hierarchical_tp8_requested() -> bool {
    std::env::var(DSV41_HIERARCHICAL_TP8_ENV)
        .ok()
        .is_some_and(|v| {
            let t = v.trim();
            t == "1"
                || t.eq_ignore_ascii_case("true")
                || t.eq_ignore_ascii_case("yes")
                || t.eq_ignore_ascii_case("on")
        })
}

/// Number of compressed KV / index_k entries owned by `dcp_rank` of `dcp_size` when partitioned
/// by `block_size`-entry candidate-block parity (`(entry / block_size) % dcp_size == dcp_rank`).
pub const fn dcp_local_entries(
    total_entries: usize,
    dcp_size: usize,
    dcp_rank: usize,
    block_size: usize,
) -> usize {
    if dcp_size <= 1 || block_size == 0 {
        return total_entries;
    }
    let full_blocks = total_entries / block_size;
    let rem = total_entries % block_size;
    let owned_full = if full_blocks > dcp_rank {
        (full_blocks - dcp_rank).div_ceil(dcp_size)
    } else {
        0
    };
    let tail = if full_blocks % dcp_size == dcp_rank {
        rem
    } else {
        0
    };
    owned_full * block_size + tail
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ExpertTpPolicy {
    #[default]
    BlockAligned,
    BalancedRows,
}

impl ExpertTpPolicy {
    pub fn from_env() -> Self {
        if std::env::var_os(BALANCED_TP_ENV).is_some_and(|value| value == "1") {
            Self::BalancedRows
        } else {
            Self::BlockAligned
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ScoreFunc {
    Softmax,
    Sigmoid,
    SqrtSoftplus,
}

impl FromStr for ScoreFunc {
    type Err = anyhow::Error;

    fn from_str(value: &str) -> Result<Self> {
        match value {
            "softmax" => Ok(Self::Softmax),
            "sigmoid" => Ok(Self::Sigmoid),
            "sqrtsoftplus" => Ok(Self::SqrtSoftplus),
            other => bail!("unsupported DeepSeek-V4.1 expert scoring function `{other}`"),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngramConfig {
    pub layer_ids: Vec<usize>,
    pub num_embeddings: Vec<usize>,
    pub max_ngram_size: usize,
    pub vocab_size: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub pad_id: u32,
    pub compressed_vocab_size: usize,
    pub file: String,
}

impl EngramConfig {
    pub fn hash_cols(&self) -> usize {
        (self.max_ngram_size - 1) * self.n_heads
    }

    pub fn slot(&self, layer: usize) -> Option<usize> {
        self.layer_ids.iter().position(|&id| id == layer)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Deepseek41Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub head_dim: usize,
    pub rope_head_dim: usize,
    pub q_lora_rank: usize,
    pub o_lora_rank: usize,
    pub o_groups: usize,
    pub window_size: usize,
    pub rms_norm_eps: f64,
    pub n_routed_experts: usize,
    pub n_activated_experts: usize,
    pub moe_intermediate_size: usize,
    pub route_scale: f32,
    pub norm_topk_prob: bool,
    pub score_func: ScoreFunc,
    pub swiglu_limit_exp: Vec<f32>,
    pub swiglu_limit_shexp: Vec<f32>,
    pub compress_ratios: Vec<usize>,
    pub kv_source_layers: Vec<usize>,
    pub index_source_layers: Vec<usize>,
    pub rope_theta: f64,
    pub compress_rope_theta: f64,
    pub original_seq_len: usize,
    pub rope_factor: f64,
    pub beta_fast: f64,
    pub beta_slow: f64,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    pub candidate_source_layer: Option<usize>,
    pub candidate_topk_blocks: usize,
    pub candidate_block_size: usize,
    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f32,
    pub engram: Option<EngramConfig>,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    pub max_position_embeddings: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttnMode {
    /// Window attention only (compress ratio 0).
    Swa,
    /// Owns the compressor, the indexer keys and the indexer queries.
    Full,
    /// Owns only indexer queries and picks top-k again inside the candidate pool.
    Reindex,
    /// Reads the cache and the top-k of the nearest source layers.
    Reuse,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerPlan {
    pub index: usize,
    pub compress_ratio: usize,
    pub mode: AttnMode,
    /// Layer whose compressed KV this layer attends to (itself for `Full`).
    pub kv_source: Option<usize>,
    /// Layer whose indexer keys this layer scores against.
    pub index_k_source: Option<usize>,
    /// Layer whose top-k this layer reads (itself for `Full` and `Reindex`).
    pub topk_source: Option<usize>,
    pub is_candidate_source: bool,
    pub uses_candidates: bool,
    pub engram_slot: Option<usize>,
}

impl LayerPlan {
    pub fn owns_compressor(&self) -> bool {
        self.mode == AttnMode::Full
    }

    pub fn has_indexer(&self) -> bool {
        matches!(self.mode, AttnMode::Full | AttnMode::Reindex)
    }

    pub fn is_decoder_source(&self) -> bool {
        self.mode == AttnMode::Full && self.compress_ratio == 1
    }
}

impl Deepseek41Config {
    pub fn from_json(json: &str) -> Result<Self> {
        let config: Self =
            serde_json::from_str(json).context("DeepSeek-V4.1 config is not valid")?;
        config.validate()?;
        Ok(config)
    }

    /// Parses an upstream Hugging Face `deepseek_v41` `config.json` (root or nested `text_config`).
    pub fn from_hf_json(json: &str) -> Result<Self> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum SwigluSpec {
            Scalar(f32),
            Array(Vec<f32>),
        }

        #[derive(Deserialize)]
        struct HfRopeScaling {
            factor: Option<f64>,
            original_max_position_embeddings: Option<usize>,
            beta_fast: Option<f64>,
            beta_slow: Option<f64>,
        }

        #[derive(Deserialize)]
        struct HfRawConfig {
            vocab_size: usize,
            hidden_size: usize,
            num_hidden_layers: usize,
            num_attention_heads: usize,
            #[serde(alias = "v_head_dim")]
            head_dim: usize,
            #[serde(alias = "qk_rope_head_dim")]
            rope_head_dim: usize,
            q_lora_rank: usize,
            o_lora_rank: usize,
            #[serde(default = "default_o_groups")]
            o_groups: usize,
            #[serde(alias = "sliding_window")]
            window_size: usize,
            #[serde(default = "default_rms_eps")]
            rms_norm_eps: f64,
            n_routed_experts: usize,
            #[serde(alias = "num_experts_per_tok")]
            n_activated_experts: usize,
            moe_intermediate_size: usize,
            #[serde(alias = "routed_scaling_factor")]
            route_scale: f32,
            #[serde(default = "default_true")]
            norm_topk_prob: bool,
            #[serde(alias = "scoring_func")]
            score_func: ScoreFunc,
            #[serde(default)]
            swiglu_limit_exp: Option<SwigluSpec>,
            #[serde(default)]
            swiglu_limit_shexp: Option<SwigluSpec>,
            #[serde(default)]
            swiglu_limit: Option<SwigluSpec>,
            compress_ratios: Vec<usize>,
            #[serde(alias = "kv_source_layer_ids")]
            kv_source_layers: Vec<usize>,
            #[serde(alias = "index_source_layer_ids")]
            index_source_layers: Vec<usize>,
            #[serde(default = "default_rope_theta")]
            rope_theta: f64,
            #[serde(default = "default_compress_rope_theta")]
            compress_rope_theta: f64,
            #[serde(default)]
            original_seq_len: Option<usize>,
            #[serde(default)]
            rope_factor: Option<f64>,
            #[serde(default)]
            beta_fast: Option<f64>,
            #[serde(default)]
            beta_slow: Option<f64>,
            #[serde(default)]
            rope_scaling: Option<HfRopeScaling>,
            index_n_heads: usize,
            index_head_dim: usize,
            index_topk: usize,
            #[serde(default, alias = "candidate_source_layer_id")]
            candidate_source_layer: Option<usize>,
            #[serde(default = "default_cand_topk_blocks")]
            candidate_topk_blocks: usize,
            #[serde(default = "default_cand_block_size")]
            candidate_block_size: usize,
            #[serde(default = "default_hc_mult")]
            hc_mult: usize,
            #[serde(default = "default_hc_iters")]
            hc_sinkhorn_iters: usize,
            #[serde(default = "default_hc_eps")]
            hc_eps: f32,
            #[serde(default)]
            engram: Option<EngramConfig>,
            #[serde(default)]
            engram_layer_ids: Option<Vec<usize>>,
            #[serde(default)]
            engram_num_embeddings: Option<Vec<usize>>,
            #[serde(default)]
            engram_max_ngram_size: Option<usize>,
            #[serde(default)]
            engram_vocab_size: Option<usize>,
            #[serde(default)]
            engram_n_heads: Option<usize>,
            #[serde(default)]
            engram_head_dim: Option<usize>,
            #[serde(default)]
            engram_compressed_vocab_size: Option<usize>,
            #[serde(default)]
            pad_token_id: Option<u32>,
            #[serde(default)]
            bos_token_id: Option<u32>,
            #[serde(default)]
            eos_token_id: Option<serde_json::Value>,
            max_position_embeddings: usize,
        }

        fn default_o_groups() -> usize {
            8
        }
        fn default_rms_eps() -> f64 {
            1e-20
        }
        fn default_true() -> bool {
            true
        }
        fn default_rope_theta() -> f64 {
            10_000.0
        }
        fn default_compress_rope_theta() -> f64 {
            160_000.0
        }
        fn default_cand_topk_blocks() -> usize {
            2048
        }
        fn default_cand_block_size() -> usize {
            8
        }
        fn default_hc_mult() -> usize {
            4
        }
        fn default_hc_iters() -> usize {
            20
        }
        fn default_hc_eps() -> f32 {
            1e-6
        }

        fn expand_swiglu(spec: Option<SwigluSpec>, fallback: f32, layers: usize) -> Vec<f32> {
            match spec {
                Some(SwigluSpec::Array(v)) => v,
                Some(SwigluSpec::Scalar(v)) => vec![v; layers],
                None => vec![fallback; layers],
            }
        }

        let root: serde_json::Value =
            serde_json::from_str(json).context("DeepSeek-V4.1 HF config is not valid JSON")?;
        let text_val = root.get("text_config").unwrap_or(&root);
        let raw: HfRawConfig =
            serde_json::from_value(text_val.clone()).context("invalid HF DeepSeek-V4.1 fields")?;

        let default_limit = match raw.swiglu_limit {
            Some(SwigluSpec::Scalar(v)) => v,
            Some(SwigluSpec::Array(ref v)) => v.first().copied().unwrap_or(10.0),
            None => 10.0,
        };
        let swiglu_limit_exp =
            expand_swiglu(raw.swiglu_limit_exp, default_limit, raw.num_hidden_layers);
        let swiglu_limit_shexp =
            expand_swiglu(raw.swiglu_limit_shexp, default_limit, raw.num_hidden_layers);

        let engram = if let Some(engram) = raw.engram {
            Some(engram)
        } else if let Some(layer_ids) = raw.engram_layer_ids.filter(|ids| !ids.is_empty()) {
            let num_embeddings = raw
                .engram_num_embeddings
                .unwrap_or_else(|| vec![0; layer_ids.len()]);
            Some(EngramConfig {
                layer_ids,
                num_embeddings,
                max_ngram_size: raw.engram_max_ngram_size.unwrap_or(4),
                vocab_size: raw.engram_vocab_size.unwrap_or(16_000_000),
                n_heads: raw.engram_n_heads.unwrap_or(8),
                head_dim: raw.engram_head_dim.unwrap_or(256),
                pad_id: raw.pad_token_id.unwrap_or(2),
                compressed_vocab_size: raw.engram_compressed_vocab_size.unwrap_or(99_092),
                file: String::new(),
            })
        } else {
            None
        };

        let eos_token_id = match raw.eos_token_id {
            Some(serde_json::Value::Number(n)) => n.as_u64().map(|v| v as u32),
            Some(serde_json::Value::Array(arr)) => {
                arr.first().and_then(|v| v.as_u64()).map(|v| v as u32)
            }
            _ => None,
        };
        let rope_scaling = raw.rope_scaling.as_ref();
        let config = Self {
            vocab_size: raw.vocab_size,
            hidden_size: raw.hidden_size,
            num_hidden_layers: raw.num_hidden_layers,
            num_attention_heads: raw.num_attention_heads,
            head_dim: raw.head_dim,
            rope_head_dim: raw.rope_head_dim,
            q_lora_rank: raw.q_lora_rank,
            o_lora_rank: raw.o_lora_rank,
            o_groups: raw.o_groups,
            window_size: raw.window_size,
            rms_norm_eps: raw.rms_norm_eps,
            n_routed_experts: raw.n_routed_experts,
            n_activated_experts: raw.n_activated_experts,
            moe_intermediate_size: raw.moe_intermediate_size,
            route_scale: raw.route_scale,
            norm_topk_prob: raw.norm_topk_prob,
            score_func: raw.score_func,
            swiglu_limit_exp,
            swiglu_limit_shexp,
            compress_ratios: raw.compress_ratios,
            kv_source_layers: raw.kv_source_layers,
            index_source_layers: raw.index_source_layers,
            rope_theta: raw.rope_theta,
            compress_rope_theta: raw.compress_rope_theta,
            original_seq_len: raw
                .original_seq_len
                .or_else(|| rope_scaling.and_then(|s| s.original_max_position_embeddings))
                .unwrap_or(65_536),
            rope_factor: raw
                .rope_factor
                .or_else(|| rope_scaling.and_then(|s| s.factor))
                .unwrap_or(16.0),
            beta_fast: raw
                .beta_fast
                .or_else(|| rope_scaling.and_then(|s| s.beta_fast))
                .unwrap_or(32.0),
            beta_slow: raw
                .beta_slow
                .or_else(|| rope_scaling.and_then(|s| s.beta_slow))
                .unwrap_or(1.0),
            index_n_heads: raw.index_n_heads,
            index_head_dim: raw.index_head_dim,
            index_topk: raw.index_topk,
            candidate_source_layer: raw.candidate_source_layer,
            candidate_topk_blocks: raw.candidate_topk_blocks,
            candidate_block_size: raw.candidate_block_size,
            hc_mult: raw.hc_mult,
            hc_sinkhorn_iters: raw.hc_sinkhorn_iters,
            hc_eps: raw.hc_eps,
            engram,
            bos_token_id: raw.bos_token_id,
            eos_token_id,
            max_position_embeddings: raw.max_position_embeddings,
        };
        config.validate()?;
        Ok(config)
    }

    pub fn n_local_groups_dim(&self) -> usize {
        self.head_dim * self.num_attention_heads / self.o_groups
    }

    pub fn first_decoder_layer(&self) -> Option<usize> {
        self.compress_ratios[..self.num_hidden_layers]
            .iter()
            .position(|&ratio| ratio == 1)
    }

    pub fn swiglu_limit(&self, layer: usize, shared: bool) -> f32 {
        let limits = if shared {
            &self.swiglu_limit_shexp
        } else {
            &self.swiglu_limit_exp
        };
        limits[layer]
    }

    pub fn layer_plans(&self) -> Result<Vec<LayerPlan>> {
        let layers = self.num_hidden_layers;
        let ratios = &self.compress_ratios[..layers];
        let first_decoder = self.first_decoder_layer();
        let mut plans = Vec::with_capacity(layers);
        for layer in 0..layers {
            let ratio = ratios[layer];
            let is_kv_source = self.kv_source_layers.contains(&layer);
            let is_index_source = self.index_source_layers.contains(&layer);
            if ratio == 0 {
                ensure!(
                    !is_kv_source && !is_index_source,
                    "layer {layer} has no compression but is listed as a KV or index source"
                );
            }
            let mode = if ratio == 0 {
                AttnMode::Swa
            } else if is_kv_source {
                ensure!(
                    is_index_source,
                    "KV source layer {layer} must also be an index source"
                );
                AttnMode::Full
            } else if is_index_source {
                AttnMode::Reindex
            } else {
                AttnMode::Reuse
            };
            if let Some(first) = first_decoder {
                ensure!(
                    layer < first || ratio == 1,
                    "decoder layer {layer} must have compress ratio 1"
                );
                ensure!(
                    layer <= first || !is_kv_source,
                    "decoder layer {layer} must read the KV of layer {first}, not own a compressor"
                );
            }
            let latest = |sources: &[usize]| sources.iter().copied().filter(|&s| s <= layer).max();
            let kv_source = (ratio > 0)
                .then(|| latest(&self.kv_source_layers))
                .flatten();
            let topk_source = (ratio > 0)
                .then(|| latest(&self.index_source_layers))
                .flatten();
            if ratio > 0 {
                let source = kv_source.with_context(|| {
                    format!("layer {layer} has compression but no earlier KV source")
                })?;
                ensure!(
                    ratios[source] == ratio,
                    "layer {layer} (ratio {ratio}) reads the KV of layer {source} (ratio {})",
                    ratios[source]
                );
                ensure!(
                    topk_source.is_some(),
                    "layer {layer} has compression but no earlier index source"
                );
            }
            let candidate_source = self.candidate_source_layer;
            plans.push(LayerPlan {
                index: layer,
                compress_ratio: ratio,
                mode,
                kv_source,
                index_k_source: (mode == AttnMode::Reindex || mode == AttnMode::Full)
                    .then_some(kv_source)
                    .flatten(),
                topk_source,
                is_candidate_source: candidate_source == Some(layer),
                uses_candidates: mode == AttnMode::Reindex
                    && candidate_source.is_some_and(|source| source < layer),
                engram_slot: self.engram.as_ref().and_then(|engram| engram.slot(layer)),
            });
        }
        if let Some(source) = self.candidate_source_layer {
            ensure!(
                plans.get(source).is_some_and(|plan| plan.has_indexer()),
                "candidate source layer {source} must own an indexer"
            );
        }
        Ok(plans)
    }

    pub fn validate(&self) -> Result<()> {
        let layers = self.num_hidden_layers;
        ensure!(
            self.compress_ratios.len() >= layers,
            "{} compress ratios for {layers} layers",
            self.compress_ratios.len()
        );
        ensure!(
            self.swiglu_limit_exp.len() >= layers && self.swiglu_limit_shexp.len() >= layers,
            "SwiGLU clamp arrays are shorter than the layer count"
        );
        ensure!(
            self.rope_head_dim.is_multiple_of(2) && self.rope_head_dim <= self.head_dim,
            "invalid rotary width {}",
            self.rope_head_dim
        );
        ensure!(
            self.num_attention_heads.is_multiple_of(self.o_groups),
            "{} heads do not split into {} output groups",
            self.num_attention_heads,
            self.o_groups
        );
        ensure!(
            self.moe_intermediate_size.is_multiple_of(SUPERBLOCK),
            "expert width {} is not a multiple of {SUPERBLOCK}",
            self.moe_intermediate_size
        );
        if let Some(engram) = &self.engram {
            ensure!(
                engram.layer_ids.len() == engram.num_embeddings.len(),
                "Engram layer and table-size lists differ in length"
            );
            ensure!(
                engram.layer_ids.iter().all(|&layer| layer < layers),
                "Engram layer outside the model"
            );
        }
        self.layer_plans().map(|_| ())
    }
}

/// Contiguous per-rank ranges over `units`, `units % world` ranks getting one extra unit.
/// The heavy ranks start at `layer % world`, so the extra work rotates between layers.
pub fn split_units(units: usize, world: usize, layer: usize) -> Vec<Range<usize>> {
    let base = units / world;
    let extra = units % world;
    let heavy_start = layer % world;
    let mut start = 0;
    (0..world)
        .map(|rank| {
            let heavy = (rank + world - heavy_start) % world < extra;
            let len = base + usize::from(heavy);
            let range = start..start + len;
            start += len;
            range
        })
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TpPlan {
    pub rank: usize,
    pub world: usize,
    pub expert_policy: ExpertTpPolicy,
    pub hierarchical_tp8: bool,
    pub island: usize,
    pub island_rank: usize,
    pub island_world: usize,
    pub ep_size: usize,
    pub ep_rank: usize,
    pub dcp_size: usize,
    pub dcp_rank: usize,
}

impl TpPlan {
    pub fn new(config: &Deepseek41Config, rank: usize, world: usize) -> Result<Self> {
        Self::with_expert_policy(config, rank, world, ExpertTpPolicy::BlockAligned)
    }

    pub fn with_expert_policy(
        config: &Deepseek41Config,
        rank: usize,
        world: usize,
        expert_policy: ExpertTpPolicy,
    ) -> Result<Self> {
        ensure!(world > 0 && rank < world, "rank {rank} of world {world}");
        let wo_b_k = config.num_attention_heads * config.head_dim;
        for (name, value) in [
            ("attention heads", config.num_attention_heads),
            ("output groups", config.o_groups),
            ("vocabulary rows", config.vocab_size),
        ] {
            ensure!(
                value.is_multiple_of(world),
                "{name} ({value}) do not split over {world} ranks"
            );
        }
        ensure!(
            world == 1 || (wo_b_k / world).is_multiple_of(SUPERBLOCK),
            "the output projection cut {} is not a multiple of {SUPERBLOCK}",
            wo_b_k / world
        );
        if let Some(engram) = &config.engram {
            let rows = (config.hc_mult + 1) * config.hidden_size;
            ensure!(
                rows.is_multiple_of(world),
                "Engram projection rows ({rows}) do not split over {world} ranks, hash cols {}",
                engram.hash_cols()
            );
        }
        if expert_policy == ExpertTpPolicy::BalancedRows {
            ensure!(
                config.moe_intermediate_size.is_multiple_of(world)
                    && (config.moe_intermediate_size / world).is_multiple_of(EXPERT_ROW_TILE)
                    && config.hidden_size.is_multiple_of(world)
                    && (config.hidden_size / world).is_multiple_of(EXPERT_ROW_TILE)
                    && config.moe_intermediate_size.is_multiple_of(SUPERBLOCK),
                "balanced expert rows need tile-aligned equal gate/down rows and an uncut quantized down K"
            );
        }
        Ok(Self {
            rank,
            world,
            expert_policy,
            hierarchical_tp8: false,
            island: 0,
            island_rank: rank,
            island_world: world,
            ep_size: 1,
            ep_rank: 0,
            dcp_size: 1,
            dcp_rank: 0,
        })
    }

    /// Dual-Island Hierarchical TP=8: Hybrid EP=2 x Island-TP=4 experts + Cross-Island DCP=2 attention
    /// preserving exact 16 heads/GPU (`64 / 4`) and 0-byte expert dispatch with mirrored TP=4 embed/head/engram.
    pub fn hierarchical_tp8(config: &Deepseek41Config, rank: usize, world: usize) -> Result<Self> {
        ensure!(
            world == HTP8_WORLD && rank < HTP8_WORLD,
            "Hierarchical-TP8 requires world={HTP8_WORLD}, got rank {rank} of {world}"
        );
        let wo_b_k = config.num_attention_heads * config.head_dim;
        for (name, value) in [
            ("attention heads", config.num_attention_heads),
            ("output groups", config.o_groups),
            ("vocabulary rows", config.vocab_size),
        ] {
            ensure!(
                value.is_multiple_of(HTP8_ISLAND_WORLD),
                "{name} ({value}) do not split over {HTP8_ISLAND_WORLD} intra-island ranks"
            );
        }
        ensure!(
            (wo_b_k / HTP8_ISLAND_WORLD).is_multiple_of(SUPERBLOCK),
            "intra-island output projection cut {} is not a multiple of {SUPERBLOCK}",
            wo_b_k / HTP8_ISLAND_WORLD
        );
        ensure!(
            config.n_routed_experts.is_multiple_of(HTP8_ISLANDS),
            "routed experts ({}) must split evenly across {HTP8_ISLANDS} islands",
            config.n_routed_experts
        );
        ensure!(
            config
                .moe_intermediate_size
                .is_multiple_of(HTP8_ISLAND_WORLD)
                && (config.moe_intermediate_size / HTP8_ISLAND_WORLD)
                    .is_multiple_of(EXPERT_ROW_TILE),
            "routed expert width {} must divide by {HTP8_ISLAND_WORLD} * {EXPERT_ROW_TILE}",
            config.moe_intermediate_size
        );
        ensure!(
            config.moe_intermediate_size.is_multiple_of(HTP8_WORLD)
                && (config.moe_intermediate_size / HTP8_WORLD).is_multiple_of(EXPERT_ROW_TILE),
            "shared expert width {} must divide by {HTP8_WORLD} * {EXPERT_ROW_TILE}",
            config.moe_intermediate_size
        );
        if let Some(engram) = &config.engram {
            let rows = (config.hc_mult + 1) * config.hidden_size;
            ensure!(
                rows.is_multiple_of(HTP8_ISLAND_WORLD),
                "Engram projection rows ({rows}) do not split over {HTP8_ISLAND_WORLD} island ranks, hash cols {}",
                engram.hash_cols()
            );
        }
        let island = rank / HTP8_ISLAND_WORLD;
        let island_rank = rank % HTP8_ISLAND_WORLD;
        let dcp_size = hierarchical_tp8_dcp_size();
        Ok(Self {
            rank,
            world,
            expert_policy: ExpertTpPolicy::BlockAligned,
            hierarchical_tp8: true,
            island,
            island_rank,
            island_world: HTP8_ISLAND_WORLD,
            ep_size: HTP8_ISLANDS,
            ep_rank: island,
            dcp_size,
            dcp_rank: if dcp_size > 1 { island } else { 0 },
        })
    }

    pub fn is_hierarchical_tp8(&self) -> bool {
        self.hierarchical_tp8
    }

    pub fn local_heads(&self, config: &Deepseek41Config) -> Range<usize> {
        let local = config.num_attention_heads / self.island_world;
        self.island_rank * local..(self.island_rank + 1) * local
    }

    pub fn local_groups(&self, config: &Deepseek41Config) -> Range<usize> {
        let local = config.o_groups / self.island_world;
        self.island_rank * local..(self.island_rank + 1) * local
    }

    pub fn vocab_rows(&self, config: &Deepseek41Config) -> Range<usize> {
        let local = config.vocab_size / self.island_world;
        self.island_rank * local..(self.island_rank + 1) * local
    }

    pub fn engram_rows(&self, config: &Deepseek41Config) -> Range<usize> {
        let local = (config.hc_mult + 1) * config.hidden_size / self.island_world;
        self.island_rank * local..(self.island_rank + 1) * local
    }

    /// Global routed expert index range owned by this rank (`0..192` or `192..384` under HTP8).
    pub fn routed_expert_range(&self, config: &Deepseek41Config) -> Range<usize> {
        let per = config.n_routed_experts / self.ep_size;
        self.ep_rank * per..(self.ep_rank + 1) * per
    }

    /// Routed expert gate/up row range (and down K range for block-aligned TP).
    /// Under HTP8 uses intra-island TP=4 (`inter_local = 576`, 0B padding).
    pub fn routed_expert_width(&self, config: &Deepseek41Config, layer: usize) -> Range<usize> {
        if self.hierarchical_tp8 {
            let local = config.moe_intermediate_size / self.island_world;
            return self.island_rank * local..(self.island_rank + 1) * local;
        }
        self.expert_width(config, layer)
    }

    /// Shared expert gate/up row range (under HTP8 uses global TP=8 `inter_local = 288`).
    pub fn shared_expert_width(&self, config: &Deepseek41Config, layer: usize) -> Range<usize> {
        if self.hierarchical_tp8 {
            let local = config.moe_intermediate_size / self.world;
            return self.rank * local..(self.rank + 1) * local;
        }
        self.expert_width(config, layer)
    }

    /// This rank's gate/up rows; block-aligned TP also uses this range for down's K.
    pub fn expert_width(&self, config: &Deepseek41Config, layer: usize) -> Range<usize> {
        if self.expert_policy == ExpertTpPolicy::BalancedRows {
            let local = config.moe_intermediate_size / self.world;
            return self.rank * local..(self.rank + 1) * local;
        }
        let units = config.moe_intermediate_size / SUPERBLOCK;
        let range = split_units(units, self.world, layer)[self.rank].clone();
        range.start * SUPERBLOCK..range.end * SUPERBLOCK
    }

    pub fn expert_output(&self, config: &Deepseek41Config) -> Range<usize> {
        let local = config.hidden_size / self.world;
        self.rank * local..(self.rank + 1) * local
    }
}

/// Which layers keep their routed experts in page-locked host memory, read by the GPU over PCIe, instead of in device memory.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum HostExperts {
    /// Every layer's experts are device planes that keep their host copy, as before.
    #[default]
    None,
    /// Layers from this one on read their experts from the host; the earlier layers' experts sit on the device alone.
    FromLayer(usize),
}

impl HostExperts {
    pub fn residency(self, layer: usize) -> GgufExpertResidency {
        match self {
            Self::None => GgufExpertResidency::Device,
            Self::FromLayer(first) if layer >= first => GgufExpertResidency::HostPinned,
            Self::FromLayer(_) => GgufExpertResidency::DeviceOnly,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SegmentSpec {
    pub layer_start: usize,
    pub layer_end: usize,
    pub has_embed: bool,
    pub has_head: bool,
}

impl SegmentSpec {
    pub fn whole(layers: usize) -> Self {
        Self {
            layer_start: 0,
            layer_end: layers,
            has_embed: true,
            has_head: true,
        }
    }

    pub fn validate(&self, config: &Deepseek41Config) -> Result<()> {
        ensure!(
            self.layer_start < self.layer_end && self.layer_end <= config.num_hidden_layers,
            "segment {}..{} outside the {} layers",
            self.layer_start,
            self.layer_end,
            config.num_hidden_layers
        );
        ensure!(
            !self.has_embed || self.layer_start == 0,
            "only the first segment embeds tokens"
        );
        Ok(())
    }

    pub fn layers(&self) -> Range<usize> {
        self.layer_start..self.layer_end
    }

    pub fn contains(&self, layer: usize) -> bool {
        self.layers().contains(&layer)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn balanced_expert_rows_cover_both_axes_without_quantized_k_cuts() {
        let config = flash_config();
        for layer in 0..config.num_hidden_layers {
            for rank in 0..4 {
                let tp = TpPlan::with_expert_policy(&config, rank, 4, ExpertTpPolicy::BalancedRows)
                    .unwrap();
                assert_eq!(
                    tp.expert_width(&config, layer),
                    rank * 576..(rank + 1) * 576
                );
                assert_eq!(tp.expert_output(&config), rank * 1280..(rank + 1) * 1280);
            }
        }
        assert_eq!(
            TpPlan::new(&config, 0, 4).unwrap().expert_policy,
            ExpertTpPolicy::BlockAligned
        );
    }

    #[test]
    fn balanced_expert_rows_reject_unequal_or_partial_tiles() {
        let mut config = flash_config();
        config.moe_intermediate_size += 1;
        assert!(TpPlan::with_expert_policy(&config, 0, 4, ExpertTpPolicy::BalancedRows).is_err());
        config = flash_config();
        config.hidden_size += 1;
        assert!(TpPlan::with_expert_policy(&config, 0, 4, ExpertTpPolicy::BalancedRows).is_err());
    }

    #[test]
    fn host_experts_split_the_layers_at_the_first_host_layer() {
        assert!((0..40).all(|l| HostExperts::None.residency(l) == GgufExpertResidency::Device));
        let split = HostExperts::FromLayer(20);
        assert!((0..20).all(|l| split.residency(l) == GgufExpertResidency::DeviceOnly));
        assert!((20..40).all(|l| split.residency(l) == GgufExpertResidency::HostPinned));
        assert_eq!(
            HostExperts::FromLayer(0).residency(0),
            GgufExpertResidency::HostPinned
        );
        assert_eq!(HostExperts::default(), HostExperts::None);
    }

    pub(crate) fn flash_config() -> Deepseek41Config {
        let mut ratios = vec![0, 0];
        ratios.extend([2; 18]);
        ratios.extend([1; 20]);
        ratios.extend([0, 0, 0]);
        Deepseek41Config {
            vocab_size: 129_280,
            hidden_size: 5120,
            num_hidden_layers: 40,
            num_attention_heads: 64,
            head_dim: 512,
            rope_head_dim: 64,
            q_lora_rank: 1280,
            o_lora_rank: 1024,
            o_groups: 8,
            window_size: 128,
            rms_norm_eps: 1e-20,
            n_routed_experts: 384,
            n_activated_experts: 6,
            moe_intermediate_size: 2304,
            route_scale: 1.5,
            norm_topk_prob: true,
            score_func: ScoreFunc::SqrtSoftplus,
            swiglu_limit_exp: vec![10.0; 40],
            swiglu_limit_shexp: vec![10.0; 40],
            compress_ratios: ratios,
            kv_source_layers: vec![2, 8, 14, 20],
            index_source_layers: vec![2, 8, 14, 20, 24, 28, 32, 36],
            rope_theta: 10_000.0,
            compress_rope_theta: 160_000.0,
            original_seq_len: 65_536,
            rope_factor: 16.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            index_n_heads: 32,
            index_head_dim: 128,
            index_topk: 512,
            candidate_source_layer: Some(20),
            candidate_topk_blocks: 2048,
            candidate_block_size: 8,
            hc_mult: 4,
            hc_sinkhorn_iters: 20,
            hc_eps: 1e-6,
            engram: Some(EngramConfig {
                layer_ids: vec![1, 14],
                num_embeddings: vec![384_006_168, 384_016_682],
                max_ngram_size: 4,
                vocab_size: 16_000_000,
                n_heads: 8,
                head_dim: 256,
                pad_id: 2,
                compressed_vocab_size: 99_092,
                file: "engram.gguf".into(),
            }),
            bos_token_id: Some(0),
            eos_token_id: Some(1),
            max_position_embeddings: 1 << 20,
        }
    }

    pub(crate) fn tiny_config() -> Deepseek41Config {
        Deepseek41Config {
            vocab_size: 64,
            hidden_size: 32,
            num_hidden_layers: 6,
            num_attention_heads: 4,
            head_dim: 32,
            rope_head_dim: 8,
            q_lora_rank: 8,
            o_lora_rank: 8,
            o_groups: 2,
            window_size: 4,
            rms_norm_eps: 1e-20,
            n_routed_experts: 8,
            n_activated_experts: 2,
            moe_intermediate_size: 256,
            route_scale: 1.5,
            norm_topk_prob: true,
            score_func: ScoreFunc::SqrtSoftplus,
            swiglu_limit_exp: vec![10.0; 6],
            swiglu_limit_shexp: vec![10.0; 6],
            compress_ratios: vec![0, 2, 2, 1, 1, 1],
            kv_source_layers: vec![1, 3],
            index_source_layers: vec![1, 3, 4],
            rope_theta: 10_000.0,
            compress_rope_theta: 160_000.0,
            original_seq_len: 64,
            rope_factor: 4.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            index_n_heads: 4,
            index_head_dim: 32,
            index_topk: 3,
            candidate_source_layer: Some(3),
            candidate_topk_blocks: 2,
            candidate_block_size: 2,
            hc_mult: 4,
            hc_sinkhorn_iters: 20,
            hc_eps: 1e-6,
            engram: Some(EngramConfig {
                layer_ids: vec![0, 2],
                num_embeddings: vec![0, 0],
                max_ngram_size: 3,
                vocab_size: 100,
                n_heads: 2,
                head_dim: 32,
                pad_id: 2,
                compressed_vocab_size: 50,
                file: "engram.gguf".into(),
            }),
            bos_token_id: Some(0),
            eos_token_id: Some(1),
            max_position_embeddings: 256,
        }
    }

    #[test]
    fn tiny_layer_table_covers_every_mode() {
        let plans = tiny_config().layer_plans().unwrap();
        let modes: Vec<AttnMode> = plans.iter().map(|plan| plan.mode).collect();
        assert_eq!(
            modes,
            [
                AttnMode::Swa,
                AttnMode::Full,
                AttnMode::Reuse,
                AttnMode::Full,
                AttnMode::Reindex,
                AttnMode::Reuse
            ]
        );
        assert!(plans[4].uses_candidates && plans[3].is_candidate_source);
        assert_eq!(plans[5].topk_source, Some(4));
        assert_eq!(plans[5].kv_source, Some(3));
    }

    #[test]
    fn flash_layer_table_matches_the_report() {
        let config = flash_config();
        config.validate().unwrap();
        let plans = config.layer_plans().unwrap();
        let mode = |layer: usize| plans[layer].mode;
        assert_eq!(mode(0), AttnMode::Swa);
        assert_eq!(mode(1), AttnMode::Swa);
        for layer in [2, 8, 14, 20] {
            assert_eq!(mode(layer), AttnMode::Full, "layer {layer}");
        }
        for layer in [24, 28, 32, 36] {
            assert_eq!(mode(layer), AttnMode::Reindex, "layer {layer}");
            assert!(plans[layer].uses_candidates);
            assert_eq!(plans[layer].index_k_source, Some(20));
        }
        for layer in [3, 7, 9, 13, 15, 19, 21, 23, 25, 27, 39] {
            assert_eq!(mode(layer), AttnMode::Reuse, "layer {layer}");
        }
        assert_eq!(plans[3].kv_source, Some(2));
        assert_eq!(plans[19].topk_source, Some(14));
        assert_eq!(plans[21].kv_source, Some(20));
        assert_eq!(plans[25].topk_source, Some(24));
        assert_eq!(plans[39].topk_source, Some(36));
        assert!(plans[20].is_candidate_source && plans[20].is_decoder_source());
        assert!(!plans[24].is_candidate_source);
        assert_eq!(plans[1].engram_slot, Some(0));
        assert_eq!(plans[14].engram_slot, Some(1));
        assert_eq!(plans[2].engram_slot, None);
        assert_eq!(config.first_decoder_layer(), Some(20));
        assert_eq!(
            plans.iter().filter(|plan| plan.owns_compressor()).count(),
            4
        );
        assert_eq!(plans.iter().filter(|plan| plan.has_indexer()).count(), 8);
    }

    #[test]
    fn decoder_layers_cannot_regain_compression() {
        let mut config = flash_config();
        config.compress_ratios[30] = 2;
        assert!(config.validate().is_err());
        let mut config = flash_config();
        config.kv_source_layers.push(25);
        config.index_source_layers.push(25);
        assert!(config.validate().is_err());
    }

    #[test]
    fn readers_need_a_source_with_the_same_ratio() {
        let mut config = flash_config();
        config.kv_source_layers = vec![8, 14, 20];
        config.index_source_layers = vec![8, 14, 20, 24, 28, 32, 36];
        assert!(config.validate().is_err());
        let mut config = flash_config();
        config.compress_ratios[3] = 4;
        assert!(config.validate().is_err());
    }

    #[test]
    fn sources_must_be_compressed_and_indexed() {
        let mut config = flash_config();
        config.index_source_layers = vec![2, 14, 20, 24, 28, 32, 36];
        assert!(config.validate().is_err());
        let mut config = flash_config();
        config.kv_source_layers.push(0);
        assert!(config.validate().is_err());
    }

    #[test]
    fn expert_splits_are_superblock_cuts_that_rotate() {
        assert_eq!(split_units(9, 4, 0), [0..3, 3..5, 5..7, 7..9]);
        assert_eq!(split_units(9, 4, 1), [0..2, 2..5, 5..7, 7..9]);
        assert_eq!(split_units(9, 4, 6), [0..2, 2..4, 4..7, 7..9]);
        assert_eq!(split_units(9, 4, 7), [0..2, 2..4, 4..6, 6..9]);
        assert_eq!(split_units(9, 1, 5).len(), 1);
        assert_eq!(split_units(9, 1, 5)[0], 0..9);
        assert_eq!(split_units(9, 8, 3)[3], 3..5);
        for world in [1, 2, 3, 4, 8] {
            for layer in 0..8 {
                let ranges = split_units(9, world, layer);
                assert_eq!(ranges.first().unwrap().start, 0);
                assert_eq!(ranges.last().unwrap().end, 9);
                assert!(ranges.windows(2).all(|pair| pair[0].end == pair[1].start));
            }
        }
    }

    #[test]
    fn four_way_plan_balances_bytes_over_forty_layers() {
        let config = flash_config();
        let mut total = [0usize; 4];
        for layer in 0..40 {
            for (rank, sum) in total.iter_mut().enumerate() {
                let plan = TpPlan::new(&config, rank, 4).unwrap();
                let width = plan.expert_width(&config, layer);
                assert_eq!(width.start % SUPERBLOCK, 0);
                assert_eq!(width.len() % SUPERBLOCK, 0);
                *sum += width.len();
            }
        }
        assert_eq!(total, [23040; 4]);
    }

    #[test]
    fn tp_plan_slices_heads_groups_vocab_and_engram_rows() {
        let config = flash_config();
        let plan = TpPlan::new(&config, 2, 4).unwrap();
        assert_eq!(plan.local_heads(&config), 32..48);
        assert_eq!(plan.local_groups(&config), 4..6);
        assert_eq!(plan.vocab_rows(&config), 64_640..96_960);
        assert_eq!(plan.engram_rows(&config), 12_800..19_200);
        assert!(TpPlan::new(&config, 0, 3).is_err());
        assert!(TpPlan::new(&config, 4, 4).is_err());
    }

    #[test]
    fn segments_validate_against_the_model() {
        let config = flash_config();
        assert!(SegmentSpec::whole(40).validate(&config).is_ok());
        let late = SegmentSpec {
            layer_start: 20,
            layer_end: 40,
            has_embed: false,
            has_head: true,
        };
        assert!(late.validate(&config).is_ok());
        assert!(SegmentSpec {
            has_embed: true,
            ..late
        }
        .validate(&config)
        .is_err());
        assert!(SegmentSpec {
            layer_end: 41,
            ..late
        }
        .validate(&config)
        .is_err());
    }

    #[test]
    fn config_round_trips_through_json() {
        let config = flash_config();
        let json = serde_json::to_string(&config).unwrap();
        let parsed = Deepseek41Config::from_json(&json).unwrap();
        assert_eq!(parsed.layer_plans().unwrap(), config.layer_plans().unwrap());
        assert_eq!(parsed.score_func, ScoreFunc::SqrtSoftplus);
        assert_eq!(
            "sqrtsoftplus".parse::<ScoreFunc>().unwrap(),
            parsed.score_func
        );
        assert!("relu".parse::<ScoreFunc>().is_err());
    }

    #[test]
    fn hf_config_parses_deepseek_v41_flash_schema() {
        let mut ratios = vec![0, 0];
        ratios.extend([2; 18]);
        ratios.extend([1; 20]);
        let ratios_json = serde_json::to_string(&ratios).unwrap();
        let hf = format!(
            r#"{{
            "architectures": ["DeepseekV41ForCausalLM"],
            "model_type": "deepseek_v41",
            "vocab_size": 129280,
            "hidden_size": 5120,
            "num_hidden_layers": 40,
            "num_attention_heads": 64,
            "v_head_dim": 512,
            "qk_rope_head_dim": 64,
            "q_lora_rank": 1280,
            "o_lora_rank": 1024,
            "o_groups": 8,
            "sliding_window": 128,
            "rms_norm_eps": 1e-20,
            "n_routed_experts": 384,
            "num_experts_per_tok": 6,
            "moe_intermediate_size": 2304,
            "routed_scaling_factor": 1.5,
            "norm_topk_prob": true,
            "scoring_func": "sqrtsoftplus",
            "swiglu_limit": 10.0,
            "compress_ratios": {ratios_json},
            "kv_source_layer_ids": [2, 8, 14, 20],
            "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
            "index_n_heads": 32,
            "index_head_dim": 128,
            "index_topk": 512,
            "candidate_source_layer_id": 20,
            "candidate_topk_blocks": 2048,
            "candidate_block_size": 8,
            "engram_layer_ids": [1, 14],
            "engram_num_embeddings": [384006168, 384016682],
            "engram_max_ngram_size": 4,
            "engram_vocab_size": 16000000,
            "engram_n_heads": 8,
            "engram_head_dim": 256,
            "engram_compressed_vocab_size": 99092,
            "pad_token_id": 2,
            "bos_token_id": 0,
            "eos_token_id": [1],
            "max_position_embeddings": 1048576,
            "rope_scaling": {{
                "factor": 16.0,
                "original_max_position_embeddings": 65536,
                "beta_fast": 32.0,
                "beta_slow": 1.0
            }}
        }}"#
        );
        let cfg = Deepseek41Config::from_hf_json(&hf).unwrap();
        let plans = cfg.layer_plans().unwrap();
        assert_eq!(plans.len(), 40);
        assert_eq!(plans[0].mode, AttnMode::Swa);
        assert_eq!(plans[20].mode, AttnMode::Full);
        assert!(plans[20].is_candidate_source);
        assert_eq!(plans[1].engram_slot, Some(0));
        assert_eq!(plans[14].engram_slot, Some(1));
        assert_eq!(cfg.eos_token_id, Some(1));
        assert_eq!(cfg.original_seq_len, 65_536);
    }

    #[test]
    fn hierarchical_tp8_plan_preserves_16_heads_and_ep2_tp4_experts() {
        let cfg = flash_config();
        assert!(TpPlan::hierarchical_tp8(&cfg, 0, 4).is_err());
        for rank in 0..8 {
            let tp = TpPlan::hierarchical_tp8(&cfg, rank, 8).unwrap();
            assert!(tp.is_hierarchical_tp8());
            assert_eq!(tp.island, rank / 4);
            assert_eq!(tp.island_rank, rank % 4);
            assert_eq!(tp.island_world, 4);
            assert_eq!(tp.ep_size, 2);
            assert_eq!(tp.ep_rank, rank / 4);
            assert_eq!(tp.dcp_size, 1);
            assert_eq!(tp.dcp_rank, 0);
            assert_eq!(tp.local_heads(&cfg).len(), 16);
            assert_eq!(tp.local_groups(&cfg).len(), 2);
            assert_eq!(tp.vocab_rows(&cfg).len(), cfg.vocab_size / 4);
            assert_eq!(tp.routed_expert_range(&cfg).len(), 192);
            assert_eq!(
                tp.routed_expert_range(&cfg),
                if rank < 4 { 0..192 } else { 192..384 }
            );
            assert_eq!(tp.routed_expert_width(&cfg, 0).len(), 576);
            assert_eq!(tp.shared_expert_width(&cfg, 0).len(), 288);
        }
        for total in 0..=64 {
            let n0 = dcp_local_entries(total, 2, 0, DCP_CAND_BLOCK);
            let n1 = dcp_local_entries(total, 2, 1, DCP_CAND_BLOCK);
            assert_eq!(n0 + n1, total, "total={total}");
            assert_eq!(dcp_local_entries(total, 1, 0, DCP_CAND_BLOCK), total);
        }
    }

    #[test]
    fn parse_htp8_dcp_size_defaults_to_single_island() {
        assert_eq!(parse_htp8_dcp_size(None), 1);
        assert_eq!(parse_htp8_dcp_size(Some("1")), 1);
        assert_eq!(parse_htp8_dcp_size(Some("2")), 2);
        assert_eq!(parse_htp8_dcp_size(Some(" 2 ")), 2);
        assert_eq!(parse_htp8_dcp_size(Some("")), 1);
        assert_eq!(parse_htp8_dcp_size(Some("0")), 1);
        assert_eq!(parse_htp8_dcp_size(Some("3")), 1);
        assert_eq!(parse_htp8_dcp_size(Some("true")), 1);
    }
}
