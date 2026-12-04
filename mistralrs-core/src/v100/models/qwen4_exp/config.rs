use mistralrs_quant::QuantizedConfig;
use std::sync::OnceLock;

use crate::gdn::{GdnGateActivation, GdnStateDType, GdnVHeadLayout};
use crate::layers::{Activation, YarnRopeConfig};
use crate::serde_default_fn;
use crate::vision_models::qwen3_5::config::RopeParameters;

pub use crate::vision_models::qwen3_vl::config::VisionConfig;

const BLOCK_ROPE_ENV: &str = "MISTRALRS_V100_QSA_BLOCK_ROPE";
const BLOCK_ROPE_RATIO: usize = 4;
const RAW_TAIL_ENV: &str = "MISTRALRS_V100_QSA_RAW_TAIL";
pub(crate) const QWEN_HIERARCHICAL_TP8_ENV: &str = "QWEN_HIERARCHICAL_TP8";
pub(crate) const QWEN4_MOE_MODE_ENV: &str = "MISTRALRS_V100_QWEN4_MOE_MODE";
pub(crate) const QWEN4_COMM_OVERLAP_ENV: &str = "MISTRALRS_V100_QWEN4_COMM_OVERLAP";
pub(crate) const HTP8_WORLD: usize = 8;
pub(crate) const HTP8_ISLAND_SIZE: usize = 4;
const HTP8_SHARED_INTER_TOTAL: usize = 640;
const HTP8_SHARED_ISLAND0_PER_RANK: usize = 96;
const HTP8_SHARED_ISLAND1_PER_RANK: usize = 64;
const HTP8_SHARED_ISLAND0_COLS: usize = HTP8_ISLAND_SIZE * HTP8_SHARED_ISLAND0_PER_RANK;

pub(crate) fn parse_env_truthy(raw: Option<&str>) -> bool {
    raw.map(str::trim).is_some_and(|v| {
        v == "1"
            || v.eq_ignore_ascii_case("true")
            || v.eq_ignore_ascii_case("on")
            || v.eq_ignore_ascii_case("yes")
    })
}

pub(crate) fn hierarchical_tp8_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    crate::v100::enabled()
        && *ENABLED.get_or_init(|| {
            parse_env_truthy(std::env::var(QWEN_HIERARCHICAL_TP8_ENV).ok().as_deref())
        })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Qwen4MoeMode {
    TensorParallel,
    HybridEp2Tp4,
    PureEp8,
}

pub(crate) fn resolve_qwen4_moe_mode(
    htp8: bool,
    raw: Option<&str>,
    world_size: usize,
) -> Qwen4MoeMode {
    if world_size != HTP8_WORLD {
        return Qwen4MoeMode::TensorParallel;
    }
    if let Some(val) = raw.map(str::trim).filter(|s| !s.is_empty()) {
        if val.eq_ignore_ascii_case("ep8") || val.eq_ignore_ascii_case("pure_ep8") {
            return Qwen4MoeMode::PureEp8;
        }
        if val.eq_ignore_ascii_case("ep2")
            || val.eq_ignore_ascii_case("ep2_tp4")
            || val.eq_ignore_ascii_case("hybrid")
        {
            return Qwen4MoeMode::HybridEp2Tp4;
        }
        if val.eq_ignore_ascii_case("tp") || val.eq_ignore_ascii_case("tp8") {
            return Qwen4MoeMode::TensorParallel;
        }
    }
    if htp8 {
        Qwen4MoeMode::HybridEp2Tp4
    } else {
        Qwen4MoeMode::TensorParallel
    }
}

pub(crate) fn qwen4_moe_mode(world_size: usize) -> Qwen4MoeMode {
    resolve_qwen4_moe_mode(
        hierarchical_tp8_enabled(),
        std::env::var(QWEN4_MOE_MODE_ENV).ok().as_deref(),
        world_size,
    )
}

pub(crate) fn qwen4_expert_range(
    num_experts: usize,
    rank: usize,
    world_size: usize,
    mode: Qwen4MoeMode,
) -> (usize, usize) {
    match mode {
        Qwen4MoeMode::HybridEp2Tp4 if world_size == HTP8_WORLD && num_experts.is_multiple_of(2) => {
            let half = num_experts / 2;
            let island = rank / HTP8_ISLAND_SIZE;
            (island * half, half)
        }
        Qwen4MoeMode::PureEp8
            if world_size == HTP8_WORLD && num_experts.is_multiple_of(HTP8_WORLD) =>
        {
            let per = num_experts / HTP8_WORLD;
            (rank * per, per)
        }
        _ => (0, num_experts),
    }
}

/// Asymmetric zero-pad sharding for `shared_inter = 640` under HTP8 (`Island 0: 4x96=384, Island 1: 4x64=256`).
pub(crate) fn qwen4_shared_expert_shard(
    shared_inter: usize,
    rank: usize,
    world_size: usize,
    htp8: bool,
) -> (usize, usize) {
    if htp8 && world_size == HTP8_WORLD && shared_inter == HTP8_SHARED_INTER_TOTAL {
        let island = rank / HTP8_ISLAND_SIZE;
        let lane = rank % HTP8_ISLAND_SIZE;
        if island == 0 {
            (
                lane * HTP8_SHARED_ISLAND0_PER_RANK,
                HTP8_SHARED_ISLAND0_PER_RANK,
            )
        } else {
            (
                HTP8_SHARED_ISLAND0_COLS + lane * HTP8_SHARED_ISLAND1_PER_RANK,
                HTP8_SHARED_ISLAND1_PER_RANK,
            )
        }
    } else if world_size > 1 && shared_inter.is_multiple_of(world_size) {
        let local = shared_inter / world_size;
        (rank * local, local)
    } else {
        (0, shared_inter)
    }
}

pub(crate) fn qwen4_comm_overlap_enabled(world_size: usize) -> bool {
    if world_size <= 1 || !crate::v100::enabled() {
        return false;
    }
    match std::env::var(QWEN4_COMM_OVERLAP_ENV).ok().as_deref() {
        Some(raw) if !raw.trim().is_empty() => parse_env_truthy(Some(raw)),
        _ => world_size == HTP8_WORLD && hierarchical_tp8_enabled(),
    }
}

pub(crate) fn raw_tail_requested() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    crate::v100::enabled()
        && *ENABLED.get_or_init(|| match std::env::var(RAW_TAIL_ENV).as_deref() {
            Ok("0") => false,
            Ok(value) => value == "1",
            Err(_) => true,
        })
}

fn block_rope_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    crate::v100::enabled()
        && *ENABLED.get_or_init(|| std::env::var(BLOCK_ROPE_ENV).is_ok_and(|value| value == "1"))
}

serde_default_fn!(usize, default_full_attn_interval, 4);
serde_default_fn!(usize, default_conv_kernel, 4);
serde_default_fn!(bool, default_norm_topk_prob, true);
serde_default_fn!(usize, default_hc_count, 4);
serde_default_fn!(usize, default_hc_lowrank, 320);
serde_default_fn!(usize, default_ple_conv_kernel_size, 4);
serde_default_fn!(usize, default_ngram_size, 3);
serde_default_fn!(usize, default_heads_per_ngram, 8);
serde_default_fn!(u64, default_ngram_vocab_size_base, 20_000_000);
serde_default_fn!(u64, default_seed, 1234);

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerType {
    #[serde(alias = "indexed_attention")]
    FullAttention,
    LinearAttention,
}

#[derive(Debug, Clone, serde::Deserialize)]
#[serde(untagged)]
pub enum TokenIds {
    Single(u32),
    Multiple(Vec<u32>),
}

impl TokenIds {
    pub fn first(&self) -> Option<u32> {
        match self {
            Self::Single(id) => Some(*id),
            Self::Multiple(ids) => ids.first().copied(),
        }
    }
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct TextConfig {
    pub head_dim: usize,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub hidden_act: Activation,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f64,
    pub rope_parameters: RopeParameters,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    #[serde(default = "default_norm_topk_prob")]
    pub norm_topk_prob: bool,
    #[serde(default = "default_full_attn_interval")]
    pub full_attention_interval: usize,
    #[serde(default)]
    pub layer_types: Option<Vec<LayerType>>,
    #[serde(default = "default_conv_kernel")]
    pub linear_conv_kernel_dim: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    #[serde(default)]
    pub mamba_ssm_dtype: GdnStateDType,
    #[serde(default)]
    pub output_gate_type: Option<GdnGateActivation>,
    #[serde(default = "default_hc_count")]
    pub hc_count: usize,
    #[serde(default = "default_hc_lowrank")]
    pub hc_lowrank: usize,
    #[serde(default)]
    pub ple_layer_ids: Vec<usize>,
    #[serde(default)]
    pub ple_embed_dim: Option<usize>,
    #[serde(default = "default_ple_conv_kernel_size")]
    pub ple_conv_kernel_size: usize,
    #[serde(default = "default_ngram_size")]
    pub ngram_size: usize,
    #[serde(default = "default_heads_per_ngram")]
    pub heads_per_ngram: usize,
    #[serde(default = "default_ngram_vocab_size_base")]
    pub ngram_vocab_size_base: u64,
    #[serde(default)]
    pub make_ngram_vocab_size_divisible_by: Option<usize>,
    #[serde(default = "default_seed")]
    pub seed: u64,
    #[serde(default)]
    pub indexer_n_heads: Option<usize>,
    #[serde(default)]
    pub indexer_kv_heads: Option<usize>,
    #[serde(default)]
    pub indexer_head_dim: Option<usize>,
    #[serde(default)]
    pub indexer_budget: Option<usize>,
    #[serde(default)]
    pub indexer_compress_ratio: Option<usize>,
    #[serde(default)]
    pub eos_token_id: Option<TokenIds>,
    #[serde(default)]
    pub mtp_num_hidden_layers: usize,
    #[serde(default)]
    pub mtp_use_dedicated_embeddings: bool,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
    #[serde(default, rename = "_mistralrs_gdn_v_head_layout")]
    pub(crate) gdn_v_head_layout: GdnVHeadLayout,
    #[serde(default, rename = "_mistralrs_ple_hash")]
    pub(crate) ple_hash: Option<PleHashConstants>,
}

/// PLE hash constants stated outright (GGUF stores these rather than the seed they derive from).
#[derive(Debug, Clone, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
pub(crate) struct PleHashConstants {
    pub layer_multipliers: Vec<u64>,
    pub head_vocab_sizes: Vec<u64>,
    pub head_offsets: Vec<u64>,
}

/// Block-sparse attention (QSA) parameters shared by every indexed attention layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QsaConfig {
    pub n_heads: usize,
    pub head_dim: usize,
    pub budget: usize,
    pub compress_ratio: usize,
}

impl QsaConfig {
    pub fn block_topk(&self) -> usize {
        self.budget / self.compress_ratio
    }

    /// Most tokens any query attends to: whole selected blocks plus the incomplete tail.
    pub fn max_selected_tokens(&self) -> usize {
        self.budget + self.compress_ratio - 1
    }

    pub(crate) fn aux_cache_elements_per_token(&self, rot_dim: usize) -> usize {
        self.aux_raw_elements_per_token(rot_dim) + self.head_dim.div_ceil(self.compress_ratio)
    }

    pub(crate) fn aux_raw_elements_per_token(&self, rot_dim: usize) -> usize {
        self.aux_raw_elements_per_token_with_block_rope(rot_dim, block_rope_enabled())
    }

    fn aux_raw_elements_per_token_with_block_rope(&self, rot_dim: usize, enabled: bool) -> usize {
        let rope = if enabled
            && self.compress_ratio == BLOCK_ROPE_RATIO
            && rot_dim > 0
            && rot_dim.is_multiple_of(BLOCK_ROPE_RATIO)
        {
            rot_dim / BLOCK_ROPE_RATIO
        } else {
            rot_dim
        };
        self.head_dim + rope
    }
}

/// Hashed n-gram PLE parameters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PleConfig {
    pub layer_idx: usize,
    pub embed_dim: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub conv_kernel_size: usize,
    pub eos_token_id: u32,
}

impl PleConfig {
    pub fn num_heads(&self) -> usize {
        (self.ngram_size - 1) * self.heads_per_ngram
    }

    pub fn head_dim(&self) -> usize {
        self.embed_dim / self.num_heads()
    }

    pub fn conv_dilation(&self) -> usize {
        self.ngram_size
    }

    pub fn conv_state_len(&self) -> usize {
        (self.conv_kernel_size - 1) * self.conv_dilation()
    }

    pub fn context_len(&self) -> usize {
        self.ngram_size - 1
    }
}

impl TextConfig {
    pub fn validate(&self) -> candle_core::Result<()> {
        if self.num_hidden_layers == 0 || self.max_position_embeddings == 0 {
            candle_core::bail!("Qwen4-Exp requires at least one layer and a positive context");
        }
        if self.hc_count <= 1 || self.hc_lowrank == 0 {
            candle_core::bail!(
                "Qwen4-Exp requires hc_count > 1 and a positive hc_lowrank, got {} and {}",
                self.hc_count,
                self.hc_lowrank
            );
        }
        let layer_types = self.layer_types();
        if layer_types.len() != self.num_hidden_layers {
            candle_core::bail!(
                "Qwen4-Exp layer_types lists {} layers, expected {}",
                layer_types.len(),
                self.num_hidden_layers
            );
        }
        if !layer_types.contains(&LayerType::FullAttention) {
            candle_core::bail!("Qwen4-Exp needs at least one attention layer");
        }
        if self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || !self
                .num_attention_heads
                .is_multiple_of(self.num_key_value_heads)
        {
            candle_core::bail!(
                "Qwen4-Exp has incompatible attention head counts: {} query and {} KV",
                self.num_attention_heads,
                self.num_key_value_heads
            );
        }
        if self.linear_num_key_heads == 0
            || !self
                .linear_num_value_heads
                .is_multiple_of(self.linear_num_key_heads)
        {
            candle_core::bail!("Qwen4-Exp has incompatible GDN head counts");
        }
        if self.num_experts_per_tok == 0 || self.num_experts_per_tok > self.num_experts {
            candle_core::bail!(
                "Qwen4-Exp has invalid MoE routing: {} of {} experts",
                self.num_experts_per_tok,
                self.num_experts
            );
        }
        let rot_dim = self.rot_dim();
        if rot_dim == 0 || rot_dim > self.head_dim || !rot_dim.is_multiple_of(2) {
            candle_core::bail!("Qwen4-Exp rotary dimension {rot_dim} is invalid");
        }
        if !self.rope_parameters.mrope_interleaved || self.mrope_section().len() != 3 {
            candle_core::bail!("Qwen4-Exp requires interleaved three-section MRoPE");
        }
        if let Some(qsa) = self.qsa()? {
            if rot_dim > qsa.head_dim {
                candle_core::bail!(
                    "Qwen4-Exp rotary dim {rot_dim} exceeds indexer head dim {}",
                    qsa.head_dim
                );
            }
        }
        if let Some(ple) = self.ple()? {
            if layer_types[ple.layer_idx] != LayerType::LinearAttention {
                candle_core::bail!("Qwen4-Exp PLE is only supported on linear attention layers");
            }
        }
        self.rope_parameters
            .validate_scaling(self.max_position_embeddings)
    }

    pub fn qsa(&self) -> candle_core::Result<Option<QsaConfig>> {
        let fields = [
            self.indexer_n_heads,
            self.indexer_kv_heads,
            self.indexer_head_dim,
            self.indexer_budget,
            self.indexer_compress_ratio,
        ];
        if fields.iter().all(Option::is_none) {
            return Ok(None);
        }
        let [Some(n_heads), Some(kv_heads), Some(head_dim), Some(budget), Some(compress_ratio)] =
            fields
        else {
            candle_core::bail!("Qwen4-Exp QSA config is missing fields: {fields:?}");
        };
        if kv_heads != 1 {
            candle_core::bail!("Qwen4-Exp QSA requires indexer_kv_heads=1, got {kv_heads}");
        }
        if n_heads == 0
            || head_dim == 0
            || compress_ratio == 0
            || budget == 0
            || !budget.is_multiple_of(compress_ratio)
        {
            candle_core::bail!("Qwen4-Exp QSA config is invalid: {fields:?}");
        }
        Ok(Some(QsaConfig {
            n_heads,
            head_dim,
            budget,
            compress_ratio,
        }))
    }

    pub fn ple(&self) -> candle_core::Result<Option<PleConfig>> {
        let mut ids = self.ple_layer_ids.clone();
        ids.sort_unstable();
        ids.dedup();
        match ids.as_slice() {
            [] => Ok(None),
            [layer_id] => {
                if *layer_id == 0 || *layer_id > self.num_hidden_layers {
                    candle_core::bail!("Qwen4-Exp ple_layer_ids are one-indexed, got {layer_id}");
                }
                let eos_token_id = self
                    .eos_token_id
                    .as_ref()
                    .and_then(TokenIds::first)
                    .ok_or_else(|| {
                        candle_core::Error::msg("Qwen4-Exp PLE requires text_config.eos_token_id")
                    })?;
                let ple = PleConfig {
                    layer_idx: layer_id - 1,
                    embed_dim: self.ple_embed_dim.unwrap_or(self.hidden_size),
                    ngram_size: self.ngram_size,
                    heads_per_ngram: self.heads_per_ngram,
                    conv_kernel_size: self.ple_conv_kernel_size,
                    eos_token_id,
                };
                let explicit_hash_mismatch = self.ple_hash.as_ref().is_some_and(|hash| {
                    hash.layer_multipliers.len() != ple.ngram_size
                        || hash.head_vocab_sizes.len() != ple.num_heads()
                        || hash.head_offsets.len() != ple.num_heads()
                });
                if ple.ngram_size < 2
                    || ple.heads_per_ngram == 0
                    || ple.conv_kernel_size == 0
                    || !ple.embed_dim.is_multiple_of(ple.num_heads())
                    || self.make_ngram_vocab_size_divisible_by == Some(0)
                    || explicit_hash_mismatch
                {
                    candle_core::bail!("Qwen4-Exp PLE config is invalid: {ple:?}");
                }
                Ok(Some(ple))
            }
            _ => candle_core::bail!("Qwen4-Exp supports a single PLE layer, got {ids:?}"),
        }
    }

    pub fn output_gate_activation(&self) -> candle_core::Result<GdnGateActivation> {
        if let Some(activation) = self.output_gate_type {
            return Ok(activation);
        }
        match self.hidden_act {
            Activation::Silu => Ok(GdnGateActivation::Silu),
            Activation::Sigmoid => Ok(GdnGateActivation::Sigmoid),
            other => {
                candle_core::bail!("Qwen4-Exp output gate activation {other:?} is unsupported")
            }
        }
    }

    pub fn rope_theta(&self) -> f64 {
        self.rope_parameters.rope_theta
    }

    pub fn mrope_section(&self) -> &[usize] {
        &self.rope_parameters.mrope_section
    }

    pub fn yarn_rope_config(&self) -> candle_core::Result<Option<YarnRopeConfig>> {
        self.rope_parameters
            .yarn_rope_config(self.max_position_embeddings, self.rot_dim())
    }

    pub fn layer_types(&self) -> Vec<LayerType> {
        if let Some(layer_types) = &self.layer_types {
            return layer_types.clone();
        }
        (0..self.num_hidden_layers)
            .map(|i| {
                if (i + 1) % self.full_attention_interval == 0 {
                    LayerType::FullAttention
                } else {
                    LayerType::LinearAttention
                }
            })
            .collect()
    }

    pub fn linear_value_dim(&self) -> usize {
        self.linear_num_value_heads * self.linear_value_head_dim
    }

    pub fn linear_conv_dim(&self) -> usize {
        2 * self.linear_num_key_heads * self.linear_key_head_dim + self.linear_value_dim()
    }

    pub fn rot_dim(&self) -> usize {
        (self.head_dim as f64 * self.rope_parameters.partial_rotary_factor) as usize
    }

    pub fn hc_hidden_size(&self) -> usize {
        self.hc_count * self.hidden_size
    }

    pub fn mtp_layers(&self, mtp: bool) -> usize {
        if mtp {
            self.mtp_num_hidden_layers
        } else {
            0
        }
    }

    pub fn paged_layer_types(&self, mtp: bool) -> Vec<LayerType> {
        let mut layers = self.layer_types();
        layers.extend(std::iter::repeat_n(
            LayerType::FullAttention,
            self.mtp_layers(mtp),
        ));
        layers
    }
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct Config {
    pub text_config: TextConfig,
    #[serde(default)]
    pub vision_config: Option<VisionConfig>,
    pub image_token_id: u32,
    pub video_token_id: u32,
    pub vision_start_token_id: u32,
    pub vision_end_token_id: u32,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
    /// Injected by the loader when the built-in MTP head should be loaded (see `MTP_CONFIG_KEY`).
    #[serde(default, rename = "_mistralrs_mtp")]
    pub mtp: bool,
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    #[test]
    fn block_rope_layout_matches_aux_budget() {
        let mut qsa = QsaConfig {
            n_heads: 4,
            head_dim: 128,
            budget: 2048,
            compress_ratio: BLOCK_ROPE_RATIO,
        };
        for (enabled, raw_width, total_width) in [(false, 192, 224), (true, 144, 176)] {
            let raw = qsa.aux_raw_elements_per_token_with_block_rope(64, enabled);
            assert_eq!(raw, raw_width);
            assert_eq!(raw + qsa.head_dim / qsa.compress_ratio, total_width);
            let slots = 32;
            assert_eq!(
                slots * raw + slots / qsa.compress_ratio * qsa.head_dim,
                slots * total_width
            );
        }
        assert_eq!(
            qsa.aux_raw_elements_per_token_with_block_rope(62, true),
            190
        );
        assert_eq!(qsa.aux_raw_elements_per_token_with_block_rope(0, true), 128);
        qsa.compress_ratio = 8;
        assert_eq!(
            qsa.aux_raw_elements_per_token_with_block_rope(64, true),
            192
        );
    }

    #[test]
    fn paged_layer_types_include_requested_mtp_attention() {
        let mut cfg = flash_next_text_config(4);
        cfg.mtp_num_hidden_layers = 1;
        assert_eq!(cfg.paged_layer_types(false), cfg.layer_types());
        let layers = cfg.paged_layer_types(true);
        assert_eq!(layers.len(), cfg.num_hidden_layers + cfg.mtp_layers(true));
        assert_eq!(layers.last(), Some(&LayerType::FullAttention));
    }

    #[test]
    fn hierarchical_tp8_moe_and_shared_sharding_are_zero_pad() {
        assert_eq!(
            resolve_qwen4_moe_mode(true, None, 8),
            Qwen4MoeMode::HybridEp2Tp4
        );
        assert_eq!(
            resolve_qwen4_moe_mode(true, Some("ep8"), 8),
            Qwen4MoeMode::PureEp8
        );
        assert_eq!(
            resolve_qwen4_moe_mode(false, None, 8),
            Qwen4MoeMode::TensorParallel
        );
        assert_eq!(
            resolve_qwen4_moe_mode(true, None, 4),
            Qwen4MoeMode::TensorParallel
        );
        for r in 0..8 {
            let (base, cnt) = qwen4_expert_range(512, r, 8, Qwen4MoeMode::HybridEp2Tp4);
            assert_eq!(cnt, 256);
            assert_eq!(base, if r < 4 { 0 } else { 256 });
            let (ep8_base, ep8_cnt) = qwen4_expert_range(512, r, 8, Qwen4MoeMode::PureEp8);
            assert_eq!((ep8_base, ep8_cnt), (r * 64, 64));
        }
        let mut covered = 0usize;
        for r in 0..8 {
            let (off, len) = qwen4_shared_expert_shard(640, r, 8, true);
            assert_eq!(off, covered);
            assert_eq!(len % 32, 0);
            covered += len;
        }
        assert_eq!(covered, 640);
    }

    /// The text config of `Qwen/Qwen3.8-Flash-Next`, with the layer list shortened.
    pub(crate) fn flash_next_text_config(num_layers: usize) -> TextConfig {
        let layer_types = (0..num_layers)
            .map(|i| {
                if (i + 1).is_multiple_of(4) {
                    "full_attention"
                } else {
                    "linear_attention"
                }
            })
            .collect::<Vec<_>>();
        serde_json::from_value(serde_json::json!({
            "eos_token_id": 248044,
            "hc_count": 4,
            "hc_lowrank": 320,
            "head_dim": 256,
            "heads_per_ngram": 8,
            "hidden_act": "silu",
            "hidden_size": 2560,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "indexer_head_dim": 128,
            "indexer_kv_heads": 1,
            "indexer_n_heads": 4,
            "layer_types": layer_types,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_value_head_dim": 128,
            "make_ngram_vocab_size_divisible_by": 128,
            "mamba_ssm_dtype": "float32",
            "max_position_embeddings": 262144,
            "moe_intermediate_size": 640,
            "ngram_size": 3,
            "ngram_vocab_size_base": 20000000,
            "num_attention_heads": 24,
            "num_experts": 512,
            "num_experts_per_tok": 10,
            "num_hidden_layers": num_layers,
            "num_key_value_heads": 2,
            "output_gate_type": "sigmoid",
            "ple_conv_kernel_size": 4,
            "ple_embed_dim": 2560,
            "ple_layer_ids": [2],
            "rms_norm_eps": 1e-06,
            "rope_parameters": {
                "mrope_interleaved": true,
                "mrope_section": [11, 11, 10],
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000,
                "rope_type": "default"
            },
            "shared_expert_intermediate_size": 640,
            "vocab_size": 248320
        }))
        .unwrap()
    }

    /// The text config of `Qwen/Qwen4-35B-A3B`, with the layer list shortened.
    pub(crate) fn qwen4_35b_a3b_text_config(num_layers: usize) -> TextConfig {
        let layer_types = (0..num_layers)
            .map(|i| {
                if (i + 1).is_multiple_of(4) {
                    "full_attention"
                } else {
                    "linear_attention"
                }
            })
            .collect::<Vec<_>>();
        serde_json::from_value(serde_json::json!({
            "eos_token_id": 248044,
            "hc_count": 4,
            "hc_lowrank": 256,
            "head_dim": 256,
            "heads_per_ngram": 8,
            "hidden_act": "silu",
            "hidden_size": 2048,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "indexer_head_dim": 128,
            "indexer_kv_heads": 1,
            "indexer_n_heads": 4,
            "layer_types": layer_types,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_value_head_dim": 128,
            "make_ngram_vocab_size_divisible_by": 512,
            "mamba_ssm_dtype": "float32",
            "max_position_embeddings": 1048576,
            "moe_intermediate_size": 512,
            "mtp_num_hidden_layers": 1,
            "ngram_size": 3,
            "ngram_vocab_size_base": 10000000,
            "num_attention_heads": 16,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "num_hidden_layers": num_layers,
            "num_key_value_heads": 2,
            "output_gate_type": "sigmoid",
            "ple_conv_kernel_size": 4,
            "ple_embed_dim": 2048,
            "ple_layer_ids": [2],
            "rms_norm_eps": 1e-06,
            "rope_parameters": {
                "mrope_interleaved": true,
                "mrope_section": [11, 11, 10],
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000,
                "rope_type": "default"
            },
            "shared_expert_intermediate_size": 512,
            "vocab_size": 248320
        }))
        .unwrap()
    }

    #[test]
    fn flash_next_config_parses_and_validates() {
        let cfg = flash_next_text_config(48);
        cfg.validate().unwrap();
        assert_eq!(cfg.rot_dim(), 64);
        assert_eq!(
            cfg.output_gate_activation().unwrap(),
            GdnGateActivation::Sigmoid
        );
        let qsa = cfg.qsa().unwrap().unwrap();
        assert_eq!((qsa.block_topk(), qsa.max_selected_tokens()), (512, 2051));
        let ple = cfg.ple().unwrap().unwrap();
        assert_eq!(ple.layer_idx, 1);
        assert_eq!(
            (ple.num_heads(), ple.head_dim(), ple.conv_state_len()),
            (16, 160, 9)
        );
        assert_eq!(cfg.layer_types()[3], LayerType::FullAttention);
    }

    #[test]
    fn qwen4_35b_a3b_config_parses_and_validates() {
        let mut cfg = qwen4_35b_a3b_text_config(40);
        cfg.validate().unwrap();
        assert_eq!(cfg.make_ngram_vocab_size_divisible_by, Some(512));
        assert_eq!(cfg.max_position_embeddings, 1_048_576);
        assert_eq!(cfg.rot_dim(), 64);
        assert_eq!(cfg.hc_hidden_size(), 8192);
        let qsa = cfg.qsa().unwrap().unwrap();
        assert_eq!((qsa.block_topk(), qsa.max_selected_tokens()), (512, 2051));
        let ple = cfg.ple().unwrap().unwrap();
        assert_eq!(ple.layer_idx, 1);
        assert_eq!(
            (ple.num_heads(), ple.head_dim(), ple.conv_state_len()),
            (16, 128, 9)
        );
        assert_eq!(cfg.layer_types().len(), 40);
        assert_eq!(
            cfg.layer_types()
                .iter()
                .filter(|t| **t == LayerType::FullAttention)
                .count(),
            10
        );
        for r in 0..8 {
            let (base, cnt) = qwen4_expert_range(256, r, 8, Qwen4MoeMode::HybridEp2Tp4);
            assert_eq!(cnt, 128);
            assert_eq!(base, if r < 4 { 0 } else { 128 });
            let (off, len) = qwen4_shared_expert_shard(512, r, 8, true);
            assert_eq!((off, len), (r * 64, 64));
        }
        cfg.make_ngram_vocab_size_divisible_by = Some(0);
        assert!(cfg.ple().is_err());
    }
}
