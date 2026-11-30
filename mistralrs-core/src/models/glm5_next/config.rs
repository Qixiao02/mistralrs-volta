use anyhow::{bail, Context, Result};
use mistralrs_quant::QuantizedConfig;
use serde::{Deserialize, Serialize};

const DEFAULT_SHARED_EXPERTS: usize = 1;
const HF_SCORING_FUNC: &str = "sigmoid";
const HF_TOPK_METHOD: &str = "noaux_tc";
const HF_HIDDEN_ACT: &str = "silu";
const HF_FULL_INDEXER: &str = "full";
// The MTP layer past `num_hidden_layers` is a sparse-MLA MoE layer like the last full-attention layer.
pub const GLM5_MTP_LAYER_TYPE: Glm5NextLayerType = Glm5NextLayerType::MlaAttention;
const DEFAULT_ROUTED_SCALING_FACTOR: f64 = 2.5;
const DEFAULT_NORM_TOPK_PROB: bool = true;
const DEFAULT_RMS_NORM_EPS: f64 = 1e-5;
const DEFAULT_LAYER_NORM_EPS: f64 = 1e-6;
const DEFAULT_KPOOL_SIZE: usize = 4;
const DEFAULT_CONV_KERNEL: usize = 4;
const DEFAULT_KDA_GATE_LOWER_BOUND: f32 = -5.0;
const DEFAULT_MHC_EXPANSION_RATE: usize = 4;
const DEFAULT_MHC_SINKHORN_ITERS: usize = 20;
const DEFAULT_MHC_NORM_EPS: f64 = 1e-6;
const DEFAULT_SWIGLU_LIMIT: f32 = 10.0;
const DEFAULT_MAX_POSITION_EMBEDDINGS: usize = 1_048_576;
pub const DEFAULT_IMAGE_TOKEN_ID: u32 = 154_854;
pub const DEFAULT_VIDEO_TOKEN_ID: u32 = 154_855;
pub const DEFAULT_IMAGE_START_TOKEN_ID: u32 = 154_830;
pub const DEFAULT_IMAGE_END_TOKEN_ID: u32 = 154_831;
pub const DEFAULT_VIDEO_START_TOKEN_ID: u32 = 154_832;
pub const DEFAULT_VIDEO_END_TOKEN_ID: u32 = 154_833;
const DEFAULT_VISION_DEPTH: usize = 24;
const DEFAULT_VISION_HIDDEN_SIZE: usize = 1024;
const DEFAULT_VISION_INTERMEDIATE_SIZE: usize = 4096;
const DEFAULT_VISION_NUM_HEADS: usize = 16;
const DEFAULT_VISION_IN_CHANNELS: usize = 3;
const DEFAULT_VISION_IMAGE_SIZE: usize = 448;
const DEFAULT_VISION_PATCH_SIZE: usize = 14;
const DEFAULT_VISION_TEMPORAL_PATCH_SIZE: usize = 2;
const DEFAULT_VISION_SPATIAL_MERGE_SIZE: usize = 2;
const DEFAULT_VISION_OUT_HIDDEN_SIZE: usize = 4096;
const DEFAULT_VISION_PROJECTION_INTERMEDIATE_SIZE: usize = 10_240;
const DEFAULT_VISION_ROPE_THETA: f32 = 10_000.0;
const HF_VISION_ROPE_TYPE: &str = "axial";

const fn default_shared_experts() -> usize {
    DEFAULT_SHARED_EXPERTS
}

const fn default_routed_scaling_factor() -> f64 {
    DEFAULT_ROUTED_SCALING_FACTOR
}

const fn default_norm_topk_prob() -> bool {
    DEFAULT_NORM_TOPK_PROB
}

const fn default_rms_norm_eps() -> f64 {
    DEFAULT_RMS_NORM_EPS
}

const fn default_layer_norm_eps() -> f64 {
    DEFAULT_LAYER_NORM_EPS
}

const fn default_kpool_size() -> usize {
    DEFAULT_KPOOL_SIZE
}

const fn default_conv_kernel() -> usize {
    DEFAULT_CONV_KERNEL
}

const fn default_kda_gate_lower_bound() -> f32 {
    DEFAULT_KDA_GATE_LOWER_BOUND
}

const fn default_mhc_expansion_rate() -> usize {
    DEFAULT_MHC_EXPANSION_RATE
}

const fn default_mhc_sinkhorn_iters() -> usize {
    DEFAULT_MHC_SINKHORN_ITERS
}

const fn default_mhc_norm_eps() -> f64 {
    DEFAULT_MHC_NORM_EPS
}

const fn default_swiglu_limit() -> f32 {
    DEFAULT_SWIGLU_LIMIT
}

const fn default_max_position_embeddings() -> usize {
    DEFAULT_MAX_POSITION_EMBEDDINGS
}

const fn default_vision_depth() -> usize {
    DEFAULT_VISION_DEPTH
}

const fn default_vision_hidden_size() -> usize {
    DEFAULT_VISION_HIDDEN_SIZE
}

const fn default_vision_intermediate_size() -> usize {
    DEFAULT_VISION_INTERMEDIATE_SIZE
}

const fn default_vision_num_heads() -> usize {
    DEFAULT_VISION_NUM_HEADS
}

const fn default_vision_in_channels() -> usize {
    DEFAULT_VISION_IN_CHANNELS
}

const fn default_vision_image_size() -> usize {
    DEFAULT_VISION_IMAGE_SIZE
}

const fn default_vision_patch_size() -> usize {
    DEFAULT_VISION_PATCH_SIZE
}

const fn default_vision_temporal_patch_size() -> usize {
    DEFAULT_VISION_TEMPORAL_PATCH_SIZE
}

const fn default_vision_spatial_merge_size() -> usize {
    DEFAULT_VISION_SPATIAL_MERGE_SIZE
}

const fn default_vision_out_hidden_size() -> usize {
    DEFAULT_VISION_OUT_HIDDEN_SIZE
}

const fn default_vision_projection_intermediate_size() -> usize {
    DEFAULT_VISION_PROJECTION_INTERMEDIATE_SIZE
}

const fn default_vision_attention_bias() -> bool {
    true
}

fn default_vision_hidden_act() -> String {
    HF_HIDDEN_ACT.to_string()
}

const fn default_vision_rope_theta() -> f32 {
    DEFAULT_VISION_ROPE_THETA
}

fn default_vision_rope_type() -> String {
    HF_VISION_ROPE_TYPE.to_string()
}

const fn default_image_token_id() -> u32 {
    DEFAULT_IMAGE_TOKEN_ID
}

const fn default_video_token_id() -> u32 {
    DEFAULT_VIDEO_TOKEN_ID
}

const fn default_image_start_token_id() -> u32 {
    DEFAULT_IMAGE_START_TOKEN_ID
}

const fn default_image_end_token_id() -> u32 {
    DEFAULT_IMAGE_END_TOKEN_ID
}

const fn default_video_start_token_id() -> u32 {
    DEFAULT_VIDEO_START_TOKEN_ID
}

const fn default_video_end_token_id() -> u32 {
    DEFAULT_VIDEO_END_TOKEN_ID
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Glm5NextLayerType {
    #[serde(rename = "linear_attention", alias = "kda")]
    LinearAttention,
    #[serde(
        rename = "mla_attention",
        alias = "dsa",
        alias = "deepseek_sparse_attention"
    )]
    MlaAttention,
}

/// How an MLA layer stores its per-token latent: int8 with an f16 scale per group of 64 (528 B, the default), or f16 (1024 B).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum Glm5NextKvFormat {
    F16,
    #[default]
    I8G64,
}

impl Glm5NextKvFormat {
    /// Bytes one token takes in one MLA layer: the latent plus its share of the pooled index key (f16, 128 wide per 4 tokens).
    pub const fn token_bytes(self) -> usize {
        self.token_bytes_for_dcp(1)
    }

    /// Per-GPU bytes one token takes in one MLA layer under context-parallel degree `dcp_size` (`1` or `2`).
    pub const fn token_bytes_for_dcp(self, dcp_size: usize) -> usize {
        const LATENT_DIM: usize = 512;
        const LATENT_GROUP: usize = 64;
        const POOLED_KEY_BYTES_PER_TOKEN: usize = 128 * 2 / 4;
        let latent = match self {
            Self::F16 => LATENT_DIM * 2,
            Self::I8G64 => LATENT_DIM + LATENT_DIM / LATENT_GROUP * 2,
        };
        let dcp = if dcp_size >= 2 { 2 } else { 1 };
        latent / dcp + POOLED_KEY_BYTES_PER_TOKEN
    }
}

impl std::str::FromStr for Glm5NextKvFormat {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "f16" => Ok(Self::F16),
            "i8g64" => Ok(Self::I8G64),
            other => Err(format!(
                "unknown GLM5 KV format {other:?}, expected f16 or i8g64"
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Glm5NextMlpType {
    Dense,
    Sparse,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Glm5NextConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    #[serde(default)]
    pub nextn_predict_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default = "default_shared_experts")]
    pub n_shared_experts: usize,
    pub n_routed_experts: usize,
    #[serde(default = "default_routed_scaling_factor")]
    pub routed_scaling_factor: f64,
    pub num_experts_per_tok: usize,
    pub first_k_dense_replace: usize,
    #[serde(default = "default_norm_topk_prob")]
    pub norm_topk_prob: bool,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_layer_norm_eps")]
    pub layer_norm_eps: f64,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    #[serde(default)]
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    #[serde(default = "default_kpool_size")]
    pub kpool_size: usize,
    #[serde(default)]
    pub linear_num_heads: usize,
    pub linear_head_dim: usize,
    #[serde(default = "default_conv_kernel")]
    pub linear_conv_kernel_dim: usize,
    #[serde(default = "default_kda_gate_lower_bound")]
    pub kda_gate_lower_bound: f32,
    #[serde(default = "default_mhc_expansion_rate")]
    pub mhc_expansion_rate: usize,
    #[serde(default = "default_mhc_sinkhorn_iters")]
    pub mhc_sinkhorn_iters: usize,
    #[serde(default = "default_mhc_norm_eps")]
    pub mhc_norm_eps: f64,
    #[serde(default = "default_swiglu_limit")]
    pub swiglu_limit: f32,
    #[serde(default = "default_swiglu_limit")]
    pub shared_swiglu_limit: f32,
    #[serde(default = "default_max_position_embeddings")]
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub layer_types: Vec<Glm5NextLayerType>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Glm5NextTpPlan {
    pub world_size: usize,
    pub dcp_size: usize,
    pub mla_tp_world: usize,
    pub kda_tp_world: usize,
    pub moe_ep_islands: usize,
    pub moe_tp_world: usize,
    pub local_routed_experts: usize,
    pub local_attention_heads: usize,
    pub local_kda_heads: usize,
    pub local_kda_conv_dim: usize,
    pub local_dense_intermediate_size: usize,
    pub local_shared_expert_intermediate_size: usize,
    pub local_routed_expert_intermediate_size: usize,
}

impl Glm5NextConfig {
    pub fn qk_head_dim(&self) -> usize {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }

    pub fn effective_linear_num_heads(&self) -> usize {
        if self.linear_num_heads == 0 {
            self.num_attention_heads
        } else {
            self.linear_num_heads
        }
    }

    pub fn kda_conv_dim(&self) -> usize {
        self.effective_linear_num_heads() * self.linear_head_dim
    }

    pub fn mhc_state_floats(&self) -> usize {
        (2 + self.mhc_expansion_rate) * self.mhc_expansion_rate
    }

    pub fn shared_expert_intermediate_size(&self) -> usize {
        self.moe_intermediate_size * self.n_shared_experts.max(1)
    }

    pub fn is_moe_layer(&self, layer_idx: usize) -> bool {
        layer_idx >= self.first_k_dense_replace && self.n_routed_experts > 0
    }

    pub fn layer_type(&self, layer_idx: usize) -> Glm5NextLayerType {
        self.layer_types[layer_idx]
    }

    pub fn num_kda_layers(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|&&t| t == Glm5NextLayerType::LinearAttention)
            .count()
    }

    pub fn num_mla_layers(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|&&t| t == Glm5NextLayerType::MlaAttention)
            .count()
    }

    pub fn validate(&self) -> Result<()> {
        if self.vocab_size == 0 || self.hidden_size == 0 || self.num_hidden_layers == 0 {
            bail!("GLM5-Next dimensions must be non-zero");
        }
        if self.layer_types.len() != self.num_hidden_layers {
            bail!(
                "GLM5-Next `layer_types` length {} does not match `num_hidden_layers` {}",
                self.layer_types.len(),
                self.num_hidden_layers
            );
        }
        if self.num_attention_heads == 0 || self.effective_linear_num_heads() == 0 {
            bail!("GLM5-Next attention head counts must be non-zero");
        }
        if self.linear_head_dim == 0 || self.linear_conv_kernel_dim < 2 {
            bail!("GLM5-Next KDA head_dim must be non-zero and conv_kernel >= 2");
        }
        if self.kda_gate_lower_bound >= 0.0 {
            bail!(
                "GLM5-Next `kda_gate_lower_bound` ({}) must be negative",
                self.kda_gate_lower_bound
            );
        }
        if self.q_lora_rank == 0
            || self.kv_lora_rank == 0
            || self.qk_nope_head_dim == 0
            || self.v_head_dim == 0
        {
            bail!("GLM5-Next MLA dimensions must be non-zero");
        }
        if self.qk_rope_head_dim != 0 {
            bail!(
                "GLM5-Next MLA is NoPE-only (`qk_rope_head_dim == 0`), got {}",
                self.qk_rope_head_dim
            );
        }
        if self.index_n_heads == 0 || self.index_head_dim == 0 || self.kpool_size == 0 {
            bail!("GLM5-Next indexer dimensions must be non-zero");
        }
        if !self.index_topk.is_multiple_of(self.kpool_size) {
            bail!(
                "GLM5-Next `index_topk` ({}) must be divisible by `kpool_size` ({})",
                self.index_topk,
                self.kpool_size
            );
        }
        if self.mhc_expansion_rate == 0 || self.mhc_sinkhorn_iters == 0 {
            bail!("GLM5-Next mHC expansion_rate and sinkhorn_iters must be non-zero");
        }
        if self.num_hidden_layers > self.first_k_dense_replace {
            if self.n_routed_experts == 0 || self.num_experts_per_tok == 0 {
                bail!("GLM5-Next MoE layers require non-zero routed experts and top-k");
            }
            if self.num_experts_per_tok > self.n_routed_experts {
                bail!(
                    "GLM5-Next `num_experts_per_tok` ({}) exceeds `n_routed_experts` ({})",
                    self.num_experts_per_tok,
                    self.n_routed_experts
                );
            }
        }
        if self.swiglu_limit <= 0.0 || self.shared_swiglu_limit <= 0.0 {
            bail!("GLM5-Next SwiGLU clamp limits must be positive");
        }
        Ok(())
    }

    pub fn tp_plan(&self, world_size: usize) -> Result<Glm5NextTpPlan> {
        self.hierarchical_tp_plan(world_size, false, false)
    }

    pub fn hierarchical_tp_plan(
        &self,
        world_size: usize,
        mla_dcp2: bool,
        moe_hybrid_ep2: bool,
    ) -> Result<Glm5NextTpPlan> {
        self.hierarchical_tp_plan_with(world_size, mla_dcp2, moe_hybrid_ep2, false)
    }

    pub fn hierarchical_tp_plan_with(
        &self,
        world_size: usize,
        mla_dcp2: bool,
        moe_hybrid_ep2: bool,
        attn_island_tp4: bool,
    ) -> Result<Glm5NextTpPlan> {
        self.validate()?;
        if world_size == 0 {
            bail!("TP world_size must be non-zero");
        }
        let use_dcp2 = mla_dcp2 && world_size == 8;
        let use_attn_island_tp4 = attn_island_tp4 && world_size == 8 && !use_dcp2;
        let use_ep2 = moe_hybrid_ep2 && world_size == 8;
        let dcp_size = if use_dcp2 { 2 } else { 1 };
        let mla_tp_world = if use_attn_island_tp4 {
            4
        } else {
            world_size / dcp_size
        };
        let kda_tp_world = if use_attn_island_tp4 { 4 } else { world_size };
        let moe_ep_islands = if use_ep2 { 2 } else { 1 };
        let moe_tp_world = world_size / moe_ep_islands;
        let kda_heads = self.effective_linear_num_heads();
        if !self.num_attention_heads.is_multiple_of(mla_tp_world) {
            bail!(
                "GLM5-Next `num_attention_heads` ({}) is not divisible by TP world_size ({mla_tp_world})",
                self.num_attention_heads
            );
        }
        if !kda_heads.is_multiple_of(kda_tp_world) {
            bail!(
                "GLM5-Next `linear_num_heads` ({kda_heads}) is not divisible by TP world_size ({kda_tp_world})"
            );
        }
        if !self.intermediate_size.is_multiple_of(world_size) {
            bail!(
                "GLM5-Next `intermediate_size` ({}) is not divisible by TP world_size ({world_size})",
                self.intermediate_size
            );
        }
        let shared_inter = self.shared_expert_intermediate_size();
        if !shared_inter.is_multiple_of(world_size) {
            bail!(
                "GLM5-Next shared expert intermediate size ({shared_inter}) is not divisible by TP world_size ({world_size})"
            );
        }
        if !self.n_routed_experts.is_multiple_of(moe_ep_islands) {
            bail!(
                "GLM5-Next `n_routed_experts` ({}) is not divisible by EP islands ({moe_ep_islands})",
                self.n_routed_experts
            );
        }
        if !self.moe_intermediate_size.is_multiple_of(moe_tp_world) {
            bail!(
                "GLM5-Next `moe_intermediate_size` ({}) is not divisible by TP world_size ({moe_tp_world})",
                self.moe_intermediate_size
            );
        }
        let local_kda_heads = kda_heads / kda_tp_world;
        Ok(Glm5NextTpPlan {
            world_size,
            dcp_size,
            mla_tp_world,
            kda_tp_world,
            moe_ep_islands,
            moe_tp_world,
            local_routed_experts: self.n_routed_experts / moe_ep_islands,
            local_attention_heads: self.num_attention_heads / mla_tp_world,
            local_kda_heads,
            local_kda_conv_dim: local_kda_heads * self.linear_head_dim,
            local_dense_intermediate_size: self.intermediate_size / world_size,
            local_shared_expert_intermediate_size: shared_inter / world_size,
            local_routed_expert_intermediate_size: self.moe_intermediate_size / moe_tp_world,
        })
    }
}

#[derive(Debug, Deserialize)]
struct HfLinearAttnConfig {
    num_heads: usize,
    head_dim: usize,
    short_conv_kernel_size: usize,
    #[serde(alias = "lower_bound")]
    gate_lower_bound: f32,
    #[serde(default)]
    kda_layers: Vec<usize>,
    #[serde(default)]
    full_attn_layers: Vec<usize>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum HfTokenIds {
    One(u32),
    Many(Vec<u32>),
}

#[derive(Debug, Deserialize)]
struct HfTextConfig {
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    moe_intermediate_size: usize,
    num_hidden_layers: usize,
    #[serde(default)]
    num_nextn_predict_layers: usize,
    num_attention_heads: usize,
    #[serde(default = "default_shared_experts")]
    n_shared_experts: usize,
    n_routed_experts: usize,
    #[serde(default = "default_routed_scaling_factor")]
    routed_scaling_factor: f64,
    num_experts_per_tok: usize,
    first_k_dense_replace: usize,
    #[serde(default = "default_norm_topk_prob")]
    norm_topk_prob: bool,
    #[serde(default = "default_rms_norm_eps")]
    rms_norm_eps: f64,
    q_lora_rank: usize,
    kv_lora_rank: usize,
    qk_nope_head_dim: usize,
    #[serde(default)]
    qk_rope_head_dim: usize,
    v_head_dim: usize,
    #[serde(default)]
    mla_use_nope: bool,
    index_n_heads: usize,
    index_head_dim: usize,
    index_topk: usize,
    #[serde(default = "default_kpool_size")]
    index_kpool: usize,
    #[serde(default)]
    index_kpool_compress: bool,
    #[serde(default)]
    index_kpool_always_select_tail: bool,
    #[serde(default)]
    indexer_types: Vec<String>,
    linear_attn_config: HfLinearAttnConfig,
    #[serde(default = "default_mhc_expansion_rate")]
    hc_mult: usize,
    #[serde(default = "default_mhc_sinkhorn_iters")]
    hc_sinkhorn_iters: usize,
    #[serde(default = "default_mhc_norm_eps")]
    hc_eps: f64,
    #[serde(default)]
    mhc: bool,
    swiglu_limit: Option<f32>,
    #[serde(default = "default_max_position_embeddings")]
    max_position_embeddings: usize,
    #[serde(default)]
    tie_word_embeddings: bool,
    layer_types: Vec<Glm5NextLayerType>,
    mlp_layer_types: Vec<Glm5NextMlpType>,
    scoring_func: String,
    topk_method: String,
    #[serde(default)]
    n_group: usize,
    #[serde(default)]
    topk_group: usize,
    hidden_act: String,
    eos_token_id: Option<HfTokenIds>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Glm5NextVisionRopeParameters {
    #[serde(default = "default_vision_rope_type")]
    pub rope_type: String,
    #[serde(default = "default_vision_rope_theta")]
    pub rope_theta: f32,
}

impl Default for Glm5NextVisionRopeParameters {
    fn default() -> Self {
        Self {
            rope_type: default_vision_rope_type(),
            rope_theta: DEFAULT_VISION_ROPE_THETA,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Glm5NextVisionConfig {
    #[serde(default = "default_vision_depth")]
    pub depth: usize,
    #[serde(default = "default_vision_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_vision_intermediate_size")]
    pub intermediate_size: usize,
    #[serde(default = "default_vision_num_heads")]
    pub num_heads: usize,
    #[serde(default = "default_vision_attention_bias")]
    pub attention_bias: bool,
    #[serde(default = "default_vision_in_channels")]
    pub in_channels: usize,
    #[serde(default = "default_vision_image_size")]
    pub image_size: usize,
    #[serde(default = "default_vision_patch_size")]
    pub patch_size: usize,
    #[serde(default = "default_vision_temporal_patch_size")]
    pub temporal_patch_size: usize,
    #[serde(default = "default_vision_spatial_merge_size")]
    pub spatial_merge_size: usize,
    #[serde(default = "default_vision_out_hidden_size")]
    pub out_hidden_size: usize,
    #[serde(default = "default_vision_projection_intermediate_size")]
    pub projection_intermediate_size: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_swiglu_limit")]
    pub swiglu_limit: f32,
    #[serde(default = "default_vision_hidden_act")]
    pub hidden_act: String,
    #[serde(default)]
    pub rope_parameters: Glm5NextVisionRopeParameters,
}

impl Glm5NextVisionConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }

    pub fn rope_theta(&self) -> f32 {
        self.rope_parameters.rope_theta
    }

    pub fn validate(&self, text_hidden_size: usize) -> Result<()> {
        if self.depth == 0
            || self.hidden_size == 0
            || self.intermediate_size == 0
            || self.num_heads == 0
            || self.patch_size == 0
            || self.temporal_patch_size == 0
            || self.spatial_merge_size == 0
            || self.projection_intermediate_size == 0
        {
            bail!("GLM-5.3 vision dimensions must be non-zero");
        }
        if !self.hidden_size.is_multiple_of(self.num_heads) {
            bail!(
                "GLM-5.3 vision `hidden_size` ({}) must be divisible by `num_heads` ({})",
                self.hidden_size,
                self.num_heads
            );
        }
        if !self.head_dim().is_multiple_of(4) {
            bail!(
                "GLM-5.3 vision `head_dim` ({}) must be divisible by 4 for 2D axial RoPE",
                self.head_dim()
            );
        }
        if self.in_channels != DEFAULT_VISION_IN_CHANNELS {
            bail!(
                "GLM-5.3 vision `in_channels` must be {DEFAULT_VISION_IN_CHANNELS}, got {}",
                self.in_channels
            );
        }
        if self.hidden_act != HF_HIDDEN_ACT {
            bail!(
                "GLM-5.3 vision `hidden_act` must be `{HF_HIDDEN_ACT}`, got `{}`",
                self.hidden_act
            );
        }
        if self.rope_parameters.rope_type != HF_VISION_ROPE_TYPE {
            bail!(
                "GLM-5.3 vision `rope_type` must be `{HF_VISION_ROPE_TYPE}`, got `{}`",
                self.rope_parameters.rope_type
            );
        }
        if self.out_hidden_size != text_hidden_size {
            bail!(
                "GLM-5.3 vision `out_hidden_size` ({}) does not match text `hidden_size` ({text_hidden_size})",
                self.out_hidden_size
            );
        }
        if self.swiglu_limit <= 0.0 {
            bail!("GLM-5.3 vision `swiglu_limit` must be positive");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Glm5NextVisionTokens {
    pub image_token_id: u32,
    pub video_token_id: u32,
    pub image_start_token_id: u32,
    pub image_end_token_id: u32,
    pub video_start_token_id: u32,
    pub video_end_token_id: u32,
}

impl Default for Glm5NextVisionTokens {
    fn default() -> Self {
        Self {
            image_token_id: DEFAULT_IMAGE_TOKEN_ID,
            video_token_id: DEFAULT_VIDEO_TOKEN_ID,
            image_start_token_id: DEFAULT_IMAGE_START_TOKEN_ID,
            image_end_token_id: DEFAULT_IMAGE_END_TOKEN_ID,
            video_start_token_id: DEFAULT_VIDEO_START_TOKEN_ID,
            video_end_token_id: DEFAULT_VIDEO_END_TOKEN_ID,
        }
    }
}

#[derive(Debug, Deserialize)]
struct HfRootConfig {
    text_config: HfTextConfig,
    vision_config: Option<Glm5NextVisionConfig>,
    #[serde(default = "default_image_token_id")]
    image_token_id: u32,
    #[serde(default = "default_video_token_id")]
    video_token_id: u32,
    #[serde(default = "default_image_start_token_id")]
    image_start_token_id: u32,
    #[serde(default = "default_image_end_token_id")]
    image_end_token_id: u32,
    #[serde(default = "default_video_start_token_id")]
    video_start_token_id: u32,
    #[serde(default = "default_video_end_token_id")]
    video_end_token_id: u32,
    quantization_config: Option<serde_json::Value>,
}

/// A Hugging Face `config.json` of GLM-5.3 (`Glm5NextForConditionalGeneration`): the text model as
/// [`Glm5NextConfig`] plus the checkpoint facts it has no field for.
#[derive(Debug, Clone)]
pub struct Glm5NextHfConfig {
    pub model: Glm5NextConfig,
    pub vision: Option<Glm5NextVisionConfig>,
    pub vision_tokens: Glm5NextVisionTokens,
    pub mlp_layer_types: Vec<Glm5NextMlpType>,
    pub index_kpool_compress: bool,
    pub index_kpool_always_select_tail: bool,
    pub eos_token_ids: Vec<u32>,
    pub quantization: Option<QuantizedConfig>,
}

impl Glm5NextHfConfig {
    pub fn from_json(json: &str) -> Result<Self> {
        let root: HfRootConfig =
            serde_json::from_str(json).context("parsing the GLM-5.3 HF config.json")?;
        let quantization = root
            .quantization_config
            .map(serde_json::from_value::<QuantizedConfig>)
            .transpose()
            .context("parsing `quantization_config`")?;
        let vision_tokens = Glm5NextVisionTokens {
            image_token_id: root.image_token_id,
            video_token_id: root.video_token_id,
            image_start_token_id: root.image_start_token_id,
            image_end_token_id: root.image_end_token_id,
            video_start_token_id: root.video_start_token_id,
            video_end_token_id: root.video_end_token_id,
        };
        Self::from_parts(
            root.text_config,
            root.vision_config,
            vision_tokens,
            quantization,
        )
    }

    pub fn from_file(path: &std::path::Path) -> Result<Self> {
        let json =
            std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        Self::from_json(&json)
    }

    fn from_parts(
        t: HfTextConfig,
        vision: Option<Glm5NextVisionConfig>,
        vision_tokens: Glm5NextVisionTokens,
        quantization: Option<QuantizedConfig>,
    ) -> Result<Self> {
        if t.scoring_func != HF_SCORING_FUNC || t.topk_method != HF_TOPK_METHOD {
            bail!(
                "GLM-5.3 routing must be `{HF_SCORING_FUNC}` scores with `{HF_TOPK_METHOD}`, got `{}` / `{}`",
                t.scoring_func,
                t.topk_method
            );
        }
        if t.n_group > 1 || t.topk_group > 1 {
            bail!(
                "GLM-5.3 grouped routing (n_group={}, topk_group={}) is not supported",
                t.n_group,
                t.topk_group
            );
        }
        if t.hidden_act != HF_HIDDEN_ACT {
            bail!(
                "GLM-5.3 activation must be `{HF_HIDDEN_ACT}`, got `{}`",
                t.hidden_act
            );
        }
        if !t.mhc {
            bail!("GLM-5.3 configs without mHC are not supported");
        }
        if !t.mla_use_nope || t.qk_rope_head_dim != 0 {
            bail!("GLM-5.3 MLA must be NoPE (`mla_use_nope` with qk_rope_head_dim 0)");
        }
        if !t.index_kpool_compress || !t.index_kpool_always_select_tail {
            bail!("GLM-5.3 indexer must compress the kpool and always select the tail pool");
        }
        if let Some(kind) = t.indexer_types.iter().find(|kind| *kind != HF_FULL_INDEXER) {
            bail!("GLM-5.3 indexer type `{kind}` is not supported");
        }
        let n = t.num_hidden_layers;
        if t.layer_types.len() != n || t.mlp_layer_types.len() != n {
            bail!(
                "GLM-5.3 `layer_types` ({}) and `mlp_layer_types` ({}) must have {n} entries",
                t.layer_types.len(),
                t.mlp_layer_types.len()
            );
        }
        let la = &t.linear_attn_config;
        for (idx, &kind) in t.layer_types.iter().enumerate() {
            let listed_kda = la.kda_layers.contains(&idx);
            let listed_full = la.full_attn_layers.contains(&idx);
            let consistent = match kind {
                Glm5NextLayerType::LinearAttention => {
                    !listed_full && (listed_kda || la.kda_layers.is_empty())
                }
                Glm5NextLayerType::MlaAttention => {
                    !listed_kda && (listed_full || la.full_attn_layers.is_empty())
                }
            };
            if !consistent {
                bail!("GLM-5.3 layer {idx} is {kind:?} in `layer_types` but not in `linear_attn_config`");
            }
        }
        for (idx, &mlp) in t.mlp_layer_types.iter().enumerate() {
            let dense = idx < t.first_k_dense_replace;
            if dense != (mlp == Glm5NextMlpType::Dense) {
                bail!(
                    "GLM-5.3 layer {idx} MLP is {mlp:?}, but `first_k_dense_replace` is {}",
                    t.first_k_dense_replace
                );
            }
        }
        // No configured limit means the unclamped SwiGLU.
        let swiglu_limit = t.swiglu_limit.unwrap_or(f32::INFINITY);
        let eos_token_ids = match t.eos_token_id {
            Some(HfTokenIds::One(id)) => vec![id],
            Some(HfTokenIds::Many(ids)) => ids,
            None => Vec::new(),
        };
        let model = Glm5NextConfig {
            vocab_size: t.vocab_size,
            hidden_size: t.hidden_size,
            intermediate_size: t.intermediate_size,
            moe_intermediate_size: t.moe_intermediate_size,
            num_hidden_layers: n,
            nextn_predict_layers: t.num_nextn_predict_layers,
            num_attention_heads: t.num_attention_heads,
            n_shared_experts: t.n_shared_experts,
            n_routed_experts: t.n_routed_experts,
            routed_scaling_factor: t.routed_scaling_factor,
            num_experts_per_tok: t.num_experts_per_tok,
            first_k_dense_replace: t.first_k_dense_replace,
            norm_topk_prob: t.norm_topk_prob,
            rms_norm_eps: t.rms_norm_eps,
            layer_norm_eps: DEFAULT_LAYER_NORM_EPS,
            q_lora_rank: t.q_lora_rank,
            kv_lora_rank: t.kv_lora_rank,
            qk_nope_head_dim: t.qk_nope_head_dim,
            qk_rope_head_dim: t.qk_rope_head_dim,
            v_head_dim: t.v_head_dim,
            index_n_heads: t.index_n_heads,
            index_head_dim: t.index_head_dim,
            index_topk: t.index_topk,
            kpool_size: t.index_kpool,
            linear_num_heads: la.num_heads,
            linear_head_dim: la.head_dim,
            linear_conv_kernel_dim: la.short_conv_kernel_size,
            kda_gate_lower_bound: la.gate_lower_bound,
            mhc_expansion_rate: t.hc_mult,
            mhc_sinkhorn_iters: t.hc_sinkhorn_iters,
            mhc_norm_eps: t.hc_eps,
            swiglu_limit,
            shared_swiglu_limit: swiglu_limit,
            max_position_embeddings: t.max_position_embeddings,
            tie_word_embeddings: t.tie_word_embeddings,
            layer_types: t.layer_types,
        };
        model.validate()?;
        if let Some(v) = &vision {
            v.validate(model.hidden_size)?;
        }
        Ok(Self {
            model,
            vision,
            vision_tokens,
            mlp_layer_types: t.mlp_layer_types,
            index_kpool_compress: t.index_kpool_compress,
            index_kpool_always_select_tail: t.index_kpool_always_select_tail,
            eos_token_ids,
            quantization,
        })
    }

    /// Attention type of `layer_idx`, the MTP layers past `num_hidden_layers` included.
    pub fn layer_type(&self, layer_idx: usize) -> Glm5NextLayerType {
        self.model
            .layer_types
            .get(layer_idx)
            .copied()
            .unwrap_or(GLM5_MTP_LAYER_TYPE)
    }
}

/// GLM-5.3-Flash as its HF checkpoint configures it, for tests and benches without the checkpoint at hand.
#[cfg(test)]
pub(crate) fn glm53_flash_config() -> Glm5NextConfig {
    let layer_types = (0..45)
        .map(|i| {
            if i % 4 == 3 {
                Glm5NextLayerType::MlaAttention
            } else {
                Glm5NextLayerType::LinearAttention
            }
        })
        .collect();
    Glm5NextConfig {
        vocab_size: 154_880,
        hidden_size: 4096,
        intermediate_size: 12_288,
        moe_intermediate_size: 2048,
        num_hidden_layers: 45,
        nextn_predict_layers: 1,
        num_attention_heads: 64,
        n_shared_experts: 1,
        n_routed_experts: 288,
        routed_scaling_factor: 2.5,
        num_experts_per_tok: 8,
        first_k_dense_replace: 3,
        norm_topk_prob: true,
        rms_norm_eps: 1e-5,
        layer_norm_eps: 1e-6,
        q_lora_rank: 1536,
        kv_lora_rank: 512,
        qk_nope_head_dim: 256,
        qk_rope_head_dim: 0,
        v_head_dim: 256,
        index_n_heads: 32,
        index_head_dim: 128,
        index_topk: 2048,
        kpool_size: 4,
        linear_num_heads: 64,
        linear_head_dim: 128,
        linear_conv_kernel_dim: 4,
        kda_gate_lower_bound: -5.0,
        mhc_expansion_rate: 4,
        mhc_sinkhorn_iters: 20,
        mhc_norm_eps: 1e-6,
        swiglu_limit: 10.0,
        shared_swiglu_limit: 10.0,
        max_position_embeddings: 1_048_576,
        tie_word_embeddings: false,
        layer_types,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HF_CONFIG_PATH: &str = "/models/GLM-5.3-Flash-NVFP4-caca4e6a/config.json";
    const KDA_LAYERS: usize = 34;
    const MLA_LAYERS: usize = 11;
    const LAST_LAYER: usize = 44;
    const MTP_LAYER: usize = 45;

    #[test]
    fn tp4_plan_divides_glm5_flash_dimensions() -> Result<()> {
        let cfg = glm53_flash_config();
        let plan = cfg.tp_plan(4)?;
        assert_eq!(plan.local_attention_heads, 16);
        assert_eq!(plan.local_kda_heads, 16);
        assert_eq!(plan.local_kda_conv_dim, 2048);
        assert_eq!(plan.local_dense_intermediate_size, 3072);
        assert_eq!(plan.local_shared_expert_intermediate_size, 512);
        assert_eq!(plan.local_routed_expert_intermediate_size, 512);
        assert_eq!(
            cfg.layer_type(LAST_LAYER),
            Glm5NextLayerType::LinearAttention
        );
        assert_eq!(cfg.num_kda_layers(), KDA_LAYERS);
        assert_eq!(cfg.num_mla_layers(), MLA_LAYERS);
        Ok(())
    }

    #[test]
    fn tp8_plan_and_index_sharding_unlock_all_glm53_flash_dimensions() -> Result<()> {
        use crate::models::glm5_next::{
            mla::index_plan::{IndexRoute, IndexSharding, IndexStep},
            moe_nvfp4::prefill_plan::PrefillShape,
            tuning::{IndexDecode, IndexShard},
        };

        let cfg = glm53_flash_config();
        let plan = cfg.tp_plan(8)?;
        assert_eq!(plan.world_size, 8);
        assert_eq!(plan.local_attention_heads, 8);
        assert_eq!(plan.local_kda_heads, 8);
        assert_eq!(plan.local_kda_conv_dim, 1024);
        assert_eq!(plan.local_dense_intermediate_size, 1536);
        assert_eq!(plan.local_shared_expert_intermediate_size, 256);
        assert_eq!(plan.local_routed_expert_intermediate_size, 256);
        assert_eq!(cfg.vocab_size % 8, 0);
        assert_eq!(cfg.vocab_size / 8, 19_360);
        assert_eq!((cfg.vocab_size / 8) % 8, 0);
        assert_eq!(cfg.index_n_heads % 8, 0);
        assert_eq!(cfg.index_n_heads / 8, 4);

        let moe_prefill = PrefillShape {
            tokens: 128,
            topk: cfg.num_experts_per_tok,
            experts: cfg.n_routed_experts,
            hidden: cfg.hidden_size,
            inter: plan.local_routed_expert_intermediate_size,
        };
        assert!(moe_prefill.supported());

        // Single-row long-context decode splits pools across all 8 ranks at 256K and 512K.
        for past in [262_143usize, 524_287usize] {
            let s0 = IndexSharding::new(0, 8, IndexShard::Rows, IndexDecode::Sharded);
            let route = s0.route(IndexStep {
                batch: 1,
                tokens: 1,
                past,
                verify: false,
            });
            assert!(matches!(route, IndexRoute::PoolShards(_)), "past={past}");
        }

        // Prefill row-sharing partitions 64 rows cleanly across all 8 ranks.
        let mut covered = Vec::new();
        for rank in 0..8 {
            let sh = IndexSharding::new(rank, 8, IndexShard::Rows, IndexDecode::Sharded);
            let route = sh.route(IndexStep {
                batch: 1,
                tokens: 64,
                past: 16_384,
                verify: false,
            });
            let IndexRoute::RowShares(shares) = route else {
                panic!("expected RowShares for rank {rank}, got {route:?}");
            };
            assert_eq!(shares.share(), 8);
            let (front, back) = shares.halves_of_rank(rank);
            covered.extend(front);
            covered.extend(back);
        }
        covered.sort_unstable();
        assert_eq!(covered, (0..64).collect::<Vec<_>>());
        Ok(())
    }

    #[test]
    fn hf_config_json_parses_into_the_glm53_flash_config() -> Result<()> {
        let path = std::path::Path::new(HF_CONFIG_PATH);
        if !path.exists() {
            eprintln!("skipping: {HF_CONFIG_PATH} is not here");
            return Ok(());
        }
        let hf = Glm5NextHfConfig::from_file(path)?;
        assert_eq!(hf.model, glm53_flash_config());
        assert_eq!(
            hf.model.layer_type(LAST_LAYER),
            Glm5NextLayerType::LinearAttention
        );
        assert_eq!(hf.layer_type(MTP_LAYER), Glm5NextLayerType::MlaAttention);
        assert_eq!(hf.mlp_layer_types.len(), hf.model.num_hidden_layers);
        for (idx, &mlp) in hf.mlp_layer_types.iter().enumerate() {
            assert_eq!(mlp == Glm5NextMlpType::Sparse, hf.model.is_moe_layer(idx));
        }
        assert!(hf.index_kpool_compress && hf.index_kpool_always_select_tail);
        assert_eq!(hf.eos_token_ids, vec![154_820, 154_827, 154_829]);
        assert!(matches!(
            hf.quantization,
            Some(QuantizedConfig::ModelOpt { .. })
        ));
        let quant = hf.quantization.as_ref().unwrap();
        let expert = quant.resolve_checkpoint("model.layers.3.mlp.experts.7.gate_proj")?;
        assert!(matches!(
            expert,
            Some(mistralrs_quant::CheckpointLinearSpec::Nvfp4(_))
        ));
        for dense in [
            "model.layers.3.mlp.shared_experts.gate_proj",
            "model.layers.0.mlp.down_proj",
            "model.layers.3.self_attn.q_b_proj",
            "lm_head",
        ] {
            assert!(quant.resolve_checkpoint(dense)?.is_none(), "{dense}");
        }
        for world in [1, 2, 4, 8] {
            hf.model.tp_plan(world)?;
        }
        let vision = hf.vision.expect("GLM-5.3 checkpoint vision_config");
        assert_eq!(vision.depth, 24);
        assert_eq!(vision.hidden_size, 1024);
        assert_eq!(vision.num_heads, 16);
        assert_eq!(vision.out_hidden_size, 4096);
        assert_eq!(vision.projection_intermediate_size, 10_240);
        assert_eq!(vision.rope_theta(), 10_000.0);
        assert_eq!(hf.vision_tokens, Glm5NextVisionTokens::default());
        Ok(())
    }

    #[test]
    fn hf_text_config_rejects_a_mismatched_mlp_layout() {
        let mut layers = vec!["\"dense\""; 3];
        layers.extend(vec!["\"sparse\""; 42]);
        layers[3] = "\"dense\"";
        let kinds = (0..45)
            .map(|i| {
                if i % 4 == 3 {
                    "\"deepseek_sparse_attention\""
                } else {
                    "\"linear_attention\""
                }
            })
            .collect::<Vec<_>>()
            .join(",");
        let json = format!(
            r#"{{"text_config": {{"vocab_size": 154880, "hidden_size": 4096, "intermediate_size": 12288,
            "moe_intermediate_size": 2048, "num_hidden_layers": 45, "num_attention_heads": 64,
            "n_routed_experts": 288, "num_experts_per_tok": 8, "first_k_dense_replace": 3,
            "q_lora_rank": 1536, "kv_lora_rank": 512, "qk_nope_head_dim": 256, "v_head_dim": 256,
            "mla_use_nope": true, "index_n_heads": 32, "index_head_dim": 128, "index_topk": 2048,
            "index_kpool_compress": true, "index_kpool_always_select_tail": true, "mhc": true,
            "linear_attn_config": {{"num_heads": 64, "head_dim": 128, "short_conv_kernel_size": 4,
            "gate_lower_bound": -5.0}}, "layer_types": [{kinds}], "mlp_layer_types": [{}],
            "scoring_func": "sigmoid", "topk_method": "noaux_tc", "hidden_act": "silu"}}}}"#,
            layers.join(",")
        );
        let err = Glm5NextHfConfig::from_json(&json).unwrap_err().to_string();
        assert!(err.contains("layer 3 MLP is Dense"), "{err}");
    }

    #[test]
    fn hierarchical_tp8_plan_and_dcp2_kv_bytes_cut_mla_latent_by_half() -> Result<()> {
        let cfg = glm53_flash_config();
        let flat = cfg.tp_plan(8)?;
        assert_eq!(flat.dcp_size, 1);
        assert_eq!(flat.mla_tp_world, 8);
        assert_eq!(flat.local_attention_heads, 8);
        assert_eq!(flat.moe_ep_islands, 1);
        assert_eq!(flat.moe_tp_world, 8);
        assert_eq!(flat.local_routed_experts, 288);
        assert_eq!(flat.local_routed_expert_intermediate_size, 256);
        assert_eq!(flat.local_shared_expert_intermediate_size, 256);

        let htp = cfg.hierarchical_tp_plan(8, true, true)?;
        assert_eq!(htp.dcp_size, 2);
        assert_eq!(htp.mla_tp_world, 4);
        assert_eq!(htp.local_attention_heads, 16);
        assert_eq!(htp.moe_ep_islands, 2);
        assert_eq!(htp.moe_tp_world, 4);
        assert_eq!(htp.local_routed_experts, 144);
        assert_eq!(htp.local_routed_expert_intermediate_size, 512);
        assert_eq!(htp.local_shared_expert_intermediate_size, 256);
        assert_eq!(htp.local_kda_heads, 8);

        assert_eq!(Glm5NextKvFormat::F16.token_bytes_for_dcp(1), 1088);
        assert_eq!(Glm5NextKvFormat::F16.token_bytes_for_dcp(2), 576);
        assert_eq!(Glm5NextKvFormat::I8G64.token_bytes_for_dcp(1), 592);
        assert_eq!(Glm5NextKvFormat::I8G64.token_bytes_for_dcp(2), 328);

        let scores = [0.7f32, -1.2, 2.1, 0.3, -0.4, 1.8, 0.9, -0.1, 1.4, 0.2];
        let vals = [1.5f32, -0.8, 0.4, 2.2, -1.1, 0.9, -0.3, 1.7, 0.6, -0.5];
        let log2_e = std::f32::consts::LOG2_E;
        for live in [3usize, 4, 5, 8, 10] {
            let s_all = &scores[..live];
            let v_all = &vals[..live];
            let m_ref = s_all
                .iter()
                .fold(f32::NEG_INFINITY, |a, &x| a.max(x * log2_e));
            let mut l_ref = 0.0f32;
            let mut acc_ref = 0.0f32;
            for (&s, &v) in s_all.iter().zip(v_all.iter()) {
                let p = (s * log2_e - m_ref).exp2();
                l_ref += p;
                acc_ref += p * v;
            }
            let want = acc_ref / l_ref;

            let island_part = |dcp_rank: usize| -> (f32, f32, f32) {
                let mut m = f32::NEG_INFINITY;
                for (tok, &s) in s_all.iter().enumerate() {
                    if ((tok / 4) & 1) == dcp_rank {
                        m = m.max(s * log2_e);
                    }
                }
                if !m.is_finite() {
                    return (f32::NEG_INFINITY, 0.0, 0.0);
                }
                let mut l = 0.0f32;
                let mut acc = 0.0f32;
                for (tok, (&s, &v)) in s_all.iter().zip(v_all.iter()).enumerate() {
                    if ((tok / 4) & 1) == dcp_rank {
                        let p = (s * log2_e - m).exp2();
                        l += p;
                        acc += p * v;
                    }
                }
                (m, l, acc / l)
            };
            let (m0, l0, o0) = island_part(0);
            let (m1, l1, o1) = island_part(1);
            let (w0, w1) = if l0 <= 0.0 {
                (0.0, 1.0)
            } else if l1 <= 0.0 {
                (1.0, 0.0)
            } else {
                let m_max = m0.max(m1);
                let u0 = l0 * (m0 - m_max).exp2();
                let u1 = l1 * (m1 - m_max).exp2();
                let inv = 1.0 / (u0 + u1);
                (u0 * inv, u1 * inv)
            };
            let got = w0 * o0 + w1 * o1;
            assert!((got - want).abs() <= 1e-6, "live={live}: {got} vs {want}");
        }
        Ok(())
    }

    #[test]
    fn attn_island_tp4_plan_mirrors_kda_and_mla_across_islands() -> Result<()> {
        let cfg = glm53_flash_config();
        let mirrored = cfg.hierarchical_tp_plan_with(8, false, true, true)?;
        assert_eq!(mirrored.dcp_size, 1);
        assert_eq!(mirrored.mla_tp_world, 4);
        assert_eq!(mirrored.kda_tp_world, 4);
        assert_eq!(mirrored.local_attention_heads, 16);
        assert_eq!(mirrored.local_kda_heads, 16);
        assert_eq!(mirrored.local_kda_conv_dim, 2048);
        assert_eq!(mirrored.moe_ep_islands, 2);
        assert_eq!(mirrored.moe_tp_world, 4);

        // Explicit DCP=2 keeps KDA at TP8 while MLA uses 4x2 DCP.
        let dcp_overrides = cfg.hierarchical_tp_plan_with(8, true, true, true)?;
        assert_eq!(dcp_overrides.dcp_size, 2);
        assert_eq!(dcp_overrides.mla_tp_world, 4);
        assert_eq!(dcp_overrides.kda_tp_world, 8);
        assert_eq!(dcp_overrides.local_attention_heads, 16);
        assert_eq!(dcp_overrides.local_kda_heads, 8);
        Ok(())
    }
}
