//! SM70 V100 DFlash2 block-diffusion drafter for Qwen3.8-Flash-Next and Qwen4-35B-A3B.
//! Reuses `v100::glm5_drafter` (W8 mma.m8n8k4, fused conv+add+norm, WMMA windowed block attention) and
//! `v100::glm5_drafter_select` (sharded top-16 pack/merge and device bilinear selector walk), running
//! TP4 inside each NVLink2 island (mirrored under HTP8 with zero cross-island traffic).

use std::{
    collections::{HashMap, VecDeque},
    path::Path,
    ptr::NonNull,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex,
    },
};

use candle_core::{
    cuda_backend::cudarc::driver::{
        result::memcpy_dtod_async,
        sys::{self as cu_sys, CUstreamCaptureMode},
        CudaEvent, CudaStream, PinnedHostSlice,
    },
    safetensors::MmapedSafetensors,
    DType, Device, IndexOp, Result, Tensor,
};
use mistralrs_quant::{distributed::SumAllReduce, Comm, QuantMethod, V100GatherPeers};
use rand::Rng;
use rand_isaac::Isaac64Rng;
use rayon::prelude::*;
use serde::Deserialize;

use crate::{
    cuda::{
        qwen4_exp::dev_ptr,
        speculative_rejection::{
            SPARSE_REJECTION_MAX_Q_WIDTH, SPARSE_REJECTION_OUTCOME_WIDTH,
            SPARSE_REJECTION_STATUS_OK,
        },
    },
    pipeline::cuda_graph::{
        self, disable_event_tracking_for_capture, end_cuda_capture_discard,
        prepare_cuda_graph_memory_pool, restore_event_tracking_after_capture, B1SpecResidentReady,
        CudaGraphHandle, CudaPhaseTimer,
    },
    speculative::{
        driver::{
            GreedyChainedVerifyHandle, GreedyChainedVerifyOutcome, SparseChainSampling,
            SparseChainedVerifyHandle, SparseChainedVerifyOutcome, SHARDED_VERIFY_PACKED_COLS,
            SHARDED_VERIFY_TOPK,
        },
        MtpConfig, MtpDraftSamplingMethod, SpeculativeProposal, SpeculativeProposalBatch,
    },
    v100::{
        glm5_drafter::{
            self as kernels, BlockAttnInputs, ConvAddNormInputs, ConvSide, DrafterRopeTheta,
            DrafterW4Weight, DrafterW8Weight, KvStorePackedInputs, MultiBlockAttnSlot,
            MultiKvStoreSlot, MultiQkvSplitInputs, MultiTapRange, PackMultiTapsSlice,
            PackTapsSlice, QkvSplitInputs, HEAD_DIM, HIDDEN_2048, HIDDEN_2560, LINEAR_MAX_ROWS,
            MAX_MULTI_SLOTS, SELECTOR_RANK, W4_GROUP, W8_GROUP,
        },
        glm5_drafter_select::{
            self as select_kernels, MultiSampledWalkOut, MultiSelectorInputs,
            SpecPrepVerifiedInputs, SpecVerifyPrepInputs, W4HeadShard, SAMPLE_SPEC_FIELDS,
            VERIFY_PREP_DRAFTS_OFF, VERIFY_PREP_OUT_WORDS, VERIFY_PREP_STATUS_OK,
            VERIFY_PREP_TARGETS_OFF,
        },
    },
};

pub(super) const LAYERS: usize = 5;
pub(super) const TAP_COUNT: usize = 5;
pub(super) const BLOCK_ROWS: usize = 8;
pub(super) const DRAFTS: usize = BLOCK_ROWS - 1;
pub(super) const WINDOW: usize = 2048;
// Extra block of slots so unused rows of a fixed 8-row graph append alias positions outside the window.
pub(super) const RING_ROWS: usize = WINDOW + BLOCK_ROWS;
pub(super) const CANDIDATES: usize = 16;
const CONV_GROUP: usize = 16;
const CONV_TAPS: usize = 2;
const CONV_SIDES: usize = 2;
const WEIGHTS_FILE: &str = "model.safetensors";
const CONFIG_FILE: &str = "config.json";
const ENV_DRAFTER_W4: &str = "MISTRALRS_DRAFTER_W4";
const ENV_DRAFTER_W8: &str = "MISTRALRS_DRAFTER_W8";
const ENV_DRAFTER_TP: &str = "MISTRALRS_DRAFTER_TP";
const ENV_DRAFTER_HEAD_W4: &str = "MISTRALRS_DRAFTER_HEAD_W4";
const ENV_DRAFTER_GPU_CHAIN: &str = "MISTRALRS_DRAFTER_GPU_CHAIN";
const ENV_DFLASH_GPU_CHAIN: &str = "MISTRALRS_DFLASH_GPU_CHAIN";
const ENV_DRAFTER_GRAPHS: &str = "MISTRALRS_V100_DFLASH_GRAPHS";
const ENV_DRAFTER_CAUSAL: &str = "MISTRALRS_DRAFTER_CAUSAL";
const DFLASH_GRAPH_PHASE: &str = "qwen_dflash_graph";
const CONV_W8_N_ALIGN: usize = 32;
const UNIT_SCALE_TOL: f64 = 1e-6;
const MAX_CACHED_MULTI_GRAPHS: usize = 32;
const PREFILL_CHUNK_ROWS: usize = LINEAR_MAX_ROWS;
const SCALARS_PER_SLOT: usize = 3;
const APPEND_FIRST_OFF: usize = 0;
const BLOCK_FIRST_OFF: usize = 1;
const CTX_LEN_OFF: usize = 2;
const STAGED_OUT_SLOTS: usize = 2;
const SPARSE_VERIFY_PARAMS_WORDS: usize = 4 + DRAFTS + 1;
const SPARSE_VERIFY_ACCEPT_OFF: usize = 4;
const SPARSE_VERIFY_SAMPLE_OFF: usize = 4 + DRAFTS;

fn env_enabled(name: &str) -> bool {
    !matches!(
        std::env::var(name).ok().as_deref().map(str::trim),
        Some("0" | "false" | "FALSE" | "no" | "NO" | "off" | "OFF")
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TriMode {
    Auto,
    ForceOff,
    ForceOn,
}

fn parse_tri_mode(val: Option<&str>) -> TriMode {
    match val.map(str::trim) {
        Some("0" | "false" | "FALSE" | "no" | "NO" | "off" | "OFF") => TriMode::ForceOff,
        Some("1" | "true" | "TRUE" | "yes" | "YES" | "on" | "ON") => TriMode::ForceOn,
        _ => TriMode::Auto,
    }
}

fn env_tri_mode(name: &str) -> TriMode {
    parse_tri_mode(std::env::var(name).ok().as_deref())
}

fn resolve_layer_is_causal(cfg_causal: [bool; LAYERS], mode: TriMode) -> [bool; LAYERS] {
    match mode {
        TriMode::Auto => cfg_causal,
        TriMode::ForceOff => [false; LAYERS],
        TriMode::ForceOn => [true; LAYERS],
    }
}

fn resolve_drafter_w4(
    cfg: &QwenDFlashConfig,
    world: usize,
    w4_mode: TriMode,
    w8_mode: TriMode,
    is_cuda: bool,
) -> bool {
    let supported = is_cuda
        && cfg.hidden_size.is_multiple_of(W4_GROUP)
        && cfg.intermediate_size.is_multiple_of(W4_GROUP)
        && cfg.tap_width().is_multiple_of(W4_GROUP);
    match w4_mode {
        TriMode::ForceOff => false,
        TriMode::ForceOn => supported,
        // TP>1 defaults to W8 TP sharding (faster than replicated W4); single-GPU uses W4 automatically.
        TriMode::Auto => {
            supported
                && world <= 1
                && w8_mode != TriMode::ForceOff
                && cfg.hidden_size == HIDDEN_2048
        }
    }
}

fn resolve_drafter_tp(
    cfg: &QwenDFlashConfig,
    world: usize,
    use_w4: bool,
    tp_mode: TriMode,
) -> bool {
    if !QwenDrafterTp::can_shard(cfg, world) {
        return false;
    }
    match tp_mode {
        TriMode::ForceOff => false,
        TriMode::ForceOn => true,
        // Replicated W4 TP=1 avoids 11 NVLink all-reduces per draft step when TP is not forced.
        TriMode::Auto => !use_w4,
    }
}

fn resolve_draft_head_w4(mode: TriMode, is_cuda: bool) -> bool {
    match mode {
        TriMode::ForceOn => is_cuda,
        TriMode::Auto | TriMode::ForceOff => false,
    }
}

pub(super) fn draft_head_w4_enabled(device: &Device) -> bool {
    resolve_draft_head_w4(env_tri_mode(ENV_DRAFTER_HEAD_W4), device.is_cuda())
}

#[derive(Deserialize)]
struct RopeParameters {
    rope_theta: Option<f64>,
    rope_type: Option<String>,
    #[serde(rename = "type")]
    legacy_type: Option<String>,
}

#[derive(Deserialize)]
struct RawDflashConfig {
    block_size: usize,
    conv_group_size: usize,
    conv_kernel_size: usize,
    mask_token_id: u32,
    selector_rank: usize,
    selector_top_k: usize,
    target_layer_ids: Vec<usize>,
    input_embedding_scale: Option<f64>,
    output_multiplier: Option<f64>,
}

#[derive(Deserialize)]
struct RawConfig {
    architectures: Option<Vec<String>>,
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    intermediate_size: usize,
    rms_norm_eps: f64,
    rope_parameters: Option<RopeParameters>,
    rope_theta: Option<f64>,
    sliding_window: usize,
    vocab_size: usize,
    is_causal: Option<bool>,
    layer_types: Option<Vec<String>>,
    dflash_config: RawDflashConfig,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct QwenDFlashConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub eps: f32,
    pub rope_theta: f64,
    pub rope_theta_mode: DrafterRopeTheta,
    pub mask_token_id: u32,
    pub block_size: usize,
    pub target_layer_ids: [usize; TAP_COUNT],
    pub layer_is_causal: [bool; LAYERS],
}

impl QwenDFlashConfig {
    pub const fn q_width(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    pub const fn kv_width(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    pub const fn tap_width(&self) -> usize {
        TAP_COUNT * self.hidden_size
    }

    pub const fn conv_coeffs(&self) -> usize {
        CONV_SIDES * CONV_TAPS * (self.hidden_size / CONV_GROUP)
    }

    pub fn read(dir: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(dir.join(CONFIG_FILE))?;
        let raw: RawConfig = serde_json::from_str(&raw).map_err(candle_core::Error::wrap)?;
        let is_dflash2 = raw
            .architectures
            .as_deref()
            .is_some_and(|a| a.iter().any(|s| s.contains("DFlash2")));
        if !is_dflash2 {
            candle_core::bail!("Qwen V100 drafter requires a DFlash2DraftModel checkpoint");
        }
        if !matches!(raw.hidden_size, HIDDEN_2048 | HIDDEN_2560) {
            candle_core::bail!(
                "Qwen DFlash2 config hidden_size {} unsupported (expected {HIDDEN_2048} or {HIDDEN_2560})",
                raw.hidden_size
            );
        }
        if raw.intermediate_size == 0 || !raw.intermediate_size.is_multiple_of(W8_GROUP) {
            candle_core::bail!(
                "Qwen DFlash2 config intermediate_size {} must be a positive multiple of {W8_GROUP}",
                raw.intermediate_size
            );
        }
        if raw.num_attention_heads == 0
            || raw.num_key_value_heads == 0
            || !raw
                .num_attention_heads
                .is_multiple_of(raw.num_key_value_heads)
        {
            candle_core::bail!(
                "Qwen DFlash2 config heads {} must be a positive multiple of kv_heads {}",
                raw.num_attention_heads,
                raw.num_key_value_heads
            );
        }
        let gqa = raw.num_attention_heads / raw.num_key_value_heads;
        if !matches!(gqa, 4 | 8) {
            candle_core::bail!("Qwen DFlash2 config GQA {gqa} unsupported (expected 4 or 8)");
        }
        let d = &raw.dflash_config;
        let checks = [
            ("num_hidden_layers", raw.num_hidden_layers, LAYERS),
            ("head_dim", raw.head_dim, HEAD_DIM),
            ("sliding_window", raw.sliding_window, WINDOW),
            ("block_size", d.block_size, BLOCK_ROWS),
            ("conv_group_size", d.conv_group_size, CONV_GROUP),
            ("conv_kernel_size", d.conv_kernel_size, CONV_TAPS),
            ("selector_rank", d.selector_rank, SELECTOR_RANK),
            ("selector_top_k", d.selector_top_k, CANDIDATES),
        ];
        for (name, got, want) in checks {
            if got != want {
                candle_core::bail!(
                    "Qwen DFlash2 config {name} is {got}, SM70 drafter expects {want}"
                );
            }
        }
        if raw.vocab_size < CANDIDATES || (d.mask_token_id as usize) >= raw.vocab_size {
            candle_core::bail!(
                "Qwen DFlash2 config invalid vocab_size {} / mask_token_id {}",
                raw.vocab_size,
                d.mask_token_id
            );
        }
        let target_layer_ids: [usize; TAP_COUNT] =
            d.target_layer_ids.as_slice().try_into().map_err(|_| {
                candle_core::Error::Msg(format!(
                    "Qwen DFlash2 config expects {TAP_COUNT} target_layer_ids, got {}",
                    d.target_layer_ids.len()
                ))
            })?;
        if !target_layer_ids.windows(2).all(|w| w[0] < w[1]) {
            candle_core::bail!(
                "Qwen DFlash2 config target_layer_ids {target_layer_ids:?} must be strictly ascending"
            );
        }
        if let Some(scale) = d.input_embedding_scale {
            if !scale.is_finite() || (scale - 1.0).abs() > UNIT_SCALE_TOL {
                candle_core::bail!(
                    "Qwen DFlash2 config input_embedding_scale {scale} unsupported (expected 1.0)"
                );
            }
        }
        if let Some(mult) = d.output_multiplier {
            if !mult.is_finite() || (mult - 1.0).abs() > UNIT_SCALE_TOL {
                candle_core::bail!(
                    "Qwen DFlash2 config output_multiplier {mult} unsupported (expected 1.0)"
                );
            }
        }
        if let Some(rp) = raw.rope_parameters.as_ref() {
            if let (Some(rt), Some(lt)) = (rp.rope_type.as_deref(), rp.legacy_type.as_deref()) {
                if rt != lt {
                    candle_core::bail!(
                        "Qwen DFlash2 config rope_type `{rt}` conflicts with legacy type `{lt}`"
                    );
                }
            }
            let rope_type = rp
                .rope_type
                .as_deref()
                .or(rp.legacy_type.as_deref())
                .unwrap_or("default");
            if rope_type != "default" {
                candle_core::bail!(
                    "Qwen DFlash2 config rope_type `{rope_type}` unsupported (expected `default`)"
                );
            }
        }
        let rope_theta = raw
            .rope_parameters
            .and_then(|r| r.rope_theta)
            .or(raw.rope_theta)
            .ok_or_else(|| candle_core::Error::Msg("DFlash2 config missing rope_theta".into()))?;
        let rope_theta_mode = DrafterRopeTheta::from_theta(rope_theta)?;
        let layer_is_causal = std::array::from_fn(|l| {
            let layer_type = raw
                .layer_types
                .as_deref()
                .and_then(|t| t.get(l))
                .map(String::as_str)
                .unwrap_or("full_attention");
            let sliding = layer_type == "sliding_attention";
            raw.is_causal.unwrap_or(sliding)
        });
        Ok(Self {
            hidden_size: raw.hidden_size,
            intermediate_size: raw.intermediate_size,
            num_hidden_layers: raw.num_hidden_layers,
            num_attention_heads: raw.num_attention_heads,
            num_key_value_heads: raw.num_key_value_heads,
            head_dim: raw.head_dim,
            vocab_size: raw.vocab_size,
            eps: raw.rms_norm_eps as f32,
            rope_theta,
            rope_theta_mode,
            mask_token_id: d.mask_token_id,
            block_size: d.block_size,
            target_layer_ids,
            layer_is_causal,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct QwenDrafterTp {
    pub rank: usize,
    pub world: usize,
    pub kv_rank: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub q_width: usize,
    pub kv_width: usize,
    pub inter: usize,
    pub tap_width: usize,
}

impl QwenDrafterTp {
    pub const fn replicated(cfg: &QwenDFlashConfig) -> Self {
        Self {
            rank: 0,
            world: 1,
            kv_rank: 0,
            q_heads: cfg.num_attention_heads,
            kv_heads: cfg.num_key_value_heads,
            q_width: cfg.q_width(),
            kv_width: cfg.kv_width(),
            inter: cfg.intermediate_size,
            tap_width: cfg.tap_width(),
        }
    }

    pub fn can_shard(cfg: &QwenDFlashConfig, world: usize) -> bool {
        if world <= 1
            || !cfg.num_attention_heads.is_multiple_of(world)
            || !cfg.tap_width().is_multiple_of(world)
            || !cfg.intermediate_size.is_multiple_of(world)
        {
            return false;
        }
        let kv_divisible = if cfg.num_key_value_heads >= world {
            cfg.num_key_value_heads.is_multiple_of(world)
        } else {
            world.is_multiple_of(cfg.num_key_value_heads)
        };
        if !kv_divisible {
            return false;
        }
        let q_heads = cfg.num_attention_heads / world;
        let kv_heads = (cfg.num_key_value_heads / world).max(1);
        let q_width = q_heads * HEAD_DIM;
        let kv_width = kv_heads * HEAD_DIM;
        let inter = cfg.intermediate_size / world;
        let tap_width = cfg.tap_width() / world;
        q_heads.is_multiple_of(kv_heads)
            && kernels::is_supported_gqa(q_heads / kv_heads)
            && q_width.is_multiple_of(W8_GROUP)
            && kv_width.is_multiple_of(W8_GROUP)
            && inter.is_multiple_of(W8_GROUP)
            && tap_width.is_multiple_of(W8_GROUP)
    }

    pub fn shard(cfg: &QwenDFlashConfig, rank: usize, world: usize) -> Result<Self> {
        if world == 1 && rank == 0 {
            return Ok(Self::replicated(cfg));
        }
        if rank >= world || !Self::can_shard(cfg, world) {
            candle_core::bail!(
                "invalid Qwen DFlash2 drafter TP geometry rank={rank} world={world}"
            );
        }
        let q_heads = cfg.num_attention_heads / world;
        let kv_heads = (cfg.num_key_value_heads / world).max(1);
        let kv_rank = if cfg.num_key_value_heads >= world {
            rank
        } else {
            rank / (world / cfg.num_key_value_heads)
        };
        Ok(Self {
            rank,
            world,
            kv_rank,
            q_heads,
            kv_heads,
            q_width: q_heads * HEAD_DIM,
            kv_width: kv_heads * HEAD_DIM,
            inter: cfg.intermediate_size / world,
            tap_width: cfg.tap_width() / world,
        })
    }

    pub fn from_comm(
        cfg: &QwenDFlashConfig,
        comm: Option<&Arc<Comm>>,
        use_w4: bool,
    ) -> (Self, Option<SumAllReduce>) {
        if let Some(comm) = comm {
            let world = comm.world_size();
            if resolve_drafter_tp(cfg, world, use_w4, env_tri_mode(ENV_DRAFTER_TP)) {
                let tp = Self::shard(cfg, comm.rank(), world).expect("checked can_shard");
                return (tp, Some(SumAllReduce::new(comm)));
            }
        }
        (Self::replicated(cfg), None)
    }
}

struct DrafterLinear {
    dense: Option<Tensor>,
    w8: Option<DrafterW8Weight>,
    w4: Option<DrafterW4Weight>,
}

impl DrafterLinear {
    fn dense_only(w: Tensor) -> Result<Self> {
        Ok(Self {
            dense: Some(w.contiguous()?),
            w8: None,
            w4: None,
        })
    }

    fn new_w8(w: Tensor) -> Result<Self> {
        let w = w.contiguous()?;
        let w8 = DrafterW8Weight::quantize(&w)?;
        Ok(Self {
            dense: None,
            w8: Some(w8),
            w4: None,
        })
    }

    fn new_heavy(w: Tensor, use_w4: bool, use_w8: bool) -> Result<Self> {
        let w = w.contiguous()?;
        if use_w4 {
            let w4 = DrafterW4Weight::quantize(&w)?;
            return Ok(Self {
                dense: None,
                w8: None,
                w4: Some(w4),
            });
        }
        if use_w8 {
            return Self::new_w8(w);
        }
        Self::dense_only(w)
    }

    fn new_conv_proj(w: Tensor, use_w8: bool) -> Result<Self> {
        if use_w8 {
            Self::new_w8(w)
        } else {
            Self::dense_only(w)
        }
    }

    fn forward_tc(
        &self,
        x: &Tensor,
        row_scale: Option<&Tensor>,
        out_dtype: DType,
    ) -> Result<Tensor> {
        let rows = x.dim(0)?;
        let x = if matches!(x.dtype(), DType::F16 | DType::F32) {
            x.contiguous()?
        } else {
            x.to_dtype(DType::F16)?.contiguous()?
        };
        if rows <= LINEAR_MAX_ROWS {
            return match (&self.w4, &self.w8, &self.dense) {
                (Some(w4), _, _) => kernels::linear_m8_w4(&x, w4, 1.0, row_scale, out_dtype),
                (None, Some(w8), _) => kernels::linear_m8_w8(&x, w8, 1.0, row_scale, out_dtype),
                (None, None, Some(w)) => kernels::linear_m8(&x, w, 1.0, row_scale, out_dtype),
                (None, None, None) => candle_core::bail!("Qwen3.8 drafter linear has no weight"),
            };
        }
        let mut parts = Vec::with_capacity(rows.div_ceil(PREFILL_CHUNK_ROWS));
        for start in (0..rows).step_by(PREFILL_CHUNK_ROWS) {
            let len = PREFILL_CHUNK_ROWS.min(rows - start);
            let xc = x.narrow(0, start, len)?.contiguous()?;
            let rsc = match row_scale {
                Some(s) => Some(s.narrow(0, start, len)?.contiguous()?),
                None => None,
            };
            parts.push(match (&self.w4, &self.w8, &self.dense) {
                (Some(w4), _, _) => kernels::linear_m8_w4(&xc, w4, 1.0, rsc.as_ref(), out_dtype)?,
                (None, Some(w8), _) => {
                    kernels::linear_m8_w8(&xc, w8, 1.0, rsc.as_ref(), out_dtype)?
                }
                (None, None, Some(w)) => kernels::linear_m8(&xc, w, 1.0, rsc.as_ref(), out_dtype)?,
                (None, None, None) => candle_core::bail!("Qwen3.8 drafter linear has no weight"),
            });
        }
        Tensor::cat(&parts, 0)
    }

    fn bytes(&self) -> usize {
        let dense = self
            .dense
            .as_ref()
            .map_or(0, |t| t.elem_count() * t.dtype().size_in_bytes());
        let w8 = self.w8.as_ref().map_or(0, DrafterW8Weight::bytes);
        let w4 = self.w4.as_ref().map_or(0, DrafterW4Weight::bytes);
        dense + w8 + w4
    }
}

struct DynConv {
    base: Tensor,
    proj: DrafterLinear,
}

struct DrafterLayer {
    input_norm: Tensor,
    post_norm: Tensor,
    qkv: DrafterLinear,
    kv: DrafterLinear,
    o: DrafterLinear,
    q_norm: Tensor,
    k_norm: Tensor,
    attn_conv: DynConv,
    mlp_conv: DynConv,
    gate_up: DrafterLinear,
    down: DrafterLinear,
}

struct DrafterWeights {
    tp: QwenDrafterTp,
    all_reduce: Option<SumAllReduce>,
    fc: DrafterLinear,
    hidden_norm: Tensor,
    norm: Tensor,
    layers: Vec<DrafterLayer>,
    hidden_projection: DrafterLinear,
    pred_codebook: Tensor,
    succ_codebook: Tensor,
}

struct Reader<'a> {
    st: MmapedSafetensors,
    device: &'a Device,
    cfg: QwenDFlashConfig,
    tp: QwenDrafterTp,
    w4: bool,
    w8: bool,
    conv_w8: bool,
}

fn cast_and_upload(t: Tensor, dtype: DType, device: &Device) -> Result<Tensor> {
    let shape = t.dims().to_vec();
    if t.dtype() == DType::BF16 && dtype == DType::F16 {
        let src = t.flatten_all()?.to_vec1::<half::bf16>()?;
        let dst: Vec<half::f16> = src
            .par_iter()
            .map(|v| half::f16::from_f32(v.to_f32()))
            .collect();
        return Tensor::from_vec(dst, shape, device);
    }
    if t.dtype() == DType::BF16 && dtype == DType::F32 {
        let src = t.flatten_all()?.to_vec1::<half::bf16>()?;
        let dst: Vec<f32> = src.par_iter().map(|v| v.to_f32()).collect();
        return Tensor::from_vec(dst, shape, device);
    }
    t.to_dtype(dtype)?.to_device(device)
}

impl Reader<'_> {
    fn cpu_tensor(&self, name: &str, shape: &[usize]) -> Result<Tensor> {
        let t = self.st.load(name, &Device::Cpu)?;
        if t.dims() != shape {
            candle_core::bail!(
                "Qwen3.8 drafter tensor {name} has shape {:?}, expected {shape:?}",
                t.dims()
            );
        }
        Ok(t)
    }

    fn upload_cast(&self, t: Tensor, dtype: DType) -> Result<Tensor> {
        cast_and_upload(t, dtype, self.device)
    }

    fn tensor(&self, name: &str, shape: &[usize], dtype: DType) -> Result<Tensor> {
        // SM70 has no native bf16 conversions, so cast in parallel on host before upload.
        let t = self.cpu_tensor(name, shape)?;
        self.upload_cast(t, dtype)
    }

    fn sliced_f16(
        &self,
        name: &str,
        full_shape: &[usize],
        dim: usize,
        start: usize,
        len: usize,
    ) -> Result<Tensor> {
        let t = self.cpu_tensor(name, full_shape)?;
        let t = if len == full_shape[dim] {
            t
        } else {
            t.narrow(dim, start, len)?.contiguous()?
        };
        self.upload_cast(t, DType::F16)
    }

    fn small(&self, name: &str, shape: &[usize]) -> Result<Tensor> {
        self.tensor(name, shape, DType::F32)
    }

    fn conv(&self, prefix: &str) -> Result<DynConv> {
        let h = self.cfg.hidden_size;
        let base = self.small(
            &format!("{prefix}.base_kernel"),
            &[CONV_SIDES, CONV_TAPS, h],
        )?;
        let proj_w = self.tensor(
            &format!("{prefix}.kernel_projection.weight"),
            &[self.cfg.conv_coeffs(), h],
            DType::F16,
        )?;
        Ok(DynConv {
            base,
            proj: DrafterLinear::new_conv_proj(proj_w, self.conv_w8)?,
        })
    }

    fn layer(&self, l: usize) -> Result<DrafterLayer> {
        let tp = self.tp;
        let h = self.cfg.hidden_size;
        let q_full = self.cfg.q_width();
        let kv_full = self.cfg.kv_width();
        let inter_full = self.cfg.intermediate_size;
        let p = format!("layers.{l}");
        let a = format!("{p}.self_attn");
        let m = format!("{p}.mlp");
        let q = self.sliced_f16(
            &format!("{a}.q_proj.weight"),
            &[q_full, h],
            0,
            tp.rank * tp.q_width,
            tp.q_width,
        )?;
        let k = self.sliced_f16(
            &format!("{a}.k_proj.weight"),
            &[kv_full, h],
            0,
            tp.kv_rank * tp.kv_width,
            tp.kv_width,
        )?;
        let v = self.sliced_f16(
            &format!("{a}.v_proj.weight"),
            &[kv_full, h],
            0,
            tp.kv_rank * tp.kv_width,
            tp.kv_width,
        )?;
        let qkv_t = Tensor::cat(&[&q, &k, &v], 0)?.contiguous()?;
        let kv_t = Tensor::cat(&[&k, &v], 0)?.contiguous()?;
        let o_t = self.sliced_f16(
            &format!("{a}.o_proj.weight"),
            &[h, q_full],
            1,
            tp.rank * tp.q_width,
            tp.q_width,
        )?;
        let gate = self.sliced_f16(
            &format!("{m}.gate_proj.weight"),
            &[inter_full, h],
            0,
            tp.rank * tp.inter,
            tp.inter,
        )?;
        let up = self.sliced_f16(
            &format!("{m}.up_proj.weight"),
            &[inter_full, h],
            0,
            tp.rank * tp.inter,
            tp.inter,
        )?;
        let gu_t = Tensor::cat(&[&gate, &up], 0)?.contiguous()?;
        let down_t = self.sliced_f16(
            &format!("{m}.down_proj.weight"),
            &[h, inter_full],
            1,
            tp.rank * tp.inter,
            tp.inter,
        )?;
        Ok(DrafterLayer {
            input_norm: self.small(&format!("{p}.input_layernorm.weight"), &[h])?,
            post_norm: self.small(&format!("{p}.post_attention_layernorm.weight"), &[h])?,
            qkv: DrafterLinear::new_heavy(qkv_t, self.w4, self.w8)?,
            kv: DrafterLinear::new_heavy(kv_t, self.w4, self.w8)?,
            o: DrafterLinear::new_heavy(o_t, self.w4, self.w8)?,
            q_norm: self.small(&format!("{a}.q_norm.weight"), &[HEAD_DIM])?,
            k_norm: self.small(&format!("{a}.k_norm.weight"), &[HEAD_DIM])?,
            attn_conv: self.conv(&format!("{p}.attention_conv"))?,
            mlp_conv: self.conv(&format!("{p}.mlp_conv"))?,
            gate_up: DrafterLinear::new_heavy(gu_t, self.w4, self.w8)?,
            down: DrafterLinear::new_heavy(down_t, self.w4, self.w8)?,
        })
    }
}

impl DrafterWeights {
    fn load(
        dir: &Path,
        cfg: &QwenDFlashConfig,
        device: &Device,
        comm: Option<&Arc<Comm>>,
    ) -> Result<Self> {
        let world = comm.map_or(1, |c| c.world_size());
        let w8_mode = env_tri_mode(ENV_DRAFTER_W8);
        let w4 = resolve_drafter_w4(
            cfg,
            world,
            env_tri_mode(ENV_DRAFTER_W4),
            w8_mode,
            device.is_cuda(),
        );
        let w8 = !w4 && w8_mode != TriMode::ForceOff;
        let conv_w8 = (w4 || w8) && cfg.conv_coeffs().is_multiple_of(CONV_W8_N_ALIGN);
        let (tp, all_reduce) = QwenDrafterTp::from_comm(cfg, comm, w4);
        let st = unsafe { MmapedSafetensors::new(dir.join(WEIGHTS_FILE))? };
        let r = Reader {
            st,
            device,
            cfg: *cfg,
            tp,
            w4,
            w8,
            conv_w8,
        };
        let h = cfg.hidden_size;
        let fc_t = r.sliced_f16(
            "fc.weight",
            &[h, cfg.tap_width()],
            1,
            tp.rank * tp.tap_width,
            tp.tap_width,
        )?;
        let layers = (0..cfg.num_hidden_layers)
            .map(|l| r.layer(l))
            .collect::<Result<Vec<_>>>()?;
        let sel = "candidate_selector";
        let hp_t = r.tensor(
            &format!("{sel}.hidden_projection.weight"),
            &[SELECTOR_RANK, h],
            DType::F16,
        )?;
        Ok(Self {
            tp,
            all_reduce,
            fc: DrafterLinear::new_heavy(fc_t, w4, w8)?,
            hidden_norm: r.small("hidden_norm.weight", &[h])?,
            norm: r.small("norm.weight", &[h])?,
            layers,
            hidden_projection: DrafterLinear::dense_only(hp_t)?,
            pred_codebook: r.tensor(
                &format!("{sel}.predecessor_codebook"),
                &[cfg.vocab_size, SELECTOR_RANK],
                DType::F16,
            )?,
            succ_codebook: r.tensor(
                &format!("{sel}.successor_codebook"),
                &[cfg.vocab_size, SELECTOR_RANK],
                DType::F16,
            )?,
        })
    }

    fn reduce_hidden(&self, xs: &Tensor) -> Result<Tensor> {
        match &self.all_reduce {
            Some(ar) => ar.sum_all_reduce(&xs.contiguous()?),
            None => Ok(xs.clone()),
        }
    }

    fn bytes(&self) -> usize {
        let t = |x: &Tensor| x.elem_count() * x.dtype().size_in_bytes();
        let layer_bytes: usize = self
            .layers
            .iter()
            .map(|l| {
                t(&l.input_norm)
                    + t(&l.post_norm)
                    + l.qkv.bytes()
                    + l.kv.bytes()
                    + l.o.bytes()
                    + t(&l.q_norm)
                    + t(&l.k_norm)
                    + t(&l.attn_conv.base)
                    + l.attn_conv.proj.bytes()
                    + t(&l.mlp_conv.base)
                    + l.mlp_conv.proj.bytes()
                    + l.gate_up.bytes()
                    + l.down.bytes()
            })
            .sum();
        self.fc.bytes()
            + t(&self.hidden_norm)
            + t(&self.norm)
            + layer_bytes
            + self.hidden_projection.bytes()
            + t(&self.pred_codebook)
            + t(&self.succ_codebook)
    }
}

struct LayerRing {
    k: Tensor,
    v: Tensor,
}

struct SeqDrafterState {
    id: u64,
    rings: Vec<LayerRing>,
    next_pos: usize,
    valid_len: usize,
}

static NEXT_STATE_ID: AtomicU64 = AtomicU64::new(1);

impl SeqDrafterState {
    fn new(kv_heads: usize, device: &Device) -> Result<Self> {
        let rings = (0..LAYERS)
            .map(|_| {
                Ok(LayerRing {
                    k: Tensor::zeros((RING_ROWS, kv_heads, HEAD_DIM), DType::F16, device)?,
                    v: Tensor::zeros((RING_ROWS, kv_heads, HEAD_DIM), DType::F16, device)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            id: NEXT_STATE_ID.fetch_add(1, Ordering::Relaxed),
            rings,
            next_pos: 0,
            valid_len: 0,
        })
    }

    fn reset_at(&mut self, pos: usize) {
        self.next_pos = pos;
        self.valid_len = 0;
    }

    fn commit(&mut self, first_pos: usize, rows: usize) {
        if first_pos != self.next_pos {
            self.valid_len = 0;
        }
        self.next_pos = first_pos + rows;
        self.valid_len = (self.valid_len + rows).min(RING_ROWS);
    }

    fn effective_ctx_len(&self, added: usize) -> usize {
        (self.valid_len + added).min(WINDOW - 1)
    }

    fn plan_append(&mut self, base_len: usize, count: usize) -> (usize, usize, usize) {
        let needed = if self.next_pos <= base_len {
            (base_len - self.next_pos).min(count)
        } else {
            self.reset_at(base_len.saturating_sub(count));
            count.min(base_len)
        };
        let append_first = base_len - needed;
        if append_first != self.next_pos {
            // Invalidate stale ring slots before computing ctx_len after a position gap.
            self.reset_at(append_first);
        }
        let ctx_len = self.effective_ctx_len(needed);
        (append_first, needed, ctx_len)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct MultiGraphKey {
    n_slots: u8,
    steps: u8,
    sampled: bool,
    head_ptr: u64,
    state_ids: [u64; MAX_MULTI_SLOTS],
    tap_ptrs: [u64; TAP_COUNT],
    target_input_ptr: u64,
}

struct PinnedVerifyStage {
    _alloc: PinnedHostSlice<u32>,
    ptr: NonNull<u32>,
    len: usize,
    done: CudaEvent,
    pending: bool,
}

// Safety: `PinnedHostSlice<u32>` owns the pinned host allocation while held.
unsafe impl Send for PinnedVerifyStage {}

impl PinnedVerifyStage {
    fn new(stream: &Arc<CudaStream>, words: usize) -> Result<Self> {
        let mut alloc = unsafe { stream.context().alloc_pinned::<u32>(words) }
            .map_err(candle_core::Error::wrap)?;
        let ptr = NonNull::new(alloc.as_mut_ptr().map_err(candle_core::Error::wrap)?)
            .ok_or_else(|| candle_core::Error::msg("CUDA returned null pinned verify pointer"))?;
        let done = stream
            .context()
            .new_event(None)
            .map_err(candle_core::Error::wrap)?;
        Ok(Self {
            _alloc: alloc,
            ptr,
            len: words,
            done,
            pending: false,
        })
    }

    fn wait_and_read(&mut self) -> Result<[u32; VERIFY_PREP_OUT_WORDS]> {
        if self.pending {
            if !self.done.is_complete() {
                self.done.synchronize().map_err(candle_core::Error::wrap)?;
            }
            self.pending = false;
        }
        let mut out = [0u32; VERIFY_PREP_OUT_WORDS];
        // Safety: DMA into `ptr` completed before `done` synchronized above.
        let src = unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) };
        out.copy_from_slice(&src[..VERIFY_PREP_OUT_WORDS]);
        Ok(out)
    }

    fn as_mut_ptr(&mut self) -> *mut u32 {
        self.ptr.as_ptr()
    }

    fn record_submitted(&mut self, stream: &CudaStream) -> Result<()> {
        self.done.record(stream).map_err(candle_core::Error::wrap)?;
        self.pending = true;
        Ok(())
    }
}

impl Drop for PinnedVerifyStage {
    fn drop(&mut self) {
        if self.pending {
            let _ = self.done.synchronize();
        }
    }
}

struct PinnedStepStage {
    _alloc: PinnedHostSlice<u32>,
    ptr: NonNull<u32>,
    len: usize,
    htod_done: CudaEvent,
    htod_pending: bool,
}

// Safety: `PinnedHostSlice<u32>` owns the host allocation and `ptr` stays valid while held.
unsafe impl Send for PinnedStepStage {}

impl PinnedStepStage {
    fn new(stream: &Arc<CudaStream>, words: usize) -> Result<Self> {
        let mut alloc = unsafe { stream.context().alloc_pinned::<u32>(words) }
            .map_err(candle_core::Error::wrap)?;
        let ptr = NonNull::new(alloc.as_mut_ptr().map_err(candle_core::Error::wrap)?)
            .ok_or_else(|| candle_core::Error::msg("CUDA returned null pinned staging pointer"))?;
        let htod_done = stream
            .context()
            .new_event(None)
            .map_err(candle_core::Error::wrap)?;
        Ok(Self {
            _alloc: alloc,
            ptr,
            len: words,
            htod_done,
            htod_pending: false,
        })
    }

    fn wait_ready(&mut self) -> Result<()> {
        if self.htod_pending {
            if !self.htod_done.is_complete() {
                self.htod_done
                    .synchronize()
                    .map_err(candle_core::Error::wrap)?;
            }
            self.htod_pending = false;
        }
        Ok(())
    }

    fn as_mut_slice(&mut self) -> &mut [u32] {
        // Safety: caller waited for prior DMA via `wait_ready` and has exclusive `&mut self`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }

    fn as_ptr(&self) -> *const u32 {
        self.ptr.as_ptr()
    }

    fn record_submitted(&mut self, stream: &CudaStream) -> Result<()> {
        self.htod_done
            .record(stream)
            .map_err(candle_core::Error::wrap)?;
        self.htod_pending = true;
        Ok(())
    }
}

impl Drop for PinnedStepStage {
    fn drop(&mut self) {
        if self.htod_pending {
            let _ = self.htod_done.synchronize();
        }
    }
}

struct SparseVerifyState {
    params_host: PinnedStepStage,
    params_dev: Tensor,
    outcomes_dev: Tensor,
    det_q_probs: Tensor,
}

impl SparseVerifyState {
    fn new(stream: &Arc<CudaStream>, device: &Device) -> Result<Self> {
        Ok(Self {
            params_host: PinnedStepStage::new(stream, SPARSE_VERIFY_PARAMS_WORDS)?,
            params_dev: Tensor::zeros(SPARSE_VERIFY_PARAMS_WORDS, DType::U32, device)?,
            outcomes_dev: Tensor::zeros(SPARSE_REJECTION_OUTCOME_WIDTH, DType::U32, device)?,
            det_q_probs: Tensor::ones(DRAFTS, DType::F32, device)?,
        })
    }
}

struct StagedGraphOutputs {
    drafts: Tensor,
    cand_ids: Option<Tensor>,
    cand_probs: Option<Tensor>,
}

impl StagedGraphOutputs {
    fn new(n_slots: usize, steps: usize, sampled: bool, device: &Device) -> Result<Self> {
        Ok(Self {
            drafts: Tensor::zeros((n_slots, steps), DType::U32, device)?,
            cand_ids: sampled
                .then(|| Tensor::zeros((n_slots * steps, CANDIDATES), DType::U32, device))
                .transpose()?,
            cand_probs: sampled
                .then(|| Tensor::zeros((n_slots * steps, CANDIDATES), DType::F32, device))
                .transpose()?,
        })
    }
}

struct MultiGraphEntry {
    taps: Tensor,
    embeds: Tensor,
    scalars: Tensor,
    anchors: Tensor,
    sampling_buf: Option<Tensor>,
    host_stage: PinnedStepStage,
    drafts_out: Tensor,
    cand_ids_out: Option<Tensor>,
    cand_probs_out: Option<Tensor>,
    staged_out: [StagedGraphOutputs; STAGED_OUT_SLOTS],
    staged_cursor: usize,
    in_graph_taps: bool,
    target_input: Option<Tensor>,
    stage: GraphStage,
}

enum GraphStage {
    Cold,
    Warm,
    Captured(CudaGraphHandle),
}

struct MultiGraphCache {
    entries: HashMap<MultiGraphKey, MultiGraphEntry>,
    lru: VecDeque<MultiGraphKey>,
}

impl Default for MultiGraphCache {
    fn default() -> Self {
        Self {
            entries: HashMap::new(),
            lru: VecDeque::new(),
        }
    }
}

impl MultiGraphCache {
    fn touch(&mut self, key: MultiGraphKey) {
        if let Some(pos) = self.lru.iter().position(|k| *k == key) {
            self.lru.remove(pos);
        }
        self.lru.push_back(key);
    }

    fn evict_lru(&mut self, max_entries: usize) -> usize {
        let mut evicted = 0;
        while self.entries.len() > max_entries {
            let Some(old) = self.lru.pop_front() else {
                break;
            };
            if self.entries.remove(&old).is_some() {
                evicted += 1;
            }
        }
        evicted
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.lru.clear();
    }
}

pub(super) struct QwenDFlashSamplingSlot {
    pub inv_temp: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub uniforms: Vec<f32>,
}

pub(super) struct QwenDFlashProposeSlot {
    pub seq_id: usize,
    pub anchor: u32,
    pub batch_idx: usize,
    pub base_len: usize,
    pub count: usize,
    pub sampling: Option<QwenDFlashSamplingSlot>,
}

pub(super) struct QwenDFlashHeadShard<'a> {
    pub all_reduce: &'a SumAllReduce,
    pub rank: usize,
    pub world_size: usize,
    pub local_vocab: usize,
}

pub(super) struct QwenDFlashProposeInputs<'a> {
    pub taps: &'a [&'a Tensor; 5],
    pub source_rows: usize,
    pub slots: &'a [QwenDFlashProposeSlot],
    pub embed_fn: &'a dyn Fn(&Tensor) -> Result<Tensor>,
    pub steps: usize,
    pub head: &'a dyn QuantMethod,
    pub head_shard: Option<QwenDFlashHeadShard<'a>>,
    pub use_graphs: bool,
}

pub(super) struct GreedyChainInputs<'a> {
    pub seq_id: usize,
    pub base_len: usize,
    pub staged_len: usize,
    pub vocab_bound: usize,
    pub packed_logits: &'a Tensor,
    pub prev_drafts: &'a Tensor,
    pub taps: &'a [&'a Tensor; 5],
    pub source_rows: usize,
    pub head: &'a dyn QuantMethod,
}

pub(super) struct SparseChainInputs<'a> {
    pub seq_id: usize,
    pub base_len: usize,
    pub staged_len: usize,
    pub vocab_bound: usize,
    pub packed_logits: &'a Tensor,
    pub prev_drafts: &'a Tensor,
    pub q_token_ids: Option<&'a Tensor>,
    pub q_probs: Option<&'a Tensor>,
    pub sampling: SparseChainSampling,
    pub seq_rng: &'a Arc<Mutex<Isaac64Rng>>,
    pub taps: &'a [&'a Tensor; 5],
    pub source_rows: usize,
    pub head: &'a dyn QuantMethod,
}

pub(super) struct ChainedProposeReady {
    pub seq_id: usize,
    pub bonus: u32,
    pub next_base_len: usize,
    pub keep_rows: usize,
    pub steps: usize,
    pub drafts: Tensor,
    pub cand_ids: Option<Tensor>,
    pub cand_probs: Option<Tensor>,
    pub sampling_key: Option<(u32, usize, u32, u32)>,
    pub device: Device,
    pub resident_target: Option<B1SpecResidentReady>,
}

pub(super) fn finalize_chained_propose(
    ready: &ChainedProposeReady,
) -> Result<SpeculativeProposalBatch> {
    if let Some(mut resident) = ready.resident_target {
        resident.expected_offset = ready.next_base_len;
        cuda_graph::mark_b1_spec_input_resident(&ready.device, resident);
    }
    let proposal = match (&ready.cand_ids, &ready.cand_probs) {
        (Some(ids), Some(probs)) => SpeculativeProposal::with_device_sparse_probs(
            ready.drafts.clone(),
            ids.clone(),
            probs.clone(),
        )?,
        _ => SpeculativeProposal::from_device(ready.drafts.clone())?,
    };
    Ok(SpeculativeProposalBatch::new(vec![proposal]))
}

struct GraphedChunkCtx<'a> {
    key: MultiGraphKey,
    in_graph_taps: bool,
    b1_slot: Option<cuda_graph::B1SpecInputSlot>,
    inp: &'a QwenDFlashProposeInputs<'a>,
    slots: &'a [QwenDFlashProposeSlot],
    append_meta: &'a [(u64, usize, usize, usize, usize)],
    states: &'a HashMap<usize, SeqDrafterState>,
}

pub(super) struct QwenDFlashProposer {
    cfg: QwenDFlashConfig,
    weights: DrafterWeights,
    mask_embed: Tensor,
    device: Device,
    draft_sampling: MtpDraftSamplingMethod,
    graphs_enabled: bool,
    gpu_chain_enabled: bool,
    draft_head_w4: Option<DrafterW4Weight>,
    head_gather_peers: Option<V100GatherPeers>,
    verify_out_dev: Option<Tensor>,
    verify_stage: Option<Arc<Mutex<PinnedVerifyStage>>>,
    sparse_verify: Option<Mutex<SparseVerifyState>>,
    states: Mutex<HashMap<usize, SeqDrafterState>>,
    free_states: Mutex<Vec<SeqDrafterState>>,
    graphs: Mutex<MultiGraphCache>,
}

fn htod_pinned_words(
    dst: &Tensor,
    src_base: *const u32,
    word_offset: usize,
    words: usize,
    stream: cu_sys::CUstream,
) -> Result<()> {
    if words == 0 {
        return Ok(());
    }
    let bytes = words * std::mem::size_of::<u32>();
    let dst_ptr = dev_ptr(dst)?;
    // Safety: `src_base + word_offset` lies in pinned memory ordered by `PinnedStepStage::htod_done`.
    unsafe {
        cu_sys::cuMemcpyHtoDAsync_v2(dst_ptr, src_base.add(word_offset).cast(), bytes, stream)
    }
    .result()
    .map_err(candle_core::Error::wrap)
}

fn dtoh_pinned_words(
    dst: *mut u32,
    src: &Tensor,
    words: usize,
    stream: cu_sys::CUstream,
) -> Result<()> {
    if words == 0 {
        return Ok(());
    }
    let bytes = words * std::mem::size_of::<u32>();
    let src_ptr = dev_ptr(src)?;
    // Safety: `dst` points to pinned memory of at least `words` u32s ordered by `PinnedVerifyStage::done`.
    unsafe { cu_sys::cuMemcpyDtoHAsync_v2(dst.cast(), src_ptr, bytes, stream) }
        .result()
        .map_err(candle_core::Error::wrap)
}

fn dtod_bytes(dst: &Tensor, src: &Tensor, bytes: usize) -> Result<()> {
    let stream = dst.device().as_cuda_device()?.cuda_stream().cu_stream();
    // Safety: both buffers hold at least `bytes` on the same CUDA device.
    unsafe { memcpy_dtod_async(dev_ptr(dst)?, dev_ptr(src)?, bytes, stream) }
        .map_err(candle_core::Error::wrap)
}

fn head_topk16_device(
    draft_head_w4: Option<&DrafterW4Weight>,
    head_gather_peers: Option<&V100GatherPeers>,
    head: &dyn QuantMethod,
    head_shard: Option<QwenDFlashHeadShard<'_>>,
    draft_hidden: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let rows = draft_hidden.dim(0)?;
    if let Some(w4) = draft_head_w4 {
        let k = draft_hidden.dim(1)?;
        let shard_ok = match &head_shard {
            Some(s) => w4.n == s.local_vocab,
            None => w4.n >= CANDIDATES,
        };
        if k == w4.k && shard_ok {
            let shard = head_shard.map(|s| W4HeadShard {
                all_reduce: s.all_reduce,
                peers: head_gather_peers
                    .filter(|p| p.world as usize == s.world_size && p.rank as usize == s.rank),
                rank: s.rank,
                world_size: s.world_size,
            });
            return select_kernels::w4_head_topk16(draft_hidden, w4, shard);
        }
    }
    let local_logits = head.forward(draft_hidden)?;
    if let Some(shard) = head_shard {
        let local_vocab = local_logits.dim(candle_core::D::Minus1)?;
        if local_vocab == shard.local_vocab {
            let packed = select_kernels::shard_topk16_pack(
                &local_logits,
                shard.rank * shard.local_vocab,
                shard.rank,
                shard.world_size,
            )?;
            let summed = shard.all_reduce.sum_all_reduce(&packed)?;
            return select_kernels::shard_topk16_merge(&summed, shard.world_size, rows);
        }
    }
    kernels::topk16_rows(&local_logits)
}

fn extract_draft_rows(hidden: &Tensor, n_slots: usize, steps: usize) -> Result<Tensor> {
    if n_slots == 1 {
        return hidden.narrow(0, 1, steps)?.contiguous();
    }
    let parts = (0..n_slots)
        .map(|s| hidden.narrow(0, s * BLOCK_ROWS + 1, steps))
        .collect::<Result<Vec<_>>>()?;
    Tensor::cat(&parts, 0)?.contiguous()
}

fn run_block_layers_multi(
    w: &DrafterWeights,
    cfg: &QwenDFlashConfig,
    r: &Tensor,
    pos0_list: &[&Tensor],
    ctx_lens: &[&Tensor],
    rings: &[&[LayerRing]],
) -> Result<Tensor> {
    let eps = cfg.eps;
    let rope_theta = cfg.rope_theta_mode;
    let n_slots = pos0_list.len();
    let total_rows = n_slots * BLOCK_ROWS;
    let tp = w.tp;
    let r = r.contiguous()?;
    let mut x_norm = kernels::rms_norm(&r, &w.layers[0].input_norm, eps)?;
    let num_layers = w.layers.len();
    for l in 0..num_layers {
        let layer = &w.layers[l];
        let coeff = layer.attn_conv.proj.forward_tc(&x_norm, None, DType::F32)?;
        let x_pre = kernels::dyn_conv(
            &x_norm,
            &coeff,
            &layer.attn_conv.base,
            ConvSide::Pre,
            DType::F16,
        )?;
        let qkv = layer.qkv.forward_tc(&x_pre, None, DType::F32)?;
        let (q, k, v) = if n_slots == 1 {
            kernels::qkv_norm_rope_split_with_theta(&QkvSplitInputs {
                qkv: &qkv,
                q_w: &layer.q_norm,
                k_w: &layer.k_norm,
                pos0: pos0_list[0],
                q_heads: tp.q_heads,
                kv_heads: tp.kv_heads,
                eps,
                rope_theta,
            })?
        } else {
            kernels::qkv_norm_rope_split_multi_with_theta(
                &MultiQkvSplitInputs {
                    qkv: &qkv,
                    q_w: &layer.q_norm,
                    k_w: &layer.k_norm,
                    pos0_list,
                    q_heads: tp.q_heads,
                    kv_heads: tp.kv_heads,
                    eps,
                },
                rope_theta,
            )?
        };
        let is_causal = cfg.layer_is_causal[l];
        let attn_o = if n_slots == 1 {
            kernels::block_attention_with_causal(
                &BlockAttnInputs {
                    q: &q,
                    k_blk: &k,
                    v_blk: &v,
                    ring_k: &rings[0][l].k,
                    ring_v: &rings[0][l].v,
                    ctx_len: ctx_lens[0],
                    block_pos: pos0_list[0],
                },
                is_causal,
            )?
            .reshape((total_rows, tp.q_width))?
        } else {
            let slots: Vec<MultiBlockAttnSlot<'_>> = (0..n_slots)
                .map(|s| MultiBlockAttnSlot {
                    ring_k: &rings[s][l].k,
                    ring_v: &rings[s][l].v,
                    ctx_len: ctx_lens[s],
                    block_pos: pos0_list[s],
                })
                .collect();
            kernels::block_attention_multi_with_causal(&q, &k, &v, &slots, is_causal)?
                .reshape((total_rows, tp.q_width))?
        };
        let o_local = layer.o.forward_tc(&attn_o, None, DType::F16)?;
        let o = w.reduce_hidden(&o_local)?.contiguous()?;
        let x_norm2 = kernels::dyn_conv_add_rms_norm(&ConvAddNormInputs {
            x: &o,
            coeff: &coeff,
            base: &layer.attn_conv.base,
            residual: &r,
            norm_w: &layer.post_norm,
            scale: 1.0,
            eps,
        })?;
        let coeff2 = layer.mlp_conv.proj.forward_tc(&x_norm2, None, DType::F32)?;
        let x_pre2 = kernels::dyn_conv(
            &x_norm2,
            &coeff2,
            &layer.mlp_conv.base,
            ConvSide::Pre,
            DType::F16,
        )?;
        let gu = layer.gate_up.forward_tc(&x_pre2, None, DType::F32)?;
        let (act, row_scale) = kernels::swiglu_scaled(&gu)?;
        // down_proj rescales swiglu activations and can exceed F16 range before conv+norm.
        let y_local = layer.down.forward_tc(&act, Some(&row_scale), DType::F32)?;
        let y = w.reduce_hidden(&y_local)?.contiguous()?;
        let next_norm = if l + 1 < num_layers {
            &w.layers[l + 1].input_norm
        } else {
            &w.norm
        };
        x_norm = kernels::dyn_conv_add_rms_norm(&ConvAddNormInputs {
            x: &y,
            coeff: &coeff2,
            base: &layer.mlp_conv.base,
            residual: &r,
            norm_w: next_norm,
            scale: 1.0,
            eps,
        })?;
    }
    Ok(x_norm)
}

fn append_context_multi_strided(
    w: &DrafterWeights,
    cfg: &QwenDFlashConfig,
    local_taps: &Tensor,
    append_pos: &[&Tensor],
    rings: &[&[LayerRing]],
) -> Result<()> {
    let eps = cfg.eps;
    let rope_theta = cfg.rope_theta_mode;
    let n_slots = append_pos.len();
    let fc_local = w.fc.forward_tc(local_taps, None, DType::F16)?;
    let ctx = w.reduce_hidden(&fc_local)?;
    let cn = kernels::rms_norm(&ctx.contiguous()?, &w.hidden_norm, eps)?;
    for (l, layer) in w.layers.iter().enumerate() {
        let kv = layer.kv.forward_tc(&cn, None, DType::F32)?.contiguous()?;
        if n_slots == 1 {
            kernels::kv_store_packed_with_theta(&KvStorePackedInputs {
                kv: &kv,
                k_w: &layer.k_norm,
                ring_k: &rings[0][l].k,
                ring_v: &rings[0][l].v,
                first_pos: append_pos[0],
                eps,
                rope_theta,
            })?;
        } else {
            let slots: Vec<MultiKvStoreSlot<'_>> = (0..n_slots)
                .map(|s| MultiKvStoreSlot {
                    ring_k: &rings[s][l].k,
                    ring_v: &rings[s][l].v,
                    first_pos: append_pos[s],
                    row_offset: s * BLOCK_ROWS,
                    rows: BLOCK_ROWS,
                })
                .collect();
            kernels::kv_store_packed_multi_with_theta(&kv, &layer.k_norm, &slots, eps, rope_theta)?;
        }
    }
    Ok(())
}

impl QwenDFlashProposer {
    pub fn load(
        config: &MtpConfig,
        device: &Device,
        comm: Option<&Arc<Comm>>,
        mask_embed: Tensor,
    ) -> Result<Self> {
        let dir = config.resolve_path()?;
        let mut cfg = QwenDFlashConfig::read(&dir)?;
        let causal_mode = env_tri_mode(ENV_DRAFTER_CAUSAL);
        cfg.layer_is_causal = resolve_layer_is_causal(cfg.layer_is_causal, causal_mode);
        if mask_embed.elem_count() != cfg.hidden_size {
            candle_core::bail!(
                "Qwen DFlash2 mask_embed has {} elements, expected hidden_size {}",
                mask_embed.elem_count(),
                cfg.hidden_size
            );
        }
        let weights = DrafterWeights::load(&dir, &cfg, device, comm)?;
        let draft_sampling = match config.draft_sampling_method {
            MtpDraftSamplingMethod::Auto => MtpDraftSamplingMethod::Probabilistic,
            other => other,
        };
        let (verify_out_dev, verify_stage, sparse_verify) = if device.is_cuda() {
            let stream = device.as_cuda_device()?.cuda_stream();
            (
                Some(Tensor::zeros(VERIFY_PREP_OUT_WORDS, DType::U32, device)?),
                Some(Arc::new(Mutex::new(PinnedVerifyStage::new(
                    &stream,
                    VERIFY_PREP_OUT_WORDS,
                )?))),
                Some(Mutex::new(SparseVerifyState::new(&stream, device)?)),
            )
        } else {
            (None, None, None)
        };
        let gpu_chain_enabled =
            env_enabled(ENV_DRAFTER_GPU_CHAIN) && env_enabled(ENV_DFLASH_GPU_CHAIN);
        tracing::info!(
            dir = %dir.display(),
            hidden = cfg.hidden_size,
            rope_theta = cfg.rope_theta,
            causal_mode = ?causal_mode,
            causal = ?cfg.layer_is_causal,
            tp_world = weights.tp.world,
            q_heads = weights.tp.q_heads,
            kv_heads = weights.tp.kv_heads,
            w4 = weights.fc.w4.is_some(),
            w8 = weights.fc.w8.is_some(),
            conv_w8 = weights.layers.first().is_some_and(|l| l.attn_conv.proj.w8.is_some()),
            gpu_chain = gpu_chain_enabled,
            mib = weights.bytes() / (1 << 20),
            "Loaded SM70 Qwen DFlash2 block8 drafter"
        );
        Ok(Self {
            cfg,
            weights,
            mask_embed: mask_embed
                .to_dtype(DType::F16)?
                .reshape((1, cfg.hidden_size))?
                .contiguous()?,
            device: device.clone(),
            draft_sampling,
            graphs_enabled: env_enabled(ENV_DRAFTER_GRAPHS),
            gpu_chain_enabled,
            draft_head_w4: None,
            head_gather_peers: None,
            verify_out_dev,
            verify_stage,
            sparse_verify,
            states: Mutex::new(HashMap::new()),
            free_states: Mutex::new(Vec::new()),
            graphs: Mutex::new(MultiGraphCache::default()),
        })
    }

    pub fn with_draft_head_w4(
        mut self,
        w4: DrafterW4Weight,
        peers: Option<V100GatherPeers>,
    ) -> Self {
        tracing::info!(
            local_vocab = w4.n,
            hidden = w4.k,
            mib = w4.bytes() / (1 << 20),
            p2p_gather = peers.is_some(),
            "Attached SM70 W4G64 fused draft lm_head"
        );
        self.draft_head_w4 = Some(w4);
        self.head_gather_peers = peers;
        self
    }

    fn head_key_ptr(&self, head: &dyn QuantMethod) -> u64 {
        match &self.draft_head_w4 {
            Some(w4) => w4 as *const DrafterW4Weight as u64,
            None => head as *const dyn QuantMethod as *const () as u64,
        }
    }

    pub fn block_size(&self) -> usize {
        self.cfg.block_size
    }

    pub(super) fn hidden_size(&self) -> usize {
        self.cfg.hidden_size
    }

    pub(super) fn tap_layers(&self) -> &[usize] {
        &self.cfg.target_layer_ids
    }

    pub fn draft_sampling_method(&self) -> MtpDraftSamplingMethod {
        self.draft_sampling
    }

    pub fn evict_cuda_graphs(&self, max_entries: usize) -> usize {
        let mut cache = self.graphs.lock().expect("qwen dflash graphs poisoned");
        if max_entries == usize::MAX {
            let n = cache.entries.len();
            cache.clear();
            return n;
        }
        cache.evict_lru(max_entries)
    }

    pub fn release_sequences(&self, seq_ids: &[usize]) {
        let mut states = self.states.lock().expect("qwen dflash states poisoned");
        let mut free = self.free_states.lock().expect("qwen dflash free poisoned");
        for &seq_id in seq_ids {
            if let Some(mut st) = states.remove(&seq_id) {
                st.reset_at(0);
                free.push(st);
            }
        }
    }

    fn get_or_alloc_state<'a>(
        states: &'a mut HashMap<usize, SeqDrafterState>,
        free: &mut Vec<SeqDrafterState>,
        seq_id: usize,
        kv_heads: usize,
        device: &Device,
    ) -> Result<&'a mut SeqDrafterState> {
        if !states.contains_key(&seq_id) {
            let st = match free.pop() {
                Some(mut recycled) => {
                    recycled.reset_at(0);
                    recycled
                }
                None => SeqDrafterState::new(kv_heads, device)?,
            };
            states.insert(seq_id, st);
        }
        Ok(states.get_mut(&seq_id).expect("inserted above"))
    }

    /// Appends the trailing window (`<= WINDOW` rows per sequence) of target prefill taps.
    pub fn prefill_append(
        &self,
        taps: &[&Tensor; 5],
        seq_ids: &[usize],
        spans: &[(usize, usize, usize)],
    ) -> Result<()> {
        if seq_ids.is_empty() || spans.len() != seq_ids.len() {
            return Ok(());
        }
        let mut states = self.states.lock().expect("qwen dflash states poisoned");
        let mut free = self.free_states.lock().expect("qwen dflash free poisoned");
        let tp = self.weights.tp;
        for (&seq_id, &(src_start, len, start_pos)) in seq_ids.iter().zip(spans) {
            if len == 0 {
                continue;
            }
            let st = Self::get_or_alloc_state(
                &mut states,
                &mut free,
                seq_id,
                tp.kv_heads,
                &self.device,
            )?;
            let keep = len.min(WINDOW);
            let skip = len - keep;
            let eff_src = src_start + skip;
            let eff_pos = start_pos + skip;
            if eff_pos != st.next_pos {
                st.reset_at(eff_pos);
            }
            for off in (0..keep).step_by(PREFILL_CHUNK_ROWS) {
                let chunk = PREFILL_CHUNK_ROWS.min(keep - off);
                let local_taps = kernels::pack_taps_rows_slice_h(
                    &PackTapsSlice {
                        taps,
                        row_offset: eff_src + off,
                        rows: chunk,
                        hidden: self.cfg.hidden_size,
                        col_start: tp.rank * tp.tap_width,
                        col_len: tp.tap_width,
                    },
                    None,
                )?;
                let fc_local = self.weights.fc.forward_tc(&local_taps, None, DType::F16)?;
                let ctx = self.weights.reduce_hidden(&fc_local)?;
                let cn =
                    kernels::rms_norm(&ctx.contiguous()?, &self.weights.hidden_norm, self.cfg.eps)?;
                let pos0 = Tensor::new(
                    &[i32::try_from(eff_pos + off).map_err(candle_core::Error::wrap)?],
                    &self.device,
                )?;
                for (l, layer) in self.weights.layers.iter().enumerate() {
                    let kv = layer.kv.forward_tc(&cn, None, DType::F32)?.contiguous()?;
                    kernels::kv_store_packed_with_theta(&KvStorePackedInputs {
                        kv: &kv,
                        k_w: &layer.k_norm,
                        ring_k: &st.rings[l].k,
                        ring_v: &st.rings[l].v,
                        first_pos: &pos0,
                        eps: self.cfg.eps,
                        rope_theta: self.cfg.rope_theta_mode,
                    })?;
                }
            }
            st.commit(eff_pos, keep);
        }
        Ok(())
    }

    pub fn propose_batch(
        &self,
        inp: &QwenDFlashProposeInputs<'_>,
    ) -> Result<SpeculativeProposalBatch> {
        let total = inp.slots.len();
        if total == 0 || !(1..=DRAFTS).contains(&inp.steps) {
            return Ok(SpeculativeProposalBatch::new(Vec::new()));
        }
        let mut proposals = Vec::with_capacity(total);
        for chunk_start in (0..total).step_by(MAX_MULTI_SLOTS) {
            let chunk_len = MAX_MULTI_SLOTS.min(total - chunk_start);
            let sub_slots = &inp.slots[chunk_start..chunk_start + chunk_len];
            let sub = self.propose_chunk(inp, sub_slots)?;
            proposals.extend(sub);
        }
        Ok(SpeculativeProposalBatch::new(proposals))
    }

    pub fn try_chain_greedy_b1(
        self: &Arc<Self>,
        inp: &GreedyChainInputs<'_>,
    ) -> Result<Option<GreedyChainedVerifyHandle>> {
        if !self.graphs_enabled || !self.gpu_chain_enabled {
            return Ok(None);
        }
        let steps = inp.staged_len;
        if steps == 0 || steps > DRAFTS || inp.source_rows != BLOCK_ROWS {
            return Ok(None);
        }
        let (Some(verify_out_dev), Some(verify_stage)) =
            (self.verify_out_dev.as_ref(), self.verify_stage.as_ref())
        else {
            return Ok(None);
        };
        if inp.packed_logits.dtype() != DType::F32
            || !inp.packed_logits.is_contiguous()
            || !inp.packed_logits.device().same_device(&self.device)
            || inp.prev_drafts.dtype() != DType::U32
            || !inp.prev_drafts.is_contiguous()
            || !inp.prev_drafts.device().same_device(&self.device)
            || inp.prev_drafts.dims() != [steps]
        {
            return Ok(None);
        }
        let rows = steps + 1;
        let packed_2d = match inp.packed_logits.dims() {
            [1, r, c] if *r == rows && *c == SHARDED_VERIFY_PACKED_COLS => {
                inp.packed_logits.reshape((rows, *c))?
            }
            [r, c] if *r == rows && *c == SHARDED_VERIFY_PACKED_COLS => inp.packed_logits.clone(),
            _ => return Ok(None),
        };
        let mut tap_ptrs = [0u64; TAP_COUNT];
        for (i, t) in inp.taps.iter().enumerate() {
            tap_ptrs[i] = dev_ptr(t)?;
        }
        let b1_slot = cuda_graph::last_b1_spec_input(&self.device, rows);
        let target_input_ptr = b1_slot.as_ref().map_or(0, |s| s.input_ids_ptr);

        let (state_id, prev_valid_len) = {
            let states = self.states.lock().expect("qwen dflash states poisoned");
            let Some(st) = states.get(&inp.seq_id) else {
                return Ok(None);
            };
            if st.next_pos != inp.base_len {
                return Ok(None);
            }
            (st.id, st.valid_len)
        };

        let mut state_ids = [0u64; MAX_MULTI_SLOTS];
        state_ids[0] = state_id;
        let key = MultiGraphKey {
            n_slots: 1,
            steps: steps as u8,
            sampled: false,
            head_ptr: self.head_key_ptr(inp.head),
            state_ids,
            tap_ptrs,
            target_input_ptr,
        };

        let cuda_stream = self.device.as_cuda_device()?.cuda_stream();
        let cu_stream = cuda_stream.cu_stream();
        let drafts_view = {
            let mut cache = self.graphs.lock().expect("qwen dflash graphs poisoned");
            let ready_entry = cache
                .entries
                .get(&key)
                .is_some_and(|e| e.in_graph_taps && matches!(e.stage, GraphStage::Captured(_)));
            if !ready_entry {
                return Ok(None);
            }
            cache.touch(key);
            let entry = cache.entries.get_mut(&key).expect("checked above");
            entry.host_stage.wait_ready()?;

            select_kernels::spec_verify_and_prep(&SpecVerifyPrepInputs {
                packed_logits: &packed_2d,
                prev_drafts: inp.prev_drafts,
                drafter_scalars: &entry.scalars,
                drafter_anchor: &entry.anchors,
                verify_out: verify_out_dev,
                staged_len: steps,
                base_len: inp.base_len,
                prev_valid_len,
                vocab_bound: inp.vocab_bound,
            })?;
            {
                let mut stage = verify_stage
                    .lock()
                    .expect("qwen dflash verify stage poisoned");
                dtoh_pinned_words(
                    stage.as_mut_ptr(),
                    verify_out_dev,
                    VERIFY_PREP_OUT_WORDS,
                    cu_stream,
                )?;
                stage.record_submitted(&cuda_stream)?;
            }
            let GraphStage::Captured(handle) = &entry.stage else {
                unreachable!("checked above");
            };
            let phase_timer = CudaPhaseTimer::start(&cuda_stream)?;
            handle.launch()?;
            if let Some(timer) = phase_timer {
                timer.finish(DFLASH_GRAPH_PHASE, 1, steps)?;
            }
            entry.drafts_out.i(0)?
        };

        let resident_target = b1_slot.map(|s| B1SpecResidentReady {
            generation: s.generation,
            replay_epoch: s.replay_epoch,
            q_len: s.q_len,
            state_index: s.state_index,
            input_ids_ptr: s.input_ids_ptr,
            expected_offset: 0,
        });
        let proposer = Arc::clone(self);
        let stage = Arc::clone(verify_stage);
        let seq_id = inp.seq_id;
        let base_len = inp.base_len;
        Ok(Some(GreedyChainedVerifyHandle::new(Box::new(move || {
            let words = stage
                .lock()
                .expect("qwen dflash verify stage poisoned")
                .wait_and_read()?;
            let status = words[0];
            let accepted = words[1] as usize;
            let bonus = words[2];
            let prev_drafts =
                words[VERIFY_PREP_DRAFTS_OFF..VERIFY_PREP_DRAFTS_OFF + steps].to_vec();
            if status != VERIFY_PREP_STATUS_OK || accepted > steps {
                let mut states = proposer.states.lock().expect("qwen dflash states poisoned");
                if let Some(st) = states.get_mut(&seq_id) {
                    st.reset_at(base_len);
                }
                cuda_graph::invalidate_b1_spec_input_ready();
                return Ok(GreedyChainedVerifyOutcome::InvalidStatus { prev_drafts });
            }
            let targets =
                words[VERIFY_PREP_TARGETS_OFF..VERIFY_PREP_TARGETS_OFF + steps + 1].to_vec();
            let keep_rows = accepted + 1;
            let next_base_len = base_len + keep_rows;
            {
                let mut states = proposer.states.lock().expect("qwen dflash states poisoned");
                if let Some(st) = states.get_mut(&seq_id) {
                    st.commit(base_len, keep_rows);
                }
            }
            let ready = ChainedProposeReady {
                seq_id,
                bonus,
                next_base_len,
                keep_rows,
                steps,
                drafts: drafts_view,
                cand_ids: None,
                cand_probs: None,
                sampling_key: None,
                device: proposer.device.clone(),
                resident_target,
            };
            Ok(GreedyChainedVerifyOutcome::Verified {
                targets,
                prev_drafts,
                ready: Box::new(ready),
            })
        }))))
    }

    pub fn try_chain_sparse_b1(
        self: &Arc<Self>,
        inp: &SparseChainInputs<'_>,
    ) -> Result<Option<SparseChainedVerifyHandle>> {
        if !self.graphs_enabled || !self.gpu_chain_enabled {
            return Ok(None);
        }
        let steps = inp.staged_len;
        if steps == 0
            || steps > DRAFTS
            || inp.source_rows != BLOCK_ROWS
            || inp.vocab_bound == 0
            || inp.vocab_bound > i32::MAX as usize
            || inp.sampling.top_k > SHARDED_VERIFY_TOPK
            || !(inp.sampling.inv_temp > 0.0)
            || !inp.sampling.inv_temp.is_finite()
        {
            return Ok(None);
        }
        let (Some(verify_out_dev), Some(verify_stage), Some(sparse_verify)) = (
            self.verify_out_dev.as_ref(),
            self.verify_stage.as_ref(),
            self.sparse_verify.as_ref(),
        ) else {
            return Ok(None);
        };
        if inp.packed_logits.dtype() != DType::F32
            || !inp.packed_logits.is_contiguous()
            || !inp.packed_logits.device().same_device(&self.device)
            || inp.prev_drafts.dtype() != DType::U32
            || !inp.prev_drafts.is_contiguous()
            || !inp.prev_drafts.device().same_device(&self.device)
            || inp.prev_drafts.dims() != [steps]
        {
            return Ok(None);
        }
        let rows = steps + 1;
        let packed_2d = match inp.packed_logits.dims() {
            [1, r, c] if *r == rows && *c == SHARDED_VERIFY_PACKED_COLS => {
                inp.packed_logits.reshape((rows, *c))?
            }
            [r, c] if *r == rows && *c == SHARDED_VERIFY_PACKED_COLS => inp.packed_logits.clone(),
            _ => return Ok(None),
        };
        let (q_width, sparse_q_ptrs) = match (inp.q_token_ids, inp.q_probs) {
            (None, None) => (1usize, None),
            (Some(ids), Some(probs)) => {
                let [pos, width] = *ids.dims() else {
                    return Ok(None);
                };
                if pos != steps
                    || width == 0
                    || width > SPARSE_REJECTION_MAX_Q_WIDTH
                    || probs.dims() != [steps, width]
                    || ids.dtype() != DType::U32
                    || probs.dtype() != DType::F32
                    || !ids.is_contiguous()
                    || !probs.is_contiguous()
                    || !ids.device().same_device(&self.device)
                    || !probs.device().same_device(&self.device)
                {
                    return Ok(None);
                }
                (width, Some((dev_ptr(ids)?, dev_ptr(probs)?)))
            }
            _ => return Ok(None),
        };
        let packed_ptr = dev_ptr(&packed_2d)?;
        let prev_drafts_ptr = dev_ptr(inp.prev_drafts)?;
        let mut tap_ptrs = [0u64; TAP_COUNT];
        for (i, t) in inp.taps.iter().enumerate() {
            tap_ptrs[i] = dev_ptr(t)?;
        }
        let b1_slot = cuda_graph::last_b1_spec_input(&self.device, rows);
        let target_input_ptr = b1_slot.as_ref().map_or(0, |s| s.input_ids_ptr);

        let (state_id, prev_valid_len) = {
            let states = self.states.lock().expect("qwen dflash states poisoned");
            let Some(st) = states.get(&inp.seq_id) else {
                return Ok(None);
            };
            if st.next_pos != inp.base_len {
                return Ok(None);
            }
            (st.id, st.valid_len)
        };

        let next_sampled = self.draft_sampling != MtpDraftSamplingMethod::Greedy;
        let mut state_ids = [0u64; MAX_MULTI_SLOTS];
        state_ids[0] = state_id;
        let key = MultiGraphKey {
            n_slots: 1,
            steps: steps as u8,
            sampled: next_sampled,
            head_ptr: self.head_key_ptr(inp.head),
            state_ids,
            tap_ptrs,
            target_input_ptr,
        };

        let cuda_stream = self.device.as_cuda_device()?.cuda_stream();
        let cu_stream = cuda_stream.cu_stream();
        let (drafts_view, cand_ids_view, cand_probs_view) = {
            let mut cache = self.graphs.lock().expect("qwen dflash graphs poisoned");
            let ready_entry = cache.entries.get(&key).is_some_and(|e| {
                e.in_graph_taps
                    && matches!(e.stage, GraphStage::Captured(_))
                    && (!next_sampled
                        || (e.sampling_buf.is_some()
                            && e.cand_ids_out.is_some()
                            && e.cand_probs_out.is_some()
                            && e.staged_out[0].cand_ids.is_some()
                            && e.staged_out[0].cand_probs.is_some()))
            });
            if !ready_entry {
                return Ok(None);
            }
            cache.touch(key);
            let entry = cache.entries.get_mut(&key).expect("checked above");
            let mut sv = sparse_verify
                .lock()
                .expect("qwen dflash sparse verify poisoned");
            let params_base_ptr = dev_ptr(&sv.params_dev)?;
            let outcomes_ptr = dev_ptr(&sv.outcomes_dev)?;
            let det_q_probs_ptr = dev_ptr(&sv.det_q_probs)?;
            sv.params_host.wait_ready()?;
            entry.host_stage.wait_ready()?;

            // Draw RNG only after all preconditions and graph capture readiness succeed.
            let (accept_u, sample_u, draft_u) = {
                let mut guard = inp
                    .seq_rng
                    .lock()
                    .expect("could not lock sequence sampling rng");
                let accept: Vec<f32> = (0..steps).map(|_| guard.random::<f32>()).collect();
                let sample: f32 = guard.random::<f32>();
                let draft = next_sampled.then(|| {
                    (0..steps)
                        .map(|_| guard.random::<f32>())
                        .collect::<Vec<f32>>()
                });
                (accept, sample, draft)
            };

            let eff_top_k = if inp.sampling.top_k == 0 {
                SHARDED_VERIFY_TOPK
            } else {
                inp.sampling.top_k
            };
            {
                let buf = sv.params_host.as_mut_slice();
                buf.fill(0);
                buf[0] = inp.sampling.inv_temp.to_bits();
                buf[1] = eff_top_k as u32;
                buf[2] = inp.sampling.top_p.to_bits();
                buf[3] = inp.sampling.min_p.to_bits();
                for (i, &u) in accept_u.iter().enumerate() {
                    buf[SPARSE_VERIFY_ACCEPT_OFF + i] = u.to_bits();
                }
                buf[SPARSE_VERIFY_SAMPLE_OFF] = sample_u.to_bits();
            }
            htod_pinned_words(
                &sv.params_dev,
                sv.params_host.as_ptr(),
                0,
                SPARSE_VERIFY_PARAMS_WORDS,
                cu_stream,
            )?;
            sv.params_host.record_submitted(&cuda_stream)?;

            if let Some(ref draft_u) = draft_u {
                let sampling_off = SCALARS_PER_SLOT + 1;
                let sampling_elems = SAMPLE_SPEC_FIELDS + steps;
                {
                    let buf = entry.host_stage.as_mut_slice();
                    buf[sampling_off] = inp.sampling.inv_temp.to_bits();
                    buf[sampling_off + 1] = (inp.sampling.top_k as f32).to_bits();
                    buf[sampling_off + 2] = inp.sampling.top_p.to_bits();
                    buf[sampling_off + 3] = inp.sampling.min_p.to_bits();
                    for (j, &u) in draft_u.iter().enumerate() {
                        buf[sampling_off + SAMPLE_SPEC_FIELDS + j] = u.to_bits();
                    }
                }
                htod_pinned_words(
                    entry.sampling_buf.as_ref().expect("checked above"),
                    entry.host_stage.as_ptr(),
                    sampling_off,
                    sampling_elems,
                    cu_stream,
                )?;
                entry.host_stage.record_submitted(&cuda_stream)?;
            }

            let (q_ids_ptr, q_probs_ptr) = match sparse_q_ptrs {
                Some((ids_p, probs_p)) => (ids_p, probs_p),
                None => (prev_drafts_ptr, det_q_probs_ptr),
            };
            let word_bytes = std::mem::size_of::<u32>() as u64;
            // Safety: all device buffers stay live on `cuda_stream` for this launch.
            unsafe {
                crate::cuda::ffi::sparse_rejection_topk_f32(
                    packed_ptr as *const f32,
                    prev_drafts_ptr as *const u32,
                    q_ids_ptr as *const u32,
                    q_probs_ptr as *const f32,
                    params_base_ptr as *const f32,
                    (params_base_ptr + word_bytes) as *const u32,
                    (params_base_ptr + 2 * word_bytes) as *const f32,
                    (params_base_ptr + 3 * word_bytes) as *const f32,
                    (params_base_ptr + (SPARSE_VERIFY_ACCEPT_OFF as u64) * word_bytes)
                        as *const f32,
                    (params_base_ptr + (SPARSE_VERIFY_SAMPLE_OFF as u64) * word_bytes)
                        as *const f32,
                    outcomes_ptr as *mut u32,
                    1,
                    steps as i32,
                    inp.vocab_bound as i32,
                    q_width as i32,
                    SHARDED_VERIFY_TOPK as i32,
                    cu_stream as i64,
                );
            }
            select_kernels::spec_prep_from_verified(&SpecPrepVerifiedInputs {
                outcomes: &sv.outcomes_dev,
                prev_drafts: inp.prev_drafts,
                drafter_scalars: &entry.scalars,
                drafter_anchor: &entry.anchors,
                verify_out: verify_out_dev,
                staged_len: steps,
                base_len: inp.base_len,
                prev_valid_len,
                vocab_bound: inp.vocab_bound,
            })?;
            {
                let mut stage = verify_stage
                    .lock()
                    .expect("qwen dflash verify stage poisoned");
                dtoh_pinned_words(
                    stage.as_mut_ptr(),
                    verify_out_dev,
                    VERIFY_PREP_OUT_WORDS,
                    cu_stream,
                )?;
                stage.record_submitted(&cuda_stream)?;
            }
            let GraphStage::Captured(handle) = &entry.stage else {
                unreachable!("checked above");
            };
            let phase_timer = CudaPhaseTimer::start(&cuda_stream)?;
            handle.launch()?;
            if let Some(timer) = phase_timer {
                timer.finish(DFLASH_GRAPH_PHASE, 1, steps)?;
            }
            if next_sampled {
                // Ping-pong into the other staged slot so fallback keeps previous q_ids/q_probs intact.
                let out_slot = entry.staged_cursor;
                entry.staged_cursor ^= 1;
                let dst = &entry.staged_out[out_slot];
                dtod_bytes(
                    &dst.drafts,
                    &entry.drafts_out,
                    entry.drafts_out.elem_count() * std::mem::size_of::<u32>(),
                )?;
                let src_ids = entry.cand_ids_out.as_ref().expect("checked above");
                let src_probs = entry.cand_probs_out.as_ref().expect("checked above");
                let dst_ids = dst.cand_ids.as_ref().expect("checked above");
                let dst_probs = dst.cand_probs.as_ref().expect("checked above");
                dtod_bytes(
                    dst_ids,
                    src_ids,
                    src_ids.elem_count() * std::mem::size_of::<u32>(),
                )?;
                dtod_bytes(
                    dst_probs,
                    src_probs,
                    src_probs.elem_count() * std::mem::size_of::<f32>(),
                )?;
                (
                    dst.drafts.i(0)?,
                    Some(dst_ids.clone()),
                    Some(dst_probs.clone()),
                )
            } else {
                (entry.drafts_out.i(0)?, None, None)
            }
        };

        let sampling_key = next_sampled.then_some(inp.sampling.bits_key());
        let resident_target = b1_slot.map(|s| B1SpecResidentReady {
            generation: s.generation,
            replay_epoch: s.replay_epoch,
            q_len: s.q_len,
            state_index: s.state_index,
            input_ids_ptr: s.input_ids_ptr,
            expected_offset: 0,
        });
        let proposer = Arc::clone(self);
        let stage = Arc::clone(verify_stage);
        let seq_id = inp.seq_id;
        let base_len = inp.base_len;
        let vocab_bound = inp.vocab_bound;
        Ok(Some(SparseChainedVerifyHandle::new(Box::new(move || {
            let words = stage
                .lock()
                .expect("qwen dflash verify stage poisoned")
                .wait_and_read()?;
            let status = words[0];
            let accepted = words[1] as usize;
            let bonus = words[2];
            let prev_drafts =
                words[VERIFY_PREP_DRAFTS_OFF..VERIFY_PREP_DRAFTS_OFF + steps].to_vec();
            if status != SPARSE_REJECTION_STATUS_OK
                || accepted > steps
                || (bonus as usize) >= vocab_bound
            {
                let mut states = proposer.states.lock().expect("qwen dflash states poisoned");
                if let Some(st) = states.get_mut(&seq_id) {
                    st.reset_at(base_len);
                }
                cuda_graph::invalidate_b1_spec_input_ready();
                return Ok(SparseChainedVerifyOutcome::InvalidStatus {
                    status,
                    prev_drafts,
                });
            }
            let keep_rows = accepted + 1;
            let next_base_len = base_len + keep_rows;
            {
                let mut states = proposer.states.lock().expect("qwen dflash states poisoned");
                if let Some(st) = states.get_mut(&seq_id) {
                    st.commit(base_len, keep_rows);
                }
            }
            let ready = ChainedProposeReady {
                seq_id,
                bonus,
                next_base_len,
                keep_rows,
                steps,
                drafts: drafts_view,
                cand_ids: cand_ids_view,
                cand_probs: cand_probs_view,
                sampling_key,
                device: proposer.device.clone(),
                resident_target,
            };
            Ok(SparseChainedVerifyOutcome::Verified {
                accepted_drafts: accepted,
                continuation_token: bonus,
                prev_drafts,
                ready: Box::new(ready),
            })
        }))))
    }

    fn propose_chunk(
        &self,
        inp: &QwenDFlashProposeInputs<'_>,
        slots: &[QwenDFlashProposeSlot],
    ) -> Result<Vec<SpeculativeProposal>> {
        let n_slots = slots.len();
        let steps = inp.steps;
        let sampled = slots.iter().any(|s| s.sampling.is_some());
        let mut states = self.states.lock().expect("qwen dflash states poisoned");
        let mut free = self.free_states.lock().expect("qwen dflash free poisoned");

        let mut append_meta = Vec::with_capacity(n_slots);
        let mut all_have_append = true;
        for sl in slots {
            let st = Self::get_or_alloc_state(
                &mut states,
                &mut free,
                sl.seq_id,
                self.weights.tp.kv_heads,
                &self.device,
            )?;
            let (append_first, needed, ctx_len) = st.plan_append(sl.base_len, sl.count);
            if needed == 0 || needed > BLOCK_ROWS {
                all_have_append = false;
            }
            let src_start = sl.batch_idx * inp.source_rows + (sl.count - needed);
            append_meta.push((st.id, append_first, needed, src_start, ctx_len));
        }

        let use_graph = self.graphs_enabled && inp.use_graphs && all_have_append;
        if use_graph {
            let mut state_ids = [0u64; MAX_MULTI_SLOTS];
            for (i, m) in append_meta.iter().enumerate() {
                state_ids[i] = m.0;
            }
            let in_graph_taps =
                n_slots == 1 && inp.source_rows == BLOCK_ROWS && append_meta[0].3 == 0;
            let mut tap_ptrs = [0u64; TAP_COUNT];
            if in_graph_taps {
                for (i, t) in inp.taps.iter().enumerate() {
                    tap_ptrs[i] = dev_ptr(t)?;
                }
            }
            let b1_slot = if in_graph_taps {
                cuda_graph::last_b1_spec_input(&self.device, steps + 1)
            } else {
                None
            };
            let target_input_ptr = b1_slot.as_ref().map_or(0, |s| s.input_ids_ptr);
            let key = MultiGraphKey {
                n_slots: n_slots as u8,
                steps: steps as u8,
                sampled,
                head_ptr: self.head_key_ptr(inp.head),
                state_ids,
                tap_ptrs,
                target_input_ptr,
            };
            let result = self.run_graphed_chunk(GraphedChunkCtx {
                key,
                in_graph_taps,
                b1_slot,
                inp,
                slots,
                append_meta: &append_meta,
                states: &states,
            })?;
            for (sl, &(_, append_first, needed, _, _)) in slots.iter().zip(&append_meta) {
                let st = states.get_mut(&sl.seq_id).expect("state exists");
                st.commit(append_first, needed);
            }
            return Ok(result);
        }

        // Eager fallback: handles needed == 0 (first step after prefill) or CUDA graphs disabled.
        let tp = self.weights.tp;
        for (sl, &(_, append_first, needed, src_start, _)) in slots.iter().zip(&append_meta) {
            if needed == 0 {
                continue;
            }
            let st = states.get_mut(&sl.seq_id).expect("state exists");
            let local_taps = kernels::pack_taps_rows_slice_h(
                &PackTapsSlice {
                    taps: inp.taps,
                    row_offset: src_start,
                    rows: needed,
                    hidden: self.cfg.hidden_size,
                    col_start: tp.rank * tp.tap_width,
                    col_len: tp.tap_width,
                },
                None,
            )?;
            let fc_local = self.weights.fc.forward_tc(&local_taps, None, DType::F16)?;
            let ctx = self.weights.reduce_hidden(&fc_local)?;
            let cn =
                kernels::rms_norm(&ctx.contiguous()?, &self.weights.hidden_norm, self.cfg.eps)?;
            let pos0 = Tensor::new(
                &[i32::try_from(append_first).map_err(candle_core::Error::wrap)?],
                &self.device,
            )?;
            for (l, layer) in self.weights.layers.iter().enumerate() {
                let kv = layer.kv.forward_tc(&cn, None, DType::F32)?.contiguous()?;
                kernels::kv_store_packed_with_theta(&KvStorePackedInputs {
                    kv: &kv,
                    k_w: &layer.k_norm,
                    ring_k: &st.rings[l].k,
                    ring_v: &st.rings[l].v,
                    first_pos: &pos0,
                    eps: self.cfg.eps,
                    rope_theta: self.cfg.rope_theta_mode,
                })?;
            }
            st.commit(append_first, needed);
        }

        let anchors_vec: Vec<u32> = slots.iter().map(|s| s.anchor).collect();
        let anchors_dev = Tensor::from_vec(anchors_vec, n_slots, &self.device)?;
        let anchor_embeds = (inp.embed_fn)(&anchors_dev)?.contiguous()?;
        let embeds = Tensor::zeros(
            (n_slots * BLOCK_ROWS, self.cfg.hidden_size),
            DType::F32,
            &self.device,
        )?;
        if n_slots == 1 {
            kernels::pack_block_embeds_into(&anchor_embeds, &self.mask_embed, &embeds)?;
        } else {
            kernels::pack_multi_block_embeds_into(
                &anchor_embeds,
                &self.mask_embed,
                n_slots,
                &embeds,
            )?;
        }
        let mut scalar_host = Vec::with_capacity(n_slots * 2);
        for (sl, &(_, _, _, _, ctx_len)) in slots.iter().zip(&append_meta) {
            scalar_host.push(i32::try_from(sl.base_len).map_err(candle_core::Error::wrap)?);
            scalar_host.push(i32::try_from(ctx_len).map_err(candle_core::Error::wrap)?);
        }
        let scalar_dev = Tensor::from_vec(scalar_host, n_slots * 2, &self.device)?;
        let pos_tensors: Vec<Tensor> = (0..n_slots)
            .map(|i| scalar_dev.narrow(0, i * 2, 1))
            .collect::<Result<_>>()?;
        let ctx_tensors: Vec<Tensor> = (0..n_slots)
            .map(|i| scalar_dev.narrow(0, i * 2 + 1, 1))
            .collect::<Result<_>>()?;
        let pos_refs: Vec<&Tensor> = pos_tensors.iter().collect();
        let ctx_refs: Vec<&Tensor> = ctx_tensors.iter().collect();
        let ring_refs: Vec<&[LayerRing]> = slots
            .iter()
            .map(|sl| {
                states
                    .get(&sl.seq_id)
                    .expect("state exists")
                    .rings
                    .as_slice()
            })
            .collect();

        let hidden = run_block_layers_multi(
            &self.weights,
            &self.cfg,
            &embeds,
            &pos_refs,
            &ctx_refs,
            &ring_refs,
        )?;
        let draft_hidden = extract_draft_rows(&hidden, n_slots, steps)?;
        let (vals, ids) = head_topk16_device(
            self.draft_head_w4.as_ref(),
            self.head_gather_peers.as_ref(),
            inp.head,
            inp.head_shard.as_ref().map(|h| QwenDFlashHeadShard {
                all_reduce: h.all_reduce,
                rank: h.rank,
                world_size: h.world_size,
                local_vocab: h.local_vocab,
            }),
            &draft_hidden,
        )?;
        let g = self
            .weights
            .hidden_projection
            .forward_tc(&draft_hidden, None, DType::F32)?;
        let drafts_out = Tensor::zeros((n_slots, steps), DType::U32, &self.device)?;
        let sel_in = MultiSelectorInputs {
            vals: &vals,
            ids: &ids,
            g: &g,
            pred: &self.weights.pred_codebook,
            succ: &self.weights.succ_codebook,
            anchors: &anchors_dev,
        };
        if sampled {
            let (specs_dev, uniforms_dev) = self.upload_sampling_inputs(slots, steps)?;
            let probs_out = Tensor::zeros((n_slots * steps, CANDIDATES), DType::F32, &self.device)?;
            select_kernels::selector_walk_multi_sampled_into(
                &sel_in,
                &specs_dev,
                &uniforms_dev,
                n_slots,
                steps,
                MultiSampledWalkOut {
                    drafts: &drafts_out,
                    probs: &probs_out,
                },
            )?;
            build_proposals(slots, steps, &drafts_out, Some((&ids, &probs_out)))
        } else {
            select_kernels::selector_walk_multi_greedy_into(&sel_in, n_slots, steps, &drafts_out)?;
            build_proposals(slots, steps, &drafts_out, None)
        }
    }

    fn upload_sampling_inputs(
        &self,
        slots: &[QwenDFlashProposeSlot],
        steps: usize,
    ) -> Result<(Tensor, Tensor)> {
        let n_slots = slots.len();
        let mut specs = vec![0.0f32; n_slots * SAMPLE_SPEC_FIELDS];
        let mut uniforms = vec![0.0f32; n_slots * steps];
        for (i, sl) in slots.iter().enumerate() {
            if let Some(sp) = &sl.sampling {
                specs[i * SAMPLE_SPEC_FIELDS] = sp.inv_temp;
                specs[i * SAMPLE_SPEC_FIELDS + 1] = sp.top_k as f32;
                specs[i * SAMPLE_SPEC_FIELDS + 2] = sp.top_p;
                specs[i * SAMPLE_SPEC_FIELDS + 3] = sp.min_p;
                for (j, &u) in sp.uniforms.iter().take(steps).enumerate() {
                    uniforms[i * steps + j] = u;
                }
            }
        }
        let specs_t = Tensor::from_vec(specs, (n_slots, SAMPLE_SPEC_FIELDS), &self.device)?;
        let uniforms_t = Tensor::from_vec(uniforms, (n_slots, steps), &self.device)?;
        Ok((specs_t, uniforms_t))
    }

    fn run_graphed_chunk(&self, ctx: GraphedChunkCtx<'_>) -> Result<Vec<SpeculativeProposal>> {
        let GraphedChunkCtx {
            key,
            in_graph_taps,
            b1_slot,
            inp,
            slots,
            append_meta,
            states,
        } = ctx;
        let n_slots = slots.len();
        let steps = inp.steps;
        let sampled = key.sampled;
        let tp = self.weights.tp;
        let scalars_elems = n_slots * SCALARS_PER_SLOT;
        let specs_elems = if sampled {
            n_slots * SAMPLE_SPEC_FIELDS
        } else {
            0
        };
        let uniforms_elems = if sampled { n_slots * steps } else { 0 };
        let sampling_elems = specs_elems + uniforms_elems;
        let stage_words = scalars_elems + n_slots + sampling_elems;
        let cuda_stream = self.device.as_cuda_device()?.cuda_stream();

        let mut cache = self.graphs.lock().expect("qwen dflash graphs poisoned");
        if !cache.entries.contains_key(&key) {
            cache.evict_lru(MAX_CACHED_MULTI_GRAPHS.saturating_sub(1));
            let entry = MultiGraphEntry {
                taps: Tensor::zeros(
                    (n_slots * BLOCK_ROWS, tp.tap_width),
                    DType::F16,
                    &self.device,
                )?,
                embeds: Tensor::zeros(
                    (n_slots * BLOCK_ROWS, self.cfg.hidden_size),
                    DType::F32,
                    &self.device,
                )?,
                scalars: Tensor::zeros(scalars_elems, DType::I32, &self.device)?,
                anchors: Tensor::zeros(n_slots, DType::U32, &self.device)?,
                sampling_buf: sampled
                    .then(|| Tensor::zeros(sampling_elems, DType::F32, &self.device))
                    .transpose()?,
                host_stage: PinnedStepStage::new(&cuda_stream, stage_words)?,
                drafts_out: Tensor::zeros((n_slots, steps), DType::U32, &self.device)?,
                cand_ids_out: sampled
                    .then(|| Tensor::zeros((n_slots * steps, CANDIDATES), DType::U32, &self.device))
                    .transpose()?,
                cand_probs_out: sampled
                    .then(|| Tensor::zeros((n_slots * steps, CANDIDATES), DType::F32, &self.device))
                    .transpose()?,
                staged_out: [
                    StagedGraphOutputs::new(n_slots, steps, sampled, &self.device)?,
                    StagedGraphOutputs::new(n_slots, steps, sampled, &self.device)?,
                ],
                staged_cursor: 0,
                in_graph_taps,
                target_input: b1_slot.as_ref().map(|s| s.input_ids.clone()),
                stage: GraphStage::Cold,
            };
            cache.entries.insert(key, entry);
        }
        cache.touch(key);
        let entry = cache.entries.get_mut(&key).expect("inserted above");

        let col_start = tp.rank * tp.tap_width;
        if !entry.in_graph_taps {
            let mut ranges = [MultiTapRange {
                src_offset: 0,
                rows: 0,
            }; MAX_MULTI_SLOTS];
            for (i, &(_, _, needed, src_start, _)) in append_meta.iter().enumerate() {
                ranges[i] = MultiTapRange {
                    src_offset: src_start,
                    rows: needed,
                };
            }
            if n_slots == 1 {
                kernels::pack_taps_rows_slice_h(
                    &PackTapsSlice {
                        taps: inp.taps,
                        row_offset: ranges[0].src_offset,
                        rows: ranges[0].rows,
                        hidden: self.cfg.hidden_size,
                        col_start,
                        col_len: tp.tap_width,
                    },
                    Some(&entry.taps),
                )?;
            } else {
                kernels::pack_multi_taps_rows_strided_slice_h(
                    &PackMultiTapsSlice {
                        taps: inp.taps,
                        ranges: &ranges[..n_slots],
                        slot_stride_rows: BLOCK_ROWS,
                        hidden: self.cfg.hidden_size,
                        col_start,
                        col_len: tp.tap_width,
                    },
                    &entry.taps,
                )?;
            }
        }

        entry.host_stage.wait_ready()?;
        {
            let buf = entry.host_stage.as_mut_slice();
            for (i, (sl, &(_, append_first, _, _, ctx_len))) in
                slots.iter().zip(append_meta).enumerate()
            {
                let base = i * SCALARS_PER_SLOT;
                buf[base + APPEND_FIRST_OFF] =
                    i32::try_from(append_first).map_err(candle_core::Error::wrap)? as u32;
                buf[base + BLOCK_FIRST_OFF] =
                    i32::try_from(sl.base_len).map_err(candle_core::Error::wrap)? as u32;
                buf[base + CTX_LEN_OFF] =
                    i32::try_from(ctx_len).map_err(candle_core::Error::wrap)? as u32;
                buf[scalars_elems + i] = sl.anchor;
            }
            if sampled {
                let sampling_off = scalars_elems + n_slots;
                let uniforms_off = sampling_off + specs_elems;
                buf[sampling_off..sampling_off + sampling_elems].fill(0);
                for (i, sl) in slots.iter().enumerate() {
                    if let Some(sp) = &sl.sampling {
                        let sb = sampling_off + i * SAMPLE_SPEC_FIELDS;
                        buf[sb] = sp.inv_temp.to_bits();
                        buf[sb + 1] = (sp.top_k as f32).to_bits();
                        buf[sb + 2] = sp.top_p.to_bits();
                        buf[sb + 3] = sp.min_p.to_bits();
                        let ub = uniforms_off + i * steps;
                        for (j, &u) in sp.uniforms.iter().take(steps).enumerate() {
                            buf[ub + j] = u.to_bits();
                        }
                    }
                }
            }
        }
        let stage_ptr = entry.host_stage.as_ptr();
        let cu_stream = cuda_stream.cu_stream();
        htod_pinned_words(&entry.scalars, stage_ptr, 0, scalars_elems, cu_stream)?;
        htod_pinned_words(&entry.anchors, stage_ptr, scalars_elems, n_slots, cu_stream)?;
        if sampled {
            htod_pinned_words(
                entry.sampling_buf.as_ref().expect("sampled buffer"),
                stage_ptr,
                scalars_elems + n_slots,
                sampling_elems,
                cu_stream,
            )?;
        }
        entry.host_stage.record_submitted(&cuda_stream)?;

        let body = |entry: &MultiGraphEntry| -> Result<()> {
            if entry.in_graph_taps {
                kernels::pack_taps_rows_slice_h(
                    &PackTapsSlice {
                        taps: inp.taps,
                        row_offset: 0,
                        rows: BLOCK_ROWS,
                        hidden: self.cfg.hidden_size,
                        col_start,
                        col_len: tp.tap_width,
                    },
                    Some(&entry.taps),
                )?;
            }
            let anchor_embeds = (inp.embed_fn)(&entry.anchors)?.contiguous()?;
            if n_slots == 1 {
                kernels::pack_block_embeds_into(&anchor_embeds, &self.mask_embed, &entry.embeds)?;
            } else {
                kernels::pack_multi_block_embeds_into(
                    &anchor_embeds,
                    &self.mask_embed,
                    n_slots,
                    &entry.embeds,
                )?;
            }
            let ring_refs: Vec<&[LayerRing]> = slots
                .iter()
                .map(|sl| {
                    states
                        .get(&sl.seq_id)
                        .expect("state exists")
                        .rings
                        .as_slice()
                })
                .collect();
            let append_pos: Vec<Tensor> = (0..n_slots)
                .map(|i| {
                    entry
                        .scalars
                        .narrow(0, i * SCALARS_PER_SLOT + APPEND_FIRST_OFF, 1)
                })
                .collect::<Result<_>>()?;
            let block_pos: Vec<Tensor> = (0..n_slots)
                .map(|i| {
                    entry
                        .scalars
                        .narrow(0, i * SCALARS_PER_SLOT + BLOCK_FIRST_OFF, 1)
                })
                .collect::<Result<_>>()?;
            let ctx_lens: Vec<Tensor> = (0..n_slots)
                .map(|i| {
                    entry
                        .scalars
                        .narrow(0, i * SCALARS_PER_SLOT + CTX_LEN_OFF, 1)
                })
                .collect::<Result<_>>()?;
            let append_refs: Vec<&Tensor> = append_pos.iter().collect();
            let block_refs: Vec<&Tensor> = block_pos.iter().collect();
            let ctx_refs: Vec<&Tensor> = ctx_lens.iter().collect();

            append_context_multi_strided(
                &self.weights,
                &self.cfg,
                &entry.taps,
                &append_refs,
                &ring_refs,
            )?;
            let hidden = run_block_layers_multi(
                &self.weights,
                &self.cfg,
                &entry.embeds,
                &block_refs,
                &ctx_refs,
                &ring_refs,
            )?;
            let draft_hidden = extract_draft_rows(&hidden, n_slots, steps)?;
            let (vals, ids) = head_topk16_device(
                self.draft_head_w4.as_ref(),
                self.head_gather_peers.as_ref(),
                inp.head,
                inp.head_shard.as_ref().map(|h| QwenDFlashHeadShard {
                    all_reduce: h.all_reduce,
                    rank: h.rank,
                    world_size: h.world_size,
                    local_vocab: h.local_vocab,
                }),
                &draft_hidden,
            )?;
            let g = self
                .weights
                .hidden_projection
                .forward_tc(&draft_hidden, None, DType::F32)?;
            let sel_in = MultiSelectorInputs {
                vals: &vals,
                ids: &ids,
                g: &g,
                pred: &self.weights.pred_codebook,
                succ: &self.weights.succ_codebook,
                anchors: &entry.anchors,
            };
            if sampled {
                let ids_out = entry.cand_ids_out.as_ref().expect("sampled ids out");
                let probs_out = entry.cand_probs_out.as_ref().expect("sampled probs out");
                let sampling_buf = entry.sampling_buf.as_ref().expect("sampled buffer");
                let specs = sampling_buf
                    .narrow(0, 0, specs_elems)?
                    .reshape((n_slots, SAMPLE_SPEC_FIELDS))?;
                let uniforms = sampling_buf
                    .narrow(0, specs_elems, uniforms_elems)?
                    .reshape((n_slots, steps))?;
                dtod_bytes(ids_out, &ids, ids.elem_count() * std::mem::size_of::<u32>())?;
                select_kernels::selector_walk_multi_sampled_into_with_next(
                    &sel_in,
                    &specs,
                    &uniforms,
                    n_slots,
                    steps,
                    MultiSampledWalkOut {
                        drafts: &entry.drafts_out,
                        probs: probs_out,
                    },
                    entry.target_input.as_ref(),
                )?;
            } else {
                select_kernels::selector_walk_multi_greedy_into_with_next(
                    &sel_in,
                    n_slots,
                    steps,
                    &entry.drafts_out,
                    entry.target_input.as_ref(),
                )?;
            }
            Ok(())
        };

        match &mut entry.stage {
            GraphStage::Captured(handle) => {
                let phase_timer = CudaPhaseTimer::start(&cuda_stream)?;
                handle.launch()?;
                if let Some(timer) = phase_timer {
                    timer.finish(DFLASH_GRAPH_PHASE, n_slots, steps)?;
                }
            }
            GraphStage::Cold => {
                let _htod = self.device.as_cuda_device()?.enable_cuda_graph_htod_cache();
                body(entry)?;
                entry.stage = GraphStage::Warm;
            }
            GraphStage::Warm => {
                let cuda = self.device.as_cuda_device()?;
                self.device.synchronize()?;
                let stream = cuda.cuda_stream();
                let _pool = prepare_cuda_graph_memory_pool(&stream)?;
                let scope = mistralrs_quant::V100GgufCaptureScope::new(&stream)?;
                let restore = disable_event_tracking_for_capture(&stream);
                let _htod = cuda.enable_cuda_graph_htod_cache();
                if let Err(err) =
                    stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
                {
                    restore_event_tracking_after_capture(&stream, restore);
                    return Err(candle_core::Error::wrap(err));
                }
                let res = body(entry);
                let handle = if res.is_ok() {
                    CudaGraphHandle::end_capture(&stream)
                } else {
                    end_cuda_capture_discard(&stream);
                    Ok(None)
                };
                restore_event_tracking_after_capture(&stream, restore);
                res?;
                let handle = handle?.ok_or_else(|| {
                    candle_core::Error::Msg("Qwen3.8 DFlash2 capture produced no graph".into())
                })?;
                drop(scope);
                handle.upload()?;
                let phase_timer = CudaPhaseTimer::start(&cuda_stream)?;
                handle.launch()?;
                if let Some(timer) = phase_timer {
                    timer.finish(DFLASH_GRAPH_PHASE, n_slots, steps)?;
                }
                entry.stage = GraphStage::Captured(handle);
            }
        }

        if n_slots == 1 {
            if let Some(slot) = b1_slot {
                cuda_graph::mark_b1_spec_input_resident(
                    &self.device,
                    B1SpecResidentReady {
                        generation: slot.generation,
                        replay_epoch: slot.replay_epoch,
                        q_len: slot.q_len,
                        state_index: slot.state_index,
                        input_ids_ptr: slot.input_ids_ptr,
                        expected_offset: slots[0].base_len,
                    },
                );
            }
            if !sampled {
                return Ok(vec![SpeculativeProposal::from_device(
                    entry.drafts_out.i(0)?,
                )?]);
            }
        }

        // Copy into alternating pre-allocated ring buffers so graph replay avoids per-step allocs.
        let out_slot = entry.staged_cursor;
        entry.staged_cursor ^= 1;
        let dst = &entry.staged_out[out_slot];
        dtod_bytes(
            &dst.drafts,
            &entry.drafts_out,
            entry.drafts_out.elem_count() * std::mem::size_of::<u32>(),
        )?;
        let sparse_ref = if sampled {
            let src_ids = entry.cand_ids_out.as_ref().expect("ids");
            let src_probs = entry.cand_probs_out.as_ref().expect("probs");
            let dst_ids = dst.cand_ids.as_ref().expect("staged ids");
            let dst_probs = dst.cand_probs.as_ref().expect("staged probs");
            dtod_bytes(
                dst_ids,
                src_ids,
                src_ids.elem_count() * std::mem::size_of::<u32>(),
            )?;
            dtod_bytes(
                dst_probs,
                src_probs,
                src_probs.elem_count() * std::mem::size_of::<f32>(),
            )?;
            Some((dst_ids, dst_probs))
        } else {
            None
        };
        build_proposals(slots, steps, &dst.drafts, sparse_ref)
    }
}

fn build_proposals(
    slots: &[QwenDFlashProposeSlot],
    steps: usize,
    drafts: &Tensor,
    sparse: Option<(&Tensor, &Tensor)>,
) -> Result<Vec<SpeculativeProposal>> {
    let mut out = Vec::with_capacity(slots.len());
    for (i, sl) in slots.iter().enumerate() {
        let tok = drafts.i(i)?.contiguous()?;
        if let (Some((ids, probs)), true) = (sparse, sl.sampling.is_some()) {
            let row_ids = ids.narrow(0, i * steps, steps)?.contiguous()?;
            let row_probs = probs.narrow(0, i * steps, steps)?.contiguous()?;
            out.push(SpeculativeProposal::with_device_sparse_probs(
                tok, row_ids, row_probs,
            )?);
        } else {
            out.push(SpeculativeProposal::from_device(tok)?);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn qwen38_cfg() -> QwenDFlashConfig {
        QwenDFlashConfig {
            hidden_size: HIDDEN_2560,
            intermediate_size: 7680,
            num_hidden_layers: LAYERS,
            num_attention_heads: 32,
            num_key_value_heads: 8,
            head_dim: HEAD_DIM,
            vocab_size: 248_320,
            eps: 1e-6,
            rope_theta: 10_000.0,
            rope_theta_mode: DrafterRopeTheta::Theta1e4,
            mask_token_id: 248_077,
            block_size: BLOCK_ROWS,
            target_layer_ids: [5, 15, 25, 35, 45],
            layer_is_causal: [false; LAYERS],
        }
    }

    fn qwen4_35b_cfg() -> QwenDFlashConfig {
        QwenDFlashConfig {
            hidden_size: HIDDEN_2048,
            intermediate_size: 6144,
            num_hidden_layers: LAYERS,
            num_attention_heads: 16,
            num_key_value_heads: 2,
            head_dim: HEAD_DIM,
            vocab_size: 248_320,
            eps: 1e-6,
            rope_theta: 10_000_000.0,
            rope_theta_mode: DrafterRopeTheta::Theta1e7,
            mask_token_id: 248_077,
            block_size: BLOCK_ROWS,
            target_layer_ids: [19, 23, 27, 31, 35],
            layer_is_causal: [true; LAYERS],
        }
    }

    fn parse_cfg_json(tag: &str, cfg_json: &str) -> Result<QwenDFlashConfig> {
        let tmp = std::env::temp_dir().join(format!("qwen_dflash2_{tag}_{}", std::process::id()));
        std::fs::create_dir_all(&tmp)?;
        std::fs::write(tmp.join(CONFIG_FILE), cfg_json)?;
        let res = QwenDFlashConfig::read(&tmp);
        let _ = std::fs::remove_dir_all(&tmp);
        res
    }

    #[test]
    fn qwen38_dflash2_tp1_tp2_tp4_tp8_geometry_align_to_w8_group() -> Result<()> {
        let cfg = qwen38_cfg();
        assert_eq!(cfg.conv_coeffs(), 640);
        assert_eq!(cfg.tap_width(), 12_800);

        let tp1 = QwenDrafterTp::shard(&cfg, 0, 1)?;
        assert_eq!(tp1, QwenDrafterTp::replicated(&cfg));
        assert_eq!(tp1.kv_rank, 0);
        assert_eq!(tp1.q_heads / tp1.kv_heads, 4);

        for world in [2usize, 4, 8] {
            assert!(QwenDrafterTp::can_shard(&cfg, world));
            for rank in 0..world {
                let tp = QwenDrafterTp::shard(&cfg, rank, world)?;
                assert_eq!(tp.rank, rank);
                assert_eq!(tp.kv_rank, rank);
                assert_eq!(tp.q_heads * world, cfg.num_attention_heads);
                assert_eq!(tp.kv_heads * world, cfg.num_key_value_heads);
                assert_eq!(tp.q_heads / tp.kv_heads, 4);
                assert_eq!(tp.inter * world, cfg.intermediate_size);
                assert_eq!(tp.tap_width * world, cfg.tap_width());
                assert_eq!(tp.q_width % W8_GROUP, 0);
                assert_eq!(tp.kv_width % W8_GROUP, 0);
                assert_eq!(tp.inter % W8_GROUP, 0);
                assert_eq!(tp.tap_width % W8_GROUP, 0);
            }
        }
        assert!(!QwenDrafterTp::can_shard(&cfg, 3));
        Ok(())
    }

    #[test]
    fn qwen4_35b_dflash2_tp1_tp2_tp4_tp8_geometry_and_kv_replication() -> Result<()> {
        let cfg = qwen4_35b_cfg();
        assert_eq!(cfg.conv_coeffs(), 512);
        assert_eq!(cfg.tap_width(), 10_240);

        // TP1: 16Q/2KV (GQA=8), unsharded.
        let tp1 = QwenDrafterTp::shard(&cfg, 0, 1)?;
        assert_eq!(tp1, QwenDrafterTp::replicated(&cfg));
        assert_eq!((tp1.q_heads, tp1.kv_heads, tp1.kv_rank), (16, 2, 0));
        assert_eq!((tp1.inter, tp1.tap_width), (6144, 10_240));

        // TP2: 8Q/1KV per rank (GQA=8), no KV replication.
        assert!(QwenDrafterTp::can_shard(&cfg, 2));
        for rank in 0..2 {
            let tp = QwenDrafterTp::shard(&cfg, rank, 2)?;
            assert_eq!((tp.q_heads, tp.kv_heads, tp.kv_rank), (8, 1, rank));
            assert_eq!((tp.q_width, tp.kv_width), (1024, 128));
            assert_eq!((tp.inter, tp.tap_width), (3072, 5120));
            assert_eq!(tp.inter % W8_GROUP, 0);
            assert_eq!(tp.tap_width % W8_GROUP, 0);
        }

        // TP4 / HTP8 island: 4Q/1KV per rank (GQA=4), 2x KV replication (ranks 0..1 -> KV 0, 2..3 -> KV 1).
        assert!(QwenDrafterTp::can_shard(&cfg, 4));
        let expected_tp4_kv = [0usize, 0, 1, 1];
        for (rank, &want_kv_rank) in expected_tp4_kv.iter().enumerate() {
            let tp = QwenDrafterTp::shard(&cfg, rank, 4)?;
            assert_eq!((tp.q_heads, tp.kv_heads, tp.kv_rank), (4, 1, want_kv_rank));
            assert_eq!((tp.q_width, tp.kv_width), (512, 128));
            assert_eq!((tp.inter, tp.tap_width), (1536, 2560));
            assert_eq!(tp.q_width % W8_GROUP, 0);
            assert_eq!(tp.kv_width % W8_GROUP, 0);
            assert_eq!(tp.inter % W8_GROUP, 0);
            assert_eq!(tp.tap_width % W8_GROUP, 0);
        }

        // TP8: 2Q/1KV per rank (GQA=2), 4x KV replication (ranks 0..3 -> KV 0, 4..7 -> KV 1).
        assert!(QwenDrafterTp::can_shard(&cfg, 8));
        let expected_tp8_kv = [0usize, 0, 0, 0, 1, 1, 1, 1];
        for (rank, &want_kv_rank) in expected_tp8_kv.iter().enumerate() {
            let tp = QwenDrafterTp::shard(&cfg, rank, 8)?;
            assert_eq!((tp.q_heads, tp.kv_heads, tp.kv_rank), (2, 1, want_kv_rank));
            assert_eq!((tp.q_width, tp.kv_width), (256, 128));
            assert_eq!((tp.inter, tp.tap_width), (768, 1280));
            assert_eq!(tp.q_width % W8_GROUP, 0);
            assert_eq!(tp.kv_width % W8_GROUP, 0);
            assert_eq!(tp.inter % W8_GROUP, 0);
            assert_eq!(tp.tap_width % W8_GROUP, 0);
        }

        assert!(!QwenDrafterTp::can_shard(&cfg, 3));
        assert!(!QwenDrafterTp::can_shard(&cfg, 16));
        Ok(())
    }

    #[test]
    fn qwen38_dflash2_config_validates_official_incoai_schema() -> Result<()> {
        let cfg_json = r#"{
            "architectures": ["DFlash2DraftModel"],
            "dflash_config": {
                "block_size": 8,
                "conv_group_size": 16,
                "conv_kernel_size": 2,
                "mask_token_id": 248077,
                "selector_rank": 256,
                "selector_top_k": 16,
                "target_layer_ids": [5, 15, 25, 35, 45]
            },
            "head_dim": 128,
            "hidden_size": 2560,
            "intermediate_size": 7680,
            "num_attention_heads": 32,
            "num_hidden_layers": 5,
            "num_key_value_heads": 8,
            "rms_norm_eps": 1e-06,
            "rope_parameters": { "rope_theta": 10000, "rope_type": "default" },
            "sliding_window": 2048,
            "vocab_size": 248320
        }"#;
        let parsed = parse_cfg_json("incoai_38", cfg_json)?;
        assert_eq!(parsed.hidden_size, 2560);
        assert_eq!(parsed.intermediate_size, 7680);
        assert_eq!(parsed.num_attention_heads, 32);
        assert_eq!(parsed.num_key_value_heads, 8);
        assert_eq!(parsed.block_size, 8);
        assert_eq!(parsed.mask_token_id, 248_077);
        assert_eq!(parsed.target_layer_ids, [5, 15, 25, 35, 45]);
        assert_eq!(parsed.rope_theta_mode, DrafterRopeTheta::Theta1e4);
        assert!((parsed.rope_theta - 10_000.0).abs() < 1e-6);
        assert_eq!(parsed.conv_coeffs(), 640);
        assert_eq!(parsed.tap_width(), 12_800);
        Ok(())
    }

    #[test]
    fn qwen4_35b_dflash2_config_validates_radixark_schema() -> Result<()> {
        let cfg_json = r#"{
            "architectures": ["DFlash2DraftModel"],
            "dflash_config": {
                "block_size": 8,
                "conv_group_size": 16,
                "conv_kernel_size": 2,
                "mask_token_id": 248077,
                "selector_rank": 256,
                "selector_top_k": 16,
                "target_layer_ids": [19, 23, 27, 31, 35]
            },
            "head_dim": 128,
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "num_attention_heads": 16,
            "num_hidden_layers": 5,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-06,
            "rope_parameters": { "rope_theta": 10000000, "rope_type": "default" },
            "sliding_window": 2048,
            "vocab_size": 248320
        }"#;
        let parsed = parse_cfg_json("radixark_35b", cfg_json)?;
        assert_eq!(parsed.hidden_size, 2048);
        assert_eq!(parsed.intermediate_size, 6144);
        assert_eq!(parsed.num_attention_heads, 16);
        assert_eq!(parsed.num_key_value_heads, 2);
        assert_eq!(parsed.block_size, 8);
        assert_eq!(parsed.mask_token_id, 248_077);
        assert_eq!(parsed.target_layer_ids, [19, 23, 27, 31, 35]);
        assert_eq!(parsed.rope_theta_mode, DrafterRopeTheta::Theta1e7);
        assert!((parsed.rope_theta - 10_000_000.0).abs() < 1e-3);
        assert_eq!(parsed.conv_coeffs(), 512);
        assert_eq!(parsed.tap_width(), 10_240);

        // Top-level rope_theta fallback when rope_parameters is absent.
        let top_level_rope = cfg_json.replace(
            r#""rope_parameters": { "rope_theta": 10000000, "rope_type": "default" }"#,
            r#""rope_theta": 10000000.0"#,
        );
        let parsed_fallback = parse_cfg_json("radixark_top_rope", &top_level_rope)?;
        assert_eq!(parsed_fallback.rope_theta_mode, DrafterRopeTheta::Theta1e7);

        // Reject unsupported hidden_size, rope_theta, GQA, tap count/order, non-unit scales, and rope_type.
        let bad_hidden = cfg_json.replace(r#""hidden_size": 2048"#, r#""hidden_size": 3072"#);
        assert!(parse_cfg_json("bad_hidden", &bad_hidden).is_err());
        let bad_theta = cfg_json.replace("10000000", "500000");
        assert!(parse_cfg_json("bad_theta", &bad_theta).is_err());
        let bad_gqa =
            cfg_json.replace(r#""num_key_value_heads": 2"#, r#""num_key_value_heads": 1"#);
        assert!(parse_cfg_json("bad_gqa", &bad_gqa).is_err());
        let bad_taps = cfg_json.replace("[19, 23, 27, 31, 35]", "[19, 23, 27, 31]");
        assert!(parse_cfg_json("bad_taps", &bad_taps).is_err());
        let unsorted_taps = cfg_json.replace("[19, 23, 27, 31, 35]", "[19, 27, 23, 31, 35]");
        assert!(parse_cfg_json("unsorted_taps", &unsorted_taps).is_err());
        let unit_scales = cfg_json.replace(
            r#""block_size": 8,"#,
            r#""block_size": 8, "input_embedding_scale": 1.0, "output_multiplier": 1.0,"#,
        );
        assert!(parse_cfg_json("unit_scales", &unit_scales).is_ok());
        let bad_emb_scale = cfg_json.replace(
            r#""block_size": 8,"#,
            r#""block_size": 8, "input_embedding_scale": 2.0,"#,
        );
        assert!(parse_cfg_json("bad_emb_scale", &bad_emb_scale).is_err());
        let bad_out_mult = cfg_json.replace(
            r#""block_size": 8,"#,
            r#""block_size": 8, "output_multiplier": 0.5,"#,
        );
        assert!(parse_cfg_json("bad_out_mult", &bad_out_mult).is_err());
        let bad_rope_type = cfg_json.replace(r#""rope_type": "default""#, r#""rope_type": "yarn""#);
        assert!(parse_cfg_json("bad_rope_type", &bad_rope_type).is_err());
        Ok(())
    }

    #[test]
    fn dflash2_causal_mode_env_parsing_and_override() {
        assert_eq!(parse_tri_mode(None), TriMode::Auto);
        assert_eq!(parse_tri_mode(Some("auto")), TriMode::Auto);
        assert_eq!(parse_tri_mode(Some(" AUTO ")), TriMode::Auto);
        assert_eq!(parse_tri_mode(Some("0")), TriMode::ForceOff);
        assert_eq!(parse_tri_mode(Some("false")), TriMode::ForceOff);
        assert_eq!(parse_tri_mode(Some(" off ")), TriMode::ForceOff);
        assert_eq!(parse_tri_mode(Some("1")), TriMode::ForceOn);
        assert_eq!(parse_tri_mode(Some("true")), TriMode::ForceOn);
        assert_eq!(parse_tri_mode(Some(" ON ")), TriMode::ForceOn);

        let mixed = [true, false, true, false, true];
        assert_eq!(
            resolve_layer_is_causal([true; LAYERS], TriMode::Auto),
            [true; LAYERS]
        );
        assert_eq!(
            resolve_layer_is_causal([false; LAYERS], TriMode::Auto),
            [false; LAYERS]
        );
        assert_eq!(resolve_layer_is_causal(mixed, TriMode::Auto), mixed);
        assert_eq!(
            resolve_layer_is_causal([true; LAYERS], TriMode::ForceOff),
            [false; LAYERS]
        );
        assert_eq!(
            resolve_layer_is_causal(mixed, TriMode::ForceOff),
            [false; LAYERS]
        );
        assert_eq!(
            resolve_layer_is_causal([false; LAYERS], TriMode::ForceOn),
            [true; LAYERS]
        );
        assert_eq!(
            resolve_layer_is_causal(mixed, TriMode::ForceOn),
            [true; LAYERS]
        );
    }

    #[test]
    fn dflash2_w4_tp_and_head_w4_mode_resolution() {
        let qwen4 = qwen4_35b_cfg();
        let qwen38 = qwen38_cfg();

        // Auto enables W4 only for world <= 1 CUDA hidden=2048; TP>1 defaults to W8 TP unless forced.
        assert!(resolve_drafter_w4(
            &qwen4,
            1,
            TriMode::Auto,
            TriMode::Auto,
            true
        ));
        assert!(!resolve_drafter_w4(
            &qwen4,
            4,
            TriMode::Auto,
            TriMode::Auto,
            true
        ));
        assert!(resolve_drafter_w4(
            &qwen4,
            4,
            TriMode::ForceOn,
            TriMode::Auto,
            true
        ));
        assert!(!resolve_drafter_w4(
            &qwen4,
            1,
            TriMode::Auto,
            TriMode::ForceOff,
            true
        ));
        assert!(!resolve_drafter_w4(
            &qwen4,
            1,
            TriMode::ForceOff,
            TriMode::Auto,
            true
        ));
        assert!(resolve_drafter_w4(
            &qwen4,
            1,
            TriMode::ForceOn,
            TriMode::ForceOff,
            true
        ));
        assert!(!resolve_drafter_w4(
            &qwen4,
            1,
            TriMode::ForceOn,
            TriMode::Auto,
            false
        ));

        // Auto leaves hidden=2560 on W8 unless W4 is explicitly forced on.
        assert!(!resolve_drafter_w4(
            &qwen38,
            1,
            TriMode::Auto,
            TriMode::Auto,
            true
        ));
        assert!(resolve_drafter_w4(
            &qwen38,
            4,
            TriMode::ForceOn,
            TriMode::Auto,
            true
        ));

        // Replicated TP=1 is auto-selected when W4 is active; forcing TP=1 overrides it.
        assert!(!resolve_drafter_tp(&qwen4, 4, true, TriMode::Auto));
        assert!(resolve_drafter_tp(&qwen4, 4, true, TriMode::ForceOn));
        assert!(!resolve_drafter_tp(&qwen4, 4, false, TriMode::ForceOff));
        assert!(resolve_drafter_tp(&qwen4, 4, false, TriMode::Auto));
        assert!(!resolve_drafter_tp(&qwen4, 3, false, TriMode::ForceOn));

        // Draft head W4 is opt-in via ForceOn on CUDA; Auto and ForceOff stay disabled.
        assert!(!resolve_draft_head_w4(TriMode::Auto, true));
        assert!(resolve_draft_head_w4(TriMode::ForceOn, true));
        assert!(!resolve_draft_head_w4(TriMode::ForceOff, true));
        assert!(!resolve_draft_head_w4(TriMode::ForceOn, false));
    }

    #[test]
    fn qwen38_dflash2_seq_state_commit_and_ring_window_cap() -> Result<()> {
        let mut st = SeqDrafterState::new(2, &Device::Cpu)?;
        assert_eq!(RING_ROWS, WINDOW + BLOCK_ROWS);
        assert!(RING_ROWS - BLOCK_ROWS >= WINDOW);

        st.commit(0, 128);
        assert_eq!(st.next_pos, 128);
        assert_eq!(st.valid_len, 128);
        assert_eq!(st.effective_ctx_len(5), 133);

        st.commit(128, 2000);
        assert_eq!(st.next_pos, 2128);
        assert_eq!(st.valid_len, RING_ROWS);
        assert_eq!(st.effective_ctx_len(8), WINDOW - 1);

        // Non-contiguous first_pos resets valid_len to just the newly committed span.
        st.commit(3000, 4);
        assert_eq!(st.next_pos, 3004);
        assert_eq!(st.valid_len, 4);
        assert_eq!(st.effective_ctx_len(1), 5);
        Ok(())
    }

    #[test]
    fn dflash2_config_parses_is_causal_and_layer_types() -> Result<()> {
        let qwen4_json = r#"{
            "architectures": ["DFlash2DraftModel"],
            "dflash_config": {
                "block_size": 8,
                "conv_group_size": 16,
                "conv_kernel_size": 2,
                "mask_token_id": 248077,
                "selector_rank": 256,
                "selector_top_k": 16,
                "target_layer_ids": [19, 23, 27, 31, 35]
            },
            "head_dim": 128,
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "is_causal": true,
            "layer_types": [
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention"
            ],
            "num_attention_heads": 16,
            "num_hidden_layers": 5,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-06,
            "rope_parameters": { "rope_theta": 10000000, "rope_type": "default" },
            "sliding_window": 2048,
            "vocab_size": 248320
        }"#;
        let qwen4 = parse_cfg_json("qwen4_causal", qwen4_json)?;
        assert_eq!(qwen4.layer_is_causal, [true; LAYERS]);

        let qwen38_json = r#"{
            "architectures": ["DFlash2DraftModel"],
            "dflash_config": {
                "block_size": 8,
                "conv_group_size": 16,
                "conv_kernel_size": 2,
                "mask_token_id": 248077,
                "selector_rank": 256,
                "selector_top_k": 16,
                "target_layer_ids": [5, 15, 25, 35, 45]
            },
            "head_dim": 128,
            "hidden_size": 2560,
            "intermediate_size": 7680,
            "is_causal": false,
            "layer_types": [
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention"
            ],
            "num_attention_heads": 32,
            "num_hidden_layers": 5,
            "num_key_value_heads": 8,
            "rms_norm_eps": 1e-06,
            "rope_parameters": { "rope_theta": 10000, "rope_type": "default" },
            "sliding_window": 2048,
            "vocab_size": 248320
        }"#;
        let qwen38 = parse_cfg_json("qwen38_noncausal", qwen38_json)?;
        assert_eq!(qwen38.layer_is_causal, [false; LAYERS]);

        // Omitted is_causal follows layer_types: sliding_attention is causal, full_attention is not.
        let mixed_json = qwen4_json
            .replace(r#""is_causal": true,"#, "")
            .replace(
                r#""layer_types": [
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention"
            ]"#,
                r#""layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention", "sliding_attention"]"#,
            );
        let mixed = parse_cfg_json("qwen4_mixed_types", &mixed_json)?;
        assert_eq!(mixed.layer_is_causal, [true, false, true, false, true]);

        // Omitting both is_causal and layer_types defaults every layer to non-causal.
        let neither_json = qwen38_json.replace(r#""is_causal": false,"#, "").replace(
            r#""layer_types": [
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention"
            ],"#,
            "",
        );
        let neither = parse_cfg_json("qwen38_defaults", &neither_json)?;
        assert_eq!(neither.layer_is_causal, [false; LAYERS]);
        Ok(())
    }

    #[test]
    fn qwen38_dflash2_seq_state_gap_recovery_resets_ctx_len() -> Result<()> {
        let mut st = SeqDrafterState::new(2, &Device::Cpu)?;
        st.commit(0, 100);
        assert_eq!((st.next_pos, st.valid_len), (100, 100));

        // Contiguous step preserves accumulated valid_len.
        assert_eq!(st.plan_append(105, 8), (100, 5, 105));
        st.commit(100, 5);
        assert_eq!((st.next_pos, st.valid_len), (105, 105));

        // Forward gap (base_len - count > next_pos) resets valid_len before computing ctx_len.
        assert_eq!(st.plan_append(130, 5), (125, 5, 5));
        assert_eq!((st.next_pos, st.valid_len), (125, 0));
        st.commit(125, 5);
        assert_eq!((st.next_pos, st.valid_len), (130, 5));

        // Backward jump resets to base_len - count with ctx_len == needed.
        assert_eq!(st.plan_append(120, 4), (116, 4, 4));
        st.commit(116, 4);
        assert_eq!((st.next_pos, st.valid_len), (120, 4));

        // Forward gap with count == 0 invalidates stale slots so ctx_len == 0.
        assert_eq!(st.plan_append(150, 0), (150, 0, 0));
        assert_eq!((st.next_pos, st.valid_len), (150, 0));
        Ok(())
    }

    #[test]
    fn qwen38_dflash2_bf16_parallel_cast_matches_reference() -> Result<()> {
        let vals = [0.0f32, -1.25, 3.5, 42.0, -0.0625, 1024.0];
        let bf16_vals: Vec<half::bf16> = vals.iter().map(|&v| half::bf16::from_f32(v)).collect();
        let src = Tensor::from_vec(bf16_vals.clone(), (2, 3), &Device::Cpu)?;

        let f16_out = cast_and_upload(src.clone(), DType::F16, &Device::Cpu)?
            .flatten_all()?
            .to_vec1::<half::f16>()?;
        let f32_out = cast_and_upload(src, DType::F32, &Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        for (i, b) in bf16_vals.iter().enumerate() {
            assert_eq!(f16_out[i], half::f16::from_f32(b.to_f32()));
            assert_eq!(f32_out[i], b.to_f32());
        }
        Ok(())
    }

    #[test]
    fn finalize_chained_propose_preserves_sparse_and_greedy_proposals() -> Result<()> {
        use crate::speculative::SpeculativeProposalDistribution;

        let drafts = Tensor::from_slice(&[11u32, 22, 33, 44, 55, 66, 77], DRAFTS, &Device::Cpu)?;
        let greedy_ready = ChainedProposeReady {
            seq_id: 1,
            bonus: 99,
            next_base_len: 42,
            keep_rows: 4,
            steps: DRAFTS,
            drafts: drafts.clone(),
            cand_ids: None,
            cand_probs: None,
            sampling_key: None,
            device: Device::Cpu,
            resident_target: None,
        };
        let greedy_batch = finalize_chained_propose(&greedy_ready)?;
        assert_eq!(greedy_batch.proposals.len(), 1);
        assert!(greedy_batch.proposals[0].distribution.is_none());
        assert_eq!(
            greedy_batch.proposals[0]
                .tokens
                .as_device()
                .expect("device tokens")
                .to_vec1::<u32>()?,
            vec![11, 22, 33, 44, 55, 66, 77]
        );

        let ids = Tensor::zeros((DRAFTS, CANDIDATES), DType::U32, &Device::Cpu)?;
        let probs = Tensor::ones((DRAFTS, CANDIDATES), DType::F32, &Device::Cpu)?;
        let key = SparseChainSampling {
            inv_temp: 1.0 / 0.6,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
        }
        .bits_key();
        let sparse_ready = ChainedProposeReady {
            seq_id: 1,
            bonus: 99,
            next_base_len: 42,
            keep_rows: 4,
            steps: DRAFTS,
            drafts,
            cand_ids: Some(ids),
            cand_probs: Some(probs),
            sampling_key: Some(key),
            device: Device::Cpu,
            resident_target: None,
        };
        let sparse_batch = finalize_chained_propose(&sparse_ready)?;
        assert_eq!(sparse_batch.proposals.len(), 1);
        match sparse_batch.proposals[0].distribution.as_ref() {
            Some(SpeculativeProposalDistribution::SparseProbs(sp)) => {
                assert_eq!(sp.token_ids().dims(), &[DRAFTS, CANDIDATES]);
                assert_eq!(sp.probs().dims(), &[DRAFTS, CANDIDATES]);
            }
            _ => panic!("expected SparseProbs distribution from sparse chained proposal"),
        }
        Ok(())
    }
}
