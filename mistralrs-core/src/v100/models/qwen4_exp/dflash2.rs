//! SM70 V100 DFlash2 block-diffusion drafter for Qwen3.8-Flash-Next (`incoai/Qwen3.8-Flash-Next-DFlash2`).
//! Reuses `v100::glm5_drafter` (W8 mma.m8n8k4, fused conv+add+norm, WMMA windowed block attention) and
//! `v100::glm5_drafter_select` (sharded top-16 pack/merge and device bilinear selector walk), running
//! TP4 inside each NVLink2 island (mirrored under HTP8 with zero cross-island traffic).

use std::{
    collections::{HashMap, VecDeque},
    path::Path,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex,
    },
};

use candle_core::{
    cuda_backend::cudarc::driver::{
        result::memcpy_dtod_async,
        sys::{self as cu_sys, CUstreamCaptureMode},
    },
    safetensors::MmapedSafetensors,
    DType, Device, IndexOp, Result, Tensor,
};
use mistralrs_quant::{distributed::SumAllReduce, Comm, QuantMethod};
use rayon::prelude::*;
use serde::Deserialize;

use crate::{
    cuda::qwen4_exp::dev_ptr,
    pipeline::cuda_graph::{
        disable_event_tracking_for_capture, end_cuda_capture_discard,
        prepare_cuda_graph_memory_pool, restore_event_tracking_after_capture, CudaGraphHandle,
    },
    speculative::{
        MtpConfig, MtpDraftSamplingMethod, SpeculativeProposal, SpeculativeProposalBatch,
    },
    v100::{
        glm5_drafter::{
            self as kernels, BlockAttnInputs, ConvAddNormInputs, ConvSide, DrafterW8Weight,
            MultiBlockAttnSlot, MultiKvStoreSlot, MultiQkvSplitInputs, MultiTapRange, HEAD_DIM,
            HIDDEN_2560, LINEAR_MAX_ROWS, MAX_MULTI_SLOTS, SELECTOR_RANK, W8_GROUP,
        },
        glm5_drafter_select::{
            self as select_kernels, MultiSampledWalkOut, MultiSelectorInputs, SAMPLE_SPEC_FIELDS,
        },
    },
};

pub(super) const HIDDEN: usize = HIDDEN_2560;
pub(super) const INTERMEDIATE: usize = 7680;
pub(super) const LAYERS: usize = 5;
pub(super) const HEADS: usize = 32;
pub(super) const KV_HEADS: usize = 8;
pub(super) const Q_WIDTH: usize = HEADS * HEAD_DIM;
pub(super) const KV_WIDTH: usize = KV_HEADS * HEAD_DIM;
pub(super) const BLOCK_ROWS: usize = 8;
pub(super) const DRAFTS: usize = BLOCK_ROWS - 1;
pub(super) const WINDOW: usize = 2048;
// Extra block of slots so unused rows of a fixed 8-row graph append alias positions outside the window.
pub(super) const RING_ROWS: usize = WINDOW + BLOCK_ROWS;
pub(super) const TAP_LAYERS: [usize; 5] = [5, 15, 25, 35, 45];
pub(super) const TAP_WIDTH: usize = TAP_LAYERS.len() * HIDDEN;
pub(super) const VOCAB: usize = 248_320;
pub(super) const CANDIDATES: usize = 16;
const CONV_GROUP: usize = 16;
const CONV_TAPS: usize = 2;
const CONV_COEFFS: usize = 2 * CONV_TAPS * (HIDDEN / CONV_GROUP);
const WEIGHTS_FILE: &str = "model.safetensors";
const CONFIG_FILE: &str = "config.json";
const ENV_DRAFTER_W8: &str = "MISTRALRS_DRAFTER_W8";
const ENV_DRAFTER_TP: &str = "MISTRALRS_DRAFTER_TP";
const ENV_DRAFTER_GRAPHS: &str = "MISTRALRS_V100_DFLASH_GRAPHS";
const MAX_CACHED_MULTI_GRAPHS: usize = 32;
const PREFILL_CHUNK_ROWS: usize = LINEAR_MAX_ROWS;
const SCALARS_PER_SLOT: usize = 3;
const APPEND_FIRST_OFF: usize = 0;
const BLOCK_FIRST_OFF: usize = 1;
const CTX_LEN_OFF: usize = 2;

fn env_enabled(name: &str) -> bool {
    !matches!(
        std::env::var(name).ok().as_deref().map(str::trim),
        Some("0" | "false" | "FALSE" | "no" | "NO" | "off" | "OFF")
    )
}

#[derive(Deserialize)]
struct RopeParameters {
    rope_theta: f64,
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
    dflash_config: RawDflashConfig,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct QwenDFlashConfig {
    pub eps: f32,
    pub rope_theta: f64,
    pub mask_token_id: u32,
    pub block_size: usize,
}

impl QwenDFlashConfig {
    pub fn read(dir: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(dir.join(CONFIG_FILE))?;
        let raw: RawConfig = serde_json::from_str(&raw).map_err(candle_core::Error::wrap)?;
        let is_dflash2 = raw
            .architectures
            .as_deref()
            .is_some_and(|a| a.iter().any(|s| s.contains("DFlash2")));
        if !is_dflash2 {
            candle_core::bail!("Qwen3.8 V100 drafter requires a DFlash2DraftModel checkpoint");
        }
        let d = &raw.dflash_config;
        let checks = [
            ("hidden_size", raw.hidden_size, HIDDEN),
            ("num_hidden_layers", raw.num_hidden_layers, LAYERS),
            ("num_attention_heads", raw.num_attention_heads, HEADS),
            ("num_key_value_heads", raw.num_key_value_heads, KV_HEADS),
            ("head_dim", raw.head_dim, HEAD_DIM),
            ("intermediate_size", raw.intermediate_size, INTERMEDIATE),
            ("sliding_window", raw.sliding_window, WINDOW),
            ("vocab_size", raw.vocab_size, VOCAB),
            ("block_size", d.block_size, BLOCK_ROWS),
            ("conv_group_size", d.conv_group_size, CONV_GROUP),
            ("conv_kernel_size", d.conv_kernel_size, CONV_TAPS),
            ("selector_rank", d.selector_rank, SELECTOR_RANK),
            ("selector_top_k", d.selector_top_k, CANDIDATES),
        ];
        for (name, got, want) in checks {
            if got != want {
                candle_core::bail!(
                    "Qwen3.8 DFlash2 config {name} is {got}, SM70 drafter expects {want}"
                );
            }
        }
        if d.target_layer_ids != TAP_LAYERS {
            candle_core::bail!(
                "Qwen3.8 DFlash2 target_layer_ids {:?} differ from {TAP_LAYERS:?}",
                d.target_layer_ids
            );
        }
        let rope_theta = raw
            .rope_parameters
            .map(|r| r.rope_theta)
            .or(raw.rope_theta)
            .ok_or_else(|| candle_core::Error::Msg("DFlash2 config missing rope_theta".into()))?;
        if (rope_theta - 10_000.0).abs() > 1e-3 {
            candle_core::bail!(
                "Qwen3.8 DFlash2 rope_theta {rope_theta} differs from SM70 kernel table 10000.0"
            );
        }
        Ok(Self {
            eps: raw.rms_norm_eps as f32,
            rope_theta,
            mask_token_id: d.mask_token_id,
            block_size: d.block_size,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct QwenDrafterTp {
    pub rank: usize,
    pub world: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub q_width: usize,
    pub kv_width: usize,
    pub inter: usize,
    pub tap_width: usize,
}

impl QwenDrafterTp {
    pub const fn replicated() -> Self {
        Self {
            rank: 0,
            world: 1,
            q_heads: HEADS,
            kv_heads: KV_HEADS,
            q_width: Q_WIDTH,
            kv_width: KV_WIDTH,
            inter: INTERMEDIATE,
            tap_width: TAP_WIDTH,
        }
    }

    pub const fn can_shard(world: usize) -> bool {
        world > 1
            && KV_HEADS.is_multiple_of(world)
            && TAP_WIDTH.is_multiple_of(world)
            && INTERMEDIATE.is_multiple_of(world)
            && (TAP_WIDTH / world).is_multiple_of(W8_GROUP)
            && (INTERMEDIATE / world).is_multiple_of(W8_GROUP)
    }

    pub fn shard(rank: usize, world: usize) -> Result<Self> {
        if world == 1 && rank == 0 {
            return Ok(Self::replicated());
        }
        if rank >= world || !Self::can_shard(world) {
            candle_core::bail!("invalid Qwen3.8 drafter TP geometry rank={rank} world={world}");
        }
        let q_heads = HEADS / world;
        let kv_heads = KV_HEADS / world;
        Ok(Self {
            rank,
            world,
            q_heads,
            kv_heads,
            q_width: q_heads * HEAD_DIM,
            kv_width: kv_heads * HEAD_DIM,
            inter: INTERMEDIATE / world,
            tap_width: TAP_WIDTH / world,
        })
    }

    pub fn from_comm(comm: Option<&Arc<Comm>>) -> (Self, Option<SumAllReduce>) {
        if let Some(comm) = comm {
            let world = comm.world_size();
            if Self::can_shard(world) && env_enabled(ENV_DRAFTER_TP) {
                let tp = Self::shard(comm.rank(), world).expect("checked can_shard");
                return (tp, Some(SumAllReduce::new(comm)));
            }
        }
        (Self::replicated(), None)
    }
}

struct DrafterLinear {
    dense: Option<Tensor>,
    w8: Option<DrafterW8Weight>,
}

impl DrafterLinear {
    fn dense_only(w: Tensor) -> Result<Self> {
        Ok(Self {
            dense: Some(w.contiguous()?),
            w8: None,
        })
    }

    fn new_heavy(w: Tensor, use_w8: bool) -> Result<Self> {
        let w = w.contiguous()?;
        if use_w8 {
            let w8 = DrafterW8Weight::quantize(&w)?;
            return Ok(Self {
                dense: None,
                w8: Some(w8),
            });
        }
        Self::dense_only(w)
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
            return match (&self.w8, &self.dense) {
                (Some(w8), _) => kernels::linear_m8_w8(&x, w8, 1.0, row_scale, out_dtype),
                (None, Some(w)) => kernels::linear_m8(&x, w, 1.0, row_scale, out_dtype),
                (None, None) => candle_core::bail!("Qwen3.8 drafter linear has no weight"),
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
            parts.push(match (&self.w8, &self.dense) {
                (Some(w8), _) => kernels::linear_m8_w8(&xc, w8, 1.0, rsc.as_ref(), out_dtype)?,
                (None, Some(w)) => kernels::linear_m8(&xc, w, 1.0, rsc.as_ref(), out_dtype)?,
                (None, None) => candle_core::bail!("Qwen3.8 drafter linear has no weight"),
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
        dense + w8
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
    tp: QwenDrafterTp,
    w8: bool,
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
        let base = self.small(&format!("{prefix}.base_kernel"), &[2, CONV_TAPS, HIDDEN])?;
        let proj_w = self.tensor(
            &format!("{prefix}.kernel_projection.weight"),
            &[CONV_COEFFS, HIDDEN],
            DType::F16,
        )?;
        Ok(DynConv {
            base,
            proj: DrafterLinear::dense_only(proj_w)?,
        })
    }

    fn layer(&self, l: usize) -> Result<DrafterLayer> {
        let tp = self.tp;
        let p = format!("layers.{l}");
        let a = format!("{p}.self_attn");
        let m = format!("{p}.mlp");
        let q = self.sliced_f16(
            &format!("{a}.q_proj.weight"),
            &[Q_WIDTH, HIDDEN],
            0,
            tp.rank * tp.q_width,
            tp.q_width,
        )?;
        let k = self.sliced_f16(
            &format!("{a}.k_proj.weight"),
            &[KV_WIDTH, HIDDEN],
            0,
            tp.rank * tp.kv_width,
            tp.kv_width,
        )?;
        let v = self.sliced_f16(
            &format!("{a}.v_proj.weight"),
            &[KV_WIDTH, HIDDEN],
            0,
            tp.rank * tp.kv_width,
            tp.kv_width,
        )?;
        let qkv_t = Tensor::cat(&[&q, &k, &v], 0)?.contiguous()?;
        let kv_t = Tensor::cat(&[&k, &v], 0)?.contiguous()?;
        let o_t = self.sliced_f16(
            &format!("{a}.o_proj.weight"),
            &[HIDDEN, Q_WIDTH],
            1,
            tp.rank * tp.q_width,
            tp.q_width,
        )?;
        let gate = self.sliced_f16(
            &format!("{m}.gate_proj.weight"),
            &[INTERMEDIATE, HIDDEN],
            0,
            tp.rank * tp.inter,
            tp.inter,
        )?;
        let up = self.sliced_f16(
            &format!("{m}.up_proj.weight"),
            &[INTERMEDIATE, HIDDEN],
            0,
            tp.rank * tp.inter,
            tp.inter,
        )?;
        let gu_t = Tensor::cat(&[&gate, &up], 0)?.contiguous()?;
        let down_t = self.sliced_f16(
            &format!("{m}.down_proj.weight"),
            &[HIDDEN, INTERMEDIATE],
            1,
            tp.rank * tp.inter,
            tp.inter,
        )?;
        Ok(DrafterLayer {
            input_norm: self.small(&format!("{p}.input_layernorm.weight"), &[HIDDEN])?,
            post_norm: self.small(&format!("{p}.post_attention_layernorm.weight"), &[HIDDEN])?,
            qkv: DrafterLinear::new_heavy(qkv_t, self.w8)?,
            kv: DrafterLinear::new_heavy(kv_t, self.w8)?,
            o: DrafterLinear::new_heavy(o_t, self.w8)?,
            q_norm: self.small(&format!("{a}.q_norm.weight"), &[HEAD_DIM])?,
            k_norm: self.small(&format!("{a}.k_norm.weight"), &[HEAD_DIM])?,
            attn_conv: self.conv(&format!("{p}.attention_conv"))?,
            mlp_conv: self.conv(&format!("{p}.mlp_conv"))?,
            gate_up: DrafterLinear::new_heavy(gu_t, self.w8)?,
            down: DrafterLinear::new_heavy(down_t, self.w8)?,
        })
    }
}

impl DrafterWeights {
    fn load(dir: &Path, device: &Device, comm: Option<&Arc<Comm>>) -> Result<Self> {
        let (tp, all_reduce) = QwenDrafterTp::from_comm(comm);
        let w8 = env_enabled(ENV_DRAFTER_W8);
        let st = unsafe { MmapedSafetensors::new(dir.join(WEIGHTS_FILE))? };
        let r = Reader { st, device, tp, w8 };
        let fc_t = r.sliced_f16(
            "fc.weight",
            &[HIDDEN, TAP_WIDTH],
            1,
            tp.rank * tp.tap_width,
            tp.tap_width,
        )?;
        let layers = (0..LAYERS)
            .map(|l| r.layer(l))
            .collect::<Result<Vec<_>>>()?;
        let sel = "candidate_selector";
        let hp_t = r.tensor(
            &format!("{sel}.hidden_projection.weight"),
            &[SELECTOR_RANK, HIDDEN],
            DType::F16,
        )?;
        Ok(Self {
            tp,
            all_reduce,
            fc: DrafterLinear::new_heavy(fc_t, w8)?,
            hidden_norm: r.small("hidden_norm.weight", &[HIDDEN])?,
            norm: r.small("norm.weight", &[HIDDEN])?,
            layers,
            hidden_projection: DrafterLinear::dense_only(hp_t)?,
            pred_codebook: r.tensor(
                &format!("{sel}.predecessor_codebook"),
                &[VOCAB, SELECTOR_RANK],
                DType::F16,
            )?,
            succ_codebook: r.tensor(
                &format!("{sel}.successor_codebook"),
                &[VOCAB, SELECTOR_RANK],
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
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct MultiGraphKey {
    n_slots: u8,
    steps: u8,
    sampled: bool,
    head_ptr: u64,
    state_ids: [u64; MAX_MULTI_SLOTS],
}

struct MultiGraphEntry {
    taps: Tensor,
    embeds: Tensor,
    scalars: Tensor,
    anchors: Tensor,
    specs: Option<Tensor>,
    uniforms: Option<Tensor>,
    drafts_out: Tensor,
    cand_ids_out: Option<Tensor>,
    cand_probs_out: Option<Tensor>,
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
    pub anchor_embeds: &'a Tensor,
    pub steps: usize,
    pub head: &'a dyn QuantMethod,
    pub head_shard: Option<QwenDFlashHeadShard<'a>>,
    pub use_graphs: bool,
}

pub(super) struct QwenDFlashProposer {
    cfg: QwenDFlashConfig,
    weights: DrafterWeights,
    mask_embed: Tensor,
    device: Device,
    draft_sampling: MtpDraftSamplingMethod,
    graphs_enabled: bool,
    states: Mutex<HashMap<usize, SeqDrafterState>>,
    free_states: Mutex<Vec<SeqDrafterState>>,
    graphs: Mutex<MultiGraphCache>,
}

fn htod_slice<T: Copy>(dst: &Tensor, src: &[T]) -> Result<()> {
    let bytes = std::mem::size_of_val(src);
    if bytes == 0 {
        return Ok(());
    }
    let stream = dst.device().as_cuda_device()?.cuda_stream().cu_stream();
    let dst_ptr = dev_ptr(dst)?;
    // Safety: `src` stays alive through the stream-ordered copy and fits inside `dst`.
    unsafe { cu_sys::cuMemcpyHtoDAsync_v2(dst_ptr, src.as_ptr().cast(), bytes, stream) }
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
    head: &dyn QuantMethod,
    head_shard: Option<QwenDFlashHeadShard<'_>>,
    draft_hidden: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let rows = draft_hidden.dim(0)?;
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
    eps: f32,
    r: &Tensor,
    pos0_list: &[&Tensor],
    ctx_lens: &[&Tensor],
    rings: &[&[LayerRing]],
) -> Result<Tensor> {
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
            kernels::qkv_norm_rope_split(
                &qkv,
                &layer.q_norm,
                &layer.k_norm,
                pos0_list[0],
                tp.q_heads,
                tp.kv_heads,
                eps,
            )?
        } else {
            kernels::qkv_norm_rope_split_multi(&MultiQkvSplitInputs {
                qkv: &qkv,
                q_w: &layer.q_norm,
                k_w: &layer.k_norm,
                pos0_list,
                q_heads: tp.q_heads,
                kv_heads: tp.kv_heads,
                eps,
            })?
        };
        let attn_o = if n_slots == 1 {
            kernels::block_attention(&BlockAttnInputs {
                q: &q,
                k_blk: &k,
                v_blk: &v,
                ring_k: &rings[0][l].k,
                ring_v: &rings[0][l].v,
                ctx_len: ctx_lens[0],
                block_pos: pos0_list[0],
            })?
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
            kernels::block_attention_multi(&q, &k, &v, &slots)?.reshape((total_rows, tp.q_width))?
        };
        let o_local = layer.o.forward_tc(&attn_o, None, DType::F32)?;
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
    eps: f32,
    taps: &Tensor,
    append_pos: &[&Tensor],
    rings: &[&[LayerRing]],
) -> Result<()> {
    let n_slots = append_pos.len();
    let tp = w.tp;
    let local_taps = if tp.world > 1 {
        taps.narrow(1, tp.rank * tp.tap_width, tp.tap_width)?
            .contiguous()?
    } else {
        taps.contiguous()?
    };
    let fc_local = w.fc.forward_tc(&local_taps, None, DType::F32)?;
    let ctx = w.reduce_hidden(&fc_local)?;
    let cn = kernels::rms_norm(&ctx.contiguous()?, &w.hidden_norm, eps)?;
    for l in 0..LAYERS {
        let layer = &w.layers[l];
        let kv = layer.kv.forward_tc(&cn, None, DType::F32)?.contiguous()?;
        if n_slots == 1 {
            kernels::kv_store_packed(
                &kv,
                &layer.k_norm,
                &rings[0][l].k,
                &rings[0][l].v,
                append_pos[0],
                eps,
            )?;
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
            kernels::kv_store_packed_multi(&kv, &layer.k_norm, &slots, eps)?;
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
        let cfg = QwenDFlashConfig::read(&dir)?;
        let weights = DrafterWeights::load(&dir, device, comm)?;
        let draft_sampling = match config.draft_sampling_method {
            MtpDraftSamplingMethod::Auto => MtpDraftSamplingMethod::Probabilistic,
            other => other,
        };
        tracing::info!(
            dir = %dir.display(),
            tp_world = weights.tp.world,
            w8 = weights.fc.w8.is_some(),
            mib = weights.bytes() / (1 << 20),
            "Loaded SM70 Qwen3.8 DFlash2 block8 drafter"
        );
        Ok(Self {
            cfg,
            weights,
            mask_embed: mask_embed
                .to_dtype(DType::F16)?
                .reshape((1, HIDDEN))?
                .contiguous()?,
            device: device.clone(),
            draft_sampling,
            graphs_enabled: env_enabled(ENV_DRAFTER_GRAPHS),
            states: Mutex::new(HashMap::new()),
            free_states: Mutex::new(Vec::new()),
            graphs: Mutex::new(MultiGraphCache::default()),
        })
    }

    pub fn block_size(&self) -> usize {
        self.cfg.block_size
    }

    pub fn tap_layers(&self) -> Vec<usize> {
        TAP_LAYERS.to_vec()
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
                let packed = kernels::pack_taps_rows_h(taps, eff_src + off, chunk, HIDDEN, None)?;
                let local_taps = if tp.world > 1 {
                    packed
                        .narrow(1, tp.rank * tp.tap_width, tp.tap_width)?
                        .contiguous()?
                } else {
                    packed
                };
                let fc_local = self.weights.fc.forward_tc(&local_taps, None, DType::F32)?;
                let ctx = self.weights.reduce_hidden(&fc_local)?;
                let cn =
                    kernels::rms_norm(&ctx.contiguous()?, &self.weights.hidden_norm, self.cfg.eps)?;
                let pos0 = Tensor::new(
                    &[i32::try_from(eff_pos + off).map_err(candle_core::Error::wrap)?],
                    &self.device,
                )?;
                for (l, layer) in self.weights.layers.iter().enumerate() {
                    let kv = layer.kv.forward_tc(&cn, None, DType::F32)?.contiguous()?;
                    kernels::kv_store_packed(
                        &kv,
                        &layer.k_norm,
                        &st.rings[l].k,
                        &st.rings[l].v,
                        &pos0,
                        self.cfg.eps,
                    )?;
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
            let sub_anchors = inp
                .anchor_embeds
                .narrow(0, chunk_start, chunk_len)?
                .contiguous()?;
            let sub = self.propose_chunk(inp, sub_slots, &sub_anchors)?;
            proposals.extend(sub);
        }
        Ok(SpeculativeProposalBatch::new(proposals))
    }

    fn propose_chunk(
        &self,
        inp: &QwenDFlashProposeInputs<'_>,
        slots: &[QwenDFlashProposeSlot],
        anchor_embeds: &Tensor,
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
            let needed = if st.next_pos <= sl.base_len {
                (sl.base_len - st.next_pos).min(sl.count)
            } else {
                st.reset_at(sl.base_len.saturating_sub(sl.count));
                sl.count.min(sl.base_len)
            };
            if needed == 0 || needed > BLOCK_ROWS {
                all_have_append = false;
            }
            let append_first = sl.base_len - needed;
            let src_start = sl.batch_idx * inp.source_rows + (sl.count - needed);
            let ctx_len = st.effective_ctx_len(needed);
            append_meta.push((st.id, append_first, needed, src_start, ctx_len));
        }

        let use_graph = self.graphs_enabled && inp.use_graphs && all_have_append;
        if use_graph {
            let mut state_ids = [0u64; MAX_MULTI_SLOTS];
            for (i, m) in append_meta.iter().enumerate() {
                state_ids[i] = m.0;
            }
            let head_ptr = inp.head as *const dyn QuantMethod as *const () as u64;
            let key = MultiGraphKey {
                n_slots: n_slots as u8,
                steps: steps as u8,
                sampled,
                head_ptr,
                state_ids,
            };
            let result =
                self.run_graphed_chunk(key, inp, slots, anchor_embeds, &append_meta, &states)?;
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
            let packed = kernels::pack_taps_rows_h(inp.taps, src_start, needed, HIDDEN, None)?;
            let local_taps = if tp.world > 1 {
                packed
                    .narrow(1, tp.rank * tp.tap_width, tp.tap_width)?
                    .contiguous()?
            } else {
                packed
            };
            let fc_local = self.weights.fc.forward_tc(&local_taps, None, DType::F32)?;
            let ctx = self.weights.reduce_hidden(&fc_local)?;
            let cn =
                kernels::rms_norm(&ctx.contiguous()?, &self.weights.hidden_norm, self.cfg.eps)?;
            let pos0 = Tensor::new(
                &[i32::try_from(append_first).map_err(candle_core::Error::wrap)?],
                &self.device,
            )?;
            for (l, layer) in self.weights.layers.iter().enumerate() {
                let kv = layer.kv.forward_tc(&cn, None, DType::F32)?.contiguous()?;
                kernels::kv_store_packed(
                    &kv,
                    &layer.k_norm,
                    &st.rings[l].k,
                    &st.rings[l].v,
                    &pos0,
                    self.cfg.eps,
                )?;
            }
            st.commit(append_first, needed);
        }

        let embeds = Tensor::zeros((n_slots * BLOCK_ROWS, HIDDEN), DType::F32, &self.device)?;
        if n_slots == 1 {
            kernels::pack_block_embeds_into(anchor_embeds, &self.mask_embed, &embeds)?;
        } else {
            kernels::pack_multi_block_embeds_into(
                anchor_embeds,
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
            self.cfg.eps,
            &embeds,
            &pos_refs,
            &ctx_refs,
            &ring_refs,
        )?;
        let draft_hidden = extract_draft_rows(&hidden, n_slots, steps)?;
        let (vals, ids) = head_topk16_device(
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
        let anchors_vec: Vec<u32> = slots.iter().map(|s| s.anchor).collect();
        let anchors_dev = Tensor::from_vec(anchors_vec, n_slots, &self.device)?;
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

    fn run_graphed_chunk(
        &self,
        key: MultiGraphKey,
        inp: &QwenDFlashProposeInputs<'_>,
        slots: &[QwenDFlashProposeSlot],
        anchor_embeds: &Tensor,
        append_meta: &[(u64, usize, usize, usize, usize)],
        states: &HashMap<usize, SeqDrafterState>,
    ) -> Result<Vec<SpeculativeProposal>> {
        let n_slots = slots.len();
        let steps = inp.steps;
        let sampled = key.sampled;
        let mut cache = self.graphs.lock().expect("qwen dflash graphs poisoned");
        if !cache.entries.contains_key(&key) {
            cache.evict_lru(MAX_CACHED_MULTI_GRAPHS.saturating_sub(1));
            let entry = MultiGraphEntry {
                taps: Tensor::zeros((n_slots * BLOCK_ROWS, TAP_WIDTH), DType::F16, &self.device)?,
                embeds: Tensor::zeros((n_slots * BLOCK_ROWS, HIDDEN), DType::F32, &self.device)?,
                scalars: Tensor::zeros(n_slots * SCALARS_PER_SLOT, DType::I32, &self.device)?,
                anchors: Tensor::zeros(n_slots, DType::U32, &self.device)?,
                specs: sampled
                    .then(|| Tensor::zeros((n_slots, SAMPLE_SPEC_FIELDS), DType::F32, &self.device))
                    .transpose()?,
                uniforms: sampled
                    .then(|| Tensor::zeros((n_slots, steps), DType::F32, &self.device))
                    .transpose()?,
                drafts_out: Tensor::zeros((n_slots, steps), DType::U32, &self.device)?,
                cand_ids_out: sampled
                    .then(|| Tensor::zeros((n_slots * steps, CANDIDATES), DType::U32, &self.device))
                    .transpose()?,
                cand_probs_out: sampled
                    .then(|| Tensor::zeros((n_slots * steps, CANDIDATES), DType::F32, &self.device))
                    .transpose()?,
                stage: GraphStage::Cold,
            };
            cache.entries.insert(key, entry);
        }
        cache.touch(key);
        let entry = cache.entries.get_mut(&key).expect("inserted above");

        // Load per-step inputs into fixed graph buffers (all stream-ordered async, zero sync).
        let ranges: Vec<MultiTapRange> = append_meta
            .iter()
            .map(|&(_, _, needed, src_start, _)| MultiTapRange {
                src_offset: src_start,
                rows: needed,
            })
            .collect();
        if n_slots == 1 {
            kernels::pack_taps_rows_h(
                inp.taps,
                ranges[0].src_offset,
                ranges[0].rows,
                HIDDEN,
                Some(&entry.taps),
            )?;
            kernels::pack_block_embeds_into(anchor_embeds, &self.mask_embed, &entry.embeds)?;
        } else {
            kernels::pack_multi_taps_rows_strided_h(
                inp.taps,
                &ranges,
                BLOCK_ROWS,
                HIDDEN,
                &entry.taps,
            )?;
            kernels::pack_multi_block_embeds_into(
                anchor_embeds,
                &self.mask_embed,
                n_slots,
                &entry.embeds,
            )?;
        }

        let mut scalars_host = [0i32; MAX_MULTI_SLOTS * SCALARS_PER_SLOT];
        let mut anchors_host = [0u32; MAX_MULTI_SLOTS];
        for (i, (sl, &(_, append_first, _, _, ctx_len))) in
            slots.iter().zip(append_meta).enumerate()
        {
            let base = i * SCALARS_PER_SLOT;
            scalars_host[base + APPEND_FIRST_OFF] =
                i32::try_from(append_first).map_err(candle_core::Error::wrap)?;
            scalars_host[base + BLOCK_FIRST_OFF] =
                i32::try_from(sl.base_len).map_err(candle_core::Error::wrap)?;
            scalars_host[base + CTX_LEN_OFF] =
                i32::try_from(ctx_len).map_err(candle_core::Error::wrap)?;
            anchors_host[i] = sl.anchor;
        }
        htod_slice(&entry.scalars, &scalars_host[..n_slots * SCALARS_PER_SLOT])?;
        htod_slice(&entry.anchors, &anchors_host[..n_slots])?;
        if sampled {
            let mut specs_host = [0.0f32; MAX_MULTI_SLOTS * SAMPLE_SPEC_FIELDS];
            let mut uniforms_host = [0.0f32; MAX_MULTI_SLOTS * DRAFTS];
            for (i, sl) in slots.iter().enumerate() {
                if let Some(sp) = &sl.sampling {
                    specs_host[i * SAMPLE_SPEC_FIELDS] = sp.inv_temp;
                    specs_host[i * SAMPLE_SPEC_FIELDS + 1] = sp.top_k as f32;
                    specs_host[i * SAMPLE_SPEC_FIELDS + 2] = sp.top_p;
                    specs_host[i * SAMPLE_SPEC_FIELDS + 3] = sp.min_p;
                    for (j, &u) in sp.uniforms.iter().take(steps).enumerate() {
                        uniforms_host[i * steps + j] = u;
                    }
                }
            }
            htod_slice(
                entry.specs.as_ref().expect("sampled specs"),
                &specs_host[..n_slots * SAMPLE_SPEC_FIELDS],
            )?;
            htod_slice(
                entry.uniforms.as_ref().expect("sampled uniforms"),
                &uniforms_host[..n_slots * steps],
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

        let body = |entry: &MultiGraphEntry| -> Result<()> {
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
                self.cfg.eps,
                &entry.taps,
                &append_refs,
                &ring_refs,
            )?;
            let hidden = run_block_layers_multi(
                &self.weights,
                self.cfg.eps,
                &entry.embeds.copy()?,
                &block_refs,
                &ctx_refs,
                &ring_refs,
            )?;
            let draft_hidden = extract_draft_rows(&hidden, n_slots, steps)?;
            let (vals, ids) = head_topk16_device(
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
                dtod_bytes(ids_out, &ids, ids.elem_count() * std::mem::size_of::<u32>())?;
                select_kernels::selector_walk_multi_sampled_into(
                    &sel_in,
                    entry.specs.as_ref().expect("sampled specs"),
                    entry.uniforms.as_ref().expect("sampled uniforms"),
                    n_slots,
                    steps,
                    MultiSampledWalkOut {
                        drafts: &entry.drafts_out,
                        probs: probs_out,
                    },
                )?;
            } else {
                select_kernels::selector_walk_multi_greedy_into(
                    &sel_in,
                    n_slots,
                    steps,
                    &entry.drafts_out,
                )?;
            }
            Ok(())
        };

        match &mut entry.stage {
            GraphStage::Captured(handle) => {
                handle.launch()?;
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
                handle.launch()?;
                entry.stage = GraphStage::Captured(handle);
            }
        }

        // Copy out of persistent graph buffers so the next launch cannot overwrite staged device proposals.
        let drafts_copy = entry.drafts_out.copy()?;
        let sparse = if sampled {
            let ids_copy = entry.cand_ids_out.as_ref().expect("ids").copy()?;
            let probs_copy = entry.cand_probs_out.as_ref().expect("probs").copy()?;
            Some((ids_copy, probs_copy))
        } else {
            None
        };
        let sparse_ref = sparse.as_ref().map(|(i, p)| (i, p));
        build_proposals(slots, steps, &drafts_copy, sparse_ref)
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

    #[test]
    fn qwen38_dflash2_tp4_and_tp8_geometry_align_to_w8_group() -> Result<()> {
        for world in [4usize, 8usize] {
            assert!(QwenDrafterTp::can_shard(world));
            let tp = QwenDrafterTp::shard(world - 1, world)?;
            assert_eq!(tp.q_heads * world, HEADS);
            assert_eq!(tp.kv_heads * world, KV_HEADS);
            assert_eq!(tp.inter * world, INTERMEDIATE);
            assert_eq!(tp.tap_width * world, TAP_WIDTH);
            assert_eq!(tp.inter % W8_GROUP, 0);
            assert_eq!(tp.tap_width % W8_GROUP, 0);
        }
        assert!(!QwenDrafterTp::can_shard(3));
        assert_eq!(CONV_COEFFS, 640);
        assert_eq!(TAP_WIDTH, 12_800);
        Ok(())
    }

    #[test]
    fn qwen38_dflash2_config_validates_official_incoai_schema() -> Result<()> {
        let tmp =
            std::env::temp_dir().join(format!("qwen38_dflash2_cfg_test_{}", std::process::id()));
        std::fs::create_dir_all(&tmp)?;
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
        std::fs::write(tmp.join(CONFIG_FILE), cfg_json)?;
        let parsed = QwenDFlashConfig::read(&tmp)?;
        assert_eq!(parsed.block_size, 8);
        assert_eq!(parsed.mask_token_id, 248_077);
        assert!((parsed.rope_theta - 10_000.0).abs() < 1e-6);
        let _ = std::fs::remove_dir_all(&tmp);
        Ok(())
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
}
