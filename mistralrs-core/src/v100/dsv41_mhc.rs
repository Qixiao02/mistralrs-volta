//! DeepSeek-V4.1 mHC boundary, router and Engram kernels on SM70; see `src/cuda/v100/dsv41_mhc.cu`.
//! Nothing here allocates or synchronizes, so the calls can sit in a CUDA graph.
//!
//! Public (and re-exported hidden from the crate root) so the integration test links these kernels through the library.
#![allow(clippy::cast_possible_truncation)]

use core::ffi::c_void;
#[cfg(feature = "nccl")]
use std::sync::{Arc, Mutex};

#[cfg(feature = "nccl")]
use candle_core::cuda_backend::cudarc::driver::sys as cu_sys;
use candle_core::{
    cuda_backend::cudarc::driver::DevicePtr, DType, Device, Result, Storage, Tensor,
};
use mistralrs_quant::V100GatherPeers;

pub const HC_STREAMS: usize = 4;
pub const HC_STATE_FLOATS: usize = 24;
pub const ROUTE_EXPERTS: usize = 384;
pub const ROUTE_TOPK: usize = 6;
pub const ENGRAM_COLS: usize = 24;
pub const ENGRAM_NGRAM: usize = 4;
pub const ENGRAM_KV_PARTS: usize = HC_STREAMS + 1;
/// Token id the Engram hash reads as "no token here": before the sequence start or inside an image span.
pub const ENGRAM_NO_TOKEN: u32 = u32::MAX;

const NORM_EPS: f32 = 1e-20;
const HC_EPS: f32 = 1e-6;
const SINKHORN_ITERS: i32 = 20;
/// `routed_scaling_factor` of the model.
pub const ROUTE_SCALE: f32 = 1.5;
const ROUTE_WEIGHT_EPS: f32 = 1e-20;
const VEC_ALIGN_BYTES: u64 = 16;
const HIDDEN_SLICE: usize = 64;

const MODE_FULL: i32 = 0;
const MODE_MIX_ONLY: i32 = 1;
const MODE_FINAL: i32 = 2;
const DTYPE_F16: i32 = 0;
const DTYPE_F32: i32 = 1;
const PRE_STATE: i32 = 0;
const PRE_IDENTITY: i32 = 1;
const PRE_ACTIVATED: i32 = 2;
const TAIL_AUTO: i32 = 0;
const TAIL_LAST_BLOCK: i32 = 1;
const TAIL_BARRIER: i32 = 2;

/// Mirrors `DsV41HcBoundaryParams` in the kernel file.
#[repr(C)]
struct BoundaryParams {
    h_prev: *const f32,
    h_new: *mut f32,
    out: *const c_void,
    state: *mut f32,
    x: *mut c_void,
    hc_fn: *const f32,
    hc_scale: *const f32,
    hc_base: *const f32,
    norm_weight: *const f32,
    partials: *mut f32,
    counters: *mut u32,
    x_raw: *mut f32,
    tokens: i32,
    hidden: i32,
    mode: i32,
    out_dtype: i32,
    pre_source: i32,
    sinkhorn_iters: i32,
    tail_policy: i32,
    norm_eps: f32,
    hc_eps: f32,
    /// Diagnostics words the kernel fills when set; never used here, but the C struct has it and reads it.
    trace: *mut u32,
}

#[repr(C)]
struct Split2BandArgs {
    src: *const f32,
    band0: *mut c_void,
    band1: *mut c_void,
    rows: i32,
    hidden: i32,
    scale: f32,
}

#[repr(C)]
struct Stitch2BandArgs {
    band0: *const c_void,
    band1: *const c_void,
    dst: *mut f32,
    rows: i32,
    hidden: i32,
}

#[repr(C)]
struct IslandGatherPeersC {
    packets: [u64; 8],
    wide: [u64; 8],
    counters: u64,
    globals: u64,
    rank: i32,
    world: i32,
    slot_elems: i32,
    wide_elems: i32,
    max_ctas: i32,
    max_globals: i32,
}

mod ffi {
    use core::ffi::c_void;

    use super::{BoundaryParams, IslandGatherPeersC, Split2BandArgs, Stitch2BandArgs};

    extern "C" {
        pub(super) fn mistralrs_v100_dsv41_hc_supported(tokens: i32, hidden: i32) -> i32;
        pub(super) fn mistralrs_v100_dsv41_hc_workspace(
            tokens: i32,
            hidden: i32,
            partials_floats: *mut usize,
            counters: *mut usize,
            x_raw_floats: *mut usize,
        );
        pub(super) fn mistralrs_v100_dsv41_hc_boundary(
            p: *const BoundaryParams,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_hc_update(
            h_prev: *const f32,
            h_new: *mut f32,
            out: *const c_void,
            out_dtype: i32,
            state: *const f32,
            tokens: i32,
            hidden: i32,
            hc_eps: f32,
            sinkhorn_iters: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_hc_state_split(
            state: *const f32,
            coef: *mut f32,
            tokens: i32,
            hc_eps: f32,
            sinkhorn_iters: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_route_selection_scores(
            logits: *const f32,
            bias: *const f32,
            scores: *mut f32,
            tokens: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_route_top6(
            logits: *const f32,
            bias: *const f32,
            bias_vl: *const f32,
            image_mask: *const u8,
            ids: *mut u32,
            weights: *mut f32,
            tokens: i32,
            route_scale: f32,
            weight_eps: f32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_engram_hash(
            ids4: *const u32,
            token_map: *const u32,
            vocab: i32,
            primes: *const i64,
            offsets: *const i64,
            multipliers: *const i64,
            layers: i32,
            pad_token_id: u32,
            tokens: i32,
            rows: *mut i64,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_engram_ids4_chunk(
            tokens: *const u32,
            carry: *const u32,
            tokens_n: i32,
            ids4: *mut u32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_engram_ids4_step(
            cur: *const u32,
            hist: *mut u32,
            sequences: i32,
            ids4: *mut u32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_engram_gate(
            h: *mut f32,
            kv: *const c_void,
            kv_dtype: i32,
            weight: *const f32,
            token_mask: *const u8,
            tokens: i32,
            hidden: i32,
            eps: f32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_split_2band_f32_to_f16(
            a: *const Split2BandArgs,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_stitch_2band_f16_to_f32(
            a: *const Stitch2BandArgs,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_hc_boundary_island_gather(
            p: *const BoundaryParams,
            peers: *const IslandGatherPeersC,
            stream: i64,
        ) -> i32;
    }
}

/// Device address of a tensor's first element. The tensor must stay alive while it is used.
fn dev_ptr(t: &Tensor) -> Result<u64> {
    mistralrs_quant::v100_retain_capture_tensors([t])?;
    let (storage, layout) = t.storage_and_layout();
    let Storage::Cuda(storage) = &*storage else {
        candle_core::bail!("expected a CUDA tensor");
    };
    macro_rules! ptr {
        ($ty:ty) => {{
            let slice = storage.as_cuda_slice::<$ty>()?;
            slice
                .slice(layout.start_offset()..)
                .device_ptr(slice.stream())
                .0
        }};
    }
    Ok(match t.dtype() {
        DType::F16 => ptr!(half::f16),
        DType::F32 => ptr!(f32),
        DType::U32 => ptr!(u32),
        DType::I32 => ptr!(i32),
        DType::I64 => ptr!(i64),
        DType::U8 => ptr!(u8),
        other => candle_core::bail!("unsupported dtype {other:?} for a raw device pointer"),
    })
}

fn stream(device: &Device) -> Result<i64> {
    Ok(device.as_cuda_device()?.cuda_stream().cu_stream() as i64)
}

fn check(status: i32, what: &str) -> Result<()> {
    if status != 0 {
        candle_core::bail!("v100 DeepSeek-V4.1 {what} failed with CUDA status {status}");
    }
    Ok(())
}

/// A CUDA tensor of the given dtype and shape, contiguous and 16-byte aligned; returns its address.
fn expect(t: &Tensor, name: &str, dtypes: &[DType], dims: &[usize]) -> Result<u64> {
    if !t.device().is_cuda() {
        candle_core::bail!("{name} must be a CUDA tensor");
    }
    if !dtypes.contains(&t.dtype()) || t.dims() != dims || !t.is_contiguous() {
        candle_core::bail!(
            "{name} must be contiguous {dtypes:?} with shape {dims:?}, got {:?} {:?}",
            t.dtype(),
            t.dims()
        );
    }
    let ptr = dev_ptr(t)?;
    if ptr % VEC_ALIGN_BYTES != 0 {
        candle_core::bail!("{name} must be 16-byte aligned");
    }
    Ok(ptr)
}

/// The tolerances and the Sinkhorn length of the mixes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HcNumerics {
    /// RMSNorm epsilon of the model.
    pub norm_eps: f32,
    /// Epsilon of the `pre` offset and of the Sinkhorn normalizations.
    pub hc_eps: f32,
    pub sinkhorn_iters: i32,
}

impl Default for HcNumerics {
    fn default() -> Self {
        Self {
            norm_eps: NORM_EPS,
            hc_eps: HC_EPS,
            sinkhorn_iters: SINKHORN_ITERS,
        }
    }
}

/// A sublayer's output after the tensor-parallel all-reduce, `[tokens, hidden]`.
#[derive(Clone, Copy)]
pub enum HcOut<'a> {
    F16(&'a Tensor),
    F32(&'a Tensor),
}

impl<'a> HcOut<'a> {
    pub fn from_tensor(t: &'a Tensor) -> Result<Self> {
        match t.dtype() {
            DType::F16 => Ok(Self::F16(t)),
            DType::F32 => Ok(Self::F32(t)),
            other => candle_core::bail!("HcOut expected F16 or F32, got {other:?}"),
        }
    }

    fn tensor(&self) -> &Tensor {
        match self {
            Self::F16(t) | Self::F32(t) => t,
        }
    }

    fn code(&self) -> i32 {
        match self {
            Self::F16(_) => DTYPE_F16,
            Self::F32(_) => DTYPE_F32,
        }
    }

    fn dtype(&self) -> DType {
        match self {
            Self::F16(_) => DType::F16,
            Self::F32(_) => DType::F32,
        }
    }
}

/// The three tensors of one `hc_{attn,ffn}` parameter set.
#[derive(Clone, Copy)]
pub struct HcMixWeights<'a> {
    /// f32 `[24, 4 * hidden]`.
    pub hc_fn: &'a Tensor,
    /// f32 `[3]`.
    pub scale: &'a Tensor,
    /// f32 `[24]`.
    pub base: &'a Tensor,
}

/// Where a mix-only boundary takes the previous boundary's `pre` from.
#[derive(Clone, Copy, Debug)]
pub enum PreSource<'a> {
    State,
    /// `[1, 0, 0, 0]`, for the first boundary of the model; the state is not read.
    Identity,
    Activated(&'a Tensor),
}

/// How the fused boundary finishes `x`, which needs the norm of the whole row.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HcTail {
    /// The barrier for small batches the GPU can hold at once, the last block otherwise.
    #[default]
    Auto,
    /// The last block to finish a tile normalizes the whole tile; no residency requirement.
    LastBlock,
    /// The blocks wait for the last one's norms and each normalizes its own slice; one tile of at most 8 tokens.
    Barrier,
}

impl HcTail {
    fn code(self) -> i32 {
        match self {
            Self::Auto => TAIL_AUTO,
            Self::LastBlock => TAIL_LAST_BLOCK,
            Self::Barrier => TAIL_BARRIER,
        }
    }
}

/// Scratch the fused boundary kernel reduces through; one per stream, sized for the largest call.
pub struct HcWorkspace {
    partials: Tensor,
    counters: Tensor,
    x_raw: Tensor,
    max_tokens: usize,
    hidden: usize,
}

fn workspace_sizes(tokens: usize, hidden: usize) -> [usize; 3] {
    let (mut partials, mut counters, mut x_raw) = (0usize, 0usize, 0usize);
    unsafe {
        ffi::mistralrs_v100_dsv41_hc_workspace(
            tokens as i32,
            hidden as i32,
            &mut partials,
            &mut counters,
            &mut x_raw,
        );
    }
    [partials, counters, x_raw]
}

impl HcWorkspace {
    pub(crate) fn shared_scratch_elements(max_tokens: usize, hidden: usize) -> Result<usize> {
        if hidden % HIDDEN_SLICE != 0 || hidden == 0 || max_tokens == 0 {
            candle_core::bail!("invalid DeepSeek-V4.1 mHC workspace dimensions");
        }
        let [partials, _, x_raw] = workspace_sizes(max_tokens, hidden);
        Ok(partials + x_raw)
    }

    pub(crate) fn with_shared_scratch(
        max_tokens: usize,
        hidden: usize,
        scratch: &Tensor,
    ) -> Result<Self> {
        let required = Self::shared_scratch_elements(max_tokens, hidden)?;
        if scratch.dtype() != DType::F32
            || scratch.rank() != 1
            || !scratch.is_contiguous()
            || scratch.elem_count() < required
            || !(scratch.layout().start_offset() * size_of::<f32>())
                .is_multiple_of(VEC_ALIGN_BYTES as usize)
        {
            candle_core::bail!(
                "mHC shared scratch needs an aligned contiguous F32 backing of {required} elements"
            );
        }
        let [partials, counters, x_raw] = workspace_sizes(max_tokens, hidden);
        Ok(Self {
            partials: scratch.narrow(0, 0, partials)?,
            counters: Tensor::zeros(counters, DType::U32, scratch.device())?,
            x_raw: scratch.narrow(0, partials, x_raw)?,
            max_tokens,
            hidden,
        })
    }

    pub fn new(max_tokens: usize, hidden: usize, device: &Device) -> Result<Self> {
        if hidden % HIDDEN_SLICE != 0 || hidden == 0 || max_tokens == 0 {
            candle_core::bail!("DeepSeek-V4.1 mHC workspace needs a hidden size that is a multiple of {HIDDEN_SLICE}");
        }
        let [partials, counters, x_raw] = workspace_sizes(max_tokens, hidden);
        Ok(Self {
            partials: Tensor::zeros(partials, DType::F32, device)?,
            counters: Tensor::zeros(counters, DType::U32, device)?,
            x_raw: Tensor::zeros(x_raw, DType::F32, device)?,
            max_tokens,
            hidden,
        })
    }
}

/// Which kind of boundary to run; see the module documentation of the kernel file for what each does.
#[derive(Clone, Copy)]
pub enum BoundaryKind<'a> {
    /// Residual update, mixes and `x`.
    Full {
        out: HcOut<'a>,
        mix: HcMixWeights<'a>,
    },
    /// Mixes and `x` of a residual that is already up to date.
    MixOnly {
        pre: PreSource<'a>,
        mix: HcMixWeights<'a>,
    },
    /// Residual update, `hc_pre` and the output norm.
    Final { out: HcOut<'a> },
}

pub struct BoundaryArgs<'a> {
    pub kind: BoundaryKind<'a>,
    /// f32 `[tokens, 4, hidden]`.
    pub h_prev: &'a Tensor,
    /// Same shape; may be the same tensor as `h_prev`. `None` for `MixOnly`, required otherwise.
    pub h_new: Option<&'a Tensor>,
    /// f32 `[tokens, 24]`, updated in place.
    pub state: &'a Tensor,
    /// f16 `[tokens, hidden]`.
    pub x: &'a Tensor,
    /// f32 `[hidden]`.
    pub norm_weight: &'a Tensor,
    pub numerics: HcNumerics,
    pub tail: HcTail,
}

fn check_mix(mix: &HcMixWeights<'_>, hidden: usize) -> Result<(u64, u64, u64)> {
    Ok((
        expect(
            mix.hc_fn,
            "hc_fn",
            &[DType::F32],
            &[HC_STATE_FLOATS, HC_STREAMS * hidden],
        )?,
        expect(mix.scale, "hc_scale", &[DType::F32], &[3])?,
        expect(mix.base, "hc_base", &[DType::F32], &[HC_STATE_FLOATS])?,
    ))
}

/// One fused boundary of the single-pass mHC chain.
pub fn hc_boundary(args: &BoundaryArgs<'_>, ws: &HcWorkspace) -> Result<()> {
    let (tokens, streams, hidden) = args.h_prev.dims3()?;
    if streams != HC_STREAMS || hidden != ws.hidden || tokens == 0 || tokens > ws.max_tokens {
        candle_core::bail!(
            "mHC boundary got h_prev {:?}, workspace is for up to {} tokens of hidden {}",
            args.h_prev.dims(),
            ws.max_tokens,
            ws.hidden
        );
    }
    let h_prev = expect(
        args.h_prev,
        "h_prev",
        &[DType::F32],
        &[tokens, HC_STREAMS, hidden],
    )?;
    let state = expect(
        args.state,
        "state",
        &[DType::F32],
        &[tokens, HC_STATE_FLOATS],
    )?;
    let x = expect(args.x, "x", &[DType::F16], &[tokens, hidden])?;
    let norm_weight = expect(args.norm_weight, "norm_weight", &[DType::F32], &[hidden])?;
    let (mode, out, mix, pre_source) = match &args.kind {
        BoundaryKind::Full { out, mix } => (MODE_FULL, Some(*out), Some(mix), PRE_STATE),
        BoundaryKind::MixOnly { pre, mix } => (
            MODE_MIX_ONLY,
            None,
            Some(mix),
            match pre {
                PreSource::Identity => PRE_IDENTITY,
                PreSource::State => PRE_STATE,
                PreSource::Activated(_) => PRE_ACTIVATED,
            },
        ),
        BoundaryKind::Final { out } => (MODE_FINAL, Some(*out), None, PRE_STATE),
    };
    let update = mode != MODE_MIX_ONLY;
    let out_ptr = match &out {
        Some(out) => expect(out.tensor(), "out", &[out.dtype()], &[tokens, hidden])?,
        None => match &args.kind {
            BoundaryKind::MixOnly {
                pre: PreSource::Activated(pre),
                ..
            } => expect(pre, "pre_mix", &[DType::F32], &[tokens, HC_STREAMS])?,
            _ => 0,
        },
    };
    let h_new = match args.h_new {
        Some(t) => expect(t, "h_new", &[DType::F32], &[tokens, HC_STREAMS, hidden])?,
        None if update => candle_core::bail!("mHC boundary with a residual update needs h_new"),
        None => 0,
    };
    let (hc_fn, hc_scale, hc_base) = match &mix {
        Some(mix) => check_mix(mix, hidden)?,
        None => (0, 0, 0),
    };
    let params = BoundaryParams {
        h_prev: h_prev as *const f32,
        h_new: h_new as *mut f32,
        out: out_ptr as *const c_void,
        state: state as *mut f32,
        x: x as *mut c_void,
        hc_fn: hc_fn as *const f32,
        hc_scale: hc_scale as *const f32,
        hc_base: hc_base as *const f32,
        norm_weight: norm_weight as *const f32,
        partials: dev_ptr(&ws.partials)? as *mut f32,
        counters: dev_ptr(&ws.counters)? as *mut u32,
        x_raw: dev_ptr(&ws.x_raw)? as *mut f32,
        tokens: tokens as i32,
        hidden: hidden as i32,
        mode,
        out_dtype: out.map_or(DTYPE_F16, |o| o.code()),
        pre_source,
        sinkhorn_iters: args.numerics.sinkhorn_iters,
        tail_policy: args.tail.code(),
        norm_eps: args.numerics.norm_eps,
        hc_eps: args.numerics.hc_eps,
        trace: core::ptr::null_mut(),
    };
    let status =
        unsafe { ffi::mistralrs_v100_dsv41_hc_boundary(&params, stream(args.h_prev.device())?) };
    check(status, "hc boundary")
}

/// Residual update only: `h_new = post * out + comb^T h_prev` with the coefficients of `state`. `h_new` may be `h_prev`.
pub fn hc_update(
    h_prev: &Tensor,
    h_new: &Tensor,
    out: HcOut<'_>,
    state: &Tensor,
    numerics: HcNumerics,
) -> Result<()> {
    let (tokens, streams, hidden) = h_prev.dims3()?;
    if streams != HC_STREAMS || hidden % HIDDEN_SLICE != 0 {
        candle_core::bail!("mHC update got h_prev {:?}", h_prev.dims());
    }
    let status = unsafe {
        ffi::mistralrs_v100_dsv41_hc_update(
            expect(
                h_prev,
                "h_prev",
                &[DType::F32],
                &[tokens, HC_STREAMS, hidden],
            )? as *const f32,
            expect(h_new, "h_new", &[DType::F32], &[tokens, HC_STREAMS, hidden])? as *mut f32,
            expect(out.tensor(), "out", &[out.dtype()], &[tokens, hidden])? as *const c_void,
            out.code(),
            expect(state, "state", &[DType::F32], &[tokens, HC_STATE_FLOATS])? as *const f32,
            tokens as i32,
            hidden as i32,
            numerics.hc_eps,
            numerics.sinkhorn_iters,
            stream(h_prev.device())?,
        )
    };
    check(status, "hc update")
}

/// Expands a mix state into `pre | post | comb` (f32 `[tokens, 24]`), for checks and diagnostics.
pub fn hc_state_split(state: &Tensor, coef: &Tensor, numerics: HcNumerics) -> Result<()> {
    let tokens = state.dim(0)?;
    let status = unsafe {
        ffi::mistralrs_v100_dsv41_hc_state_split(
            expect(state, "state", &[DType::F32], &[tokens, HC_STATE_FLOATS])? as *const f32,
            expect(coef, "coef", &[DType::F32], &[tokens, HC_STATE_FLOATS])? as *mut f32,
            tokens as i32,
            numerics.hc_eps,
            numerics.sinkhorn_iters,
            stream(state.device())?,
        )
    };
    check(status, "hc state split")
}

pub struct RouteArgs<'a> {
    /// f32 `[tokens, 384]`.
    pub logits: &'a Tensor,
    /// f32 `[384]`.
    pub bias: &'a Tensor,
    /// `(bias_vl f32 [384], image_mask u8 [tokens])`: image tokens select with the second bias.
    pub vl: Option<(&'a Tensor, &'a Tensor)>,
    /// u32 or i32 `[tokens, 6]`, written.
    pub ids: &'a Tensor,
    /// f32 `[tokens, 6]`, written.
    pub weights: &'a Tensor,
    pub route_scale: f32,
}

/// The exact biased scores used by the text router, including the unselected seventh expert.
pub fn route_selection_scores(logits: &Tensor, bias: &Tensor, scores: &Tensor) -> Result<()> {
    let tokens = logits.dim(0)?;
    let logits_ptr = expect(logits, "logits", &[DType::F32], &[tokens, ROUTE_EXPERTS])?;
    let bias_ptr = expect(bias, "bias", &[DType::F32], &[ROUTE_EXPERTS])?;
    let scores_ptr = expect(scores, "scores", &[DType::F32], &[tokens, ROUTE_EXPERTS])?;
    let status = unsafe {
        ffi::mistralrs_v100_dsv41_route_selection_scores(
            logits_ptr as *const f32,
            bias_ptr as *const f32,
            scores_ptr as *mut f32,
            tokens as i32,
            stream(logits.device())?,
        )
    };
    check(status, "route selection scores")
}

/// `sqrt(softplus)` scores, biased top-6 with ties to the smaller expert, unbiased normalized weights.
pub fn route_top6(args: &RouteArgs<'_>) -> Result<()> {
    let tokens = args.logits.dim(0)?;
    let logits = expect(
        args.logits,
        "logits",
        &[DType::F32],
        &[tokens, ROUTE_EXPERTS],
    )?;
    let bias = expect(args.bias, "bias", &[DType::F32], &[ROUTE_EXPERTS])?;
    let (bias_vl, image_mask) = match args.vl {
        Some((bias_vl, mask)) => (
            expect(bias_vl, "bias_vl", &[DType::F32], &[ROUTE_EXPERTS])?,
            expect(mask, "image_mask", &[DType::U8], &[tokens])?,
        ),
        None => (0, 0),
    };
    let ids = expect(
        args.ids,
        "ids",
        &[DType::U32, DType::I32],
        &[tokens, ROUTE_TOPK],
    )?;
    let weights = expect(
        args.weights,
        "weights",
        &[DType::F32],
        &[tokens, ROUTE_TOPK],
    )?;
    let status = unsafe {
        ffi::mistralrs_v100_dsv41_route_top6(
            logits as *const f32,
            bias as *const f32,
            bias_vl as *const f32,
            image_mask as *const u8,
            ids as *mut u32,
            weights as *mut f32,
            tokens as i32,
            args.route_scale,
            ROUTE_WEIGHT_EPS,
            stream(args.logits.device())?,
        )
    };
    check(status, "route top6")
}

/// The constant tensors of the Engram hash, straight from the GGUF.
pub struct EngramHashTables<'a> {
    /// u32 or i32 `[vocab]`: `engram_token_map`.
    pub token_map: &'a Tensor,
    /// i64 `[layers, 24]`.
    pub primes: &'a Tensor,
    /// i64 `[layers, 24]`.
    pub offsets: &'a Tensor,
    /// i64 `[layers, 4]`.
    pub multipliers: &'a Tensor,
    /// Raw token id whose compressed id pads the n-grams (`engram_pad_id`).
    pub pad_token_id: u32,
}

/// Table row numbers of every Engram layer for each token: `ids4` is u32 or i32 `[tokens, 4]` holding
/// `[id_t, id_{t-1}, id_{t-2}, id_{t-3}]` (`ENGRAM_NO_TOKEN` where there is none), `rows` is i64 `[tokens, layers, 24]`.
pub fn engram_hash(ids4: &Tensor, tables: &EngramHashTables<'_>, rows: &Tensor) -> Result<()> {
    let tokens = ids4.dim(0)?;
    let vocab = tables.token_map.dim(0)?;
    let layers = tables.primes.dim(0)?;
    let ids4_ptr = expect(
        ids4,
        "ids4",
        &[DType::U32, DType::I32],
        &[tokens, ENGRAM_NGRAM],
    )?;
    let token_map = expect(
        tables.token_map,
        "token_map",
        &[DType::U32, DType::I32],
        &[vocab],
    )?;
    let primes = expect(
        tables.primes,
        "primes",
        &[DType::I64],
        &[layers, ENGRAM_COLS],
    )?;
    let offsets = expect(
        tables.offsets,
        "offsets",
        &[DType::I64],
        &[layers, ENGRAM_COLS],
    )?;
    let multipliers = expect(
        tables.multipliers,
        "multipliers",
        &[DType::I64],
        &[layers, ENGRAM_NGRAM],
    )?;
    let rows_ptr = expect(rows, "rows", &[DType::I64], &[tokens, layers, ENGRAM_COLS])?;
    let status = unsafe {
        ffi::mistralrs_v100_dsv41_engram_hash(
            ids4_ptr as *const u32,
            token_map as *const u32,
            vocab as i32,
            primes as *const i64,
            offsets as *const i64,
            multipliers as *const i64,
            layers as i32,
            tables.pad_token_id,
            tokens as i32,
            rows_ptr as *mut i64,
            stream(ids4.device())?,
        )
    };
    check(status, "engram hash")
}

/// `ids4` rows of one sequence's chunk of `n` tokens (u32 or i32 `[n]`, `ENGRAM_NO_TOKEN` inside an image span):
/// row t is `[tok_t, tok_{t-1}, tok_{t-2}, tok_{t-3}]`, reading `carry` (`[3]`, the tokens before the chunk newest first,
/// `ENGRAM_NO_TOKEN` at a sequence start) where the chunk does not reach.
pub fn engram_ids4_chunk(tokens: &Tensor, carry: &Tensor, ids4: &Tensor) -> Result<()> {
    let n = tokens.dim(0)?;
    let dtypes = [DType::U32, DType::I32];
    let status = unsafe {
        ffi::mistralrs_v100_dsv41_engram_ids4_chunk(
            expect(tokens, "tokens", &dtypes, &[n])? as *const u32,
            expect(carry, "carry", &dtypes, &[ENGRAM_NGRAM - 1])? as *const u32,
            n as i32,
            expect(ids4, "ids4", &dtypes, &[n, ENGRAM_NGRAM])? as *mut u32,
            stream(tokens.device())?,
        )
    };
    check(status, "engram ids4 chunk")
}

/// `ids4` for one new token per sequence (`cur` u32 or i32 `[n]`); `hist` (`[n, 3]`, the previous three tokens newest
/// first) advances by the token.
pub fn engram_ids4_step(cur: &Tensor, hist: &Tensor, ids4: &Tensor) -> Result<()> {
    let n = cur.dim(0)?;
    let dtypes = [DType::U32, DType::I32];
    let status = unsafe {
        ffi::mistralrs_v100_dsv41_engram_ids4_step(
            expect(cur, "cur", &dtypes, &[n])? as *const u32,
            expect(hist, "hist", &dtypes, &[n, ENGRAM_NGRAM - 1])? as *mut u32,
            n as i32,
            expect(ids4, "ids4", &dtypes, &[n, ENGRAM_NGRAM])? as *mut u32,
            stream(cur.device())?,
        )
    };
    check(status, "engram ids4 step")
}

/// In-place Engram gate: `h` is f32 `[tokens, 4, hidden]`, `kv` f16 or f32 `[tokens, 5 * hidden]` (four keys, then the
/// value), `weight` f32 `[4, hidden]` is `q_weight * k_weight`, `token_mask` u8 `[tokens]` (0 leaves a token alone).
pub fn engram_gate(
    h: &Tensor,
    kv: &Tensor,
    weight: &Tensor,
    token_mask: Option<&Tensor>,
    eps: f32,
) -> Result<()> {
    let (tokens, streams, hidden) = h.dims3()?;
    if streams != HC_STREAMS {
        candle_core::bail!("Engram gate got h {:?}", h.dims());
    }
    let h_ptr = expect(h, "h", &[DType::F32], &[tokens, HC_STREAMS, hidden])?;
    let kv_ptr = expect(
        kv,
        "kv",
        &[DType::F16, DType::F32],
        &[tokens, ENGRAM_KV_PARTS * hidden],
    )?;
    let weight_ptr = expect(weight, "weight", &[DType::F32], &[HC_STREAMS, hidden])?;
    let mask_ptr = match token_mask {
        Some(mask) => expect(mask, "token_mask", &[DType::U8], &[tokens])?,
        None => 0,
    };
    let status = unsafe {
        ffi::mistralrs_v100_dsv41_engram_gate(
            h_ptr as *mut f32,
            kv_ptr as *const c_void,
            if kv.dtype() == DType::F16 {
                DTYPE_F16
            } else {
                DTYPE_F32
            },
            weight_ptr as *const f32,
            mask_ptr as *const u8,
            tokens as i32,
            hidden as i32,
            eps,
            stream(h.device())?,
        )
    };
    check(status, "engram gate")
}

/// Whether the boundary kernels take this shape.
pub fn hc_supported(tokens: usize, hidden: usize) -> bool {
    unsafe { ffi::mistralrs_v100_dsv41_hc_supported(tokens as i32, hidden as i32) != 0 }
}

pub fn split_2band_f32_to_f16(
    src: &Tensor,
    band0: &Tensor,
    band1: &Tensor,
    scale: f32,
) -> Result<()> {
    let (rows, hidden) = src.dims2()?;
    if hidden == 0 || !hidden.is_multiple_of(2) {
        candle_core::bail!("split_2band_f32_to_f16 needs even hidden size, got {hidden}");
    }
    let half = hidden / 2;
    let src_ptr = expect(src, "src", &[DType::F32], &[rows, hidden])?;
    let b0_ptr = expect(band0, "band0", &[DType::F16], &[rows, half])?;
    let b1_ptr = expect(band1, "band1", &[DType::F16], &[rows, half])?;
    let args = Split2BandArgs {
        src: src_ptr as *const f32,
        band0: b0_ptr as *mut c_void,
        band1: b1_ptr as *mut c_void,
        rows: rows as i32,
        hidden: hidden as i32,
        scale,
    };
    let status =
        unsafe { ffi::mistralrs_v100_dsv41_split_2band_f32_to_f16(&args, stream(src.device())?) };
    check(status, "split_2band_f32_to_f16")
}

pub fn stitch_2band_f16_to_f32(band0: &Tensor, band1: &Tensor, dst: &Tensor) -> Result<()> {
    let (rows, hidden) = dst.dims2()?;
    if hidden == 0 || !hidden.is_multiple_of(2) {
        candle_core::bail!("stitch_2band_f16_to_f32 needs even hidden size, got {hidden}");
    }
    let half = hidden / 2;
    let b0_ptr = expect(band0, "band0", &[DType::F16], &[rows, half])?;
    let b1_ptr = expect(band1, "band1", &[DType::F16], &[rows, half])?;
    let dst_ptr = expect(dst, "dst", &[DType::F32], &[rows, hidden])?;
    let args = Stitch2BandArgs {
        band0: b0_ptr as *const c_void,
        band1: b1_ptr as *const c_void,
        dst: dst_ptr as *mut f32,
        rows: rows as i32,
        hidden: hidden as i32,
    };
    let status =
        unsafe { ffi::mistralrs_v100_dsv41_stitch_2band_f16_to_f32(&args, stream(dst.device())?) };
    check(status, "stitch_2band_f16_to_f32")
}

/// Fused intra-island 4-GPU NVLink2 gather-reduce + mHC boundary (for small decode/verify batches).
pub fn hc_boundary_island_gather(
    args: &BoundaryArgs<'_>,
    ws: &HcWorkspace,
    peers: &V100GatherPeers,
) -> Result<()> {
    let (tokens, streams, hidden) = args.h_prev.dims3()?;
    if streams != HC_STREAMS || hidden != ws.hidden || tokens == 0 || tokens > ws.max_tokens {
        candle_core::bail!(
            "mHC island gather boundary got h_prev {:?}, workspace max_tokens={} hidden={}",
            args.h_prev.dims(),
            ws.max_tokens,
            ws.hidden
        );
    }
    let h_prev = expect(
        args.h_prev,
        "h_prev",
        &[DType::F32],
        &[tokens, HC_STREAMS, hidden],
    )?;
    let state = expect(
        args.state,
        "state",
        &[DType::F32],
        &[tokens, HC_STATE_FLOATS],
    )?;
    let x = expect(args.x, "x", &[DType::F16], &[tokens, hidden])?;
    let norm_weight = expect(args.norm_weight, "norm_weight", &[DType::F32], &[hidden])?;
    let (mode, out, mix) = match &args.kind {
        BoundaryKind::Full { out, mix } => (MODE_FULL, *out, Some(mix)),
        BoundaryKind::Final { out } => (MODE_FINAL, *out, None),
        BoundaryKind::MixOnly { .. } => {
            candle_core::bail!("mHC island gather boundary requires Full or Final kind")
        }
    };
    let out_ptr = expect(out.tensor(), "out", &[out.dtype()], &[tokens, hidden])?;
    let h_new = match args.h_new {
        Some(t) => expect(t, "h_new", &[DType::F32], &[tokens, HC_STREAMS, hidden])?,
        None => candle_core::bail!("mHC island gather boundary needs h_new"),
    };
    let (hc_fn, hc_scale, hc_base) = match &mix {
        Some(mix) => check_mix(mix, hidden)?,
        None => (0, 0, 0),
    };
    let params = BoundaryParams {
        h_prev: h_prev as *const f32,
        h_new: h_new as *mut f32,
        out: out_ptr as *const c_void,
        state: state as *mut f32,
        x: x as *mut c_void,
        hc_fn: hc_fn as *const f32,
        hc_scale: hc_scale as *const f32,
        hc_base: hc_base as *const f32,
        norm_weight: norm_weight as *const f32,
        partials: dev_ptr(&ws.partials)? as *mut f32,
        counters: dev_ptr(&ws.counters)? as *mut u32,
        x_raw: dev_ptr(&ws.x_raw)? as *mut f32,
        tokens: tokens as i32,
        hidden: hidden as i32,
        mode,
        out_dtype: out.code(),
        pre_source: PRE_STATE,
        sinkhorn_iters: args.numerics.sinkhorn_iters,
        tail_policy: args.tail.code(),
        norm_eps: args.numerics.norm_eps,
        hc_eps: args.numerics.hc_eps,
        trace: core::ptr::null_mut(),
    };
    let mut packets = [0u64; 8];
    let mut wide = [0u64; 8];
    let n = peers.packets.len().min(8);
    packets[..n].copy_from_slice(&peers.packets[..n]);
    wide[..n].copy_from_slice(&peers.wide[..n]);
    let peers_c = IslandGatherPeersC {
        packets,
        wide,
        counters: peers.counters,
        globals: peers.globals,
        rank: peers.rank,
        world: peers.world,
        slot_elems: peers.slot_elems,
        wide_elems: peers.wide_elems,
        max_ctas: peers.max_ctas,
        max_globals: peers.max_globals,
    };
    let status = unsafe {
        ffi::mistralrs_v100_dsv41_hc_boundary_island_gather(
            &params,
            &peers_c,
            stream(args.h_prev.device())?,
        )
    };
    check(status, "hc boundary island gather")
}

pub const DSV41_OVERLAP_HIDDEN: usize = 5120;
pub const DSV41_OVERLAP_BAND_COLS: usize = DSV41_OVERLAP_HIDDEN / 4;
pub const DSV41_OVERLAP_MIN_ROWS: usize = 256;
pub const DSV41_OVERLAP_MAX_ROWS: usize = 4096;
#[cfg(feature = "nccl")]
const DSV41_OVERLAP_PIN_SLOT: usize = 4;
#[cfg(feature = "nccl")]
const DSV41_OVERLAP_BANDS: usize = 4;
#[cfg(feature = "nccl")]
const LARGE_QUARTER_CHUNK_BYTES: usize = 16 * 1024 * 1024;
#[cfg(feature = "nccl")]
const DMA_JOB_QUEUE_CAP: usize = DSV41_OVERLAP_BANDS * 2;

#[cfg(feature = "nccl")]
type BandReply = (usize, std::sync::mpsc::Receiver<Result<bool>>);

#[cfg(feature = "nccl")]
fn bind_main_stream(device: &Device) -> Result<cu_sys::CUstream> {
    let cuda_stream = device.as_cuda_device()?.cuda_stream();
    cuda_stream
        .context()
        .bind_to_thread()
        .map_err(candle_core::Error::wrap)?;
    Ok(cuda_stream.cu_stream())
}

#[cfg(feature = "nccl")]
struct Dsv41BandDmaJob {
    bytes: usize,
    slot: i32,
    use_int8: bool,
    reply: std::sync::mpsc::SyncSender<Result<bool>>,
}

/// 4-band (`4 x 1280`) direct-scatter DualIslandStreamComm prefill all-reduce overlap for DeepSeek-V4.1 (`H=5120`).
#[cfg(feature = "nccl")]
pub struct Dsv41CommOverlap {
    stream_comm: Arc<mistralrs_quant::DualIslandStreamComm>,
    device: Device,
    ev_ready: [cu_sys::CUevent; DSV41_OVERLAP_BANDS],
    ev_done: [cu_sys::CUevent; DSV41_OVERLAP_BANDS],
    job_tx: Option<std::sync::mpsc::SyncSender<Dsv41BandDmaJob>>,
    worker: Option<std::thread::JoinHandle<()>>,
    max_rows: usize,
    hidden: usize,
    lock: Mutex<()>,
}

#[cfg(feature = "nccl")]
unsafe impl Send for Dsv41CommOverlap {}
#[cfg(feature = "nccl")]
unsafe impl Sync for Dsv41CommOverlap {}

#[cfg(feature = "nccl")]
impl Drop for Dsv41CommOverlap {
    fn drop(&mut self) {
        drop(self.job_tx.take());
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
        unsafe {
            for ev in self.ev_ready.iter().chain(self.ev_done.iter()) {
                if !ev.is_null() {
                    let _ = cu_sys::cuEventDestroy_v2(*ev);
                }
            }
        }
    }
}

#[cfg(feature = "nccl")]
impl Dsv41CommOverlap {
    pub fn try_new(
        comm: &Arc<mistralrs_quant::Comm>,
        device: &Device,
        hidden: usize,
    ) -> Result<Option<Arc<Self>>> {
        if !device.is_cuda()
            || comm.world_size() != 8
            || !hidden.is_multiple_of(DSV41_OVERLAP_BANDS * 8)
        {
            return Ok(None);
        }
        let Some(stream_comm) = mistralrs_quant::DualIslandStreamComm::for_comm(comm, device)?
        else {
            return Ok(None);
        };
        let stream_comm = Arc::new(stream_comm);
        let band_cols = hidden / DSV41_OVERLAP_BANDS;
        let max_by_comm = LARGE_QUARTER_CHUNK_BYTES / (band_cols * size_of::<half::f16>());
        let max_rows = max_by_comm.min(DSV41_OVERLAP_MAX_ROWS);
        if max_rows < DSV41_OVERLAP_MIN_ROWS {
            return Ok(None);
        }
        let cuda = device.as_cuda_device()?;
        let context = cuda.cuda_stream().context().clone();
        context.bind_to_thread().map_err(candle_core::Error::wrap)?;
        let make_ev = || -> Result<cu_sys::CUevent> {
            let mut ev: cu_sys::CUevent = core::ptr::null_mut();
            let st = unsafe {
                cu_sys::cuEventCreate(
                    &mut ev,
                    cu_sys::CUevent_flags_enum::CU_EVENT_DISABLE_TIMING as u32,
                )
            };
            if st != cu_sys::cudaError_enum::CUDA_SUCCESS {
                candle_core::bail!("dsv41 comm_overlap cuEventCreate failed: {st:?}");
            }
            Ok(ev)
        };
        let ev_ready = [make_ev()?, make_ev()?, make_ev()?, make_ev()?];
        let ev_done = [make_ev()?, make_ev()?, make_ev()?, make_ev()?];
        let (job_tx, job_rx) = std::sync::mpsc::sync_channel::<Dsv41BandDmaJob>(DMA_JOB_QUEUE_CAP);
        let ready_u = ev_ready.map(|e| e as usize);
        let done_u = ev_done.map(|e| e as usize);
        let worker_comm = Arc::clone(&stream_comm);
        let rank = stream_comm.rank();
        let worker = std::thread::Builder::new()
            .name(format!("v100-dsv41-overlap-r{rank}"))
            .spawn(move || {
                mistralrs_quant::v100_pin_thread_for_rank(rank, DSV41_OVERLAP_PIN_SLOT);
                if let Err(err) = context.bind_to_thread() {
                    while let Ok(job) = job_rx.recv() {
                        let _ = job
                            .reply
                            .send(Err(candle_core::Error::Msg(format!("{err:?}"))));
                    }
                    return;
                }
                let rev = ready_u.map(|u| u as cu_sys::CUevent);
                let dev = done_u.map(|u| u as cu_sys::CUevent);
                while let Ok(job) = job_rx.recv() {
                    let s = job.slot as usize;
                    let res = unsafe {
                        worker_comm.exchange_4band_dma_raw(
                            job.bytes,
                            job.slot,
                            job.use_int8,
                            rev[s],
                            dev[s],
                        )
                    };
                    let _ = job.reply.send(res);
                }
            })
            .map_err(|e| candle_core::Error::Msg(format!("spawn dsv41 overlap worker: {e}")))?;
        Ok(Some(Arc::new(Self {
            stream_comm,
            device: device.clone(),
            ev_ready,
            ev_done,
            job_tx: Some(job_tx),
            worker: Some(worker),
            max_rows,
            hidden,
            lock: Mutex::new(()),
        })))
    }

    pub fn stream_comm(&self) -> &mistralrs_quant::DualIslandStreamComm {
        &self.stream_comm
    }

    pub fn eligible(&self, rows: usize, hidden: usize) -> bool {
        hidden == self.hidden && rows >= DSV41_OVERLAP_MIN_ROWS && rows <= self.max_rows
    }

    fn band_bytes(&self, rows: usize) -> Option<usize> {
        rows.checked_mul(self.hidden / DSV41_OVERLAP_BANDS)?
            .checked_mul(size_of::<half::f16>())
    }

    pub fn supports_4band_for_rows(&self, rows: usize) -> bool {
        self.eligible(rows, self.hidden)
            && self
                .band_bytes(rows)
                .is_some_and(|bytes| self.stream_comm.supports_4band_bytes(bytes))
            && (0..DSV41_OVERLAP_BANDS).all(|b| self.stream_comm.band4_scatter_ptr(b).is_some())
    }

    fn drain_inflight(
        &self,
        main_stream: cu_sys::CUstream,
        replies: impl IntoIterator<Item = BandReply>,
    ) {
        for (slot, rx) in replies {
            let _ = rx.recv();
            unsafe {
                let _ = cu_sys::cuStreamWaitEvent(main_stream, self.ev_done[slot], 0);
            }
        }
    }

    fn start_4band(
        &self,
        scatter_ptr: u64,
        band_bytes: usize,
        slot: usize,
        use_int8: bool,
        main_stream: cu_sys::CUstream,
        replies: &mut Vec<BandReply>,
    ) -> Result<bool> {
        let s1_ok = match unsafe {
            self.stream_comm.stage1_4band_f16_raw(
                scatter_ptr,
                band_bytes,
                slot as i32,
                use_int8,
                main_stream,
            )
        } {
            Ok(v) => v,
            Err(err) => {
                self.drain_inflight(main_stream, replies.drain(..));
                return Err(err);
            }
        };
        if !s1_ok {
            self.drain_inflight(main_stream, replies.drain(..));
            return Ok(false);
        }
        let st = unsafe { cu_sys::cuEventRecord(self.ev_ready[slot], main_stream) };
        if st != cu_sys::cudaError_enum::CUDA_SUCCESS {
            self.drain_inflight(main_stream, replies.drain(..));
            candle_core::bail!("dsv41 comm_overlap cuEventRecord({slot}) failed: {st:?}");
        }
        let tx = self.job_tx.as_ref().expect("dsv41 overlap worker active");
        let (rtx, rrx) = std::sync::mpsc::sync_channel(1);
        if tx
            .send(Dsv41BandDmaJob {
                bytes: band_bytes,
                slot: slot as i32,
                use_int8,
                reply: rtx,
            })
            .is_err()
        {
            self.drain_inflight(main_stream, replies.drain(..));
            candle_core::bail!("dsv41 comm_overlap worker send({slot}) failed");
        }
        replies.push((slot, rrx));
        Ok(true)
    }

    pub fn all_reduce_f32(&self, _src: &Tensor) -> Result<Option<Tensor>> {
        Ok(None)
    }

    /// Computes each `[rows, hidden/4]` band directly into `scatter_data`, overlaps DMA with W2,
    /// and repacks directly into contiguous `[rows, hidden] F16`.
    pub fn all_reduce_4band_pipelined<F>(
        &self,
        rows: usize,
        device: &Device,
        mut produce_band: F,
    ) -> Result<Option<Tensor>>
    where
        F: FnMut(usize, u64) -> Result<()>,
    {
        if !device.same_device(&self.device) {
            candle_core::bail!("dsv41 comm_overlap device mismatch");
        }
        let Some(band_bytes) = self.band_bytes(rows) else {
            return Ok(None);
        };
        if !self.eligible(rows, self.hidden) || !self.stream_comm.supports_4band_bytes(band_bytes) {
            return Ok(None);
        }
        let mut scatter_ptrs = [0u64; DSV41_OVERLAP_BANDS];
        for (b, ptr) in scatter_ptrs.iter_mut().enumerate() {
            let Some(p) = self.stream_comm.band4_scatter_ptr(b) else {
                return Ok(None);
            };
            *ptr = p;
        }
        // Safety: repack_4band_col_ag_f16_raw overwrites every element of out.
        let out = unsafe { Tensor::empty((rows, self.hidden), DType::F16, device)? };
        let out_ptr = dev_ptr(&out)?;
        if !out_ptr.is_multiple_of(VEC_ALIGN_BYTES) {
            return Ok(None);
        }
        let band_cols = self.hidden / DSV41_OVERLAP_BANDS;
        let _guard = self.lock.lock().expect("dsv41 comm_overlap lock");
        let use_int8 = self.stream_comm.use_int8_for_bytes(band_bytes);
        let main_stream = bind_main_stream(device)?;
        let mut replies = Vec::with_capacity(DSV41_OVERLAP_BANDS);

        for (b, &scatter_ptr) in scatter_ptrs.iter().enumerate() {
            if let Err(err) = produce_band(b, scatter_ptr) {
                self.drain_inflight(main_stream, replies);
                return Err(err);
            }
            if !self.start_4band(
                scatter_ptr,
                band_bytes,
                b,
                use_int8,
                main_stream,
                &mut replies,
            )? {
                return Ok(None);
            }
        }

        let mut all_ok = true;
        let mut iter = replies.into_iter();
        while let Some((b, rx)) = iter.next() {
            let ok = match rx.recv() {
                Ok(Ok(v)) => v,
                Ok(Err(e)) => {
                    self.drain_inflight(main_stream, iter);
                    return Err(e);
                }
                Err(_) => {
                    self.drain_inflight(main_stream, iter);
                    candle_core::bail!("dsv41 comm_overlap worker({b}) dropped");
                }
            };
            unsafe {
                let _ = cu_sys::cuStreamWaitEvent(main_stream, self.ev_done[b], 0);
            }
            if !ok {
                all_ok = false;
                continue;
            }
            let add_ok = match unsafe {
                self.stream_comm
                    .add_4band_f16_raw(band_bytes, b as i32, use_int8, main_stream)
            } {
                Ok(v) => v,
                Err(e) => {
                    self.drain_inflight(main_stream, iter);
                    return Err(e);
                }
            };
            if !add_ok {
                all_ok = false;
            }
        }
        if !all_ok {
            return Ok(None);
        }
        let repacked = unsafe {
            self.stream_comm
                .repack_4band_col_ag_f16_raw(out_ptr, rows, band_cols, main_stream)?
        };
        Ok(repacked.then_some(out))
    }
}

#[cfg(test)]
mod shared_workspace_tests {
    use super::*;

    const HIDDEN: usize = 5120;
    const HC_ROWS: usize = 4096;
    const INDEX_STRIDE: usize = 132_097;
    const PARTIAL_BYTES: usize = 40 * 1024 * 1024;
    const RAW_BYTES: usize = 80 * 1024 * 1024;
    const COUNTER_BYTES: usize = 4096;

    fn storage_id(tensor: &Tensor) -> usize {
        let (storage, _) = tensor.storage_and_layout();
        std::ptr::from_ref::<Storage>(&*storage) as usize
    }

    #[test]
    fn shared_hc_regions_are_disjoint_and_keep_persistent_counters_separate() -> Result<()> {
        let hc_elements = HcWorkspace::shared_scratch_elements(HC_ROWS, HIDDEN)?;
        assert_eq!(hc_elements * size_of::<f32>(), PARTIAL_BYTES + RAW_BYTES);
        for rows in [256, 128, 64] {
            let index_elements = rows * INDEX_STRIDE;
            let backing = Tensor::zeros(hc_elements.max(index_elements), DType::F32, &Device::Cpu)?;
            let workspace = HcWorkspace::with_shared_scratch(HC_ROWS, HIDDEN, &backing)?;
            assert_eq!(storage_id(&workspace.partials), storage_id(&backing));
            assert_eq!(storage_id(&workspace.x_raw), storage_id(&backing));
            assert_ne!(storage_id(&workspace.counters), storage_id(&backing));
            assert_eq!(
                workspace.partials.elem_count() * size_of::<f32>(),
                PARTIAL_BYTES
            );
            assert_eq!(workspace.x_raw.elem_count() * size_of::<f32>(), RAW_BYTES);
            assert_eq!(
                workspace.counters.elem_count() * size_of::<u32>(),
                COUNTER_BYTES
            );
            assert_eq!(workspace.partials.layout().start_offset(), 0);
            assert_eq!(
                workspace.x_raw.layout().start_offset(),
                workspace.partials.elem_count()
            );
            assert!(workspace.partials.is_contiguous());
            assert!(workspace.x_raw.is_contiguous());
        }
        Ok(())
    }

    #[test]
    fn shared_hc_rejects_short_misaligned_and_wrong_dtype_backing() -> Result<()> {
        let rows = 8;
        let hidden = HIDDEN_SLICE;
        let required = HcWorkspace::shared_scratch_elements(rows, hidden)?;
        let backing = Tensor::zeros(required + 1, DType::F32, &Device::Cpu)?;
        assert!(HcWorkspace::with_shared_scratch(
            rows,
            hidden,
            &backing.narrow(0, 0, required - 1)?
        )
        .is_err());
        assert!(
            HcWorkspace::with_shared_scratch(rows, hidden, &backing.narrow(0, 1, required)?)
                .is_err()
        );
        assert!(HcWorkspace::with_shared_scratch(
            rows,
            hidden,
            &Tensor::zeros(required, DType::U32, &Device::Cpu)?
        )
        .is_err());
        Ok(())
    }

    #[test]
    fn overlap_row_bounds_include_ced_decoder_range() {
        assert_eq!(DSV41_OVERLAP_MIN_ROWS, 256);
        assert_eq!(DSV41_OVERLAP_MAX_ROWS, 4096);
        assert_eq!(DSV41_OVERLAP_HIDDEN, 5120);
        assert_eq!(DSV41_OVERLAP_BAND_COLS, 1280);
        assert_eq!(DSV41_OVERLAP_BAND_COLS % 128, 0);
    }

    #[test]
    fn hc_out_from_tensor_accepts_f16_and_f32() -> Result<()> {
        let f16_t = Tensor::zeros((2, 8), DType::F16, &Device::Cpu)?;
        let f32_t = Tensor::zeros((2, 8), DType::F32, &Device::Cpu)?;
        let u32_t = Tensor::zeros((2, 8), DType::U32, &Device::Cpu)?;
        assert_eq!(HcOut::from_tensor(&f16_t)?.dtype(), DType::F16);
        assert_eq!(HcOut::from_tensor(&f32_t)?.dtype(), DType::F32);
        assert!(HcOut::from_tensor(&u32_t).is_err());
        Ok(())
    }
}
