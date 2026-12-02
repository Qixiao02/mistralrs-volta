#![allow(clippy::cast_possible_truncation, dead_code)]

#[cfg(feature = "v100")]
use core::ffi::c_void;
#[cfg(feature = "v100")]
use std::sync::Mutex;

#[cfg(any(feature = "v100", test))]
use candle_core::Device;
#[cfg(feature = "v100")]
use candle_core::{cuda_backend::cudarc::driver::DevicePtr, Storage};
use candle_core::{DType, Result, Tensor, D};
use candle_nn::ops::{sigmoid, softmax_last_dim};

pub const HC_STREAMS: usize = 4;
pub const MAX_HC_STREAMS: usize = 8;
pub const HC_STATE_FLOATS: usize = 24;
pub const HC_POST_OFFSET: usize = 4;
pub const HC_COMB_OFFSET: usize = 8;
pub const HC_SCALE_PARTS: usize = 3;
/// Hidden positions per split-K block of the fused kernels; the hidden size must be a multiple of it.
pub const HC_SPLIT_D: usize = 64;
pub const HC_MAX_HIDDEN: usize = 4096;
pub const HC_SINGLE_MAX_ROWS: usize = 8;
pub const DEFAULT_HC_EPS: f64 = 1e-6;
/// GLM-5.3 `rms_norm_eps`, which the reference also uses for the RMS over the flattened streams.
pub const DEFAULT_RMS_EPS: f64 = 1e-5;
pub const DEFAULT_NORM_EPS: f64 = 1e-20;
pub const DEFAULT_SINKHORN_ITERS: usize = 20;
const HC_POST_MULT: f64 = 2.0;
const HC_VEC: usize = 4;
#[cfg(feature = "v100")]
const HC_ROW_KERNEL_HIDDEN: usize = 4096;
#[cfg(feature = "v100")]
const HC_ROW_KERNEL_MAX_ROWS: usize = 64;
#[cfg(feature = "v100")]
const VEC_ALIGN_BYTES: u64 = 16;
#[cfg(feature = "v100")]
const SHARED_MIN_ROWS: usize = 64;

#[cfg(feature = "v100")]
const IO_F16: i32 = 0;
#[cfg(feature = "v100")]
const IO_BF16: i32 = 1;
#[cfg(feature = "v100")]
const IO_F32: i32 = 2;
#[cfg(feature = "v100")]
const IO_F32_F16: i32 = 3;
#[cfg(feature = "v100")]
const PLAN_AUTO: i32 = 0;
#[cfg(feature = "v100")]
const PLAN_SINGLE: i32 = 1;
#[cfg(feature = "v100")]
const PLAN_TWO: i32 = 2;

pub const GLM5_ROUTE_TOPK: usize = 8;
pub const GLM5_ROUTE_EXPERTS: usize = 288;
pub const GLM5_MAX_EXPERTS: usize = 384;
pub const GLM5_ROUTE_SCALE: f32 = 2.5;
pub const FUSED_MHC_AR_ENV: &str = "GLM5_FUSED_MHC_AR";
pub const FUSED_MHC_AR_ALT_ENV: &str = "MISTRALRS_V100_GLM5_MHC_AR";
pub const MHC_FUSED_ZC_PROXY_ENV: &str = "GLM5_MHC_FUSED_ZC_PROXY";
const PUSH_AR_ENV: &str = "MISTRALRS_V100_PUSH_ALLREDUCE";
const ISLAND_AR_ENV: &str = "MISTRALRS_V100_ISLAND_ALLREDUCE";
const ISLAND_AR_SHORT_ENV: &str = "MISTRALRS_V100_ISLAND_AR";
const ISLAND_IPC_ENV: &str = "MISTRALRS_V100_ISLAND_IPC";
const ISLAND_IPC_ALT_ENV: &str = "MISTRALRS_V100_ISLAND_ALLREDUCE_IPC";
const HIERARCHICAL_TP8_ENV: &str = "GLM5_HIERARCHICAL_TP8";
const ISLAND_AR_COMPRESS_ENV: &str = "MISTRALRS_V100_ISLAND_AR_COMPRESS";
const ROUTE_NORM_EPS: f32 = 1e-20;
const MHC_AR_NONE: i32 = 0;
const MHC_AR_CLIQUE: i32 = 1;
const MHC_AR_ISLAND: i32 = 2;
const MHC_AR_ISLAND_ZC: i32 = 3;
const MHC_AR_ISLAND_ZC_I8: i32 = 4;
const MHC_AR_ZC_I8_MIN_BYTES: usize = 32 * 1024;
const MHC_AR_MAX_CLIQUE: usize = 4;
const MHC_AR_RING_SLOTS: u32 = 4;
const MHC_AR_HIDDEN: usize = 4096;
const MHC_AR_MAX_ROWS: usize = 64;
#[cfg(all(feature = "v100", feature = "nccl"))]
const GATHER_ALIGN_BYTES: usize = 16;
#[cfg(all(feature = "v100", feature = "nccl", unix))]
const SHM_NAME_MAX: usize = 64;
#[cfg(all(feature = "v100", feature = "nccl", unix))]
const MHC_ZC_RING_SLOTS: usize = 4;
#[cfg(all(feature = "v100", feature = "nccl", unix))]
const MHC_ZC_RING_MASK: u32 = (MHC_ZC_RING_SLOTS - 1) as u32;
#[cfg(all(feature = "v100", feature = "nccl", unix))]
const MHC_ZC_NUM_ISLANDS: usize = 2;
#[cfg(all(feature = "v100", feature = "nccl", unix))]
const MHC_ZC_SHM_HEADER_BYTES: usize = 4096;
#[cfg(all(feature = "v100", feature = "nccl", unix))]
const MHC_ZC_TAG_STRIDE_BYTES: usize = 64;
#[cfg(any(test, all(feature = "v100", feature = "nccl", unix)))]
const MHC_ZC_SLOT_BYTES: usize = 128 * 1024;
#[cfg(all(feature = "v100", feature = "nccl", unix))]
const MHC_ZC_SHM_BYTES: usize = MHC_ZC_SHM_HEADER_BYTES
    + MHC_ZC_RING_SLOTS * MHC_ZC_NUM_ISLANDS * MHC_AR_MAX_CLIQUE * MHC_ZC_SLOT_BYTES;
#[cfg(all(feature = "v100", feature = "nccl", unix))]
const MHC_ZC_PROXY_PIN_SLOT: usize = 3;
#[cfg(all(feature = "v100", feature = "nccl", unix))]
const MHC_ZC_PROXY_SPIN_BEFORE_YIELD: u32 = 65_536;
#[cfg(all(feature = "v100", feature = "nccl", unix))]
const MHC_ZC_PROXY_IDLE_SPINS: u32 = 15_000_000;
#[cfg(all(feature = "v100", feature = "nccl", unix))]
const MHC_ZC_PROXY_WARM_ITERS: u32 = 400;
#[cfg(all(feature = "v100", feature = "nccl", unix))]
const MHC_ZC_PROXY_WARM_SLEEP_US: u64 = 50;
#[cfg(all(feature = "v100", feature = "nccl", unix))]
const MHC_ZC_PROXY_IDLE_SLEEP_US: u64 = 1_000;
#[cfg(all(feature = "v100", feature = "nccl"))]
const BRIDGE_KIND_NONE: u8 = 0;
#[cfg(all(feature = "v100", feature = "nccl", unix))]
const BRIDGE_KIND_DEVICEMAP: u8 = 1;
#[cfg(all(feature = "v100", feature = "nccl", unix))]
const BRIDGE_KIND_ZC_PROXY: u8 = 2;
#[cfg(feature = "v100")]
const V100_CC: u32 = 700;

#[cfg(feature = "v100")]
mod ffi {
    use core::ffi::c_void;

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct MhcArDesc {
        pub peers: [*mut c_void; super::MHC_AR_MAX_CLIQUE],
        pub own: *mut c_void,
        pub bridge: *mut c_void,
        pub mode: i32,
        pub clique_size: i32,
        pub island: i32,
        pub lane_id: i32,
    }

    impl MhcArDesc {
        pub(super) const fn none() -> Self {
            Self {
                peers: [core::ptr::null_mut(); super::MHC_AR_MAX_CLIQUE],
                own: core::ptr::null_mut(),
                bridge: core::ptr::null_mut(),
                mode: super::MHC_AR_NONE,
                clique_size: 0,
                island: 0,
                lane_id: 0,
            }
        }
    }

    /// Mirrors `HcArgs` in `cuda/v100/glm5_next_mhc.cu`.
    #[repr(C)]
    pub(super) struct HcArgs {
        pub h_prev: *const c_void,
        pub h_new: *mut c_void,
        pub sub_out: *const c_void,
        pub prev_state: *const f32,
        pub hc_fn: *const f32,
        pub hc_fn_f16: *const c_void,
        pub hc_scale: *const f32,
        pub hc_base: *const f32,
        pub norm_w: *const f32,
        pub state: *mut f32,
        pub x: *mut c_void,
        pub partials: *mut f32,
        pub counters: *mut u64,
        pub rows: i32,
        pub hidden: i32,
        pub sinkhorn_iters: i32,
        pub io: i32,
        pub rms_eps: f32,
        pub hc_eps: f32,
        pub norm_eps: f32,
        pub plan: i32,
        pub ar: MhcArDesc,
    }

    extern "C" {
        pub(super) fn mistralrs_v100_glm5_hc_workspace(
            rows: i32,
            hidden: i32,
            partial_floats: *mut usize,
            counter_words: *mut usize,
        ) -> i32;

        pub(super) fn mistralrs_v100_glm5_hc_boundary(args: *const HcArgs, stream: i64) -> i32;

        pub(super) fn mistralrs_v100_glm5_hc_combine(
            h: *const c_void,
            sub_out: *const c_void,
            state: *const f32,
            h_out: *mut c_void,
            rows: i32,
            hidden: i32,
            io: i32,
            stream: i64,
        ) -> i32;

        pub(super) fn mistralrs_v100_glm5_hc_combine_ar(
            h: *const c_void,
            sub_out: *const c_void,
            state: *const f32,
            h_out: *mut c_void,
            rows: i32,
            hidden: i32,
            io: i32,
            ar: *const MhcArDesc,
            stream: i64,
        ) -> i32;

        pub(super) fn mistralrs_v100_glm5_mhc_ar_bridge_bytes() -> usize;
        #[cfg(all(feature = "nccl", unix))]
        pub(super) fn mistralrs_v100_glm5_mhc_ar_zc_bridge_bytes() -> usize;
        #[cfg(all(feature = "nccl", unix))]
        pub(super) fn mistralrs_v100_glm5_mhc_ar_zc_bridge_ptrs(
            host_bridge: *mut c_void,
            tx_seq: *mut *mut u32,
            tx_bytes: *mut *mut u32,
            rx_seq: *mut *mut u32,
            tx_data: *mut *mut u8,
            rx_data: *mut *mut u8,
            slot_stride: *mut usize,
        );
        pub(super) fn mistralrs_v100_glm5_mhc_ar_handle_bytes() -> i32;
        pub(super) fn mistralrs_v100_glm5_mhc_ar_can_access_peer(
            dev: i32,
            peer: i32,
            can: *mut i32,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_mhc_ar_enable_peer(dev: i32, peer: i32) -> i32;
        pub(super) fn mistralrs_v100_glm5_mhc_ar_alloc(
            own_out: *mut *mut c_void,
            ipc_handle_out: *mut c_void,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_mhc_ar_open(
            ipc_handle: *const c_void,
            peer_out: *mut *mut c_void,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_mhc_ar_close(ptr: *mut c_void, is_own: i32) -> i32;

        pub(super) fn mistralrs_v100_glm5_hc_entry(
            h: *const c_void,
            state: *const f32,
            norm_w: *const f32,
            x_out: *mut c_void,
            rows: i32,
            hidden: i32,
            norm_eps: f32,
            io: i32,
            stream: i64,
        ) -> i32;

        pub(super) fn mistralrs_v100_glm5_hc_mean_norm(
            h: *const c_void,
            norm_w: *const f32,
            out: *mut c_void,
            rows: i32,
            n: i32,
            hidden: i32,
            norm_eps: f32,
            io: i32,
            stream: i64,
        ) -> i32;

        pub(super) fn mistralrs_v100_glm5_route_top8(
            logits: *const c_void,
            bias: *const f32,
            top_weights: *mut f32,
            top_indices: *mut u32,
            rows: i32,
            n_experts: i32,
            route_scale: f32,
            io: i32,
            stream: i64,
        ) -> i32;
    }
}

#[cfg(feature = "v100")]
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
        DType::BF16 => ptr!(half::bf16),
        DType::F32 => ptr!(f32),
        DType::U32 => ptr!(u32),
        DType::I32 => ptr!(i32),
        DType::I64 => ptr!(i64),
        DType::U8 => ptr!(u8),
        other => candle_core::bail!("unsupported dtype {other:?} for a raw device pointer"),
    })
}

#[cfg(feature = "v100")]
fn stream(device: &Device) -> Result<i64> {
    let s = device.as_cuda_device()?.cuda_stream();
    s.context()
        .bind_to_thread()
        .map_err(candle_core::Error::wrap)?;
    Ok(s.cu_stream() as i64)
}

#[cfg(feature = "v100")]
fn check(status: i32, what: &str) -> Result<()> {
    if status != 0 {
        candle_core::bail!("v100 GLM-5.3 {what} failed with CUDA status {status}");
    }
    Ok(())
}

#[cfg(feature = "v100")]
fn use_cuda_fast_path(device: &Device) -> bool {
    device.is_cuda() && crate::v100::enabled()
}

#[cfg(feature = "v100")]
fn expect(t: &Tensor, what: &str, dtype: DType, dims: &[usize], device: &Device) -> Result<u64> {
    if t.dtype() != dtype || t.dims() != dims {
        candle_core::bail!(
            "GLM-5.3 mHC {what}: expected {dtype:?} {dims:?}, got {:?} {:?}",
            t.dtype(),
            t.dims()
        );
    }
    expect_raw(t, what, device)
}

#[cfg(feature = "v100")]
fn expect_len(t: &Tensor, what: &str, len: usize, device: &Device) -> Result<u64> {
    if t.dtype() != DType::F32 || t.elem_count() != len {
        candle_core::bail!(
            "GLM-5.3 mHC {what}: expected {len} f32 values, got {:?} {:?}",
            t.dtype(),
            t.dims()
        );
    }
    expect_raw(t, what, device)
}

#[cfg(feature = "v100")]
fn expect_raw(t: &Tensor, what: &str, device: &Device) -> Result<u64> {
    if !t.is_contiguous() || !t.device().same_device(device) {
        candle_core::bail!("GLM-5.3 mHC {what} must be contiguous on the stream device");
    }
    let ptr = dev_ptr(t)?;
    if ptr % VEC_ALIGN_BYTES != 0 {
        candle_core::bail!("GLM-5.3 mHC {what} is not {VEC_ALIGN_BYTES}-byte aligned");
    }
    Ok(ptr)
}

/// Stream and activation dtypes one fused launch reads and writes.
#[cfg(feature = "v100")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HcIo {
    F16,
    Bf16,
    F32,
    F32F16,
}

#[cfg(feature = "v100")]
impl HcIo {
    fn new(streams: DType, act: DType) -> Option<Self> {
        match (streams, act) {
            (DType::F16, DType::F16) => Some(Self::F16),
            (DType::BF16, DType::BF16) => Some(Self::Bf16),
            (DType::F32, DType::F32) => Some(Self::F32),
            (DType::F32, DType::F16) => Some(Self::F32F16),
            _ => None,
        }
    }

    /// `(streams, act)` when a kernel exists for it, otherwise activations in the stream dtype.
    fn resolve(streams: DType, act: DType) -> Result<Self> {
        Self::new(streams, act)
            .or_else(|| Self::new(streams, streams))
            .ok_or_else(|| {
                candle_core::Error::Msg(format!(
                    "GLM-5.3 mHC has no kernel for {streams:?} streams"
                ))
            })
    }

    fn act(self) -> DType {
        match self {
            Self::F16 | Self::F32F16 => DType::F16,
            Self::Bf16 => DType::BF16,
            Self::F32 => DType::F32,
        }
    }

    fn code(self) -> i32 {
        match self {
            Self::F16 => IO_F16,
            Self::Bf16 => IO_BF16,
            Self::F32 => IO_F32,
            Self::F32F16 => IO_F32_F16,
        }
    }
}

/// How a fused boundary is scheduled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HcPlan {
    /// One launch up to 4 rows, two kernels above.
    #[default]
    Auto,
    /// One launch: the blocks of a row tile arrive at a counter, then each reduces the partials itself and writes `x`
    /// for its own 64 columns; the last arrival also writes the state. The 64 blocks of a tile must be resident together.
    SingleLaunch,
    /// The split-K kernel walks the tiles with its `fn` slice in registers; a second kernel reduces and writes `x`.
    TwoKernel,
}

#[cfg(feature = "v100")]
impl HcPlan {
    fn code(self) -> i32 {
        match self {
            Self::Auto => PLAN_AUTO,
            Self::SingleLaunch => PLAN_SINGLE,
            Self::TwoKernel => PLAN_TWO,
        }
    }
}

#[derive(Debug, Clone)]
pub struct HcParams {
    pub fn_w: Tensor,
    pub scale: Tensor,
    pub base: Tensor,
    /// Added to `pre` and inside every Sinkhorn normalization.
    pub hc_eps: f64,
    /// Epsilon of the RMS over the flattened streams that scales the mix logits.
    pub rms_eps: f64,
    pub sinkhorn_iters: usize,
}

impl HcParams {
    pub fn new(
        fn_w: Tensor,
        scale: Tensor,
        base: Tensor,
        hc_eps: f64,
        sinkhorn_iters: usize,
    ) -> Result<Self> {
        let fn_w = if fn_w.device().is_cuda() && fn_w.dtype() == DType::F16 {
            fn_w.contiguous()?
        } else {
            fn_w.to_dtype(DType::F32)?.contiguous()?
        };
        Ok(Self {
            fn_w,
            scale: scale.to_dtype(DType::F32)?.contiguous()?,
            base: base.to_dtype(DType::F32)?.contiguous()?,
            hc_eps,
            rms_eps: DEFAULT_RMS_EPS,
            sinkhorn_iters,
        })
    }

    pub fn with_defaults(fn_w: Tensor, scale: Tensor, base: Tensor) -> Result<Self> {
        Self::new(fn_w, scale, base, DEFAULT_HC_EPS, DEFAULT_SINKHORN_ITERS)
    }

    pub fn with_rms_eps(mut self, rms_eps: f64) -> Self {
        self.rms_eps = rms_eps;
        self
    }

    pub fn fn_(&self) -> &Tensor {
        &self.fn_w
    }
}

pub struct HcStateCtx<'a> {
    pub h: &'a Tensor,
    pub hc_fn: &'a Tensor,
    pub hc_scale: &'a Tensor,
    pub hc_base: &'a Tensor,
    pub hc_eps: f64,
    pub rms_eps: f64,
    pub sinkhorn_iters: usize,
}

pub struct HcSelfBoundaryCtx<'a> {
    pub h: &'a Tensor,
    pub sub_out: &'a Tensor,
    pub prev_state: &'a Tensor,
    pub next_params: &'a HcParams,
    pub next_norm_w: &'a Tensor,
    pub norm_eps: f64,
}

/// Split-K partials and per-tile arrival counters of the fused kernels. Kernels on one stream may share one; a launch
/// adds exactly `splits` to every counter it uses, so they never need a reset.
#[cfg(feature = "v100")]
#[derive(Clone)]
pub struct HcWorkspace {
    partials: Tensor,
    counters: Tensor,
    max_rows: usize,
    hidden: usize,
}

#[cfg(feature = "v100")]
impl HcWorkspace {
    pub fn new(max_rows: usize, hidden: usize, device: &Device) -> Result<Self> {
        if max_rows == 0 || !hc_hidden_supported(hidden) {
            candle_core::bail!(
                "GLM-5.3 mHC workspace needs rows > 0 and a hidden size that is a multiple of {HC_SPLIT_D} up to {HC_MAX_HIDDEN}"
            );
        }
        let (mut partials, mut counters) = (0usize, 0usize);
        check(
            unsafe {
                ffi::mistralrs_v100_glm5_hc_workspace(
                    max_rows as i32,
                    hidden as i32,
                    &mut partials,
                    &mut counters,
                )
            },
            "hc_workspace",
        )?;
        Ok(Self {
            partials: unsafe { Tensor::empty(partials, DType::F32, device)? },
            counters: Tensor::zeros(counters, DType::I64, device)?,
            max_rows,
            hidden,
        })
    }

    pub fn max_rows(&self) -> usize {
        self.max_rows
    }

    pub fn hidden(&self) -> usize {
        self.hidden
    }
}

#[cfg(feature = "v100")]
static SHARED_WORKSPACES: Mutex<Vec<HcWorkspace>> = Mutex::new(Vec::new());

#[cfg(feature = "v100")]
pub(crate) fn purge_shared_workspaces(device: &Device) {
    if let Ok(mut cache) = SHARED_WORKSPACES.lock() {
        cache.retain(|w| !w.partials.device().same_device(device));
    }
}

/// The per-device workspace the allocating entry points use, grown on demand (never during a graph capture once warm).
#[cfg(feature = "v100")]
fn shared_workspace(device: &Device, rows: usize, hidden: usize) -> Result<HcWorkspace> {
    let mut cache = SHARED_WORKSPACES
        .lock()
        .map_err(|_| candle_core::Error::Msg("GLM-5.3 mHC workspace cache poisoned".into()))?;
    let slot = cache
        .iter()
        .position(|w| w.hidden == hidden && w.partials.device().same_device(device));
    if let Some(i) = slot {
        if cache[i].max_rows >= rows {
            return Ok(cache[i].clone());
        }
    }
    let grown = slot.map_or(0, |i| 2 * cache[i].max_rows);
    let ws = HcWorkspace::new(rows.max(grown).max(SHARED_MIN_ROWS), hidden, device)?;
    match slot {
        Some(i) => cache[i] = ws.clone(),
        None => cache.push(ws.clone()),
    }
    Ok(ws)
}

pub fn hc_hidden_supported(hidden: usize) -> bool {
    hidden >= HC_SPLIT_D && hidden.is_multiple_of(HC_SPLIT_D) && hidden <= HC_MAX_HIDDEN
}

/// Whether the fused CUDA kernels take these `[rows, 4, hidden]` or `[b, s, 4, hidden]` streams.
pub fn hc_fused_supported(h: &Tensor) -> bool {
    #[cfg(feature = "v100")]
    {
        let dims = h.dims();
        let shape_ok = matches!(dims.len(), 3 | 4)
            && dims[dims.len() - 2] == HC_STREAMS
            && hc_hidden_supported(dims[dims.len() - 1]);
        shape_ok && use_cuda_fast_path(h.device())
    }
    #[cfg(not(feature = "v100"))]
    {
        let _ = h;
        false
    }
}

/// The residual update half of a boundary: `h_new = comb^T h + post * sub_out`, from the previous state.
#[cfg(feature = "v100")]
pub struct HcUpdate<'a> {
    /// `[rows, hidden]` branch output in the activation dtype.
    pub sub_out: &'a Tensor,
    /// f32 `[rows, 24]` packed state of the boundary that fed the branch.
    pub prev_state: &'a Tensor,
    /// `[rows, 4, hidden]` in the stream dtype; may be `h` itself.
    pub h_new: &'a Tensor,
}

/// The entry half of a boundary: `x = RMSNorm(sum_s pre_s h_s) * norm_w`.
#[cfg(feature = "v100")]
pub struct HcEntry<'a> {
    /// `[rows, hidden]` in the activation dtype.
    pub x: &'a Tensor,
    /// f32 with `hidden` elements.
    pub norm_w: &'a Tensor,
    pub norm_eps: f64,
}

#[cfg(feature = "v100")]
pub struct HcBoundaryArgs<'a> {
    /// `[rows, 4, hidden]` streams before the update.
    pub h: &'a Tensor,
    pub update: Option<HcUpdate<'a>>,
    pub params: &'a HcParams,
    /// f32 `[rows, 24]`: pre | post | comb of the new streams; may be the update's `prev_state`.
    pub state: &'a Tensor,
    pub entry: Option<HcEntry<'a>>,
    pub plan: HcPlan,
}

/// One mHC boundary into caller-owned tensors: optional residual update, then the state of the (new) streams and the
/// next block's normalized input. One launch for up to 8 rows, or one CTA per row at hidden 4096. No allocation, so it
/// can be captured in a graph.
#[cfg(feature = "v100")]
pub fn hc_boundary_into(args: &HcBoundaryArgs<'_>, ws: &HcWorkspace) -> Result<()> {
    let (rows, n, hidden) = args.h.dims3()?;
    if n != HC_STREAMS || hidden != ws.hidden || rows == 0 || rows > ws.max_rows {
        candle_core::bail!(
            "GLM-5.3 mHC boundary got streams {:?}, the workspace is for up to {} rows of hidden {}",
            args.h.dims(),
            ws.max_rows,
            ws.hidden
        );
    }
    hc_boundary_raw(args, Some(ws), ffi::MhcArDesc::none())
}

#[cfg(feature = "v100")]
fn hc_auto_boundary(args: &HcBoundaryArgs<'_>) -> Result<()> {
    hc_auto_boundary_ar(args, ffi::MhcArDesc::none())
}

#[cfg(feature = "v100")]
fn hc_auto_boundary_ar(args: &HcBoundaryArgs<'_>, ar: ffi::MhcArDesc) -> Result<()> {
    hc_auto_boundary_with_x_ptr(args, None, ar)
}

#[cfg(feature = "v100")]
fn hc_auto_boundary_with_x_ptr(
    args: &HcBoundaryArgs<'_>,
    x_ptr_override: Option<(u64, DType, &Tensor, f64)>,
    ar: ffi::MhcArDesc,
) -> Result<()> {
    let (rows, _, hidden) = args.h.dims3()?;
    let ws = shared_workspace(args.h.device(), rows, hidden)?;
    hc_boundary_raw_ptr(args, x_ptr_override, Some(&ws), ar)
}

#[cfg(feature = "v100")]
fn hc_boundary_raw(
    args: &HcBoundaryArgs<'_>,
    ws: Option<&HcWorkspace>,
    ar: ffi::MhcArDesc,
) -> Result<()> {
    hc_boundary_raw_ptr(args, None, ws, ar)
}

#[cfg(feature = "v100")]
fn hc_boundary_raw_ptr(
    args: &HcBoundaryArgs<'_>,
    x_ptr_override: Option<(u64, DType, &Tensor, f64)>,
    ws: Option<&HcWorkspace>,
    ar: ffi::MhcArDesc,
) -> Result<()> {
    let (rows, n, hidden) = args.h.dims3()?;
    if n != HC_STREAMS || rows == 0 || !hc_hidden_supported(hidden) {
        candle_core::bail!(
            "GLM-5.3 mHC boundary got invalid streams {:?}",
            args.h.dims()
        );
    }
    let p = args.params;
    if p.sinkhorn_iters == 0 {
        candle_core::bail!("GLM-5.3 mHC needs at least one Sinkhorn iteration");
    }
    let device = args.h.device();
    let streams = args.h.dtype();
    let act = x_ptr_override
        .map(|(_, dt, _, _)| dt)
        .or_else(|| args.entry.as_ref().map(|e| e.x.dtype()))
        .or_else(|| args.update.as_ref().map(|u| u.sub_out.dtype()))
        .unwrap_or(streams);
    let io = HcIo::new(streams, act).ok_or_else(|| {
        candle_core::Error::Msg(format!(
            "GLM-5.3 mHC has no kernel for {streams:?} streams with {act:?} activations"
        ))
    })?;
    let stream_dims = [rows, n, hidden];
    let row_dims = [rows, hidden];
    let state_dims = [rows, HC_STATE_FLOATS];
    let h_prev = expect(args.h, "h", streams, &stream_dims, device)?;
    let (h_new, sub_out, prev_state) = match &args.update {
        Some(u) => (
            expect(u.h_new, "h_new", streams, &stream_dims, device)?,
            expect(u.sub_out, "sub_out", act, &row_dims, device)?,
            expect(u.prev_state, "prev_state", DType::F32, &state_dims, device)?,
        ),
        None => (0, 0, 0),
    };
    let (x, norm_w, norm_eps) = match x_ptr_override {
        Some((ptr, _, nw, eps)) => (ptr, expect_len(nw, "norm_w", hidden, device)?, eps),
        None => match &args.entry {
            Some(e) => (
                expect(e.x, "x", act, &row_dims, device)?,
                expect_len(e.norm_w, "norm_w", hidden, device)?,
                e.norm_eps,
            ),
            None => (0, 0, 0.0),
        },
    };
    let (partials, counters) = match ws {
        Some(ws) => (
            dev_ptr(&ws.partials)? as *mut f32,
            dev_ptr(&ws.counters)? as *mut u64,
        ),
        None => (core::ptr::null_mut(), core::ptr::null_mut()),
    };
    let (hc_fn, hc_fn_f16) = if p.fn_w.dtype() == DType::F16 {
        (
            core::ptr::null(),
            expect(
                &p.fn_w,
                "hc_fn",
                DType::F16,
                &[HC_STATE_FLOATS, n * hidden],
                device,
            )? as *const c_void,
        )
    } else {
        (
            expect(
                &p.fn_w,
                "hc_fn",
                DType::F32,
                &[HC_STATE_FLOATS, n * hidden],
                device,
            )? as *const f32,
            core::ptr::null(),
        )
    };
    let ffi_args = ffi::HcArgs {
        h_prev: h_prev as *const c_void,
        h_new: h_new as *mut c_void,
        sub_out: sub_out as *const c_void,
        prev_state: prev_state as *const f32,
        hc_fn,
        hc_fn_f16,
        hc_scale: expect(&p.scale, "hc_scale", DType::F32, &[HC_SCALE_PARTS], device)?
            as *const f32,
        hc_base: expect(&p.base, "hc_base", DType::F32, &[HC_STATE_FLOATS], device)? as *const f32,
        norm_w: norm_w as *const f32,
        state: expect(args.state, "state", DType::F32, &state_dims, device)? as *mut f32,
        x: x as *mut c_void,
        partials,
        counters,
        rows: rows as i32,
        hidden: hidden as i32,
        sinkhorn_iters: p.sinkhorn_iters as i32,
        io: io.code(),
        rms_eps: p.rms_eps as f32,
        hc_eps: p.hc_eps as f32,
        norm_eps: norm_eps as f32,
        plan: args.plan.code(),
        ar,
    };
    let s = stream(device)?;
    check(
        unsafe { ffi::mistralrs_v100_glm5_hc_boundary(&ffi_args, s) },
        "hc_boundary",
    )
}

/// Branch output and previous state for a boundary that first folds the branch into the streams.
pub struct HcStep<'a> {
    pub sub_out: &'a Tensor,
    pub prev_state: &'a Tensor,
}

pub struct HcFusedCtx<'a> {
    /// `[rows, 4, hidden]` or `[b, s, 4, hidden]`.
    pub h: &'a Tensor,
    pub step: Option<HcStep<'a>>,
    pub params: &'a HcParams,
    pub norm_w: &'a Tensor,
    pub norm_eps: f64,
    pub x_dtype: DType,
}

pub struct HcFused {
    /// The updated streams, shaped like `h`; `None` without a step.
    pub h_new: Option<Tensor>,
    /// f32 `[rows, 24]`.
    pub state: Tensor,
    /// `h`'s leading dims plus `hidden`, in `x_dtype`.
    pub x: Tensor,
}

fn with_tail(prefix: &[usize], tail: &[usize]) -> Vec<usize> {
    let mut dims = prefix.to_vec();
    dims.extend_from_slice(tail);
    dims
}

/// Allocating form of a boundary (combine, state, entry). On V100 one launch for all row counts at hidden 4096.
pub fn hc_fused(ctx: &HcFusedCtx<'_>) -> Result<HcFused> {
    let (h_3d, prefix, _, n, hidden) = flatten_streams(ctx.h)?;

    #[cfg(feature = "v100")]
    if hc_fused_supported(&h_3d) {
        let rows = h_3d.dim(0)?;
        let device = h_3d.device();
        let io = HcIo::resolve(h_3d.dtype(), ctx.x_dtype)?;
        let state = unsafe { Tensor::empty((rows, HC_STATE_FLOATS), DType::F32, device)? };
        let x = unsafe { Tensor::empty((rows, hidden), io.act(), device)? };
        let norm_w = ctx.norm_w.to_dtype(DType::F32)?.contiguous()?;
        let step = match &ctx.step {
            Some(step) => Some((
                step.sub_out
                    .to_dtype(io.act())?
                    .reshape((rows, hidden))?
                    .contiguous()?,
                step.prev_state.to_dtype(DType::F32)?.contiguous()?,
                unsafe { Tensor::empty((rows, n, hidden), h_3d.dtype(), device)? },
            )),
            None => None,
        };
        hc_auto_boundary(&HcBoundaryArgs {
            h: &h_3d,
            update: step.as_ref().map(|(sub_out, prev_state, h_new)| HcUpdate {
                sub_out,
                prev_state,
                h_new,
            }),
            params: ctx.params,
            state: &state,
            entry: Some(HcEntry {
                x: &x,
                norm_w: &norm_w,
                norm_eps: ctx.norm_eps,
            }),
            plan: HcPlan::Auto,
        })?;
        let h_new = step
            .map(|(_, _, h_new)| h_new.reshape(with_tail(&prefix, &[n, hidden])))
            .transpose()?;
        return Ok(HcFused {
            h_new,
            state,
            x: x.to_dtype(ctx.x_dtype)?
                .reshape(with_tail(&prefix, &[hidden]))?,
        });
    }

    let h_new = match &ctx.step {
        Some(step) => Some(hc_combine_only(&h_3d, step.sub_out, step.prev_state, n)?),
        None => None,
    };
    let cur = h_new.as_ref().unwrap_or(&h_3d);
    let state = hc_state_with_params(cur, ctx.params)?;
    let x = hc_entry(cur, &state, ctx.norm_w, ctx.norm_eps)?.to_dtype(ctx.x_dtype)?;
    Ok(HcFused {
        h_new: h_new
            .map(|h| h.reshape(with_tail(&prefix, &[n, hidden])))
            .transpose()?,
        state,
        x: x.reshape(with_tail(&prefix, &[hidden]))?,
    })
}

pub struct HcFusedInPlace<'a> {
    pub h: Tensor,
    pub sub_out: &'a Tensor,
    pub prev_state: Tensor,
    pub params: &'a HcParams,
    pub norm_w: &'a Tensor,
    pub norm_eps: f64,
    pub x_dtype: DType,
}

pub fn mhc_ar_env_flag_enabled(val: Option<&str>) -> bool {
    !matches!(
        val.map(str::trim),
        Some(v) if v.eq_ignore_ascii_case("0")
            || v.eq_ignore_ascii_case("off")
            || v.eq_ignore_ascii_case("false")
            || v.eq_ignore_ascii_case("no")
    )
}

pub fn mhc_fused_ar_enabled_pair(primary: Option<&str>, alt: Option<&str>) -> bool {
    mhc_ar_env_flag_enabled(primary) && mhc_ar_env_flag_enabled(alt)
}

pub fn mhc_ar_force_enabled(val: Option<&str>) -> bool {
    matches!(
        val.map(str::trim),
        Some(v) if v.eq_ignore_ascii_case("force")
    )
}

pub fn mhc_ar_opt_in_enabled(val: Option<&str>) -> bool {
    matches!(
        val.map(str::trim),
        Some(v) if v.eq_ignore_ascii_case("1")
            || v.eq_ignore_ascii_case("on")
            || v.eq_ignore_ascii_case("true")
            || v.eq_ignore_ascii_case("force")
    )
}

pub fn mhc_ar_island_ipc_enabled(
    island_enable: Option<&str>,
    ipc_primary: Option<&str>,
    ipc_alt: Option<&str>,
) -> bool {
    if !mhc_ar_env_flag_enabled(island_enable) {
        return false;
    }
    match ipc_primary.or(ipc_alt) {
        Some(v) => mhc_ar_opt_in_enabled(Some(v)),
        None => mhc_ar_opt_in_enabled(island_enable),
    }
}

pub fn mhc_ar_island_ipc_forced(
    island_enable: Option<&str>,
    ipc_primary: Option<&str>,
    ipc_alt: Option<&str>,
) -> bool {
    if !mhc_ar_env_flag_enabled(island_enable) {
        return false;
    }
    match ipc_primary.or(ipc_alt) {
        Some(v) => mhc_ar_force_enabled(Some(v)),
        None => mhc_ar_force_enabled(island_enable),
    }
}

pub fn mhc_ar_iommu_allows_shm_parts(
    has_iommu_units: bool,
    cmdline: &str,
    all_groups_identity: bool,
) -> bool {
    !has_iommu_units
        || cmdline.split_whitespace().any(|tok| {
            tok.eq_ignore_ascii_case("iommu=pt")
                || tok.eq_ignore_ascii_case("iommu=off")
                || tok.eq_ignore_ascii_case("intel_iommu=off")
                || tok.eq_ignore_ascii_case("amd_iommu=off")
                || tok.eq_ignore_ascii_case("iommu.passthrough=1")
        })
        || all_groups_identity
}

#[cfg_attr(not(all(feature = "v100", feature = "nccl", unix)), allow(dead_code))]
pub(crate) fn host_iommu_allows_shm_devicemap() -> bool {
    static ALLOWS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ALLOWS.get_or_init(|| {
        let has_units = std::fs::read_dir("/sys/class/iommu")
            .ok()
            .is_some_and(|mut d| d.next().is_some());
        if !has_units {
            return true;
        }
        let cmdline = std::fs::read_to_string("/proc/cmdline").unwrap_or_default();
        let all_identity = std::fs::read_dir("/sys/kernel/iommu_groups")
            .ok()
            .is_some_and(|entries| {
                let mut saw = false;
                for entry in entries.flatten() {
                    let Ok(kind) = std::fs::read_to_string(entry.path().join("type")) else {
                        return false;
                    };
                    if kind.trim() != "identity" {
                        return false;
                    }
                    saw = true;
                }
                saw
            });
        mhc_ar_iommu_allows_shm_parts(has_units, &cmdline, all_identity)
    })
}

pub fn mhc_zc_mode_for_bytes(mode: i32, bytes: usize) -> i32 {
    if mode == MHC_AR_ISLAND_ZC_I8 && bytes < MHC_AR_ZC_I8_MIN_BYTES {
        MHC_AR_ISLAND_ZC
    } else {
        mode
    }
}

pub fn mhc_ar_shape_supported(rows: usize, hidden: usize, sub_dtype: DType) -> bool {
    hidden == MHC_AR_HIDDEN && (1..=MHC_AR_MAX_ROWS).contains(&rows) && sub_dtype == DType::F16
}

pub fn mhc_zc_proxy_enabled(val: Option<&str>) -> bool {
    match val {
        None => false,
        Some(_) => mhc_ar_env_flag_enabled(val),
    }
}

pub const fn mhc_next_nonzero_seq(cur: u32) -> u32 {
    let next = cur.wrapping_add(1);
    if next == 0 {
        MHC_AR_RING_SLOTS
    } else {
        next
    }
}

#[cfg(feature = "v100")]
mod fused_ar {
    use super::*;
    use std::sync::Arc;

    #[cfg(feature = "nccl")]
    use candle_core::cuda_backend::cudarc::driver::{sys, CudaContext};
    #[cfg(feature = "nccl")]
    use std::{
        collections::HashMap,
        sync::{
            atomic::{AtomicU64, Ordering},
            OnceLock, Weak,
        },
    };

    #[cfg(all(feature = "nccl", unix))]
    const REGISTER_FLAGS: u32 =
        sys::CU_MEMHOSTREGISTER_PORTABLE | sys::CU_MEMHOSTREGISTER_DEVICEMAP;
    #[cfg(all(feature = "nccl", unix))]
    const PAGE_BYTES: usize = 4096;

    #[cfg(feature = "nccl")]
    struct InProcBridge {
        id: u64,
        ptr: *mut c_void,
        context: Arc<CudaContext>,
    }

    #[cfg(feature = "nccl")]
    unsafe impl Send for InProcBridge {}
    #[cfg(feature = "nccl")]
    unsafe impl Sync for InProcBridge {}

    #[cfg(feature = "nccl")]
    fn live_bridges() -> &'static Mutex<HashMap<u64, Weak<InProcBridge>>> {
        static LIVE: OnceLock<Mutex<HashMap<u64, Weak<InProcBridge>>>> = OnceLock::new();
        LIVE.get_or_init(Default::default)
    }

    #[cfg(feature = "nccl")]
    fn next_bridge_id() -> u64 {
        static SEQ: AtomicU64 = AtomicU64::new(1);
        SEQ.fetch_add(1, Ordering::Relaxed)
    }

    #[cfg(feature = "nccl")]
    impl InProcBridge {
        fn alloc(len: usize, context: &Arc<CudaContext>) -> std::result::Result<Arc<Self>, i32> {
            context.bind_to_thread().map_err(|e| e.0 as i32)?;
            let mut ptr: *mut c_void = core::ptr::null_mut();
            let flags = sys::CU_MEMHOSTALLOC_PORTABLE | sys::CU_MEMHOSTALLOC_DEVICEMAP;
            let status = unsafe { sys::cuMemHostAlloc(&mut ptr, len, flags) };
            if status != sys::CUresult::CUDA_SUCCESS || ptr.is_null() {
                return Err(status as i32);
            }
            unsafe {
                std::ptr::write_bytes(ptr.cast::<u8>(), 0, len);
            }
            let id = next_bridge_id();
            let bridge = Arc::new(Self {
                id,
                ptr,
                context: Arc::clone(context),
            });
            live_bridges()
                .lock()
                .expect("mhc bridge registry poisoned")
                .insert(id, Arc::downgrade(&bridge));
            Ok(bridge)
        }

        fn find(id: u64) -> Option<Arc<Self>> {
            live_bridges().lock().ok()?.get(&id)?.upgrade()
        }

        fn device_ptr_for(&self, context: &CudaContext) -> std::result::Result<u64, i32> {
            context.bind_to_thread().map_err(|e| e.0 as i32)?;
            let mut dev_ptr: sys::CUdeviceptr = 0;
            let status = unsafe { sys::cuMemHostGetDevicePointer_v2(&mut dev_ptr, self.ptr, 0) };
            if status != sys::CUresult::CUDA_SUCCESS {
                return Err(status as i32);
            }
            Ok(dev_ptr as u64)
        }
    }

    #[cfg(feature = "nccl")]
    impl Drop for InProcBridge {
        fn drop(&mut self) {
            if let Ok(mut live) = live_bridges().lock() {
                live.remove(&self.id);
            }
            let _ = self.context.bind_to_thread();
            unsafe {
                let _ = sys::cuMemFreeHost(self.ptr);
            }
        }
    }

    #[cfg(all(feature = "nccl", unix))]
    struct ShmBridge {
        ptr: *mut c_void,
        len: usize,
        dev_ptr: u64,
        context: Arc<CudaContext>,
    }

    #[cfg(all(feature = "nccl", unix))]
    unsafe impl Send for ShmBridge {}
    #[cfg(all(feature = "nccl", unix))]
    unsafe impl Sync for ShmBridge {}

    #[cfg(all(feature = "nccl", unix))]
    impl ShmBridge {
        fn register(
            ptr: *mut c_void,
            len: usize,
            zero_fill: bool,
            context: &Arc<CudaContext>,
        ) -> std::result::Result<Self, i32> {
            #[cfg(target_os = "linux")]
            unsafe {
                let _ = libc::madvise(ptr, len, libc::MADV_NOHUGEPAGE);
            }
            if zero_fill {
                unsafe {
                    std::ptr::write_bytes(ptr.cast::<u8>(), 0, len);
                }
            } else {
                for off in (0..len).step_by(PAGE_BYTES) {
                    unsafe {
                        let byte = std::sync::atomic::AtomicU8::from_ptr(ptr.cast::<u8>().add(off));
                        byte.fetch_or(0, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            }
            if context.bind_to_thread().is_err() {
                unsafe {
                    let _ = libc::munmap(ptr, len);
                }
                return Err(-1);
            }
            let reg = unsafe { sys::cuMemHostRegister_v2(ptr, len, REGISTER_FLAGS) };
            if reg != sys::CUresult::CUDA_SUCCESS {
                unsafe {
                    let _ = libc::munmap(ptr, len);
                }
                return Err(reg as i32);
            }
            let mut dev_ptr: sys::CUdeviceptr = 0;
            let status = unsafe { sys::cuMemHostGetDevicePointer_v2(&mut dev_ptr, ptr, 0) };
            if status != sys::CUresult::CUDA_SUCCESS {
                unsafe {
                    let _ = sys::cuMemHostUnregister(ptr);
                    let _ = libc::munmap(ptr, len);
                }
                return Err(status as i32);
            }
            Ok(Self {
                ptr,
                len,
                dev_ptr: dev_ptr as u64,
                context: Arc::clone(context),
            })
        }
    }

    #[cfg(all(feature = "nccl", unix))]
    impl Drop for ShmBridge {
        fn drop(&mut self) {
            let _ = self.context.bind_to_thread();
            unsafe {
                let _ = sys::cuMemHostUnregister(self.ptr);
                let _ = libc::munmap(self.ptr, self.len);
            }
        }
    }

    #[cfg(all(feature = "nccl", unix))]
    struct ShmUnlinkGuard(std::ffi::CString);

    #[cfg(all(feature = "nccl", unix))]
    impl Drop for ShmUnlinkGuard {
        fn drop(&mut self) {
            unsafe {
                let _ = libc::unlink(self.0.as_ptr());
            }
        }
    }

    #[cfg(all(feature = "nccl", unix))]
    struct ZcProxyShm {
        ptr: *mut u8,
        len: usize,
    }

    #[cfg(all(feature = "nccl", unix))]
    unsafe impl Send for ZcProxyShm {}
    #[cfg(all(feature = "nccl", unix))]
    unsafe impl Sync for ZcProxyShm {}

    #[cfg(all(feature = "nccl", unix))]
    impl ZcProxyShm {
        fn create_rank0(
            pid: u32,
            id: u64,
        ) -> std::result::Result<(Self, ShmUnlinkGuard, std::ffi::CString), i32> {
            let name = format!("/mistralrs_mhc_zc_{pid}_{id}");
            if name.len() >= SHM_NAME_MAX {
                return Err(-1);
            }
            let c_name = std::ffi::CString::new(name.as_str()).map_err(|_| -1)?;
            let c_path = std::ffi::CString::new(format!("/dev/shm{name}")).map_err(|_| -1)?;
            let fd = unsafe {
                libc::open(
                    c_path.as_ptr(),
                    libc::O_CREAT | libc::O_EXCL | libc::O_RDWR,
                    0o600,
                )
            };
            if fd < 0 {
                return Err(-1);
            }
            let guard = ShmUnlinkGuard(c_path);
            let trunc = unsafe { libc::ftruncate(fd, MHC_ZC_SHM_BYTES as libc::off_t) };
            let ptr = if trunc == 0 {
                unsafe {
                    libc::mmap(
                        core::ptr::null_mut(),
                        MHC_ZC_SHM_BYTES,
                        libc::PROT_READ | libc::PROT_WRITE,
                        libc::MAP_SHARED,
                        fd,
                        0,
                    )
                }
            } else {
                libc::MAP_FAILED
            };
            unsafe {
                let _ = libc::close(fd);
            }
            if ptr == libc::MAP_FAILED {
                return Err(-1);
            }
            #[cfg(target_os = "linux")]
            unsafe {
                let _ = libc::madvise(ptr, MHC_ZC_SHM_BYTES, libc::MADV_NOHUGEPAGE);
            }
            unsafe {
                std::ptr::write_bytes(ptr.cast::<u8>(), 0, MHC_ZC_SHM_BYTES);
            }
            Ok((
                Self {
                    ptr: ptr.cast::<u8>(),
                    len: MHC_ZC_SHM_BYTES,
                },
                guard,
                c_name,
            ))
        }

        fn open_peer(name_str: &str) -> std::result::Result<Self, i32> {
            let c_path = std::ffi::CString::new(format!("/dev/shm{name_str}")).map_err(|_| -1)?;
            let fd = unsafe { libc::open(c_path.as_ptr(), libc::O_RDWR) };
            if fd < 0 {
                return Err(-1);
            }
            let ptr = unsafe {
                libc::mmap(
                    core::ptr::null_mut(),
                    MHC_ZC_SHM_BYTES,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED,
                    fd,
                    0,
                )
            };
            unsafe {
                let _ = libc::close(fd);
            }
            if ptr == libc::MAP_FAILED {
                return Err(-1);
            }
            #[cfg(target_os = "linux")]
            unsafe {
                let _ = libc::madvise(ptr, MHC_ZC_SHM_BYTES, libc::MADV_NOHUGEPAGE);
            }
            for off in (0..MHC_ZC_SHM_BYTES).step_by(PAGE_BYTES) {
                unsafe {
                    let byte = std::sync::atomic::AtomicU8::from_ptr(ptr.cast::<u8>().add(off));
                    byte.fetch_or(0, Ordering::Relaxed);
                }
            }
            Ok(Self {
                ptr: ptr.cast::<u8>(),
                len: MHC_ZC_SHM_BYTES,
            })
        }
    }

    #[cfg(all(feature = "nccl", unix))]
    impl Drop for ZcProxyShm {
        fn drop(&mut self) {
            unsafe {
                let _ = libc::munmap(self.ptr.cast::<c_void>(), self.len);
            }
        }
    }

    #[cfg(all(feature = "nccl", unix))]
    #[inline]
    fn zc_shm_slot_index(slot: usize, island: usize, lane: usize) -> usize {
        (slot * MHC_ZC_NUM_ISLANDS + island) * MHC_AR_MAX_CLIQUE + lane
    }

    #[cfg(all(feature = "nccl", unix))]
    #[inline]
    unsafe fn zc_shm_tag_ptr(
        shm_base: *mut u8,
        slot: usize,
        island: usize,
        lane: usize,
    ) -> *mut u32 {
        let off = zc_shm_slot_index(slot, island, lane) * MHC_ZC_TAG_STRIDE_BYTES;
        shm_base.add(off).cast::<u32>()
    }

    #[cfg(all(feature = "nccl", unix))]
    #[inline]
    unsafe fn zc_shm_tag_ref<'a>(
        shm_base: *mut u8,
        slot: usize,
        island: usize,
        lane: usize,
    ) -> &'a std::sync::atomic::AtomicU32 {
        std::sync::atomic::AtomicU32::from_ptr(zc_shm_tag_ptr(shm_base, slot, island, lane))
    }

    #[cfg(all(feature = "nccl", unix))]
    #[inline]
    unsafe fn zc_shm_payload_ptr(
        shm_base: *mut u8,
        slot: usize,
        island: usize,
        lane: usize,
    ) -> *mut u8 {
        let off =
            MHC_ZC_SHM_HEADER_BYTES + zc_shm_slot_index(slot, island, lane) * MHC_ZC_SLOT_BYTES;
        shm_base.add(off)
    }

    #[cfg(all(feature = "nccl", unix))]
    struct MhcZcProxyRuntime {
        host_ptr: *mut c_void,
        dev_ptr: u64,
        stop: Arc<std::sync::atomic::AtomicBool>,
        worker: Option<std::thread::JoinHandle<()>>,
        shared_ar: Option<mistralrs_quant::DualIslandStreamComm>,
        context: Arc<CudaContext>,
        _shm: ZcProxyShm,
    }

    #[cfg(all(feature = "nccl", unix))]
    unsafe impl Send for MhcZcProxyRuntime {}
    #[cfg(all(feature = "nccl", unix))]
    unsafe impl Sync for MhcZcProxyRuntime {}

    #[cfg(all(feature = "nccl", unix))]
    impl MhcZcProxyRuntime {
        fn new(
            shm: ZcProxyShm,
            rank: usize,
            island: usize,
            lane: usize,
            context: &Arc<CudaContext>,
            shared_ar: Option<mistralrs_quant::DualIslandStreamComm>,
        ) -> std::result::Result<Self, i32> {
            context.bind_to_thread().map_err(|e| e.0 as i32)?;
            let zc_bytes = unsafe { ffi::mistralrs_v100_glm5_mhc_ar_zc_bridge_bytes() };
            let mut host_ptr: *mut c_void = core::ptr::null_mut();
            let flags = sys::CU_MEMHOSTALLOC_PORTABLE | sys::CU_MEMHOSTALLOC_DEVICEMAP;
            let status = unsafe { sys::cuMemHostAlloc(&mut host_ptr, zc_bytes, flags) };
            if status != sys::CUresult::CUDA_SUCCESS || host_ptr.is_null() {
                return Err(status as i32);
            }
            unsafe {
                std::ptr::write_bytes(host_ptr.cast::<u8>(), 0, zc_bytes);
            }
            let mut dev_ptr: sys::CUdeviceptr = 0;
            let dp_status = unsafe { sys::cuMemHostGetDevicePointer_v2(&mut dev_ptr, host_ptr, 0) };
            if dp_status != sys::CUresult::CUDA_SUCCESS || dev_ptr == 0 {
                unsafe {
                    let _ = sys::cuMemFreeHost(host_ptr);
                }
                return Err(dp_status as i32);
            }
            let mut tx_seq: *mut u32 = core::ptr::null_mut();
            let mut tx_bytes: *mut u32 = core::ptr::null_mut();
            let mut rx_seq: *mut u32 = core::ptr::null_mut();
            let mut tx_data: *mut u8 = core::ptr::null_mut();
            let mut rx_data: *mut u8 = core::ptr::null_mut();
            let mut slot_stride = 0usize;
            unsafe {
                ffi::mistralrs_v100_glm5_mhc_ar_zc_bridge_ptrs(
                    host_ptr,
                    &mut tx_seq,
                    &mut tx_bytes,
                    &mut rx_seq,
                    &mut tx_data,
                    &mut rx_data,
                    &mut slot_stride,
                );
            }
            if slot_stride == 0 || slot_stride > MHC_ZC_SLOT_BYTES {
                unsafe {
                    let _ = sys::cuMemFreeHost(host_ptr);
                }
                return Err(-1);
            }
            let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
            if let Some(ar) = shared_ar {
                let mut my_tags = [core::ptr::null_mut(); MHC_AR_RING_SLOTS as usize];
                let mut rem_tags = [core::ptr::null(); MHC_AR_RING_SLOTS as usize];
                let mut my_payloads = [core::ptr::null_mut(); MHC_AR_RING_SLOTS as usize];
                let mut rem_payloads = [core::ptr::null(); MHC_AR_RING_SLOTS as usize];
                for slot in 0..(MHC_AR_RING_SLOTS as usize) {
                    unsafe {
                        my_tags[slot] = zc_shm_tag_ptr(shm.ptr, slot, island, lane);
                        rem_tags[slot] =
                            zc_shm_tag_ptr(shm.ptr, slot, 1 - island, lane).cast_const();
                        my_payloads[slot] = zc_shm_payload_ptr(shm.ptr, slot, island, lane);
                        rem_payloads[slot] =
                            zc_shm_payload_ptr(shm.ptr, slot, 1 - island, lane).cast_const();
                    }
                }
                let registered = unsafe {
                    ar.register_aux_zc_proxy(
                        (
                            tx_seq,
                            tx_bytes,
                            rx_seq,
                            tx_data.cast_const(),
                            rx_data,
                            slot_stride,
                        ),
                        (my_tags, rem_tags, my_payloads, rem_payloads),
                    )
                };
                if registered {
                    return Ok(Self {
                        host_ptr,
                        dev_ptr: dev_ptr as u64,
                        stop,
                        worker: None,
                        shared_ar: Some(ar),
                        context: Arc::clone(context),
                        _shm: shm,
                    });
                }
            }
            let stop_w = Arc::clone(&stop);
            let shm_u = shm.ptr as usize;
            let tx_seq_u = tx_seq as usize;
            let tx_bytes_u = tx_bytes as usize;
            let rx_seq_u = rx_seq as usize;
            let tx_data_u = tx_data as usize;
            let rx_data_u = rx_data as usize;
            let worker = std::thread::Builder::new()
                .name(format!("v100-mhc-zc-r{rank}"))
                .spawn(move || unsafe {
                    mistralrs_quant::v100_pin_thread_for_rank(rank, MHC_ZC_PROXY_PIN_SLOT);
                    let shm_p = shm_u as *mut u8;
                    let tx_seq_p = tx_seq_u as *mut u32;
                    let tx_bytes_p = tx_bytes_u as *mut u32;
                    let rx_seq_p = rx_seq_u as *mut u32;
                    let tx_data_p = tx_data_u as *const u8;
                    let rx_data_p = rx_data_u as *mut u8;
                    let mut expected = mhc_next_nonzero_seq(0);
                    let mut idle_spins = 0u32;
                    while !stop_w.load(Ordering::Relaxed) {
                        let slot = (expected & MHC_ZC_RING_MASK) as usize;
                        let seen = std::sync::atomic::AtomicU32::from_ptr(tx_seq_p.add(slot))
                            .load(Ordering::Acquire);
                        if seen == expected {
                            idle_spins = 0;
                            let bytes =
                                (std::sync::atomic::AtomicU32::from_ptr(tx_bytes_p.add(slot))
                                    .load(Ordering::Relaxed)
                                    as usize)
                                    .min(slot_stride);
                            let my_shm = zc_shm_payload_ptr(shm_p, slot, island, lane);
                            std::ptr::copy_nonoverlapping(
                                tx_data_p.add(slot * slot_stride),
                                my_shm,
                                bytes,
                            );
                            zc_shm_tag_ref(shm_p, slot, island, lane)
                                .store(expected, Ordering::Release);
                            let rem_tag = zc_shm_tag_ref(shm_p, slot, 1 - island, lane);
                            let mut wait_spin = 0u32;
                            while rem_tag.load(Ordering::Acquire) != expected {
                                if stop_w.load(Ordering::Relaxed) {
                                    return;
                                }
                                wait_spin = wait_spin.wrapping_add(1);
                                if wait_spin >= MHC_ZC_PROXY_SPIN_BEFORE_YIELD {
                                    wait_spin = 0;
                                    std::thread::yield_now();
                                } else {
                                    std::hint::spin_loop();
                                }
                            }
                            let rem_shm = zc_shm_payload_ptr(shm_p, slot, 1 - island, lane);
                            std::ptr::copy_nonoverlapping(
                                rem_shm,
                                rx_data_p.add(slot * slot_stride),
                                bytes,
                            );
                            std::sync::atomic::AtomicU32::from_ptr(rx_seq_p.add(slot))
                                .store(expected, Ordering::Release);
                            expected = mhc_next_nonzero_seq(expected);
                        } else {
                            idle_spins = idle_spins.saturating_add(1);
                            if idle_spins < MHC_ZC_PROXY_IDLE_SPINS {
                                std::hint::spin_loop();
                            } else if idle_spins < MHC_ZC_PROXY_IDLE_SPINS + MHC_ZC_PROXY_WARM_ITERS
                            {
                                std::thread::sleep(std::time::Duration::from_micros(
                                    MHC_ZC_PROXY_WARM_SLEEP_US,
                                ));
                            } else {
                                std::thread::sleep(std::time::Duration::from_micros(
                                    MHC_ZC_PROXY_IDLE_SLEEP_US,
                                ));
                            }
                        }
                    }
                })
                .map_err(|_| {
                    unsafe {
                        let _ = sys::cuMemFreeHost(host_ptr);
                    }
                    -1
                })?;
            Ok(Self {
                host_ptr,
                dev_ptr: dev_ptr as u64,
                stop,
                worker: Some(worker),
                shared_ar: None,
                context: Arc::clone(context),
                _shm: shm,
            })
        }
    }

    #[cfg(all(feature = "nccl", unix))]
    impl Drop for MhcZcProxyRuntime {
        fn drop(&mut self) {
            if let Some(ar) = self.shared_ar.take() {
                ar.unregister_aux_zc_proxy();
            }
            self.stop.store(true, Ordering::Release);
            if let Some(worker) = self.worker.take() {
                let _ = worker.join();
            }
            let _ = self.context.synchronize();
            let _ = self.context.bind_to_thread();
            unsafe {
                let _ = sys::cuMemFreeHost(self.host_ptr);
            }
        }
    }

    #[cfg(feature = "nccl")]
    enum BridgeBacking {
        None,
        InProc(Arc<InProcBridge>),
        #[cfg(unix)]
        Shm(ShmBridge),
        #[cfg(unix)]
        ZcProxy(MhcZcProxyRuntime),
    }

    pub struct MhcFusedComm {
        peers: [u64; MHC_AR_MAX_CLIQUE],
        own: u64,
        bridge_dev_ptr: u64,
        mode: i32,
        clique_size: usize,
        own_lane: usize,
        island: usize,
        same_process: bool,
        #[cfg(feature = "nccl")]
        context: Arc<CudaContext>,
        #[cfg(feature = "nccl")]
        _bridge: BridgeBacking,
    }

    unsafe impl Send for MhcFusedComm {}
    unsafe impl Sync for MhcFusedComm {}

    impl std::fmt::Debug for MhcFusedComm {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("MhcFusedComm")
                .field("mode", &self.mode)
                .field("clique_size", &self.clique_size)
                .field("island", &self.island)
                .field("lane", &self.own_lane)
                .finish()
        }
    }

    impl Drop for MhcFusedComm {
        fn drop(&mut self) {
            #[cfg(feature = "nccl")]
            {
                let _ = self.context.bind_to_thread();
                if self.same_process {
                    if self.own != 0 {
                        unsafe {
                            let _ =
                                ffi::mistralrs_v100_glm5_mhc_ar_close(self.own as *mut c_void, 1);
                        }
                    }
                } else {
                    for lane in 0..self.clique_size {
                        let p = self.peers[lane] as *mut c_void;
                        if !p.is_null() {
                            let is_own = i32::from(lane == self.own_lane);
                            unsafe {
                                let _ = ffi::mistralrs_v100_glm5_mhc_ar_close(p, is_own);
                            }
                        }
                    }
                }
            }
        }
    }

    #[cfg(feature = "nccl")]
    struct CachedMhcComm {
        comm: Weak<mistralrs_quant::Comm>,
        ordinal: usize,
        fused: Option<Arc<MhcFusedComm>>,
    }

    #[cfg(feature = "nccl")]
    static MHC_COMM_CACHE: OnceLock<Mutex<Vec<CachedMhcComm>>> = OnceLock::new();

    #[cfg(feature = "nccl")]
    fn gather_records(
        comm: &candle_core::cuda_backend::cudarc::nccl::Comm,
        device: &Device,
        record: &[u8],
    ) -> Result<Vec<Vec<u8>>> {
        let s = device.as_cuda_device()?.cuda_stream();
        let padded_len = record.len().next_multiple_of(GATHER_ALIGN_BYTES);
        let mut padded = vec![0u8; padded_len];
        padded[..record.len()].copy_from_slice(record);
        let send = s.clone_htod(&padded).map_err(candle_core::Error::wrap)?;
        let mut recv = s
            .alloc_zeros::<u8>(padded_len * comm.world_size())
            .map_err(candle_core::Error::wrap)?;
        comm.all_gather(&send, &mut recv)
            .map_err(|e| candle_core::Error::debug(e.0))?;
        let all = s.clone_dtoh(&recv).map_err(candle_core::Error::wrap)?;
        Ok(all
            .chunks_exact(padded_len)
            .map(|c| c[..record.len()].to_vec())
            .collect())
    }

    #[cfg(feature = "nccl")]
    fn can_access_peer(ordinal: usize, peer: usize) -> bool {
        let mut can = 0i32;
        let st = unsafe {
            ffi::mistralrs_v100_glm5_mhc_ar_can_access_peer(ordinal as i32, peer as i32, &mut can)
        };
        st == 0 && can == 1
    }

    impl MhcFusedComm {
        pub fn admits(&self, rows: usize, hidden: usize, sub_dtype: DType) -> bool {
            mhc_ar_shape_supported(rows, hidden, sub_dtype)
        }

        pub(super) fn desc(&self) -> ffi::MhcArDesc {
            let mut peers = [core::ptr::null_mut(); MHC_AR_MAX_CLIQUE];
            for i in 0..self.clique_size {
                peers[i] = self.peers[i] as *mut c_void;
            }
            ffi::MhcArDesc {
                peers,
                own: self.own as *mut c_void,
                bridge: self.bridge_dev_ptr as *mut c_void,
                mode: self.mode,
                clique_size: self.clique_size as i32,
                island: self.island as i32,
                lane_id: self.own_lane as i32,
            }
        }

        pub(super) fn desc_for(
            &self,
            rows: usize,
            hidden: usize,
            sub_dtype: DType,
        ) -> ffi::MhcArDesc {
            let mut desc = self.desc();
            let bytes = rows
                .saturating_mul(hidden)
                .saturating_mul(sub_dtype.size_in_bytes());
            desc.mode = mhc_zc_mode_for_bytes(desc.mode, bytes);
            desc
        }

        pub fn for_comm(
            comm: &Arc<mistralrs_quant::Comm>,
            device: &Device,
        ) -> Result<Option<Arc<Self>>> {
            #[cfg(not(feature = "nccl"))]
            {
                let _ = (comm, device);
                return Ok(None);
            }
            #[cfg(feature = "nccl")]
            {
                if !crate::v100::enabled()
                    || !device.is_cuda()
                    || comm.world_size() <= 1
                    || !mhc_fused_ar_enabled_pair(
                        std::env::var(FUSED_MHC_AR_ENV).ok().as_deref(),
                        std::env::var(FUSED_MHC_AR_ALT_ENV).ok().as_deref(),
                    )
                    || crate::v100::capability::min_compute_capability()
                        .is_some_and(|cc| cc != V100_CC)
                {
                    return Ok(None);
                }
                let mistralrs_quant::Comm::Nccl(nccl_comm) = comm.as_ref() else {
                    return Ok(None);
                };
                let cuda = device.as_cuda_device()?;
                let context = cuda.cuda_stream().context().clone();
                let ordinal = context.ordinal();
                let cache = MHC_COMM_CACHE.get_or_init(|| Mutex::new(Vec::new()));
                {
                    let mut entries = cache.lock().expect("mhc comm cache poisoned");
                    entries.retain(|e| e.comm.strong_count() > 0);
                    if let Some(hit) = entries.iter().find(|e| {
                        e.ordinal == ordinal
                            && e.comm
                                .upgrade()
                                .is_some_and(|existing| Arc::ptr_eq(&existing, comm))
                    }) {
                        return Ok(hit.fused.clone());
                    }
                }
                let shared_ar = mistralrs_quant::DualIslandStreamComm::existing_for_comm(comm);
                let built =
                    Self::init_nccl(nccl_comm.inner(), device, &context, shared_ar)?.map(Arc::new);
                {
                    let mut entries = cache.lock().expect("mhc comm cache poisoned");
                    entries.push(CachedMhcComm {
                        comm: Arc::downgrade(comm),
                        ordinal,
                        fused: built.clone(),
                    });
                }
                Ok(built)
            }
        }

        #[cfg(feature = "nccl")]
        fn init_nccl(
            comm: &candle_core::cuda_backend::cudarc::nccl::Comm,
            device: &Device,
            context: &Arc<CudaContext>,
            shared_ar: Option<mistralrs_quant::DualIslandStreamComm>,
        ) -> Result<Option<Self>> {
            let (rank, world) = (comm.rank(), comm.world_size());
            let ordinal = context.ordinal();
            context.bind_to_thread().map_err(candle_core::Error::wrap)?;
            match world {
                2 | 4 => Self::setup_clique(comm, device, context, rank, world, ordinal),
                8 => Self::setup_island(comm, device, context, rank, ordinal, shared_ar),
                _ => Ok(None),
            }
        }

        #[cfg(feature = "nccl")]
        fn setup_clique(
            comm: &candle_core::cuda_backend::cudarc::nccl::Comm,
            device: &Device,
            context: &Arc<CudaContext>,
            rank: usize,
            world: usize,
            ordinal: usize,
        ) -> Result<Option<Self>> {
            let push_ok = mhc_ar_env_flag_enabled(std::env::var(PUSH_AR_ENV).ok().as_deref());
            let handle_bytes = unsafe { ffi::mistralrs_v100_glm5_mhc_ar_handle_bytes() } as usize;
            let rec_len = 1 + 4 + 4 + 8 + handle_bytes;
            let mut rec = vec![0u8; rec_len];
            let pid = std::process::id();
            let mut own_ptr: *mut c_void = core::ptr::null_mut();
            let base_ordinal = ordinal.checked_sub(rank);
            let eligible = push_ok
                && base_ordinal.is_some_and(|base| {
                    (0..world)
                        .filter(|&p| p != rank)
                        .all(|p| can_access_peer(ordinal, base + p))
                });
            if let (true, Some(base)) = (eligible, base_ordinal) {
                let st = unsafe {
                    ffi::mistralrs_v100_glm5_mhc_ar_alloc(
                        &mut own_ptr,
                        rec[17..].as_mut_ptr().cast(),
                    )
                };
                if st == 0 {
                    rec[0] = 1;
                    rec[1..5].copy_from_slice(&pid.to_le_bytes());
                    rec[5..9].copy_from_slice(&(base as u32).to_le_bytes());
                    rec[9..17].copy_from_slice(&(own_ptr as u64).to_le_bytes());
                }
            }
            let all = gather_records(comm, device, &rec)?;
            let base0 = u32::from_le_bytes(all[0][5..9].try_into().expect("base slice"));
            if all
                .iter()
                .any(|r| r[0] != 1 || u32::from_le_bytes(r[5..9].try_into().unwrap()) != base0)
            {
                if !own_ptr.is_null() {
                    unsafe {
                        let _ = ffi::mistralrs_v100_glm5_mhc_ar_close(own_ptr, 1);
                    }
                }
                return Ok(None);
            }
            let same_process = all
                .iter()
                .all(|r| u32::from_le_bytes(r[1..5].try_into().expect("pid slice")) == pid);
            let mut peers = [0u64; MHC_AR_MAX_CLIQUE];
            peers[rank] = own_ptr as u64;
            let mut opened = true;
            for (p, r) in all.iter().enumerate().filter(|&(p, _)| p != rank) {
                if same_process {
                    let peer_ord = base0 as i32 + p as i32;
                    let st = unsafe {
                        ffi::mistralrs_v100_glm5_mhc_ar_enable_peer(ordinal as i32, peer_ord)
                    };
                    opened &= st == 0;
                    peers[p] = u64::from_le_bytes(r[9..17].try_into().expect("ptr slice"));
                } else {
                    let mut peer_ptr: *mut c_void = core::ptr::null_mut();
                    let st = unsafe {
                        ffi::mistralrs_v100_glm5_mhc_ar_open(r[17..].as_ptr().cast(), &mut peer_ptr)
                    };
                    opened &= st == 0;
                    peers[p] = peer_ptr as u64;
                }
            }
            let ready = Self {
                peers,
                own: own_ptr as u64,
                bridge_dev_ptr: 0,
                mode: MHC_AR_CLIQUE,
                clique_size: world,
                own_lane: rank,
                island: 0,
                same_process,
                context: Arc::clone(context),
                _bridge: BridgeBacking::None,
            };
            let ack = gather_records(comm, device, &[u8::from(opened)])?;
            if ack.iter().any(|r| r[0] != 1) {
                drop(ready);
                return Ok(None);
            }
            Ok(Some(ready))
        }

        #[cfg(feature = "nccl")]
        fn setup_island(
            comm: &candle_core::cuda_backend::cudarc::nccl::Comm,
            device: &Device,
            context: &Arc<CudaContext>,
            rank: usize,
            ordinal: usize,
            shared_ar: Option<mistralrs_quant::DualIslandStreamComm>,
        ) -> Result<Option<Self>> {
            if !mhc_ar_env_flag_enabled(std::env::var(ISLAND_AR_ENV).ok().as_deref()) {
                return Ok(None);
            }
            let clique_size = 4usize;
            let island = rank / clique_size;
            let lane_id = rank % clique_size;
            let clique_start = island * clique_size;
            // Strict intra-island check: never probe or enable peer access across the two 4-GPU NVLink cliques.
            let local_ok = ordinal == rank
                && (clique_start..clique_start + clique_size)
                    .filter(|&p| p != rank)
                    .all(|p| can_access_peer(ordinal, p));
            let pid = std::process::id();
            let handle_bytes = unsafe { ffi::mistralrs_v100_glm5_mhc_ar_handle_bytes() } as usize;
            let shm_cap = 64usize;
            let shm_off = 21 + handle_bytes;
            let kind_off = shm_off + shm_cap;
            let zc_flag_off = kind_off + 1;
            let rec_len = zc_flag_off + 1;
            let mut rec = vec![0u8; rec_len];
            let zc_req =
                mhc_zc_proxy_enabled(std::env::var(MHC_FUSED_ZC_PROXY_ENV).ok().as_deref());
            rec[kind_off] = BRIDGE_KIND_NONE;
            rec[zc_flag_off] = u8::from(zc_req);
            let mut own_ptr: *mut c_void = core::ptr::null_mut();
            if local_ok {
                let st = unsafe {
                    ffi::mistralrs_v100_glm5_mhc_ar_alloc(
                        &mut own_ptr,
                        rec[21..21 + handle_bytes].as_mut_ptr().cast(),
                    )
                };
                if st == 0 {
                    rec[0] = 1;
                    rec[1..5].copy_from_slice(&pid.to_le_bytes());
                    rec[5..13].copy_from_slice(&(own_ptr as u64).to_le_bytes());
                }
            }

            let bridge_bytes = unsafe { ffi::mistralrs_v100_glm5_mhc_ar_bridge_bytes() };
            let mut rank0_inproc: Option<Arc<InProcBridge>> = None;
            #[cfg(unix)]
            let mut rank0_shm: Option<ShmBridge> = None;
            #[cfg(unix)]
            let mut rank0_zc_shm: Option<ZcProxyShm> = None;
            #[cfg(unix)]
            let mut rank0_unlink: Option<ShmUnlinkGuard> = None;
            if rank == 0 && rec[0] == 1 {
                if let Ok(b) = InProcBridge::alloc(bridge_bytes, context) {
                    rec[13..21].copy_from_slice(&b.id.to_le_bytes());
                    rank0_inproc = Some(b);
                } else {
                    rec[0] = 0;
                }
                #[cfg(unix)]
                if rec[0] == 1 {
                    let island_env = std::env::var(ISLAND_AR_ENV).ok();
                    let island_short_env = std::env::var(ISLAND_AR_SHORT_ENV).ok();
                    let ipc_env = std::env::var(ISLAND_IPC_ENV).ok();
                    let ipc_alt_env = std::env::var(ISLAND_IPC_ALT_ENV).ok();
                    let htp8_env = std::env::var(HIERARCHICAL_TP8_ENV).ok();
                    let ipc_req = mhc_ar_island_ipc_enabled(
                        island_env.as_deref(),
                        ipc_env.as_deref(),
                        ipc_alt_env.as_deref(),
                    ) || (mhc_ar_env_flag_enabled(island_env.as_deref())
                        && mhc_ar_env_flag_enabled(ipc_env.as_deref())
                        && mhc_ar_env_flag_enabled(ipc_alt_env.as_deref())
                        && (mhc_ar_opt_in_enabled(htp8_env.as_deref())
                            || mhc_ar_opt_in_enabled(island_short_env.as_deref())));
                    let devicemap_ok = ipc_req
                        && (mhc_ar_island_ipc_forced(
                            island_env.as_deref(),
                            ipc_env.as_deref(),
                            ipc_alt_env.as_deref(),
                        ) || host_iommu_allows_shm_devicemap());
                    if devicemap_ok {
                        let name = format!("/mistralrs_mhc_ar_{}_{}", pid, next_bridge_id());
                        if name.len() < SHM_NAME_MAX {
                            if let Ok(c_name) = std::ffi::CString::new(name.as_str()) {
                                let path = format!("/dev/shm{name}");
                                if let Ok(c_path) = std::ffi::CString::new(path) {
                                    let fd = unsafe {
                                        libc::open(
                                            c_path.as_ptr(),
                                            libc::O_CREAT | libc::O_EXCL | libc::O_RDWR,
                                            0o600,
                                        )
                                    };
                                    if fd >= 0 {
                                        let guard = ShmUnlinkGuard(c_path);
                                        let trunc = unsafe {
                                            libc::ftruncate(fd, bridge_bytes as libc::off_t)
                                        };
                                        let ptr = if trunc == 0 {
                                            unsafe {
                                                libc::mmap(
                                                    core::ptr::null_mut(),
                                                    bridge_bytes,
                                                    libc::PROT_READ | libc::PROT_WRITE,
                                                    libc::MAP_SHARED,
                                                    fd,
                                                    0,
                                                )
                                            }
                                        } else {
                                            libc::MAP_FAILED
                                        };
                                        unsafe {
                                            let _ = libc::close(fd);
                                        }
                                        if ptr != libc::MAP_FAILED {
                                            if let Ok(sb) = ShmBridge::register(
                                                ptr,
                                                bridge_bytes,
                                                true,
                                                context,
                                            ) {
                                                let nb = c_name.as_bytes_with_nul();
                                                rec[shm_off..shm_off + nb.len()]
                                                    .copy_from_slice(nb);
                                                rec[kind_off] = BRIDGE_KIND_DEVICEMAP;
                                                rank0_shm = Some(sb);
                                                rank0_unlink = Some(guard);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if rec[kind_off] == BRIDGE_KIND_NONE && ipc_req && zc_req {
                        if let Ok((zshm, guard, c_name)) =
                            ZcProxyShm::create_rank0(pid, next_bridge_id())
                        {
                            let nb = c_name.as_bytes_with_nul();
                            rec[shm_off..shm_off + nb.len()].copy_from_slice(nb);
                            rec[kind_off] = BRIDGE_KIND_ZC_PROXY;
                            rank0_zc_shm = Some(zshm);
                            rank0_unlink = Some(guard);
                        }
                    } else if ipc_req && !devicemap_ok && !zc_req {
                        static WARNED: std::sync::Once = std::sync::Once::new();
                        WARNED.call_once(|| {
                            tracing::warn!(
                                "[v100] GLM-5.3 mHC fused TP8 /dev/shm DEVICEMAP disabled by strict IOMMU and {MHC_FUSED_ZC_PROXY_ENV}=0; falling back to NCCL/IslandAR"
                            );
                        });
                    }
                }
            }

            let all = gather_records(comm, device, &rec)?;
            if all.iter().any(|r| r[0] != 1) {
                #[cfg(unix)]
                drop(rank0_unlink);
                if !own_ptr.is_null() {
                    unsafe {
                        let _ = ffi::mistralrs_v100_glm5_mhc_ar_close(own_ptr, 1);
                    }
                }
                return Ok(None);
            }

            let pid0 = u32::from_le_bytes(all[0][1..5].try_into().expect("pid slice"));
            let same_process = pid0 == pid
                && all
                    .iter()
                    .all(|r| u32::from_le_bytes(r[1..5].try_into().expect("pid slice")) == pid0);
            let bridge_kind = all[0][kind_off];
            let all_zc_ok = all.iter().all(|r| r[zc_flag_off] == 1);
            if !same_process
                && (bridge_kind == BRIDGE_KIND_NONE
                    || all[0][shm_off] == 0
                    || ({
                        #[cfg(unix)]
                        {
                            bridge_kind == BRIDGE_KIND_ZC_PROXY && !all_zc_ok
                        }
                        #[cfg(not(unix))]
                        {
                            let _ = all_zc_ok;
                            true
                        }
                    }))
            {
                #[cfg(unix)]
                drop(rank0_unlink);
                if !own_ptr.is_null() {
                    unsafe {
                        let _ = ffi::mistralrs_v100_glm5_mhc_ar_close(own_ptr, 1);
                    }
                }
                return Ok(None);
            }
            let mut peers = [0u64; MHC_AR_MAX_CLIQUE];
            peers[lane_id] = own_ptr as u64;
            let mut opened = true;
            for l in 0..clique_size {
                let peer_rank = clique_start + l;
                if peer_rank == rank {
                    continue;
                }
                let r = &all[peer_rank];
                if same_process {
                    let st = unsafe {
                        ffi::mistralrs_v100_glm5_mhc_ar_enable_peer(
                            ordinal as i32,
                            peer_rank as i32,
                        )
                    };
                    opened &= st == 0;
                    peers[l] = u64::from_le_bytes(r[5..13].try_into().expect("ptr slice"));
                } else {
                    let mut peer_ptr: *mut c_void = core::ptr::null_mut();
                    let st = unsafe {
                        ffi::mistralrs_v100_glm5_mhc_ar_open(
                            r[21..21 + handle_bytes].as_ptr().cast(),
                            &mut peer_ptr,
                        )
                    };
                    opened &= st == 0;
                    peers[l] = peer_ptr as u64;
                }
            }

            let mut bridge_dev_ptr = 0u64;
            let mut bridge_backing = BridgeBacking::None;
            let mut mode = MHC_AR_ISLAND;
            let mut zc_shared_thread = false;
            if same_process {
                let bridge_id =
                    u64::from_le_bytes(all[0][13..21].try_into().expect("bridge id slice"));
                if let Some(b) = rank0_inproc.or_else(|| InProcBridge::find(bridge_id)) {
                    match b.device_ptr_for(context) {
                        Ok(dp) => {
                            bridge_dev_ptr = dp;
                            bridge_backing = BridgeBacking::InProc(b);
                        }
                        Err(_) => opened = false,
                    }
                } else {
                    opened = false;
                }
            } else {
                #[cfg(unix)]
                {
                    let name_slice = &all[0][shm_off..shm_off + shm_cap];
                    let nul_pos = name_slice.iter().position(|&b| b == 0).unwrap_or(0);
                    let name_str = (nul_pos > 1)
                        .then(|| std::str::from_utf8(&name_slice[..nul_pos]).ok())
                        .flatten();
                    if bridge_kind == BRIDGE_KIND_DEVICEMAP {
                        if rank == 0 {
                            if let Some(sb) = rank0_shm.take() {
                                bridge_dev_ptr = sb.dev_ptr;
                                bridge_backing = BridgeBacking::Shm(sb);
                            } else {
                                opened = false;
                            }
                        } else if let Some(name_str) = name_str {
                            if let Ok(c_path) =
                                std::ffi::CString::new(format!("/dev/shm{name_str}"))
                            {
                                let fd = unsafe { libc::open(c_path.as_ptr(), libc::O_RDWR) };
                                if fd >= 0 {
                                    let ptr = unsafe {
                                        libc::mmap(
                                            core::ptr::null_mut(),
                                            bridge_bytes,
                                            libc::PROT_READ | libc::PROT_WRITE,
                                            libc::MAP_SHARED,
                                            fd,
                                            0,
                                        )
                                    };
                                    unsafe {
                                        let _ = libc::close(fd);
                                    }
                                    if ptr != libc::MAP_FAILED {
                                        if let Ok(sb) =
                                            ShmBridge::register(ptr, bridge_bytes, false, context)
                                        {
                                            bridge_dev_ptr = sb.dev_ptr;
                                            bridge_backing = BridgeBacking::Shm(sb);
                                        } else {
                                            opened = false;
                                        }
                                    } else {
                                        opened = false;
                                    }
                                } else {
                                    opened = false;
                                }
                            } else {
                                opened = false;
                            }
                        } else {
                            opened = false;
                        }
                    } else if bridge_kind == BRIDGE_KIND_ZC_PROXY {
                        let shm = if rank == 0 {
                            rank0_zc_shm.take()
                        } else {
                            name_str.and_then(|s| ZcProxyShm::open_peer(s).ok())
                        };
                        if let Some(shm) = shm {
                            if let Ok(rt) = MhcZcProxyRuntime::new(
                                shm, rank, island, lane_id, context, shared_ar,
                            ) {
                                zc_shared_thread = rt.shared_ar.is_some();
                                bridge_dev_ptr = rt.dev_ptr;
                                bridge_backing = BridgeBacking::ZcProxy(rt);
                                let compress_i8 = mhc_ar_opt_in_enabled(
                                    std::env::var(ISLAND_AR_COMPRESS_ENV).ok().as_deref(),
                                );
                                mode = if compress_i8 {
                                    MHC_AR_ISLAND_ZC_I8
                                } else {
                                    MHC_AR_ISLAND_ZC
                                };
                            } else {
                                opened = false;
                            }
                        } else {
                            opened = false;
                        }
                    } else {
                        opened = false;
                    }
                }
                #[cfg(not(unix))]
                {
                    let _ = (&mut mode, &mut zc_shared_thread, shared_ar);
                    opened = false;
                }
            }
            #[cfg(not(unix))]
            let _ = zc_shared_thread;

            let ready = Self {
                peers,
                own: own_ptr as u64,
                bridge_dev_ptr,
                mode,
                clique_size,
                own_lane: lane_id,
                island,
                same_process,
                context: Arc::clone(context),
                _bridge: bridge_backing,
            };
            let ack_res = gather_records(comm, device, &[u8::from(opened)]);
            #[cfg(unix)]
            drop(rank0_unlink);
            let ack = ack_res?;
            if ack.iter().any(|r| r[0] != 1) {
                drop(ready);
                return Ok(None);
            }
            #[cfg(unix)]
            if rank == 0 && (mode == MHC_AR_ISLAND_ZC || mode == MHC_AR_ISLAND_ZC_I8) {
                tracing::info!(
                    "[v100] GLM-5.3 mHC fused TP8 enabled via zc_proxy (compress_int8={}, slot_kib={}, shared_thread={})",
                    mode == MHC_AR_ISLAND_ZC_I8,
                    MHC_ZC_SLOT_BYTES >> 10,
                    zc_shared_thread
                );
            }
            Ok(Some(ready))
        }
    }
}

#[cfg(feature = "v100")]
pub use fused_ar::MhcFusedComm;

/// Fused boundary updating `ctx.h` and `ctx.prev_state` in place when contiguous on V100.
pub fn hc_fused_in_place(ctx: HcFusedInPlace<'_>) -> Result<(Tensor, Tensor, Tensor)> {
    #[cfg(feature = "v100")]
    {
        return hc_fused_in_place_ar(ctx, None);
    }
    #[cfg(not(feature = "v100"))]
    {
        let out = hc_fused(&HcFusedCtx {
            h: &ctx.h,
            step: Some(HcStep {
                sub_out: ctx.sub_out,
                prev_state: &ctx.prev_state,
            }),
            params: ctx.params,
            norm_w: ctx.norm_w,
            norm_eps: ctx.norm_eps,
            x_dtype: ctx.x_dtype,
        })?;
        let h_new = out.h_new.ok_or_else(|| {
            candle_core::Error::Msg("fused mHC boundary returned no streams".into())
        })?;
        Ok((h_new, out.state, out.x))
    }
}

#[cfg(feature = "v100")]
pub fn hc_fused_ar(ctx: &HcFusedCtx<'_>, ar: Option<&MhcFusedComm>) -> Result<HcFused> {
    let (h_3d, prefix, rows, n, hidden) = flatten_streams(ctx.h)?;
    if hc_fused_supported(&h_3d) {
        let device = h_3d.device();
        let io = HcIo::resolve(h_3d.dtype(), ctx.x_dtype)?;
        let state = unsafe { Tensor::empty((rows, HC_STATE_FLOATS), DType::F32, device)? };
        let x = unsafe { Tensor::empty((rows, hidden), io.act(), device)? };
        let norm_w = ctx.norm_w.to_dtype(DType::F32)?.contiguous()?;
        let step = match &ctx.step {
            Some(step) => Some((
                step.sub_out
                    .to_dtype(io.act())?
                    .reshape((rows, hidden))?
                    .contiguous()?,
                step.prev_state.to_dtype(DType::F32)?.contiguous()?,
                unsafe { Tensor::empty((rows, n, hidden), h_3d.dtype(), device)? },
            )),
            None => None,
        };
        let ar_desc = match ar {
            Some(c) if c.admits(rows, hidden, io.act()) => c.desc_for(rows, hidden, io.act()),
            Some(_) => {
                candle_core::bail!(
                    "GLM-5.3 mHC fused all-reduce unsupported shape rows={rows} hidden={hidden} act={:?}",
                    io.act()
                );
            }
            None => ffi::MhcArDesc::none(),
        };
        hc_auto_boundary_ar(
            &HcBoundaryArgs {
                h: &h_3d,
                update: step.as_ref().map(|(sub_out, prev_state, h_new)| HcUpdate {
                    sub_out,
                    prev_state,
                    h_new,
                }),
                params: ctx.params,
                state: &state,
                entry: Some(HcEntry {
                    x: &x,
                    norm_w: &norm_w,
                    norm_eps: ctx.norm_eps,
                }),
                plan: HcPlan::Auto,
            },
            ar_desc,
        )?;
        let h_new = step
            .map(|(_, _, h_new)| h_new.reshape(with_tail(&prefix, &[n, hidden])))
            .transpose()?;
        return Ok(HcFused {
            h_new,
            state,
            x: x.to_dtype(ctx.x_dtype)?
                .reshape(with_tail(&prefix, &[hidden]))?,
        });
    }
    if ar.is_some() {
        candle_core::bail!("GLM-5.3 mHC fused all-reduce requires contiguous CUDA streams");
    }
    hc_fused(ctx)
}

#[cfg(feature = "v100")]
pub fn hc_fused_in_place_ar(
    ctx: HcFusedInPlace<'_>,
    ar: Option<&MhcFusedComm>,
) -> Result<(Tensor, Tensor, Tensor)> {
    if hc_fused_supported(&ctx.h) && ctx.h.is_contiguous() {
        let (h_3d, prefix, rows, n, hidden) = flatten_streams(&ctx.h)?;
        let device = h_3d.device();
        let io = HcIo::resolve(h_3d.dtype(), ctx.x_dtype)?;
        let sub_out = ctx
            .sub_out
            .to_dtype(io.act())?
            .reshape((rows, hidden))?
            .contiguous()?;
        let state = if ctx.prev_state.dtype() == DType::F32 && ctx.prev_state.is_contiguous() {
            ctx.prev_state.reshape((rows, HC_STATE_FLOATS))?
        } else {
            ctx.prev_state.to_dtype(DType::F32)?.contiguous()?
        };
        let x = unsafe { Tensor::empty((rows, hidden), io.act(), device)? };
        let norm_w = ctx.norm_w.to_dtype(DType::F32)?.contiguous()?;
        let ar_desc = match ar {
            Some(c) if c.admits(rows, hidden, io.act()) => c.desc_for(rows, hidden, io.act()),
            Some(_) => {
                candle_core::bail!(
                    "GLM-5.3 mHC fused all-reduce unsupported shape rows={rows} hidden={hidden} act={:?}",
                    io.act()
                );
            }
            None => ffi::MhcArDesc::none(),
        };
        hc_auto_boundary_ar(
            &HcBoundaryArgs {
                h: &h_3d,
                update: Some(HcUpdate {
                    sub_out: &sub_out,
                    prev_state: &state,
                    h_new: &h_3d,
                }),
                params: ctx.params,
                state: &state,
                entry: Some(HcEntry {
                    x: &x,
                    norm_w: &norm_w,
                    norm_eps: ctx.norm_eps,
                }),
                plan: HcPlan::Auto,
            },
            ar_desc,
        )?;
        return Ok((
            h_3d.reshape(with_tail(&prefix, &[n, hidden]))?,
            state,
            x.to_dtype(ctx.x_dtype)?
                .reshape(with_tail(&prefix, &[hidden]))?,
        ));
    }

    if ar.is_some() {
        candle_core::bail!("GLM-5.3 mHC fused all-reduce requires contiguous CUDA streams");
    }
    let out = hc_fused(&HcFusedCtx {
        h: &ctx.h,
        step: Some(HcStep {
            sub_out: ctx.sub_out,
            prev_state: &ctx.prev_state,
        }),
        params: ctx.params,
        norm_w: ctx.norm_w,
        norm_eps: ctx.norm_eps,
        x_dtype: ctx.x_dtype,
    })?;
    let h_new = out
        .h_new
        .ok_or_else(|| candle_core::Error::Msg("fused mHC boundary returned no streams".into()))?;
    Ok((h_new, out.state, out.x))
}

/// Fused boundary updating `ctx.h` and `ctx.prev_state` in place and writing F16 `x` directly into `x_out_ptr`.
///
/// Safety: `x_out_ptr` must address `rows * hidden` aligned F16 elements on `ctx.h`'s device.
#[cfg(feature = "v100")]
pub unsafe fn hc_fused_in_place_into_raw(
    ctx: HcFusedInPlace<'_>,
    x_out_ptr: u64,
) -> Result<(Tensor, Tensor)> {
    let (h_3d, prefix, rows, n, hidden) = flatten_streams(&ctx.h)?;
    let io = HcIo::resolve(h_3d.dtype(), ctx.x_dtype)?;
    if io.act() != DType::F16 || !hc_fused_supported(&ctx.h) || !ctx.h.is_contiguous() {
        candle_core::bail!("hc_fused_in_place_into_raw requires contiguous CUDA streams and F16 x");
    }
    let sub_out = ctx
        .sub_out
        .to_dtype(DType::F16)?
        .reshape((rows, hidden))?
        .contiguous()?;
    let state = if ctx.prev_state.dtype() == DType::F32 && ctx.prev_state.is_contiguous() {
        ctx.prev_state.reshape((rows, HC_STATE_FLOATS))?
    } else {
        ctx.prev_state.to_dtype(DType::F32)?.contiguous()?
    };
    let norm_w = ctx.norm_w.to_dtype(DType::F32)?.contiguous()?;
    hc_auto_boundary_with_x_ptr(
        &HcBoundaryArgs {
            h: &h_3d,
            update: Some(HcUpdate {
                sub_out: &sub_out,
                prev_state: &state,
                h_new: &h_3d,
            }),
            params: ctx.params,
            state: &state,
            entry: None,
            plan: HcPlan::Auto,
        },
        Some((x_out_ptr, DType::F16, &norm_w, ctx.norm_eps)),
        ffi::MhcArDesc::none(),
    )?;
    Ok((h_3d.reshape(with_tail(&prefix, &[n, hidden]))?, state))
}

fn flatten_streams(h: &Tensor) -> Result<(Tensor, Vec<usize>, usize, usize, usize)> {
    let dims = h.dims();
    match dims {
        [rows, n, hidden] => Ok((h.contiguous()?, vec![*rows], *rows, *n, *hidden)),
        [b, s, n, hidden] => {
            let rows = b * s;
            Ok((
                h.reshape((rows, *n, *hidden))?.contiguous()?,
                vec![*b, *s],
                rows,
                *n,
                *hidden,
            ))
        }
        other => candle_core::bail!("expected 3D or 4D stream tensor, got {other:?}"),
    }
}

fn normalize_hc_fn(hc_fn: &Tensor, state_dim: usize, fn_cols: usize) -> Result<Tensor> {
    let f = hc_fn.to_dtype(DType::F32)?;
    if f.dims() == [state_dim, fn_cols] {
        return f.contiguous();
    }
    if f.dims() == [fn_cols, state_dim] {
        return f.t()?.contiguous();
    }
    candle_core::bail!(
        "unexpected hc_fn shape {:?}, expected [{state_dim}, {fn_cols}]",
        f.dims()
    )
}

fn normalize_vec_f32(t: &Tensor, len: usize, name: &str) -> Result<Tensor> {
    if t.elem_count() != len {
        candle_core::bail!(
            "unexpected {name} shape {:?}, expected {len} elements",
            t.dims()
        );
    }
    t.to_dtype(DType::F32)?.reshape((len,))?.contiguous()
}

fn sinkhorn_cpu(logits: &Tensor, eps: f64, iters: usize) -> Result<Tensor> {
    let col_norm = |c: &Tensor| -> Result<Tensor> { c.broadcast_div(&(c.sum_keepdim(1)? + eps)?) };
    let row_norm = |c: &Tensor| -> Result<Tensor> { c.broadcast_div(&(c.sum_keepdim(2)? + eps)?) };
    let mut comb = col_norm(&(softmax_last_dim(logits)? + eps)?)?;
    for _ in 1..iters {
        comb = col_norm(&row_norm(&comb)?)?;
    }
    Ok(comb)
}

pub fn hc_state_ctx(ctx: &HcStateCtx<'_>) -> Result<Tensor> {
    let (h_3d, _, rows, n, hidden) = flatten_streams(ctx.h)?;
    let state_dim = 2 * n + n * n;
    let fn_cols = n * hidden;
    let fn_f32 = normalize_hc_fn(ctx.hc_fn, state_dim, fn_cols)?;
    let scale_f32 = normalize_vec_f32(ctx.hc_scale, HC_SCALE_PARTS, "hc_scale")?;
    let base_f32 = normalize_vec_f32(ctx.hc_base, state_dim, "hc_base")?;

    #[cfg(feature = "v100")]
    if hc_fused_supported(&h_3d) && ctx.sinkhorn_iters >= 1 {
        let device = h_3d.device();
        let params = HcParams {
            fn_w: fn_f32,
            scale: scale_f32,
            base: base_f32,
            hc_eps: ctx.hc_eps,
            rms_eps: ctx.rms_eps,
            sinkhorn_iters: ctx.sinkhorn_iters,
        };
        let state = unsafe { Tensor::empty((rows, HC_STATE_FLOATS), DType::F32, device)? };
        hc_auto_boundary(&HcBoundaryArgs {
            h: &h_3d,
            update: None,
            params: &params,
            state: &state,
            entry: None,
            plan: HcPlan::Auto,
        })?;
        return Ok(state);
    }

    let flat = h_3d.to_dtype(DType::F32)?.reshape((rows, fn_cols))?;
    let mean_sq = flat.sqr()?.mean_keepdim(D::Minus1)?;
    let inv_rms = (mean_sq + ctx.rms_eps)?.sqrt()?.recip()?;
    let raw = flat.matmul(&fn_f32.t()?)?.broadcast_mul(&inv_rms)?;
    let scales = scale_f32.to_vec1::<f32>()?;

    let pre_raw = raw
        .narrow(1, 0, n)?
        .affine(scales[0] as f64, 0.0)?
        .broadcast_add(&base_f32.narrow(0, 0, n)?)?;
    let pre = (sigmoid(&pre_raw)? + ctx.hc_eps)?;

    let post_raw = raw
        .narrow(1, n, n)?
        .affine(scales[1] as f64, 0.0)?
        .broadcast_add(&base_f32.narrow(0, n, n)?)?;
    let post = (sigmoid(&post_raw)? * HC_POST_MULT)?;

    let comb_raw = raw
        .narrow(1, 2 * n, n * n)?
        .affine(scales[2] as f64, 0.0)?
        .broadcast_add(&base_f32.narrow(0, 2 * n, n * n)?)?
        .reshape((rows, n, n))?;
    let comb = sinkhorn_cpu(&comb_raw, ctx.hc_eps, ctx.sinkhorn_iters)?.reshape((rows, n * n))?;

    Tensor::cat(&[&pre, &post, &comb], 1)
}

pub fn hc_state(
    h: &Tensor,
    hc_fn: &Tensor,
    hc_scale: &Tensor,
    hc_base: &Tensor,
    hc_eps: f64,
    sinkhorn_iters: usize,
) -> Result<Tensor> {
    hc_state_ctx(&HcStateCtx {
        h,
        hc_fn,
        hc_scale,
        hc_base,
        hc_eps,
        rms_eps: DEFAULT_RMS_EPS,
        sinkhorn_iters,
    })
}

pub fn hc_state_with_params(h: &Tensor, params: &HcParams) -> Result<Tensor> {
    hc_state_ctx(&HcStateCtx {
        h,
        hc_fn: &params.fn_w,
        hc_scale: &params.scale,
        hc_base: &params.base,
        hc_eps: params.hc_eps,
        rms_eps: params.rms_eps,
        sinkhorn_iters: params.sinkhorn_iters,
    })
}

pub fn hc_entry(h: &Tensor, state: &Tensor, norm_w: &Tensor, norm_eps: f64) -> Result<Tensor> {
    let (h_3d, prefix, rows, n, hidden) = flatten_streams(h)?;
    let state_f32 = state.to_dtype(DType::F32)?.contiguous()?;
    let norm_w_f32 = normalize_vec_f32(norm_w, hidden, "norm_w")?;
    let state_dim = 2 * n + n * n;
    if state_f32.dims() != [rows, state_dim] {
        candle_core::bail!("invalid hc_entry state shape {:?}", state_f32.dims());
    }

    #[cfg(feature = "v100")]
    if use_cuda_fast_path(h_3d.device()) && n == HC_STREAMS {
        let device = h_3d.device();
        let io = HcIo::new(h_3d.dtype(), h_3d.dtype()).ok_or_else(|| {
            candle_core::Error::Msg(format!("unsupported hc_entry dtype {:?}", h_3d.dtype()))
        })?;
        let x_out = unsafe { Tensor::empty((rows, hidden), h_3d.dtype(), device)? };
        let status = unsafe {
            ffi::mistralrs_v100_glm5_hc_entry(
                dev_ptr(&h_3d)? as *const c_void,
                dev_ptr(&state_f32)? as *const f32,
                dev_ptr(&norm_w_f32)? as *const f32,
                dev_ptr(&x_out)? as *mut c_void,
                rows as i32,
                hidden as i32,
                norm_eps as f32,
                io.code(),
                stream(device)?,
            )
        };
        check(status, "hc_entry")?;
        return x_out.reshape(with_tail(&prefix, &[hidden]));
    }

    let pre = state_f32.narrow(1, 0, n)?.unsqueeze(2)?;
    let x = h_3d.to_dtype(DType::F32)?.broadcast_mul(&pre)?.sum(1)?;
    let inv_rms = (x.sqr()?.mean_keepdim(D::Minus1)? + norm_eps)?
        .sqrt()?
        .recip()?;
    let x_norm = x
        .broadcast_mul(&inv_rms)?
        .broadcast_mul(&norm_w_f32)?
        .to_dtype(h.dtype())?;
    x_norm.reshape(with_tail(&prefix, &[hidden]))
}

pub fn hc_self_boundary_ctx(ctx: &HcSelfBoundaryCtx<'_>) -> Result<(Tensor, Tensor, Tensor)> {
    let n = ctx.h.dims()[ctx.h.rank().saturating_sub(2)];
    if n != HC_STREAMS {
        candle_core::bail!("hc_self_boundary expects {HC_STREAMS} streams, got {n}");
    }
    let out = hc_fused(&HcFusedCtx {
        h: ctx.h,
        step: Some(HcStep {
            sub_out: ctx.sub_out,
            prev_state: ctx.prev_state,
        }),
        params: ctx.next_params,
        norm_w: ctx.next_norm_w,
        norm_eps: ctx.norm_eps,
        x_dtype: ctx.h.dtype(),
    })?;
    let h_next = out
        .h_new
        .ok_or_else(|| candle_core::Error::Msg("hc_self_boundary produced no streams".into()))?;
    Ok((h_next, out.state, out.x))
}

pub fn hc_self_boundary(
    h: &Tensor,
    sub_out: &Tensor,
    prev_state: &Tensor,
    next_params: &HcParams,
    next_norm_w: &Tensor,
    norm_eps: f64,
) -> Result<(Tensor, Tensor, Tensor)> {
    hc_self_boundary_ctx(&HcSelfBoundaryCtx {
        h,
        sub_out,
        prev_state,
        next_params,
        next_norm_w,
        norm_eps,
    })
}

/// `h_out = comb^T h + post * sub_out` into a caller tensor (`h_out` may be `h`).
#[cfg(feature = "v100")]
pub fn hc_combine_into(h: &Tensor, sub_out: &Tensor, state: &Tensor, h_out: &Tensor) -> Result<()> {
    let (rows, n, hidden) = h.dims3()?;
    if n != HC_STREAMS || hidden % HC_VEC != 0 {
        candle_core::bail!(
            "hc_combine_into expects [rows, {HC_STREAMS}, 4k] streams, got {:?}",
            h.dims()
        );
    }
    let device = h.device();
    let io = HcIo::new(h.dtype(), sub_out.dtype()).ok_or_else(|| {
        candle_core::Error::Msg(format!(
            "no hc_combine kernel for {:?} streams with {:?} branch output",
            h.dtype(),
            sub_out.dtype()
        ))
    })?;
    let stream_dims = [rows, n, hidden];
    let status = unsafe {
        ffi::mistralrs_v100_glm5_hc_combine(
            expect(h, "h", h.dtype(), &stream_dims, device)? as *const c_void,
            expect(sub_out, "sub_out", sub_out.dtype(), &[rows, hidden], device)? as *const c_void,
            expect(state, "state", DType::F32, &[rows, HC_STATE_FLOATS], device)? as *const f32,
            expect(h_out, "h_out", h.dtype(), &stream_dims, device)? as *mut c_void,
            rows as i32,
            hidden as i32,
            io.code(),
            stream(device)?,
        )
    };
    check(status, "hc_combine")
}

pub fn hc_combine_only(h: &Tensor, sub_out: &Tensor, state: &Tensor, n: usize) -> Result<Tensor> {
    let (h_3d, prefix, rows, streams, hidden) = flatten_streams(h)?;
    if streams != n || n == 0 || n > MAX_HC_STREAMS {
        candle_core::bail!("invalid stream count {n} for h {:?}", h.dims());
    }
    let state_f32 = state.to_dtype(DType::F32)?.contiguous()?;
    let state_dim = 2 * n + n * n;
    if state_f32.dims() != [rows, state_dim] {
        candle_core::bail!(
            "invalid state shape {:?}, expected [{rows}, {state_dim}]",
            state_f32.dims()
        );
    }

    #[cfg(feature = "v100")]
    if use_cuda_fast_path(h_3d.device()) && n == HC_STREAMS && hidden % HC_VEC == 0 {
        let io = HcIo::resolve(h_3d.dtype(), sub_out.dtype())?;
        let sub_2d = sub_out
            .to_dtype(io.act())?
            .reshape((rows, hidden))?
            .contiguous()?;
        let h_out = unsafe { Tensor::empty((rows, n, hidden), h_3d.dtype(), h_3d.device())? };
        hc_combine_into(&h_3d, &sub_2d, &state_f32, &h_out)?;
        return h_out.reshape(with_tail(&prefix, &[n, hidden]));
    }

    let sub_2d = sub_out
        .to_dtype(h_3d.dtype())?
        .reshape((rows, hidden))?
        .contiguous()?;
    let post = state_f32.narrow(1, n, n)?.unsqueeze(2)?;
    let comb = state_f32.narrow(1, 2 * n, n * n)?.reshape((rows, n, n))?;
    let h_f32 = h_3d.to_dtype(DType::F32)?;
    let sub_f32 = sub_2d.to_dtype(DType::F32)?.unsqueeze(1)?;
    let mixed = comb.transpose(1, 2)?.contiguous()?.matmul(&h_f32)?;
    let out = (mixed + post.broadcast_mul(&sub_f32)?)?.to_dtype(h.dtype())?;
    out.reshape(with_tail(&prefix, &[n, hidden]))
}

pub fn hc_combine_in_place(
    h: Tensor,
    sub_out: &Tensor,
    state: &Tensor,
    n: usize,
) -> Result<Tensor> {
    #[cfg(feature = "v100")]
    {
        return hc_combine_in_place_ar(h, sub_out, state, n, None);
    }
    #[cfg(not(feature = "v100"))]
    {
        hc_combine_only(&h, sub_out, state, n)
    }
}

#[cfg(feature = "v100")]
pub fn hc_combine_in_place_ar(
    h: Tensor,
    sub_out: &Tensor,
    state: &Tensor,
    n: usize,
    ar: Option<&MhcFusedComm>,
) -> Result<Tensor> {
    if h.is_contiguous() {
        let (h_3d, prefix, rows, streams, hidden) = flatten_streams(&h)?;
        if streams == n
            && use_cuda_fast_path(h_3d.device())
            && n == HC_STREAMS
            && hidden % HC_VEC == 0
        {
            let state_f32 = state.to_dtype(DType::F32)?.contiguous()?;
            if state_f32.dims() == [rows, HC_STATE_FLOATS] {
                let io = HcIo::resolve(h_3d.dtype(), sub_out.dtype())?;
                let sub_2d = sub_out
                    .to_dtype(io.act())?
                    .reshape((rows, hidden))?
                    .contiguous()?;
                if let Some(c) = ar {
                    if !c.admits(rows, hidden, io.act()) {
                        candle_core::bail!(
                            "GLM-5.3 mHC fused combine all-reduce unsupported shape rows={rows} hidden={hidden} act={:?}",
                            io.act()
                        );
                    }
                    let device = h_3d.device();
                    let stream_dims = [rows, n, hidden];
                    let desc = c.desc_for(rows, hidden, io.act());
                    let status = unsafe {
                        ffi::mistralrs_v100_glm5_hc_combine_ar(
                            expect(&h_3d, "h", h_3d.dtype(), &stream_dims, device)?
                                as *const c_void,
                            expect(&sub_2d, "sub_out", sub_2d.dtype(), &[rows, hidden], device)?
                                as *const c_void,
                            expect(
                                &state_f32,
                                "state",
                                DType::F32,
                                &[rows, HC_STATE_FLOATS],
                                device,
                            )? as *const f32,
                            expect(&h_3d, "h_out", h_3d.dtype(), &stream_dims, device)?
                                as *mut c_void,
                            rows as i32,
                            hidden as i32,
                            io.code(),
                            &desc,
                            stream(device)?,
                        )
                    };
                    check(status, "hc_combine_ar")?;
                    return h_3d.reshape(with_tail(&prefix, &[n, hidden]));
                }
                hc_combine_into(&h_3d, &sub_2d, &state_f32, &h_3d)?;
                return h_3d.reshape(with_tail(&prefix, &[n, hidden]));
            }
        }
    }
    if ar.is_some() {
        candle_core::bail!("GLM-5.3 mHC fused combine all-reduce requires contiguous CUDA streams");
    }
    hc_combine_only(&h, sub_out, state, n)
}

#[cfg(feature = "v100")]
fn mean_norm_cuda(h_3d: &Tensor, norm_w: Option<&Tensor>, norm_eps: f64) -> Result<Tensor> {
    let (rows, n, hidden) = h_3d.dims3()?;
    let device = h_3d.device();
    let io = HcIo::new(h_3d.dtype(), h_3d.dtype()).ok_or_else(|| {
        candle_core::Error::Msg(format!("unsupported hc_mean dtype {:?}", h_3d.dtype()))
    })?;
    let out = unsafe { Tensor::empty((rows, hidden), h_3d.dtype(), device)? };
    let norm_ptr = match norm_w {
        Some(w) => dev_ptr(w)? as *const f32,
        None => core::ptr::null(),
    };
    let status = unsafe {
        ffi::mistralrs_v100_glm5_hc_mean_norm(
            dev_ptr(h_3d)? as *const c_void,
            norm_ptr,
            dev_ptr(&out)? as *mut c_void,
            rows as i32,
            n as i32,
            hidden as i32,
            norm_eps as f32,
            io.code(),
            stream(device)?,
        )
    };
    check(status, "hc_mean_norm")?;
    Ok(out)
}

pub fn hc_mean(h: &Tensor) -> Result<Tensor> {
    let (h_3d, prefix, _rows, n, hidden) = flatten_streams(h)?;
    if n == 0 || n > MAX_HC_STREAMS {
        candle_core::bail!("invalid stream count {n} in hc_mean");
    }

    #[cfg(feature = "v100")]
    if use_cuda_fast_path(h_3d.device()) {
        return mean_norm_cuda(&h_3d, None, 0.0)?.reshape(with_tail(&prefix, &[hidden]));
    }

    let mean = h_3d.to_dtype(DType::F32)?.mean(1)?.to_dtype(h.dtype())?;
    mean.reshape(with_tail(&prefix, &[hidden]))
}

pub fn hc_mean_norm(h: &Tensor, norm_w: &Tensor, norm_eps: f64) -> Result<Tensor> {
    let (h_3d, prefix, _rows, n, hidden) = flatten_streams(h)?;
    if n == 0 || n > MAX_HC_STREAMS {
        candle_core::bail!("invalid stream count {n} in hc_mean_norm");
    }
    let norm_w_f32 = normalize_vec_f32(norm_w, hidden, "norm_w")?;

    #[cfg(feature = "v100")]
    if use_cuda_fast_path(h_3d.device()) {
        return mean_norm_cuda(&h_3d, Some(&norm_w_f32), norm_eps)?
            .reshape(with_tail(&prefix, &[hidden]));
    }

    let mean = h_3d.to_dtype(DType::F32)?.mean(1)?;
    let inv_rms = (mean.sqr()?.mean_keepdim(D::Minus1)? + norm_eps)?
        .sqrt()?
        .recip()?;
    let normed = mean
        .broadcast_mul(&inv_rms)?
        .broadcast_mul(&norm_w_f32)?
        .to_dtype(h.dtype())?;
    normed.reshape(with_tail(&prefix, &[hidden]))
}

/// Sigmoid top-8 routing into caller tensors: f32 `[rows, 8]` weights and u32 `[rows, 8]` expert ids.
#[cfg(feature = "v100")]
pub fn glm5_route_top8_into(
    logits: &Tensor,
    bias: &Tensor,
    route_scale: f32,
    top_weights: &Tensor,
    top_indices: &Tensor,
) -> Result<()> {
    let (rows, n_experts) = logits.dims2()?;
    if !(GLM5_ROUTE_TOPK..=GLM5_MAX_EXPERTS).contains(&n_experts) {
        candle_core::bail!(
            "glm5_route_top8 expects n_experts in [{GLM5_ROUTE_TOPK}, {GLM5_MAX_EXPERTS}], got {n_experts}"
        );
    }
    let device = logits.device();
    let logits_c = logits.contiguous()?;
    let bias_f32 = normalize_vec_f32(bias, n_experts, "bias")?;
    let io = HcIo::new(logits_c.dtype(), logits_c.dtype()).ok_or_else(|| {
        candle_core::Error::Msg(format!(
            "unsupported glm5_route_top8 dtype {:?}",
            logits_c.dtype()
        ))
    })?;
    let out_dims = [rows, GLM5_ROUTE_TOPK];
    let status = unsafe {
        ffi::mistralrs_v100_glm5_route_top8(
            dev_ptr(&logits_c)? as *const c_void,
            dev_ptr(&bias_f32)? as *const f32,
            expect(top_weights, "top_weights", DType::F32, &out_dims, device)? as *mut f32,
            expect(top_indices, "top_indices", DType::U32, &out_dims, device)? as *mut u32,
            rows as i32,
            n_experts as i32,
            route_scale,
            io.code(),
            stream(device)?,
        )
    };
    check(status, "glm5_route_top8")
}

pub fn glm5_route_top8(
    logits: &Tensor,
    bias: &Tensor,
    route_scale: f32,
) -> Result<(Tensor, Tensor)> {
    let (rows, n_experts) = logits.dims2()?;
    if !(GLM5_ROUTE_TOPK..=GLM5_MAX_EXPERTS).contains(&n_experts) {
        candle_core::bail!(
            "glm5_route_top8 expects n_experts in [{GLM5_ROUTE_TOPK}, {GLM5_MAX_EXPERTS}], got {n_experts}"
        );
    }

    #[cfg(feature = "v100")]
    if use_cuda_fast_path(logits.device()) {
        let device = logits.device();
        let top_weights = unsafe { Tensor::empty((rows, GLM5_ROUTE_TOPK), DType::F32, device)? };
        let top_indices = unsafe { Tensor::empty((rows, GLM5_ROUTE_TOPK), DType::U32, device)? };
        glm5_route_top8_into(logits, bias, route_scale, &top_weights, &top_indices)?;
        return Ok((top_weights, top_indices));
    }

    let bias_f32 = normalize_vec_f32(bias, n_experts, "bias")?;
    let logits_vec = logits.to_dtype(DType::F32)?.to_vec2::<f32>()?;
    let bias_vec = bias_f32.to_vec1::<f32>()?;
    let mut weights_out = Vec::with_capacity(rows * GLM5_ROUTE_TOPK);
    let mut indices_out = Vec::with_capacity(rows * GLM5_ROUTE_TOPK);

    for row in &logits_vec {
        let mut s = vec![0.0f32; n_experts];
        let mut sel = vec![0.0f32; n_experts];
        let mut taken = vec![false; n_experts];
        for e in 0..n_experts {
            let sv = 1.0f32 / (1.0f32 + (-row[e]).exp());
            s[e] = sv;
            sel[e] = sv + bias_vec[e];
        }
        let mut chosen_idx = [0u32; GLM5_ROUTE_TOPK];
        let mut chosen_w = [0.0f32; GLM5_ROUTE_TOPK];
        for k in 0..GLM5_ROUTE_TOPK {
            let mut best_sel = f32::NEG_INFINITY;
            let mut best_e = 0usize;
            for e in 0..n_experts {
                if !taken[e] && sel[e] > best_sel {
                    best_sel = sel[e];
                    best_e = e;
                }
            }
            taken[best_e] = true;
            chosen_idx[k] = best_e as u32;
            chosen_w[k] = s[best_e];
        }
        let sum_w: f32 = chosen_w.iter().sum::<f32>() + ROUTE_NORM_EPS;
        let inv_sum = route_scale / sum_w;
        for k in 0..GLM5_ROUTE_TOPK {
            weights_out.push(chosen_w[k] * inv_sum);
            indices_out.push(chosen_idx[k]);
        }
    }

    let dev = logits.device();
    let top_weights = Tensor::from_vec(weights_out, (rows, GLM5_ROUTE_TOPK), dev)?;
    let top_indices = Tensor::from_vec(indices_out, (rows, GLM5_ROUTE_TOPK), dev)?;
    Ok((top_weights, top_indices))
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_HIDDEN: usize = 16;

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    }

    fn rand_tensor(shape: &[usize], seed: &mut u64, scale: f32) -> Result<Tensor> {
        let n: usize = shape.iter().product();
        let data: Vec<f32> = (0..n).map(|_| lcg(seed) * scale).collect();
        Tensor::from_vec(data, shape.to_vec(), &Device::Cpu)
    }

    #[test]
    fn test_glm5_route_top8_reference_and_tie_breaking() -> Result<()> {
        let n_experts = GLM5_ROUTE_EXPERTS;
        let mut logits = vec![-5.0f32; 2 * n_experts];
        let mut bias = vec![0.0f32; n_experts];

        let target_experts = [3usize, 17, 42, 99, 128, 200, 255, 287];
        for (rank, &e) in target_experts.iter().enumerate() {
            logits[e] = 2.0 - (rank as f32) * 0.2;
            bias[e] = 0.5;
        }
        for e in 50..60 {
            logits[n_experts + e] = 4.0;
        }

        let logits_t = Tensor::from_vec(logits, (2, n_experts), &Device::Cpu)?;
        let bias_t = Tensor::from_vec(bias, (n_experts,), &Device::Cpu)?;
        let (weights, indices) = glm5_route_top8(&logits_t, &bias_t, GLM5_ROUTE_SCALE)?;

        assert_eq!(weights.dims(), &[2, GLM5_ROUTE_TOPK]);
        assert_eq!(indices.dims(), &[2, GLM5_ROUTE_TOPK]);
        assert_eq!(weights.dtype(), DType::F32);
        assert_eq!(indices.dtype(), DType::U32);

        let idx_v = indices.to_vec2::<u32>()?;
        let w_v = weights.to_vec2::<f32>()?;
        let expected_row0: Vec<u32> = target_experts.iter().map(|&e| e as u32).collect();
        assert_eq!(idx_v[0], expected_row0);

        let sum0: f32 = w_v[0].iter().sum();
        assert!((sum0 - GLM5_ROUTE_SCALE).abs() < 1e-5);

        let expected_row1: Vec<u32> = (50..58).collect();
        assert_eq!(idx_v[1], expected_row1);
        for &w in &w_v[1] {
            assert!((w - GLM5_ROUTE_SCALE / GLM5_ROUTE_TOPK as f32).abs() < 1e-5);
        }
        Ok(())
    }

    #[test]
    fn zc_int8_threshold_keeps_small_m1_lossless_f16() {
        assert_eq!(
            mhc_zc_mode_for_bytes(MHC_AR_ISLAND_ZC_I8, 4096 * 2),
            MHC_AR_ISLAND_ZC
        );
        assert_eq!(
            mhc_zc_mode_for_bytes(MHC_AR_ISLAND_ZC_I8, 3 * 4096 * 2),
            MHC_AR_ISLAND_ZC
        );
        assert_eq!(
            mhc_zc_mode_for_bytes(MHC_AR_ISLAND_ZC_I8, 4 * 4096 * 2),
            MHC_AR_ISLAND_ZC_I8
        );
        assert_eq!(
            mhc_zc_mode_for_bytes(MHC_AR_ISLAND_ZC, 64 * 4096 * 2),
            MHC_AR_ISLAND_ZC
        );
        // 1-CTA (M<=8) and 8-CTA (M=9..64) ZC stripe bytes at K=4 fit inside MHC_ZC_SLOT_BYTES.
        const PACK_BYTES: usize = 16;
        const I8_IN_PACKS: usize = 16;
        const I8_OUT_PACKS: usize = 9;
        for rows in 1..=64usize {
            let stripe_packs = (rows * 4096 * 2 / PACK_BYTES) / 4;
            let f16_tx = stripe_packs * PACK_BYTES;
            let i8_tx = stripe_packs.div_ceil(I8_IN_PACKS) * I8_OUT_PACKS * PACK_BYTES;
            assert!(f16_tx <= MHC_ZC_SLOT_BYTES, "rows={rows} f16_tx={f16_tx}");
            assert!(i8_tx <= MHC_ZC_SLOT_BYTES, "rows={rows} i8_tx={i8_tx}");
        }
    }

    #[test]
    fn test_hc_combine_only_and_mean_norm() -> Result<()> {
        let mut seed = 12345u64;
        let rows = 3usize;
        let h = rand_tensor(&[rows, HC_STREAMS, TEST_HIDDEN], &mut seed, 1.0)?;
        let sub_out = rand_tensor(&[rows, TEST_HIDDEN], &mut seed, 0.5)?;
        let fn_w = rand_tensor(
            &[HC_STATE_FLOATS, HC_STREAMS * TEST_HIDDEN],
            &mut seed,
            0.05,
        )?;
        let scale = Tensor::from_vec(vec![0.8f32, 1.1, 0.9], (HC_SCALE_PARTS,), &Device::Cpu)?;
        let base = rand_tensor(&[HC_STATE_FLOATS], &mut seed, 0.1)?;
        let state = hc_state(
            &h,
            &fn_w,
            &scale,
            &base,
            DEFAULT_HC_EPS,
            DEFAULT_SINKHORN_ITERS,
        )?;
        assert_eq!(state.dims(), &[rows, HC_STATE_FLOATS]);

        let st_v = state.to_vec2::<f32>()?;
        for row in &st_v {
            for r in 0..HC_STREAMS {
                let row_sum: f32 = (0..HC_STREAMS)
                    .map(|c| row[HC_COMB_OFFSET + r * HC_STREAMS + c])
                    .sum();
                assert!((row_sum - 1.0).abs() < 1e-3);
            }
            for c in 0..HC_STREAMS {
                let col_sum: f32 = (0..HC_STREAMS)
                    .map(|r| row[HC_COMB_OFFSET + r * HC_STREAMS + c])
                    .sum();
                assert!((col_sum - 1.0).abs() < 1e-3);
            }
        }

        let combined = hc_combine_only(&h, &sub_out, &state, HC_STREAMS)?;
        assert_eq!(combined.dims(), &[rows, HC_STREAMS, TEST_HIDDEN]);

        let norm_w = rand_tensor(&[TEST_HIDDEN], &mut seed, 1.0)?;
        let mean_only = hc_mean(&combined)?;
        let mean_normed = hc_mean_norm(&combined, &norm_w, 1e-6)?;
        assert_eq!(mean_only.dims(), &[rows, TEST_HIDDEN]);
        assert_eq!(mean_normed.dims(), &[rows, TEST_HIDDEN]);

        let inv_rms = (mean_only.sqr()?.mean_keepdim(D::Minus1)? + 1e-6)?
            .sqrt()?
            .recip()?;
        let ref_normed = mean_only.broadcast_mul(&inv_rms)?.broadcast_mul(&norm_w)?;
        let diff = (&mean_normed - &ref_normed)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(diff < 1e-6);
        Ok(())
    }

    #[test]
    fn test_mhc_fused_ar_env_and_shape_gates() {
        assert!(mhc_ar_env_flag_enabled(None));
        assert!(mhc_ar_env_flag_enabled(Some("auto")));
        assert!(mhc_ar_env_flag_enabled(Some("1")));
        assert!(!mhc_ar_env_flag_enabled(Some("0")));
        assert!(!mhc_ar_env_flag_enabled(Some("off")));
        assert!(!mhc_ar_env_flag_enabled(Some("no")));
        assert!(mhc_fused_ar_enabled_pair(None, Some("1")));
        assert!(!mhc_fused_ar_enabled_pair(None, Some("0")));
        assert!(!mhc_fused_ar_enabled_pair(Some("0"), Some("1")));
        assert!(!mhc_ar_island_ipc_enabled(None, None, None));
        assert!(mhc_ar_island_ipc_enabled(Some("1"), None, None));
        assert!(mhc_ar_island_ipc_enabled(None, None, Some("1")));
        assert!(mhc_ar_island_ipc_enabled(None, Some("force"), None));
        assert!(!mhc_ar_island_ipc_enabled(Some("1"), None, Some("0")));
        assert!(!mhc_ar_island_ipc_forced(Some("1"), Some("1"), None));
        assert!(mhc_ar_island_ipc_forced(Some("1"), Some("force"), None));
        assert!(!mhc_ar_iommu_allows_shm_parts(
            true,
            "BOOT_IMAGE=/boot/vmlinuz-7.0.0-43-generic ro quiet splash vt.handoff=7",
            false
        ));
        assert!(mhc_ar_iommu_allows_shm_parts(
            true,
            "BOOT_IMAGE=/boot/vmlinuz ro iommu=pt quiet",
            false
        ));
        assert!(mhc_ar_iommu_allows_shm_parts(
            false,
            "BOOT_IMAGE=/boot/vmlinuz ro quiet",
            false
        ));
        assert!(mhc_ar_shape_supported(1, 4096, DType::F16));
        assert!(mhc_ar_shape_supported(16, 4096, DType::F16));
        assert!(mhc_ar_shape_supported(64, 4096, DType::F16));
        assert!(!mhc_ar_shape_supported(65, 4096, DType::F16));
        assert!(!mhc_ar_shape_supported(0, 4096, DType::F16));
        assert!(!mhc_ar_shape_supported(1, 2048, DType::F16));
        assert!(!mhc_ar_shape_supported(1, 4096, DType::F32));
        assert!(!mhc_zc_proxy_enabled(None));
        assert!(mhc_zc_proxy_enabled(Some("1")));
        assert!(mhc_zc_proxy_enabled(Some("on")));
        assert!(!mhc_zc_proxy_enabled(Some("0")));
        assert!(!mhc_zc_proxy_enabled(Some("off")));
        assert_eq!(mhc_next_nonzero_seq(0), 1);
        assert_eq!(mhc_next_nonzero_seq(1), 2);
        assert_eq!(mhc_next_nonzero_seq(u32::MAX), MHC_AR_RING_SLOTS);
        assert_eq!(mhc_next_nonzero_seq(u32::MAX) & (MHC_AR_RING_SLOTS - 1), 0);
    }

    #[test]
    fn test_hc_self_boundary_matches_stepwise_reference() -> Result<()> {
        let mut seed = 98765u64;
        let rows = 4usize;
        let h0 = rand_tensor(&[rows, HC_STREAMS, TEST_HIDDEN], &mut seed, 1.0)?;
        let sub_out0 = rand_tensor(&[rows, TEST_HIDDEN], &mut seed, 0.7)?;

        let params0 = HcParams::with_defaults(
            rand_tensor(
                &[HC_STATE_FLOATS, HC_STREAMS * TEST_HIDDEN],
                &mut seed,
                0.05,
            )?,
            Tensor::from_vec(vec![1.0f32, 1.0, 1.0], (HC_SCALE_PARTS,), &Device::Cpu)?,
            rand_tensor(&[HC_STATE_FLOATS], &mut seed, 0.1)?,
        )?;
        let params1 = HcParams::with_defaults(
            rand_tensor(
                &[HC_STATE_FLOATS, HC_STREAMS * TEST_HIDDEN],
                &mut seed,
                0.05,
            )?,
            Tensor::from_vec(vec![0.9f32, 1.2, 0.8], (HC_SCALE_PARTS,), &Device::Cpu)?,
            rand_tensor(&[HC_STATE_FLOATS], &mut seed, 0.1)?,
        )?;
        let norm_w1 = rand_tensor(&[TEST_HIDDEN], &mut seed, 1.0)?;
        let norm_eps = 1e-6;

        let state0 = hc_state_with_params(&h0, &params0)?;
        let (h1, state1, x1) =
            hc_self_boundary(&h0, &sub_out0, &state0, &params1, &norm_w1, norm_eps)?;

        let ref_h1 = hc_combine_only(&h0, &sub_out0, &state0, HC_STREAMS)?;
        let ref_state1 = hc_state_with_params(&ref_h1, &params1)?;
        let ref_x1 = hc_entry(&ref_h1, &ref_state1, &norm_w1, norm_eps)?;

        let dh = (&h1 - &ref_h1)?.abs()?.max_all()?.to_scalar::<f32>()?;
        let ds = (&state1 - &ref_state1)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        let dx = (&x1 - &ref_x1)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(dh < 1e-6);
        assert!(ds < 1e-6);
        assert!(dx < 1e-6);
        Ok(())
    }
}

#[cfg(all(test, feature = "v100"))]
mod gpu_tests {
    use std::time::Instant;

    use candle_core::cuda_backend::cudarc::driver::sys;

    use super::*;

    const HIDDEN: usize = 4096;
    const ROWS: [usize; 9] = [1, 2, 3, 4, 8, 32, 128, 512, 2048];
    const SEED: u64 = 0x5eed_6c4d;
    const FN_SCALE: f32 = 0.02;
    const STREAM_SCALE: f32 = 1.7;
    const OUTLIER_EVERY: usize = 997;
    const OUTLIER_GAIN: f32 = 24.0;
    const SUB_SCALE: f32 = 0.8;
    const BASE_SCALE: f32 = 0.5;
    const NORM_W_MID: f32 = 1.0;
    const NORM_W_SPREAD: f32 = 0.5;
    const HC_SCALES: [f32; 3] = [0.7, 1.3, 0.9];
    const STATE_TOL: f32 = 3e-5;
    const COL_SUM_TOL: f32 = 1e-5;
    // 20 iterations leave rows of peaky matrices ~1e-3 off in the reference too; columns are exact by construction.
    const ROW_SUM_TOL: f32 = 1e-5;
    const F16_REL_TOL: f32 = 1.5e-3;
    const F32_REL_TOL: f32 = 5e-5;
    const ROUTE_ROWS: usize = 64;
    const ROUTE_LOGIT_SCALE: f32 = 4.0;
    const ROUTE_BIAS_SCALE: f32 = 0.1;
    const ROUTE_W_TOL: f32 = 2e-6;
    const ROUTE_TIE_TOL: f32 = 1e-5;
    const GRAPH_LAUNCHES: usize = 20;
    const GRAPH_REPS: usize = 50;
    const GRAPH_WARM_SECS: f64 = 0.2;

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    }

    fn uniform(shape: &[usize], seed: &mut u64, scale: f32, offset: f32) -> Result<Tensor> {
        let n: usize = shape.iter().product();
        let data: Vec<f32> = (0..n).map(|_| offset + lcg(seed) * scale).collect();
        Tensor::from_vec(data, shape.to_vec(), &Device::Cpu)
    }

    fn streams(rows: usize, seed: &mut u64) -> Result<Tensor> {
        let n = rows * HC_STREAMS * HIDDEN;
        let data: Vec<f32> = (0..n)
            .map(|i| {
                let v = lcg(seed) * STREAM_SCALE;
                if i % OUTLIER_EVERY == 0 {
                    v * OUTLIER_GAIN
                } else {
                    v
                }
            })
            .collect();
        Tensor::from_vec(data, (rows, HC_STREAMS, HIDDEN), &Device::Cpu)
    }

    fn params(seed: &mut u64) -> Result<HcParams> {
        HcParams::new(
            uniform(&[HC_STATE_FLOATS, HC_STREAMS * HIDDEN], seed, FN_SCALE, 0.0)?,
            Tensor::from_vec(HC_SCALES.to_vec(), (HC_SCALE_PARTS,), &Device::Cpu)?,
            uniform(&[HC_STATE_FLOATS], seed, BASE_SCALE, 0.0)?,
            DEFAULT_HC_EPS,
            DEFAULT_SINKHORN_ITERS,
        )
        .map(|p| p.with_rms_eps(DEFAULT_RMS_EPS))
    }

    fn params_on(p: &HcParams, dev: &Device) -> Result<HcParams> {
        Ok(HcParams {
            fn_w: p.fn_w.to_device(dev)?,
            scale: p.scale.to_device(dev)?,
            base: p.base.to_device(dev)?,
            ..p.clone()
        })
    }

    /// mhc_post_torch: out_j = sum_i comb[i][j] h_i + post_j * x, in f32.
    fn ref_combine(h: &Tensor, sub: &Tensor, state: &Tensor) -> Result<Tensor> {
        let rows = h.dim(0)?;
        let post = state.narrow(1, HC_POST_OFFSET, HC_STREAMS)?.unsqueeze(2)?;
        let comb = state
            .narrow(1, HC_COMB_OFFSET, HC_STREAMS * HC_STREAMS)?
            .reshape((rows, HC_STREAMS, HC_STREAMS))?;
        let mixed = comb.transpose(1, 2)?.contiguous()?.matmul(h)?;
        mixed + post.broadcast_mul(&sub.unsqueeze(1)?)?
    }

    /// mhc_pre_torch with the fused RMSNorm, in f32: (pre | post | comb, layer_input).
    fn ref_pre(
        h: &Tensor,
        p: &HcParams,
        norm_w: &Tensor,
        norm_eps: f64,
    ) -> Result<(Tensor, Tensor)> {
        let (rows, n, d) = h.dims3()?;
        let flat = h.reshape((rows, n * d))?;
        let mixes = flat.matmul(&p.fn_w.t()?)?;
        let sqrsum = flat.sqr()?.sum_keepdim(1)?;
        let rs = ((sqrsum / (n * d) as f64)? + p.rms_eps)?.sqrt()?.recip()?;
        let mixes = mixes.broadcast_mul(&rs)?;
        let part = |off: usize, len: usize, s: f32| -> Result<Tensor> {
            (mixes.narrow(1, off, len)? * s as f64)?.broadcast_add(&p.base.narrow(0, off, len)?)
        };
        let pre = (sigmoid(&part(0, n, HC_SCALES[0])?)? + p.hc_eps)?;
        let post = (sigmoid(&part(n, n, HC_SCALES[1])?)? * HC_POST_MULT)?;
        let logits = part(2 * n, n * n, HC_SCALES[2])?.reshape((rows, n, n))?;
        let mut comb = (softmax_last_dim(&logits)? + p.hc_eps)?;
        comb = comb.broadcast_div(&(comb.sum_keepdim(1)? + p.hc_eps)?)?;
        for _ in 1..p.sinkhorn_iters {
            comb = comb.broadcast_div(&(comb.sum_keepdim(2)? + p.hc_eps)?)?;
            comb = comb.broadcast_div(&(comb.sum_keepdim(1)? + p.hc_eps)?)?;
        }
        let x = h.broadcast_mul(&pre.unsqueeze(2)?)?.sum(1)?;
        let var = x.sqr()?.mean_keepdim(1)?;
        let x = x
            .broadcast_mul(&(var + norm_eps)?.sqrt()?.recip()?)?
            .broadcast_mul(norm_w)?;
        let state = Tensor::cat(&[&pre, &post, &comb.reshape((rows, n * n))?], 1)?;
        Ok((state, x))
    }

    fn host(t: &Tensor) -> Result<Vec<f32>> {
        t.to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()
    }

    fn max_abs(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max)
    }

    fn max_rel(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs() / y.abs().max(1.0))
            .fold(0.0, f32::max)
    }

    fn sinkhorn_sums(state: &[f32]) -> (f32, f32) {
        let (mut row_err, mut col_err) = (0.0f32, 0.0f32);
        for st in state.chunks(HC_STATE_FLOATS) {
            let c = &st[HC_COMB_OFFSET..];
            for k in 0..HC_STREAMS {
                let row: f32 = (0..HC_STREAMS).map(|j| c[k * HC_STREAMS + j]).sum();
                let col: f32 = (0..HC_STREAMS).map(|j| c[j * HC_STREAMS + k]).sum();
                row_err = row_err.max((row - 1.0).abs());
                col_err = col_err.max((col - 1.0).abs());
            }
        }
        (row_err, col_err)
    }

    struct Case {
        h: Tensor,
        sub: Tensor,
        prev_state: Tensor,
        params: HcParams,
        norm_w: Tensor,
    }

    fn case(rows: usize, seed: &mut u64) -> Result<Case> {
        let params = params(seed)?;
        let norm_w = uniform(&[HIDDEN], seed, NORM_W_SPREAD, NORM_W_MID)?;
        let (prev_state, _) = ref_pre(&streams(rows, seed)?, &params, &norm_w, DEFAULT_RMS_EPS)?;
        Ok(Case {
            h: streams(rows, seed)?,
            sub: uniform(&[rows, HIDDEN], seed, SUB_SCALE, 0.0)?,
            prev_state,
            params,
            norm_w,
        })
    }

    struct GpuOut {
        h_new: Tensor,
        state: Tensor,
        x: Tensor,
    }

    struct GpuCase {
        h: Tensor,
        sub: Tensor,
        prev_state: Tensor,
        params: HcParams,
        norm_w: Tensor,
    }

    impl GpuCase {
        fn new(c: &Case, s: DType, a: DType, dev: &Device) -> Result<Self> {
            Ok(Self {
                h: c.h.to_dtype(s)?.to_device(dev)?,
                sub: c.sub.to_dtype(a)?.to_device(dev)?,
                prev_state: c.prev_state.to_device(dev)?,
                params: params_on(&c.params, dev)?,
                norm_w: c.norm_w.to_device(dev)?,
            })
        }

        fn run(
            &self,
            update: bool,
            plan: HcPlan,
            in_place: bool,
            ws: &HcWorkspace,
        ) -> Result<GpuOut> {
            let (rows, n, hidden) = self.h.dims3()?;
            let dev = self.h.device();
            let h = if in_place {
                self.h.copy()?
            } else {
                self.h.clone()
            };
            let h_new = if in_place {
                h.clone()
            } else {
                Tensor::zeros((rows, n, hidden), h.dtype(), dev)?
            };
            let prev_state = if in_place {
                self.prev_state.copy()?
            } else {
                self.prev_state.clone()
            };
            let state = if in_place {
                prev_state.clone()
            } else {
                Tensor::zeros((rows, HC_STATE_FLOATS), DType::F32, dev)?
            };
            let x = Tensor::zeros((rows, hidden), self.sub.dtype(), dev)?;
            hc_boundary_into(
                &HcBoundaryArgs {
                    h: &h,
                    update: update.then_some(HcUpdate {
                        sub_out: &self.sub,
                        prev_state: &prev_state,
                        h_new: &h_new,
                    }),
                    params: &self.params,
                    state: &state,
                    entry: Some(HcEntry {
                        x: &x,
                        norm_w: &self.norm_w,
                        norm_eps: DEFAULT_RMS_EPS,
                    }),
                    plan,
                },
                ws,
            )?;
            Ok(GpuOut {
                h_new: if update { h_new } else { h },
                state,
                x,
            })
        }
    }

    fn rel_tol(dtype: DType) -> f32 {
        if dtype == DType::F32 {
            F32_REL_TOL
        } else {
            F16_REL_TOL
        }
    }

    #[test]
    fn glm5_hc_gpu_fused_matches_reference() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        let ws = HcWorkspace::new(ROWS[ROWS.len() - 1], HIDDEN, &dev)?;
        let mut seed = SEED;
        for (s, a) in [
            (DType::F16, DType::F16),
            (DType::F32, DType::F16),
            (DType::F32, DType::F32),
        ] {
            for &rows in &ROWS {
                let c = case(rows, &mut seed)?;
                let g = GpuCase::new(&c, s, a, &dev)?;
                let h_in = c.h.to_dtype(s)?.to_dtype(DType::F32)?;
                let sub_in = c.sub.to_dtype(a)?.to_dtype(DType::F32)?;
                let h_ref = ref_combine(&h_in, &sub_in, &c.prev_state)?.to_dtype(s)?;
                for plan in [HcPlan::SingleLaunch, HcPlan::TwoKernel] {
                    for update in [false, true] {
                        let t0 = Instant::now();
                        let out = g.run(update, plan, false, &ws)?;
                        let h_cur = out.h_new.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
                        let dh = if update {
                            max_rel(&host(&h_cur)?, &host(&h_ref)?)
                        } else {
                            0.0
                        };
                        let (st_ref, x_ref) =
                            ref_pre(&h_cur, &c.params, &c.norm_w, DEFAULT_RMS_EPS)?;
                        let st = host(&out.state)?;
                        let ds = max_abs(&st, &host(&st_ref)?);
                        let dx = max_rel(&host(&out.x)?, &host(&x_ref)?);
                        let (row_err, col_err) = sinkhorn_sums(&st);
                        let (ref_row_err, _) = sinkhorn_sums(&host(&st_ref)?);
                        println!(
                            "fused vs ref | {s:?}/{a:?} rows={rows:4} {plan:?} update={update} | h' rel {dh:.2e} | state abs {ds:.2e} | x rel {dx:.2e} | sinkhorn row {row_err:.1e} (ref {ref_row_err:.1e}) col {col_err:.1e} | {:.1} s",
                            t0.elapsed().as_secs_f64()
                        );
                        assert!(dh <= rel_tol(s), "h_new rel err {dh}");
                        assert!(ds <= STATE_TOL, "state abs err {ds}");
                        assert!(dx <= rel_tol(a), "x rel err {dx}");
                        assert!(col_err <= COL_SUM_TOL, "Sinkhorn column sum err {col_err}");
                        assert!(
                            row_err <= ref_row_err + ROW_SUM_TOL,
                            "Sinkhorn row sum err {row_err} vs reference {ref_row_err}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn glm5_hc_gpu_fused_matches_unfused() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        let ws = HcWorkspace::new(ROWS[ROWS.len() - 1], HIDDEN, &dev)?;
        let mut seed = SEED ^ 0xabcd;
        for (s, a) in [(DType::F16, DType::F16), (DType::F32, DType::F16)] {
            for &rows in &ROWS {
                let c = case(rows, &mut seed)?;
                let g = GpuCase::new(&c, s, a, &dev)?;
                let single = g.run(true, HcPlan::SingleLaunch, false, &ws)?;
                let two = g.run(true, HcPlan::TwoKernel, false, &ws)?;
                let auto = g.run(true, HcPlan::Auto, false, &ws)?;
                let in_place = g.run(true, HcPlan::Auto, true, &ws)?;

                let h_u = hc_combine_only(&g.h, &g.sub, &g.prev_state, HC_STREAMS)?;
                let st_u = hc_state_with_params(&h_u, &g.params)?;
                let x_u = hc_entry(&h_u, &st_u, &g.norm_w, DEFAULT_RMS_EPS)?.to_dtype(a)?;

                let h1 = host(&single.h_new)?;
                let st1 = host(&single.state)?;
                let x1 = host(&single.x)?;
                let st_auto = host(&auto.state)?;
                let x_auto = host(&auto.x)?;
                assert_eq!(h1, host(&h_u)?, "fused h' differs from hc_combine_only");
                assert_eq!(h1, host(&two.h_new)?, "plans disagree on h'");
                assert_eq!(st1, host(&two.state)?, "plans disagree on the state");
                assert_eq!(x1, host(&two.x)?, "plans disagree on x");
                assert_eq!(h1, host(&auto.h_new)?, "auto plan h' differs");
                assert_eq!(st_auto, host(&st_u)?, "fused state differs from hc_state");
                assert_eq!(h1, host(&in_place.h_new)?, "in-place h' differs");
                assert_eq!(st_auto, host(&in_place.state)?, "in-place state differs");
                assert_eq!(x_auto, host(&in_place.x)?, "in-place x differs");
                let dx = max_rel(&x_auto, &host(&x_u)?);
                println!(
                    "fused vs unfused | {s:?}/{a:?} rows={rows:4} | h', state bit-exact | x rel {dx:.2e}"
                );
                assert!(dx <= rel_tol(a), "x rel err vs hc_entry {dx}");
            }
        }
        Ok(())
    }

    #[test]
    fn glm5_route_top8_gpu_matches_reference() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        let mut seed = SEED ^ 0x77;
        for dtype in [DType::F32, DType::F16] {
            let logits = uniform(
                &[ROUTE_ROWS, GLM5_ROUTE_EXPERTS],
                &mut seed,
                ROUTE_LOGIT_SCALE,
                0.0,
            )?
            .to_dtype(dtype)?;
            let bias = uniform(&[GLM5_ROUTE_EXPERTS], &mut seed, ROUTE_BIAS_SCALE, 0.0)?;
            let (w_ref, i_ref) = glm5_route_top8(&logits, &bias, GLM5_ROUTE_SCALE)?;
            let (w, i) = glm5_route_top8(
                &logits.to_device(&dev)?,
                &bias.to_device(&dev)?,
                GLM5_ROUTE_SCALE,
            )?;
            let i_gpu = i.to_device(&Device::Cpu)?.to_vec2::<u32>()?;
            let i_ref = i_ref.to_vec2::<u32>()?;
            let lv = logits.to_dtype(DType::F32)?.to_vec2::<f32>()?;
            let bv = bias.to_vec1::<f32>()?;
            let mut swaps = 0usize;
            for (r, (got, want)) in i_gpu.iter().zip(&i_ref).enumerate() {
                let sel = |e: u32| 1.0f32 / (1.0 + (-lv[r][e as usize]).exp()) + bv[e as usize];
                for (&g, &w) in got.iter().zip(want) {
                    if g != w {
                        swaps += 1;
                        assert!(
                            (sel(g) - sel(w)).abs() <= ROUTE_TIE_TOL,
                            "row {r}: {g} vs {w} not a tie"
                        );
                    }
                }
            }
            let dw = if swaps == 0 {
                max_abs(&host(&w)?, &host(&w_ref)?)
            } else {
                0.0
            };
            println!("route top-8 {dtype:?}: {swaps} near-tie swaps, weight abs err {dw:.2e}");
            assert!(dw <= ROUTE_W_TOL);
        }
        let n = GLM5_ROUTE_EXPERTS;
        let mut tie = vec![-5.0f32; n];
        for v in tie.iter_mut().take(60).skip(50) {
            *v = 4.0;
        }
        let logits = Tensor::from_vec(tie, (1, n), &dev)?;
        let bias = Tensor::zeros(n, DType::F32, &dev)?;
        let (_, i) = glm5_route_top8(&logits, &bias, GLM5_ROUTE_SCALE)?;
        assert_eq!(
            i.to_device(&Device::Cpu)?.to_vec2::<u32>()?[0],
            (50..58).collect::<Vec<u32>>()
        );
        Ok(())
    }

    /// Device time per call of `f`, replayed from a CUDA graph of GRAPH_LAUNCHES calls.
    fn graph_us(dev: &Device, mut f: impl FnMut() -> Result<()>) -> Result<f64> {
        let stream = dev.as_cuda_device()?.cuda_stream();
        f()?;
        stream.synchronize().map_err(candle_core::Error::wrap)?;
        let ctx = stream.context();
        let tracking = ctx.is_event_tracking();
        if tracking {
            unsafe { ctx.disable_event_tracking() };
        }
        stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
            .map_err(candle_core::Error::wrap)?;
        let launched = (0..GRAPH_LAUNCHES).try_for_each(|_| f());
        let graph = stream.end_capture(
            sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
        );
        if tracking {
            unsafe { ctx.enable_event_tracking() };
        }
        launched?;
        let graph = graph
            .map_err(candle_core::Error::wrap)?
            .ok_or_else(|| candle_core::Error::Msg("empty graph".into()))?;
        // The idle clock is 135 MHz: replay long enough for the SM clock to settle before timing.
        let warm = Instant::now();
        while warm.elapsed().as_secs_f64() < GRAPH_WARM_SECS {
            graph.launch().map_err(candle_core::Error::wrap)?;
            stream.synchronize().map_err(candle_core::Error::wrap)?;
        }
        let timing = Some(sys::CUevent_flags::CU_EVENT_DEFAULT);
        let start = stream
            .record_event(timing)
            .map_err(candle_core::Error::wrap)?;
        for _ in 0..GRAPH_REPS {
            graph.launch().map_err(candle_core::Error::wrap)?;
        }
        let end = stream
            .record_event(timing)
            .map_err(candle_core::Error::wrap)?;
        let ms = start.elapsed_ms(&end).map_err(candle_core::Error::wrap)?;
        Ok(f64::from(ms) * 1e3 / (GRAPH_REPS * GRAPH_LAUNCHES) as f64)
    }

    #[test]
    #[ignore]
    fn glm5_hc_gpu_bench() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        let max_rows = ROWS[ROWS.len() - 1];
        let ws = HcWorkspace::new(max_rows, HIDDEN, &dev)?;
        let mut seed = SEED ^ 0xbe;
        let fn_bytes = (HC_STATE_FLOATS * HC_STREAMS * HIDDEN * 4) as f64;
        println!("=== GLM-5.3 mHC boundary on one V100, CUDA-graph replay, us per call ===");
        for (s, a) in [(DType::F16, DType::F16), (DType::F32, DType::F16)] {
            for &rows in &ROWS {
                let c = case(rows, &mut seed)?;
                let g = GpuCase::new(&c, s, a, &dev)?;
                let h2 = Tensor::zeros(g.h.dims(), s, &dev)?;
                let state = Tensor::zeros((rows, HC_STATE_FLOATS), DType::F32, &dev)?;
                let x = Tensor::zeros((rows, HIDDEN), a, &dev)?;
                let boundary = |plan: HcPlan, update: bool| -> Result<f64> {
                    graph_us(&dev, || {
                        hc_boundary_into(
                            &HcBoundaryArgs {
                                h: &g.h,
                                update: update.then_some(HcUpdate {
                                    sub_out: &g.sub,
                                    prev_state: &g.prev_state,
                                    h_new: &h2,
                                }),
                                params: &g.params,
                                state: &state,
                                entry: Some(HcEntry {
                                    x: &x,
                                    norm_w: &g.norm_w,
                                    norm_eps: DEFAULT_RMS_EPS,
                                }),
                                plan,
                            },
                            &ws,
                        )
                    })
                };
                let single = boundary(HcPlan::SingleLaunch, true)?;
                let two = boundary(HcPlan::TwoKernel, true)?;
                let auto = boundary(HcPlan::Auto, true)?;
                let pre_only = boundary(HcPlan::Auto, false)?;
                let combine = graph_us(&dev, || hc_combine_into(&g.h, &g.sub, &g.prev_state, &h2))?;
                let sb = s.size_in_bytes() as f64;
                let ab = a.size_in_bytes() as f64;
                let row_bytes = (HC_STREAMS * HIDDEN) as f64 * sb;
                let must = rows as f64 * (2.0 * row_bytes + 2.0 * HIDDEN as f64 * ab) + fn_bytes;
                println!(
                    "{s:?}/{a:?} M={rows:4} | boundary single {single:8.2} | two-kernel {two:8.2} | auto {auto:8.2} ({:6.1} GB/s) | pre-only {pre_only:8.2} | combine-only {combine:8.2}",
                    must / (auto * 1e-6) / 1e9
                );
            }
        }
        println!("=== sigmoid top-8 router, E={GLM5_ROUTE_EXPERTS} ===");
        let bias =
            uniform(&[GLM5_ROUTE_EXPERTS], &mut seed, ROUTE_BIAS_SCALE, 0.0)?.to_device(&dev)?;
        for &rows in &ROWS {
            let logits = uniform(
                &[rows, GLM5_ROUTE_EXPERTS],
                &mut seed,
                ROUTE_LOGIT_SCALE,
                0.0,
            )?
            .to_device(&dev)?;
            let w = Tensor::zeros((rows, GLM5_ROUTE_TOPK), DType::F32, &dev)?;
            let i = Tensor::zeros((rows, GLM5_ROUTE_TOPK), DType::U32, &dev)?;
            let route = graph_us(&dev, || {
                glm5_route_top8_into(&logits, &bias, GLM5_ROUTE_SCALE, &w, &i)
            })?;
            let t0 = Instant::now();
            for _ in 0..GRAPH_LAUNCHES {
                let _ = glm5_route_top8(&logits, &bias, GLM5_ROUTE_SCALE)?;
            }
            dev.synchronize()?;
            let eager = t0.elapsed().as_secs_f64() * 1e6 / GRAPH_LAUNCHES as f64;
            println!(
                "router M={rows:4} | graph {route:7.2} us | eager allocating call {eager:7.2} us"
            );
        }
        Ok(())
    }
}
