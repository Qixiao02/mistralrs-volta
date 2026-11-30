//! SM70 launches of the GLM-5.3 NVFP4 routed-expert prefill (`cuda/v100/glm5_moe_prefill.cu`): one dispatch, the fused
//! gate/up with the clamped SwiGLU into contiguous sorted activations, and the down projection with fused weighted
//! half2 atomic accumulation into `out` initialized from the shared expert.

use core::ffi::c_void;
use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicBool, Ordering},
        Mutex, OnceLock,
    },
};

use candle_core::{
    cuda_backend::cudarc::driver::{result::stream as cu_stream, sys, DevicePtr},
    DType, Device, DeviceLocation, Result, Storage, Tensor,
};
use mistralrs_quant::QuantMethod;

use crate::models::glm5_next::moe_nvfp4::prefill_plan::{
    dispatch_scratch_len, dispatch_table_len, down_atomic_free_scratch_halves, DispatchTables,
    PrefillPlan, PrefillShape,
};

// The kernels read activation rows as 16-byte vectors.
const X_ALIGN_HALVES: usize = 8;
const U32_BYTES: u64 = 4;
const SLICE_BLOCK_COLS: usize = 128;
const W2_ATOMIC_FREE_ENV: &str = "GLM5_MOE_W2_ATOMIC_FREE";

fn w2_atomic_free_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var(W2_ATOMIC_FREE_ENV)
            .map(|v| v.trim() != "0")
            .unwrap_or(true)
    })
}

mod ffi {
    use core::ffi::c_void;

    /// Index 0/1/2 of the expert arrays is gate/up/down.
    #[repr(C)]
    pub(super) struct Glm5MoePrefillArgs {
        pub(super) x: *const c_void,
        pub(super) weight: [*const u8; 3],
        pub(super) scales: [*const u8; 3],
        pub(super) global_scales: [*const f32; 3],
        pub(super) ids: *const u32,
        pub(super) topk_weights: *const f32,
        pub(super) shared: *const c_void,
        pub(super) expert_counts: *mut i32,
        pub(super) expert_bounds: *mut i32,
        pub(super) tile_offsets: *mut i32,
        pub(super) tile_experts: *mut i32,
        pub(super) sorted_routes: *mut i32,
        pub(super) route_pos: *mut i32,
        pub(super) act: *mut c_void,
        pub(super) out: *mut c_void,
        pub(super) w2_buf: *mut c_void,
        pub(super) slice_buf: *mut f32,
        pub(super) w2_buf_halves: i64,
        pub(super) tokens: i32,
        pub(super) topk: i32,
        pub(super) experts: i32,
        pub(super) hidden: i32,
        pub(super) inter: i32,
        pub(super) gate_up_block_rows: i32,
        pub(super) down_block_rows: i32,
        pub(super) band: i32,
        pub(super) swiglu_limit: f32,
        pub(super) expert_base: i32,
        pub(super) slice_buf_floats: i32,
        pub(super) atomic_free: i32,
    }

    extern "C" {
        pub(super) fn mistralrs_v100_glm5_moe_prefill_supported(hidden: i32, inter: i32) -> bool;
        pub(super) fn mistralrs_v100_glm5_moe_prefill_dispatch(
            args: *const Glm5MoePrefillArgs,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_moe_prefill_gate_up(
            args: *const Glm5MoePrefillArgs,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_moe_prefill_down(
            args: *const Glm5MoePrefillArgs,
            stream: i64,
        ) -> i32;
        #[cfg_attr(not(feature = "nccl"), allow(dead_code))]
        pub(super) fn mistralrs_v100_glm5_moe_prefill_down_band(
            args: *const Glm5MoePrefillArgs,
            col_base: i32,
            cols: i32,
            stream: i64,
        ) -> i32;
        #[cfg_attr(not(feature = "nccl"), allow(dead_code))]
        pub(super) fn mistralrs_v100_glm5_moe_prefill_down_band_shared(
            args: *const Glm5MoePrefillArgs,
            col_base: i32,
            cols: i32,
            stream: i64,
        ) -> i32;
    }
}

struct CachedWorkspace {
    tables: Tensor,
    sorted: Tensor,
    act: Tensor,
}

type PoolMap = Mutex<HashMap<DeviceLocation, Vec<CachedWorkspace>>>;

static WORKSPACE_POOL: OnceLock<PoolMap> = OnceLock::new();

fn workspace_pool() -> &'static PoolMap {
    WORKSPACE_POOL.get_or_init(|| Mutex::new(HashMap::new()))
}

struct CachedW2Scratch {
    route_pos: Tensor,
    w2_out: Tensor,
}

type W2ScratchPoolMap = Mutex<HashMap<DeviceLocation, Vec<CachedW2Scratch>>>;

static W2_SCRATCH_POOL: OnceLock<W2ScratchPoolMap> = OnceLock::new();

fn w2_scratch_pool() -> &'static W2ScratchPoolMap {
    W2_SCRATCH_POOL.get_or_init(|| Mutex::new(HashMap::new()))
}

struct W2ScratchLease {
    loc: DeviceLocation,
    bufs: Option<CachedW2Scratch>,
}

impl W2ScratchLease {
    fn checkout(dev: &Device, routes: usize, hidden: usize) -> Result<Self> {
        let loc = dev.location();
        let w2_elems = down_atomic_free_scratch_halves(routes, hidden);
        let existing = w2_scratch_pool()
            .lock()
            .expect("prefill w2 scratch pool lock")
            .get_mut(&loc)
            .and_then(Vec::pop);
        let bufs = match existing {
            Some(mut b) => {
                if b.route_pos.elem_count() < routes {
                    // Safety: scatter writes route_pos for every route before down reads it.
                    b.route_pos = unsafe { Tensor::empty(routes, DType::U32, dev)? };
                }
                if b.w2_out.elem_count() < w2_elems {
                    // Safety: atomic-free W2 writes active slots before unpermute_sum reads them.
                    b.w2_out = unsafe { Tensor::empty(w2_elems, DType::F16, dev)? };
                }
                b
            }
            None => unsafe {
                CachedW2Scratch {
                    route_pos: Tensor::empty(routes, DType::U32, dev)?,
                    w2_out: Tensor::empty(w2_elems, DType::F16, dev)?,
                }
            },
        };
        Ok(Self {
            loc,
            bufs: Some(bufs),
        })
    }

    fn views(&self, routes: usize, hidden: usize) -> Result<(Tensor, Tensor)> {
        let b = self.bufs.as_ref().expect("leased w2 scratch");
        let w2_elems = down_atomic_free_scratch_halves(routes, hidden);
        Ok((
            b.route_pos.narrow(0, 0, routes)?,
            b.w2_out.narrow(0, 0, w2_elems)?,
        ))
    }
}

impl Drop for W2ScratchLease {
    fn drop(&mut self) {
        if let Some(bufs) = self.bufs.take() {
            if let Ok(mut guard) = w2_scratch_pool().lock() {
                guard.entry(self.loc).or_default().push(bufs);
            }
        }
    }
}

type SlicePoolMap = Mutex<HashMap<DeviceLocation, Vec<Tensor>>>;

static SLICE_POOL: OnceLock<SlicePoolMap> = OnceLock::new();

fn slice_pool() -> &'static SlicePoolMap {
    SLICE_POOL.get_or_init(|| Mutex::new(HashMap::new()))
}

pub(crate) fn purge_prefill_scratch(device: &Device) {
    let loc = device.location();
    if let Some(pool) = WORKSPACE_POOL.get() {
        if let Ok(mut guard) = pool.lock() {
            guard.remove(&loc);
        }
    }
    if let Some(pool) = W2_SCRATCH_POOL.get() {
        if let Ok(mut guard) = pool.lock() {
            guard.remove(&loc);
        }
    }
    if let Some(pool) = SLICE_POOL.get() {
        if let Ok(mut guard) = pool.lock() {
            guard.remove(&loc);
        }
    }
}

fn required_slice_floats(tokens: usize, cols: usize) -> usize {
    tokens.saturating_mul(cols.next_multiple_of(SLICE_BLOCK_COLS))
}

struct SliceLease {
    loc: DeviceLocation,
    buf: Option<Tensor>,
    dirty: AtomicBool,
}

impl SliceLease {
    fn checkout(dev: &Device, tokens: usize, cols: usize) -> Result<Self> {
        let loc = dev.location();
        let need = required_slice_floats(tokens, cols);
        let existing = slice_pool()
            .lock()
            .expect("prefill slice pool lock")
            .get_mut(&loc)
            .and_then(Vec::pop);
        let buf = match existing {
            Some(buf) if buf.elem_count() >= need => buf,
            _ => Tensor::zeros(need, DType::F32, dev)?,
        };
        Ok(Self {
            loc,
            buf: Some(buf),
            dirty: AtomicBool::new(false),
        })
    }

    fn tensor(&self) -> &Tensor {
        self.buf.as_ref().expect("leased slice_buf")
    }

    fn mark_dirty(&self) {
        self.dirty.store(true, Ordering::Relaxed);
    }

    fn mark_clean(&self) {
        self.dirty.store(false, Ordering::Relaxed);
    }
}

impl Drop for SliceLease {
    fn drop(&mut self) {
        if !self.dirty.load(Ordering::Relaxed) {
            if let Some(buf) = self.buf.take() {
                if let Ok(mut guard) = slice_pool().lock() {
                    guard.entry(self.loc).or_default().push(buf);
                }
            }
        }
    }
}

pub(crate) struct WorkspaceLease {
    loc: DeviceLocation,
    ws: Option<CachedWorkspace>,
}

impl WorkspaceLease {
    pub(crate) fn checkout(dev: &Device, shape: &PrefillShape) -> Result<Self> {
        let loc = dev.location();
        let tables_len = dispatch_scratch_len(shape.routes(), shape.experts);
        let routes = shape.routes();
        let act_elems = routes * shape.inter;

        let existing = workspace_pool()
            .lock()
            .expect("prefill workspace pool lock")
            .get_mut(&loc)
            .and_then(Vec::pop);

        let ws = match existing {
            Some(mut ws) => {
                if ws.tables.elem_count() < tables_len {
                    // Safety: dispatch writes all active table entries before reading them.
                    ws.tables = unsafe { Tensor::empty(tables_len, DType::U32, dev)? };
                }
                if ws.sorted.elem_count() < routes {
                    // Safety: scatter writes all route entries before reading them.
                    ws.sorted = unsafe { Tensor::empty(routes, DType::U32, dev)? };
                }
                if ws.act.elem_count() < act_elems {
                    // Safety: gate/up writes all sorted route rows before down reads them.
                    ws.act = unsafe { Tensor::empty(act_elems, DType::F16, dev)? };
                }
                ws
            }
            None => unsafe {
                CachedWorkspace {
                    tables: Tensor::empty(tables_len, DType::U32, dev)?,
                    sorted: Tensor::empty(routes, DType::U32, dev)?,
                    act: Tensor::empty(act_elems, DType::F16, dev)?,
                }
            },
        };
        Ok(Self { loc, ws: Some(ws) })
    }

    pub(crate) fn views(&self, shape: &PrefillShape) -> Result<(Tensor, Tensor, Tensor)> {
        let ws = self.ws.as_ref().expect("leased workspace");
        let tables_len = dispatch_scratch_len(shape.routes(), shape.experts);
        let routes = shape.routes();
        let act_elems = routes * shape.inter;
        Ok((
            ws.tables.narrow(0, 0, tables_len)?,
            ws.sorted.narrow(0, 0, routes)?,
            ws.act
                .narrow(0, 0, act_elems)?
                .reshape((routes, shape.inter))?,
        ))
    }
}

impl Drop for WorkspaceLease {
    fn drop(&mut self) {
        if let Some(ws) = self.ws.take() {
            if let Ok(mut guard) = workspace_pool().lock() {
                guard.entry(self.loc).or_default().push(ws);
            }
        }
    }
}

fn is_capturing(device: &Device) -> bool {
    let Ok(cuda) = device.as_cuda_device() else {
        return false;
    };
    let status = unsafe { cu_stream::is_capturing(cuda.cuda_stream().cu_stream()) };
    !matches!(
        status,
        Ok(sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE)
    )
}

fn dev_ptr(t: &Tensor) -> Result<u64> {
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
        DType::U8 => ptr!(u8),
        DType::F8E4M3 => ptr!(float8::F8E4M3),
        other => candle_core::bail!("unsupported dtype {other:?} for a raw device pointer"),
    })
}

/// A buffer made for one stage, kept alive by an open graph capture.
fn call_ptr(t: &Tensor) -> Result<u64> {
    mistralrs_quant::v100_retain_capture_tensors([t])?;
    dev_ptr(t)
}

fn stream(device: &Device) -> Result<i64> {
    let s = device.as_cuda_device()?.cuda_stream();
    s.context()
        .bind_to_thread()
        .map_err(candle_core::Error::wrap)?;
    Ok(s.cu_stream() as i64)
}

fn fast_path(device: &Device) -> bool {
    device.is_cuda() && crate::v100::enabled()
}

fn check(status: i32, what: &str) -> Result<()> {
    if status != 0 {
        candle_core::bail!("v100 GLM-5.3 NVFP4 prefill {what} failed with CUDA status {status}");
    }
    Ok(())
}

fn f16_rows(x: &Tensor) -> Result<Tensor> {
    let x = x.to_dtype(DType::F16)?.contiguous()?;
    if x.layout().start_offset().is_multiple_of(X_ALIGN_HALVES) {
        Ok(x)
    } else {
        x.copy()
    }
}

/// Device pointers of the gate, up and down stacks: lane-major `weight [e, n, k / 2]`, `scales [e, n, k / 16]` e4m3
/// and `global_scales [e, n]` f32.
struct StackPtrs {
    weight: [*const u8; 3],
    scales: [*const u8; 3],
    global_scales: [*const f32; 3],
    experts: usize,
    inter: usize,
}

/// The routed experts' stacks checked against `hidden`; `None` when a layer does not expose lane-major NVFP4 tensors.
fn stack_ptrs(
    gate: &dyn QuantMethod,
    up: &dyn QuantMethod,
    down: &dyn QuantMethod,
    hidden: usize,
) -> Result<Option<StackPtrs>> {
    let (Some(gate), Some(up), Some(down)) = (
        gate.v100_nvfp4_experts(),
        up.v100_nvfp4_experts(),
        down.v100_nvfp4_experts(),
    ) else {
        return Ok(None);
    };
    let (experts, inter, gate_k) = gate.0.dims3()?;
    let (down_experts, down_n, down_k) = down.0.dims3()?;
    if gate_k * 2 != hidden
        || up.0.dims() != gate.0.dims()
        || down_experts != experts
        || down_n != hidden
        || down_k * 2 != inter
    {
        candle_core::bail!(
            "GLM-5.3 NVFP4 experts gate {:?} / up {:?} / down {:?} do not fit hidden {hidden}",
            gate.0.dims(),
            up.0.dims(),
            down.0.dims()
        );
    }
    let mut ptrs = StackPtrs {
        weight: [std::ptr::null(); 3],
        scales: [std::ptr::null(); 3],
        global_scales: [std::ptr::null(); 3],
        experts,
        inter,
    };
    for (i, (weight, scales, global_scales)) in [gate, up, down].into_iter().enumerate() {
        ptrs.weight[i] = dev_ptr(weight)? as *const u8;
        ptrs.scales[i] = dev_ptr(scales)? as *const u8;
        ptrs.global_scales[i] = dev_ptr(global_scales)? as *const f32;
    }
    Ok(Some(ptrs))
}

/// One GLM prefill MoE call: the expert stacks, `x [tokens, hidden]`, `ids` u32 and `weights` f32 `[tokens, topk]`, and
/// the shared expert output `[tokens, hidden]` added with the routed sum.
pub struct Glm5MoePrefill<'a> {
    pub gate: &'a dyn QuantMethod,
    pub up: &'a dyn QuantMethod,
    pub down: &'a dyn QuantMethod,
    pub x: &'a Tensor,
    pub ids: &'a Tensor,
    pub weights: &'a Tensor,
    pub shared: &'a Tensor,
    pub swiglu_limit: f32,
    pub expert_base: usize,
}

/// The f16 buffers a stage reads or writes; one it does not touch gets a null pointer.
#[derive(Default)]
struct Buffers<'a> {
    act: Option<&'a Tensor>,
    out: Option<&'a Tensor>,
}

#[cfg_attr(not(feature = "nccl"), allow(dead_code))]
pub struct DownBand<'a> {
    pub act: &'a Tensor,
    pub band_io: &'a Tensor,
    pub col_base: usize,
    pub cols: usize,
}

/// One prefill pass of the routed experts in its three stages: [`Self::dispatch`] sorts the routes by expert once, then
/// [`Self::gate_up`] and [`Self::down`] both run over that sorted order.
pub struct PrefillPass {
    pub shape: PrefillShape,
    pub plan: PrefillPlan,
    /// The dispatch's u32 tables, laid out as [`DispatchTables`] says, followed by `tile_experts`.
    pub tables: Tensor,
    /// The flat route indices `[tokens * topk]` u32, grouped by expert.
    pub sorted: Tensor,
    route_pos: Option<Tensor>,
    w2_buf: Option<Tensor>,
    slice_buf: Option<Tensor>,
    _w2_lease: Option<W2ScratchLease>,
    _slice_lease: Option<SliceLease>,
    atomic_free: bool,
    x: Tensor,
    ids: Tensor,
    weights: Tensor,
    shared: Tensor,
    stacks: StackPtrs,
    swiglu_limit: f32,
    expert_base: usize,
    stream: i64,
}

impl PrefillPass {
    /// `None` off the SM70 fast path and for stacks or shapes the kernels don't take; `plan` defaults to the shape's.
    pub fn new(m: &Glm5MoePrefill<'_>, plan: Option<&PrefillPlan>) -> Result<Option<Self>> {
        Self::build(m, plan, None)
    }

    pub(crate) fn build(
        m: &Glm5MoePrefill<'_>,
        plan: Option<&PrefillPlan>,
        leased: Option<(Tensor, Tensor)>,
    ) -> Result<Option<Self>> {
        Self::build_inner(m, plan, leased, w2_atomic_free_enabled())
    }

    #[cfg(test)]
    pub(crate) fn with_atomic_free(
        m: &Glm5MoePrefill<'_>,
        plan: Option<&PrefillPlan>,
        atomic_free: bool,
    ) -> Result<Option<Self>> {
        Self::build_inner(m, plan, None, atomic_free)
    }

    fn build_inner(
        m: &Glm5MoePrefill<'_>,
        plan: Option<&PrefillPlan>,
        leased: Option<(Tensor, Tensor)>,
        atomic_free: bool,
    ) -> Result<Option<Self>> {
        let (tokens, hidden) = m.x.dims2()?;
        let (id_tokens, topk) = m.ids.dims2()?;
        let dev = m.x.device();
        if !fast_path(dev) || m.ids.dtype() != DType::U32 {
            return Ok(None);
        }
        let Some(stacks) = stack_ptrs(m.gate, m.up, m.down, hidden)? else {
            return Ok(None);
        };
        if id_tokens != tokens
            || m.weights.dims() != m.ids.dims()
            || m.shared.dims() != [tokens, hidden]
        {
            candle_core::bail!(
                "GLM-5.3 NVFP4 prefill got x {:?}, routes {:?} / {:?}, shared {:?}",
                m.x.dims(),
                m.ids.dims(),
                m.weights.dims(),
                m.shared.dims()
            );
        }
        let shape = PrefillShape {
            tokens,
            topk,
            experts: stacks.experts,
            hidden,
            inter: stacks.inter,
        };
        let kernel_supported = unsafe {
            ffi::mistralrs_v100_glm5_moe_prefill_supported(hidden as i32, stacks.inter as i32)
        };
        if !shape.supported() || !kernel_supported {
            return Ok(None);
        }
        let capturing = is_capturing(dev);
        let (tables, sorted) = match leased {
            Some((tables, sorted)) => (tables, sorted),
            None => unsafe {
                // Safety: dispatch writes every active table entry and sorted slot before a kernel reads them.
                (
                    Tensor::empty(
                        dispatch_scratch_len(shape.routes(), shape.experts),
                        DType::U32,
                        dev,
                    )?,
                    Tensor::empty(shape.routes(), DType::U32, dev)?,
                )
            },
        };
        let (route_pos, w2_buf, w2_lease) = if !atomic_free {
            (None, None, None)
        } else if capturing {
            let rp = unsafe { Tensor::empty(shape.routes(), DType::U32, dev)? };
            let wb = unsafe {
                Tensor::empty(
                    down_atomic_free_scratch_halves(shape.routes(), shape.hidden),
                    DType::F16,
                    dev,
                )?
            };
            (Some(rp), Some(wb), None)
        } else {
            let lease = W2ScratchLease::checkout(dev, shape.routes(), shape.hidden)?;
            let (rp, wb) = lease.views(shape.routes(), shape.hidden)?;
            (Some(rp), Some(wb), Some(lease))
        };
        let (slice_buf, slice_lease) = if atomic_free {
            (None, None)
        } else if capturing {
            let sb = Tensor::zeros(
                required_slice_floats(shape.tokens, shape.hidden),
                DType::F32,
                dev,
            )?;
            (Some(sb), None)
        } else {
            let lease = SliceLease::checkout(dev, shape.tokens, shape.hidden)?;
            let sb = lease.tensor().clone();
            (Some(sb), Some(lease))
        };
        let pass = Self {
            shape,
            plan: plan.copied().unwrap_or_else(|| PrefillPlan::new(&shape)),
            tables,
            sorted,
            route_pos,
            w2_buf,
            slice_buf,
            _w2_lease: w2_lease,
            _slice_lease: slice_lease,
            atomic_free,
            x: f16_rows(m.x)?,
            ids: m.ids.contiguous()?,
            weights: m.weights.to_dtype(DType::F32)?.contiguous()?,
            shared: m.shared.to_dtype(DType::F16)?.contiguous()?,
            stacks,
            swiglu_limit: m.swiglu_limit,
            expert_base: m.expert_base,
            stream: stream(dev)?,
        };
        mistralrs_quant::v100_retain_capture_tensors([
            &pass.x,
            &pass.ids,
            &pass.weights,
            &pass.shared,
            &pass.tables,
            &pass.sorted,
        ])?;
        if let Some(buf) = &pass.route_pos {
            mistralrs_quant::v100_retain_capture_tensors([buf])?;
        }
        if let Some(buf) = &pass.w2_buf {
            mistralrs_quant::v100_retain_capture_tensors([buf])?;
        }
        if let Some(buf) = &pass.slice_buf {
            mistralrs_quant::v100_retain_capture_tensors([buf])?;
        }
        Ok(Some(pass))
    }

    /// Uninitialized `[rows, cols]` f16 that the stage making it must fill before anything reads it.
    unsafe fn scratch(&self, rows: usize, cols: usize, what: &str) -> Result<Tensor> {
        Tensor::empty((rows, cols), DType::F16, self.x.device()).map_err(|error| {
            error.context(format!(
                "GLM-5.3 NVFP4 prefill {what} allocation: {rows} x {cols} f16 for {} tokens",
                self.shape.tokens
            ))
        })
    }

    fn args(&self, buffers: &Buffers<'_>) -> Result<ffi::Glm5MoePrefillArgs> {
        let tables = DispatchTables::new(self.shape.experts);
        let base = dev_ptr(&self.tables)?;
        let table = |entry: usize| (base + entry as u64 * U32_BYTES) as *mut i32;
        let buffer = |t: Option<&Tensor>| t.map_or(Ok(0), call_ptr);
        let route_pos = match &self.route_pos {
            Some(buf) => dev_ptr(buf)? as *mut i32,
            None => std::ptr::null_mut(),
        };
        let (w2_buf, w2_buf_halves) = match &self.w2_buf {
            Some(buf) => (dev_ptr(buf)? as *mut c_void, buf.elem_count() as i64),
            None => (std::ptr::null_mut(), 0),
        };
        let (slice_buf, slice_buf_floats) = match &self.slice_buf {
            Some(buf) => (
                dev_ptr(buf)? as *mut f32,
                i32::try_from(buf.elem_count()).unwrap_or(i32::MAX),
            ),
            None => (std::ptr::null_mut(), 0),
        };
        Ok(ffi::Glm5MoePrefillArgs {
            x: dev_ptr(&self.x)? as *const c_void,
            weight: self.stacks.weight,
            scales: self.stacks.scales,
            global_scales: self.stacks.global_scales,
            ids: dev_ptr(&self.ids)? as *const u32,
            topk_weights: dev_ptr(&self.weights)? as *const f32,
            shared: dev_ptr(&self.shared)? as *const c_void,
            expert_counts: table(tables.counts),
            expert_bounds: table(tables.bounds),
            tile_offsets: table(tables.gate_up_tiles),
            tile_experts: table(dispatch_table_len(self.shape.experts)),
            sorted_routes: dev_ptr(&self.sorted)? as *mut i32,
            route_pos,
            act: buffer(buffers.act)? as *mut c_void,
            out: buffer(buffers.out)? as *mut c_void,
            w2_buf,
            slice_buf,
            w2_buf_halves,
            tokens: self.shape.tokens as i32,
            topk: self.shape.topk as i32,
            experts: self.shape.experts as i32,
            hidden: self.shape.hidden as i32,
            inter: self.shape.inter as i32,
            gate_up_block_rows: self.plan.gate_up_block_rows.rows() as i32,
            down_block_rows: self.plan.down_block_rows.rows() as i32,
            band: self.plan.band_cols() as i32,
            swiglu_limit: self.swiglu_limit,
            expert_base: self.expert_base as i32,
            slice_buf_floats,
            atomic_free: i32::from(self.atomic_free),
        })
    }

    /// Sorts the routes by expert into `sorted` and fills `tables`; the other stages run over what it leaves.
    pub fn dispatch(&self) -> Result<()> {
        let args = self.args(&Buffers::default())?;
        check(
            unsafe { ffi::mistralrs_v100_glm5_moe_prefill_dispatch(&args, self.stream) },
            "dispatch",
        )
    }

    pub(crate) fn gate_up_into(&self, act: &Tensor) -> Result<()> {
        let args = self.args(&Buffers {
            act: Some(act),
            out: None,
        })?;
        check(
            unsafe { ffi::mistralrs_v100_glm5_moe_prefill_gate_up(&args, self.stream) },
            "gate/up",
        )
    }

    /// The clamped SwiGLU of every sorted route's gate and up projections, `[tokens * topk, inter]` f16 in `sorted` order.
    pub fn gate_up(&self) -> Result<Tensor> {
        // Safety: the gate/up launch writes every sorted route row.
        let act = unsafe { self.scratch(self.shape.routes(), self.shape.inter, "activation")? };
        self.gate_up_into(&act)?;
        Ok(act)
    }

    /// `sum_k weights[t, k] * down(act_sorted[row]) + shared[t]` as `[tokens, hidden]` f16 for sorted `act`
    /// of `tokens * topk` rows of `inter`.
    pub fn down(&self, act: &Tensor) -> Result<Tensor> {
        let s = &self.shape;
        let act = f16_rows(&act.reshape((s.routes(), s.inter))?)?;
        // Safety: `launch_down` initializes every element of `out` from `shared` before accumulating routed projections.
        let out = unsafe { self.scratch(s.tokens, s.hidden, "output")? };
        self.down_into(&act, &out)?;
        Ok(out)
    }

    pub fn down_into(&self, act: &Tensor, out: &Tensor) -> Result<()> {
        let s = &self.shape;
        let act = f16_rows(&act.reshape((s.routes(), s.inter))?)?;
        let args = self.args(&Buffers {
            act: Some(&act),
            out: Some(out),
        })?;
        if let Some(lease) = &self._slice_lease {
            lease.mark_dirty();
        }
        check(
            unsafe { ffi::mistralrs_v100_glm5_moe_prefill_down(&args, self.stream) },
            "down",
        )?;
        if let Some(lease) = &self._slice_lease {
            lease.mark_clean();
        }
        Ok(())
    }

    #[cfg_attr(not(feature = "nccl"), allow(dead_code))]
    pub fn down_band_into(&self, b: &DownBand<'_>) -> Result<()> {
        let act = f16_rows(&b.act.reshape((self.shape.routes(), self.shape.inter))?)?;
        let mut args = self.args(&Buffers {
            act: Some(&act),
            out: Some(b.band_io),
        })?;
        args.band = b.cols as i32;
        if let Some(lease) = &self._slice_lease {
            lease.mark_dirty();
        }
        let status = unsafe {
            ffi::mistralrs_v100_glm5_moe_prefill_down_band(
                &args,
                b.col_base as i32,
                b.cols as i32,
                self.stream,
            )
        };
        check(status, "down band")?;
        if let Some(lease) = &self._slice_lease {
            lease.mark_clean();
        }
        Ok(())
    }

    #[cfg_attr(not(feature = "nccl"), allow(dead_code))]
    pub fn down_band_from_shared_into(&self, b: &DownBand<'_>) -> Result<()> {
        let act = f16_rows(&b.act.reshape((self.shape.routes(), self.shape.inter))?)?;
        let mut args = self.args(&Buffers {
            act: Some(&act),
            out: Some(b.band_io),
        })?;
        args.band = b.cols as i32;
        if let Some(lease) = &self._slice_lease {
            lease.mark_dirty();
        }
        let status = unsafe {
            ffi::mistralrs_v100_glm5_moe_prefill_down_band_shared(
                &args,
                b.col_base as i32,
                b.cols as i32,
                self.stream,
            )
        };
        check(status, "down band shared")?;
        if let Some(lease) = &self._slice_lease {
            lease.mark_clean();
        }
        Ok(())
    }

    /// Safety: `out_ptr` must address `self.shape.tokens * cols` aligned F16 elements on `self.stream`'s device.
    #[cfg_attr(not(feature = "nccl"), allow(dead_code))]
    pub unsafe fn down_band_from_shared_into_raw(
        &self,
        act: &Tensor,
        out_ptr: u64,
        col_base: usize,
        cols: usize,
    ) -> Result<()> {
        let act = f16_rows(&act.reshape((self.shape.routes(), self.shape.inter))?)?;
        let mut args = self.args(&Buffers {
            act: Some(&act),
            out: None,
        })?;
        args.out = out_ptr as *mut c_void;
        args.band = cols as i32;
        if let Some(lease) = &self._slice_lease {
            lease.mark_dirty();
        }
        let status = ffi::mistralrs_v100_glm5_moe_prefill_down_band_shared(
            &args,
            col_base as i32,
            cols as i32,
            self.stream,
        );
        check(status, "down band shared raw")?;
        if let Some(lease) = &self._slice_lease {
            lease.mark_clean();
        }
        Ok(())
    }
}

/// `sum_k weights[t, k] * down(swiglu(gate(x_t), up(x_t))) + shared[t]` for any number of routes as `[tokens, hidden]`
/// f16; `None` off SM70 or for stacks or shapes the kernels don't take.
pub fn moe_prefill(m: &Glm5MoePrefill<'_>) -> Result<Option<Tensor>> {
    moe_prefill_with(m, None)
}

/// [`moe_prefill`] on the tile height and band of `plan` instead of the ones the shape picks.
pub fn moe_prefill_with(
    m: &Glm5MoePrefill<'_>,
    plan: Option<&PrefillPlan>,
) -> Result<Option<Tensor>> {
    let dev = m.x.device();
    if is_capturing(dev) {
        let Some(pass) = PrefillPass::new(m, plan)? else {
            return Ok(None);
        };
        pass.dispatch()?;
        let act = pass.gate_up()?;
        return pass.down(&act).map(Some);
    }
    let (tokens, hidden) = m.x.dims2()?;
    let (_, topk) = m.ids.dims2()?;
    if !fast_path(dev) || m.ids.dtype() != DType::U32 {
        return Ok(None);
    }
    let Some(stacks) = stack_ptrs(m.gate, m.up, m.down, hidden)? else {
        return Ok(None);
    };
    let probe_shape = PrefillShape {
        tokens,
        topk,
        experts: stacks.experts,
        hidden,
        inter: stacks.inter,
    };
    if !probe_shape.supported() {
        return Ok(None);
    }
    let lease = WorkspaceLease::checkout(dev, &probe_shape)?;
    let (tables, sorted, act) = lease.views(&probe_shape)?;
    let Some(pass) = PrefillPass::build(m, plan, Some((tables, sorted)))? else {
        return Ok(None);
    };
    pass.dispatch()?;
    pass.gate_up_into(&act)?;
    pass.down(&act).map(Some)
}
