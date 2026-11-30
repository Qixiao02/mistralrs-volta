mod dense;
#[path = "q4_chunks.rs"]
mod q4_chunks;

use super::{
    dsv41_dense,
    host_experts::{raw, HostPageChoice, HostPlane, Plane},
};
use std::{
    collections::HashMap,
    ffi::c_void,
    io::Write,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex, Weak,
    },
};

use candle_core::{
    cuda::cudarc::driver::{sys::CUstream, DevicePtr, DevicePtrMut, DeviceRepr},
    CudaStorage, DType, Device, Error, Result, Shape, Storage, Tensor, WithDType,
};
use half::f16;

use crate::gguf::{
    archive::{GgufDType, GgufExpertRows, MappedExpertRows},
    capability::{
        DenseGemv, DenseKernel, DensePrefill, ExpertCopy, ExpertSchedule, ExpertSlab, IqPolicy,
        IqReplay, IqRole, MoeSchedule, TileGemm,
    },
    host_pages::HostPages,
    packed::PackedWeight,
    residency::ExpertResidency,
};

use candle_core::cuda::cudarc::{
    cublas::{sys as blas_sys, CudaBlas},
    driver::{result as driver_result, sys, CudaContext, CudaEvent, CudaSlice, CudaStream},
};

const DEQUANT_BYTES: usize = 4 * 1024 * 1024;
const BLAS_BYTES: usize = 4 * 1024 * 1024;
const SLAB_ROWS: usize = 256;
const STABLE_DENSE_PREFILL_ROWS: usize = 512;
const STABLE_ATTN_OUTPUT_ENV: &str = "MISTRALRS_V100_DSV41_STABLE_ATTN_OUTPUT_PREFILL";
const STABLE_SHARED_EXPERT_ENV: &str = "MISTRALRS_V100_DSV41_STABLE_SHARED_EXPERT_PREFILL";
// F16 decode of a dense weight for the prefill HGEMM; every TP4 projection of the 27B models fits in one slab.
const PREFILL_BYTES: usize = 64 * 1024 * 1024;
// F16 copy of a routed expert stack; a TP4 Flash-Next stack (512 x 160 x 2560, 400 MiB) goes through in one group, since
// every group decodes and launches over the whole call's routes.
const EXPERT_PREFILL_BYTES: usize = 448 * 1024 * 1024;
const COMPACT_EXPERT_PREFILL_BYTES: usize = 16 * 1024 * 1024;
const COMPACT_EXPERT_WORKSPACE_MIB_ENV: &str = "MISTRALRS_V100_DSV41_EXPERT_WORKSPACE_MIB";
const RESIDENT_EXPERT_OVERLAP_ENV: &str = "MISTRALRS_V100_DSV41_RESIDENT_EXPERT_OVERLAP";
const RESIDENT_EXPERT_COMPACT_GRID_ENV: &str = "MISTRALRS_V100_DSV41_RESIDENT_EXPERT_COMPACT_GRID";
const RESIDENT_WHOLE_EXPERT_OVERLAP_ENV: &str =
    "MISTRALRS_V100_DSV41_RESIDENT_WHOLE_EXPERT_OVERLAP";
const RESIDENT_WIDE192_GATE_UP_ENV: &str = "MISTRALRS_V100_DSV41_RESIDENT_WIDE192_GATE_UP";
const RESIDENT_PACKED_B64_ENV: &str = "MISTRALRS_V100_DSV41_RESIDENT_PACKED_B64";
const RESIDENT_PACKED_B128_ENV: &str = "MISTRALRS_V100_DSV41_RESIDENT_PACKED_B128";
const RESIDENT_PACKED_B192_ENV: &str = "MISTRALRS_V100_DSV41_RESIDENT_PACKED_B192";
const RESIDENT_PACKED_TAIL_ENV: &str = "MISTRALRS_V100_DSV41_RESIDENT_PACKED_TAIL";
const RESIDENT_PACKED_GLU_ENV: &str = "MISTRALRS_V100_DSV41_RESIDENT_PACKED_GLU";
const RESIDENT_PACKED_ROWS_B64: i32 = 64;
const RESIDENT_PACKED_ROWS_B128: i32 = 128;
const RESIDENT_PACKED_ROWS_B192: i32 = 192;
const WIDE192_GATE_UP_TYPES: [i32; 2] = [17, 29];
const WIDE192_GATE_UP_N: i32 = 576;
const WIDE192_GATE_UP_K: i32 = 5120;
const WIDE192_GATE_UP_MIN_TOKENS: i32 = 768;
const WIDE192_GATE_UP_TOPK: i32 = 6;
const RESIDENT_PACKED_TOKENS: i32 = 4096;
const RESIDENT_PACKED_SP_LOCAL_TOKENS: i32 = 512;
const RESIDENT_PACKED_TAIL_MIN_TOKENS: i32 = 9;
const RESIDENT_PACKED_EXPERTS: i32 = 384;
const RESIDENT_PACKED_TOPK: i32 = 6;
const RESIDENT_UPLOAD_EXPERTS: usize = 16;
const RESIDENT_PACKED_GATE_UP: (i32, i32, i32) = (576, 5120, 1);
const RESIDENT_PACKED_GATE_UP_TP8: (i32, i32, i32) = (288, 5120, 1);
const RESIDENT_PACKED_GATE_UP_ROWS: [i32; 5] = [256, 288, 512, 576, 768];
const RESIDENT_PACKED_GATE_UP_K: i32 = 5120;
const RESIDENT_PACKED_DOWN: (i32, i32, i32) = (1280, 2304, RESIDENT_PACKED_TOPK);
const RESIDENT_PACKED_DOWN_TP8: (i32, i32, i32) = (640, 2304, RESIDENT_PACKED_TOPK);
const RESIDENT_PACKED_BLOCK_DOWN_ROWS: i32 = 5120;
const RESIDENT_PACKED_BLOCK_DOWN_K: [i32; 3] = [256, 512, 768];
const MIB_BYTES: usize = 1024 * 1024;
const MAX_COMPACT_EXPERT_WORKSPACE_MIB: usize = 128;
const COMPACT_POOL_RETAIN_BYTES: usize = 0;
/// The tile kernels read activations 16 bytes at a time.
const ACTIVATION_ALIGN_HALVES: usize = 8;
static BENCH_REFERENCE: AtomicBool = AtomicBool::new(false);
static COMPACT_GRID_REPORTED: AtomicBool = AtomicBool::new(false);
static WHOLE_OVERLAP_REPORTED: AtomicBool = AtomicBool::new(false);
static WIDE192_GATE_UP_REPORTED: AtomicBool = AtomicBool::new(false);
static PACKED_B64_GATE_UP_REPORTED: AtomicBool = AtomicBool::new(false);
static PACKED_B64_DOWN_REPORTED: AtomicBool = AtomicBool::new(false);
static PACKED_B128_GATE_UP_REPORTED: AtomicBool = AtomicBool::new(false);
static PACKED_B128_DOWN_REPORTED: AtomicBool = AtomicBool::new(false);
static PACKED_B192_GATE_UP_REPORTED: AtomicBool = AtomicBool::new(false);
static PACKED_B192_DOWN_REPORTED: AtomicBool = AtomicBool::new(false);
static PACKED_TAIL_GATE_UP_REPORTED: AtomicBool = AtomicBool::new(false);
static PACKED_TAIL_DOWN_REPORTED: AtomicBool = AtomicBool::new(false);
static PACKED_GLU_REPORTED: AtomicBool = AtomicBool::new(false);
const MMA_DENSE_ROWS: usize = 8;
const MMA_MAX_ROUTES: usize = 65_535;
const PACKED_ROWS: usize = crate::gguf::packed::TILE_ROWS;
const MMA_SPLITS: usize = 8;
const MMA_SPLIT_MIN_K: usize = 1024;
const MMA_MIN_BLOCKS: usize = 160;

#[doc(hidden)]
pub fn benchmark_reference(enabled: bool) {
    BENCH_REFERENCE.store(enabled, Ordering::Release);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Backend {
    Reference,
    TensorCore,
}

#[derive(Debug)]
pub(crate) struct Context {
    lanes: Mutex<HashMap<(usize, usize), Weak<DenseLane>>>,
    policy: IqPolicy,
    q4_chunks_budget: q4_chunks::Budget,
    host_pages: HostPageChoice,
}

struct DenseState {
    blas: CudaBlas,
    decoded: CudaSlice<f32>,
    workspace: CudaSlice<u8>,
    capture: Option<dense::CaptureLane>,
    wide_decoded: Option<CudaSlice<f32>>,
    /// Counters and partials of the split dense GEMV; its kernel leaves the counters zeroed after every call.
    split: CudaSlice<u32>,
    /// Sized at load for the largest prefill slab of this lane's weights, so captured calls keep its address.
    prefill: Option<CudaSlice<f16>>,
    resident_prefill: Option<CudaSlice<f16>>,
    packed_prefill: Option<CudaSlice<u8>>,
    /// Made at load with the first expert slab.
    moe: Option<MoeStreams>,
}

/// Slab regions a pipelined MoE call cycles through (`kMoeRegions` in v100_gguf_iq.cu).
const MOE_REGIONS: usize = 3;

/// `GgufMoeStreams` in v100_gguf_iq.cu.
#[repr(C)]
struct MoeHandles {
    gemm: CUstream,
    fork: sys::CUevent,
    decoded: [sys::CUevent; MOE_REGIONS],
    multiplied: [sys::CUevent; MOE_REGIONS],
}

#[repr(C)]
struct ExpertOverlap {
    workspace: *mut c_void,
    bytes: u64,
    streams: *const MoeHandles,
    compact_grid: i32,
    groups: i32,
}

/// The GEMM stream and events of a lane's pipelined MoE calls; the GEMMs run at the context's greatest stream priority.
/// The stream stays outside cudarc's stream count, so making it leaves the context's event tracking as it was; the
/// kernels order its work against the lane's stream by the events.
struct MoeStreams {
    context: Arc<CudaContext>,
    gemm: CUstream,
    fork: CudaEvent,
    decoded: [CudaEvent; MOE_REGIONS],
    multiplied: [CudaEvent; MOE_REGIONS],
}

// Safety: the stream is a driver handle any thread may use with the context bound, as cudarc's own streams are.
unsafe impl Send for MoeStreams {}

impl MoeStreams {
    fn new(context: &Arc<CudaContext>) -> Result<Self> {
        let event = || {
            context
                .new_event(Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING))
                .map_err(Error::wrap)
        };
        let events = || -> Result<[CudaEvent; MOE_REGIONS]> { Ok([event()?, event()?, event()?]) };
        let (fork, decoded, multiplied) = (event()?, events()?, events()?);
        context.bind_to_thread().map_err(Error::wrap)?;
        let (_, greatest) = driver_result::stream::get_priority_range().map_err(Error::wrap)?;
        let gemm = driver_result::stream::create_with_priority(
            driver_result::stream::StreamKind::NonBlocking,
            greatest,
        )
        .map_err(Error::wrap)?;
        Ok(Self {
            context: context.clone(),
            gemm,
            fork,
            decoded,
            multiplied,
        })
    }

    fn handles(&self) -> MoeHandles {
        let raw = |events: &[CudaEvent; MOE_REGIONS]| events.each_ref().map(CudaEvent::cu_event);
        MoeHandles {
            gemm: self.gemm,
            fork: self.fork.cu_event(),
            decoded: raw(&self.decoded),
            multiplied: raw(&self.multiplied),
        }
    }
}

impl Drop for MoeStreams {
    fn drop(&mut self) {
        // Work still queued on the stream completes before its resources go.
        let destroyed = self
            .context
            .bind_to_thread()
            .and_then(|()| unsafe { driver_result::stream::destroy(self.gemm) });
        if let Err(error) = destroyed {
            tracing::error!("V100 GGUF MoE GEMM stream teardown failed: {error}");
        }
    }
}

struct DenseLane {
    stream: Arc<CudaStream>,
    completion: CudaEvent,
    state: Mutex<DenseState>,
    resident_overlap: bool,
    resident_schedule: ResidentSchedule,
    mapped_staging: Mutex<Option<Arc<Mutex<raw::Ring>>>>,
}

#[derive(Clone, Copy, Default)]
struct ResidentSchedule {
    compact_grid: bool,
    whole_overlap: bool,
    wide192_gate_up: bool,
    packed_b64: bool,
    packed_b128: bool,
    packed_b192: bool,
    packed_tail: bool,
    packed_glu: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PackedProjection {
    GateUp,
    Down,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResidentOverlapKernel {
    Slab,
    Wide192,
    PackedB64(PackedProjection),
    PackedB128(PackedProjection),
    PackedB192(PackedProjection),
    PackedTailB64(PackedProjection),
    PackedTailB128(PackedProjection),
}

impl PackedProjection {
    fn report_b64(self, args: &Args, groups: i32) {
        let (reported, projection) = match self {
            Self::GateUp => (&PACKED_B64_GATE_UP_REPORTED, "gate/up"),
            Self::Down => (&PACKED_B64_DOWN_REPORTED, "down"),
        };
        if !reported.load(Ordering::Relaxed) && !reported.swap(true, Ordering::Relaxed) {
            tracing::info!(
                projection,
                n = args.n,
                k = args.k,
                tokens = args.tokens,
                topk = args.topk,
                dtype = args.dtype,
                groups,
                "V100 resident packed B64 launched"
            );
        }
    }

    fn report_b128(self, args: &Args, groups: i32) {
        let (reported, projection) = match self {
            Self::GateUp => (&PACKED_B128_GATE_UP_REPORTED, "gate/up"),
            Self::Down => (&PACKED_B128_DOWN_REPORTED, "down"),
        };
        if !reported.load(Ordering::Relaxed) && !reported.swap(true, Ordering::Relaxed) {
            tracing::info!(
                path = "packed_b128",
                projection,
                n = args.n,
                k = args.k,
                tokens = args.tokens,
                topk = args.topk,
                dtype = args.dtype,
                groups,
                "V100 resident packed B128 launched"
            );
        }
    }

    fn report_tail(self, args: &Args, groups: i32, direct_rows: u32) {
        let (reported, projection) = match self {
            Self::GateUp => (&PACKED_TAIL_GATE_UP_REPORTED, "gate/up"),
            Self::Down => (&PACKED_TAIL_DOWN_REPORTED, "down"),
        };
        if !reported.load(Ordering::Relaxed) && !reported.swap(true, Ordering::Relaxed) {
            tracing::info!(
                projection,
                n = args.n,
                k = args.k,
                tokens = args.tokens,
                topk = args.topk,
                dtype = args.dtype,
                groups,
                direct_rows,
                "V100 resident packed tail launched"
            );
        }
    }

    fn report_b192(self, args: &Args, groups: i32) {
        let (reported, projection) = match self {
            Self::GateUp => (&PACKED_B192_GATE_UP_REPORTED, "gate/up"),
            Self::Down => (&PACKED_B192_DOWN_REPORTED, "down"),
        };
        if !reported.load(Ordering::Relaxed) && !reported.swap(true, Ordering::Relaxed) {
            tracing::info!(
                path = "packed_b192",
                projection,
                n = args.n,
                k = args.k,
                tokens = args.tokens,
                topk = args.topk,
                dtype = args.dtype,
                groups,
                "V100 resident packed B192 launched"
            );
        }
    }
}

impl ResidentSchedule {
    fn overlap_kernel(self, args: &Args, copy: ExpertCopy) -> ResidentOverlapKernel {
        match self.packed_projection(args, copy) {
            Some(projection) if args.tokens != RESIDENT_PACKED_TOKENS => {
                if self.packed_b128 {
                    ResidentOverlapKernel::PackedTailB128(projection)
                } else {
                    ResidentOverlapKernel::PackedTailB64(projection)
                }
            }
            Some(projection) if self.packed_b192 => ResidentOverlapKernel::PackedB192(projection),
            Some(projection) if self.packed_b128 => ResidentOverlapKernel::PackedB128(projection),
            Some(projection) => ResidentOverlapKernel::PackedB64(projection),
            None if self.uses_wide192(args, copy) => ResidentOverlapKernel::Wide192,
            None => ResidentOverlapKernel::Slab,
        }
    }

    fn uses_wide192(self, args: &Args, copy: ExpertCopy) -> bool {
        self.wide192_gate_up
            && self.compact_grid
            && copy == ExpertCopy::I8
            && WIDE192_GATE_UP_TYPES.contains(&args.dtype)
            && args.n == WIDE192_GATE_UP_N
            && args.k == WIDE192_GATE_UP_K
            && args.column_offset == 0
            && args.tokens >= WIDE192_GATE_UP_MIN_TOKENS
            && args.topk == WIDE192_GATE_UP_TOPK
            && args.f32_output == 0
    }

    fn packed_projection(self, args: &Args, copy: ExpertCopy) -> Option<PackedProjection> {
        let (projection, block_aligned) = match (args.n, args.k, args.input_slots) {
            RESIDENT_PACKED_GATE_UP | RESIDENT_PACKED_GATE_UP_TP8 => {
                (PackedProjection::GateUp, false)
            }
            (n, RESIDENT_PACKED_GATE_UP_K, 1) if RESIDENT_PACKED_GATE_UP_ROWS.contains(&n) => {
                (PackedProjection::GateUp, true)
            }
            RESIDENT_PACKED_DOWN | RESIDENT_PACKED_DOWN_TP8 => (PackedProjection::Down, false),
            (RESIDENT_PACKED_BLOCK_DOWN_ROWS, k, RESIDENT_PACKED_TOPK)
                if RESIDENT_PACKED_BLOCK_DOWN_K.contains(&k) =>
            {
                (PackedProjection::Down, true)
            }
            _ => return None,
        };
        let supported_rows = if args.tokens == RESIDENT_PACKED_TOKENS {
            self.packed_b64 || self.packed_b128 || self.packed_b192
        } else {
            (self.packed_tail || (block_aligned && args.tokens == RESIDENT_PACKED_SP_LOCAL_TOKENS))
                && (self.packed_b64 || self.packed_b128)
                && (RESIDENT_PACKED_TAIL_MIN_TOKENS..RESIDENT_PACKED_TOKENS).contains(&args.tokens)
        };
        if !supported_rows
            || !self.compact_grid
            || !self.whole_overlap
            || copy != ExpertCopy::I8
            || args.tiled != 1
            || args.f32_output != 0
            || args.column_offset != 0
            || args.experts != RESIDENT_PACKED_EXPERTS
            || args.topk != RESIDENT_PACKED_TOPK
        {
            return None;
        }
        let dtype = GgufDType::new(args.dtype as u32);
        if !matches!(
            dtype,
            GgufDType::IQ2_XXS | GgufDType::IQ2_XS | GgufDType::IQ1_M
        ) {
            return None;
        }
        let row_bytes = args.k as usize / dtype.block_size()? * dtype.type_size()?;
        (args.row_bytes == row_bytes as u64).then_some(projection)
    }
}

impl std::fmt::Debug for DenseLane {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IqDenseLane").finish_non_exhaustive()
    }
}

impl Context {
    pub(crate) fn new(policy: IqPolicy) -> Self {
        Self {
            lanes: Mutex::default(),
            host_pages: HostPageChoice::new(policy.host_pages()),
            policy,
            q4_chunks_budget: q4_chunks::Budget::default(),
        }
    }

    pub(crate) fn host_pages(&self) -> &HostPageChoice {
        &self.host_pages
    }

    fn lane(&self, device: &Device) -> Result<Arc<DenseLane>> {
        let stream = device.as_cuda_device()?.cuda_stream();
        let key = (
            stream.context().cu_ctx() as usize,
            stream.cu_stream() as usize,
        );
        let mut lanes = self.lanes.lock().unwrap();
        if let Some(lane) = lanes.get(&key).and_then(Weak::upgrade) {
            return Ok(lane);
        }
        let blas = CudaBlas::new(stream.clone()).map_err(Error::wrap)?;
        let decoded = unsafe { stream.alloc::<f32>(DEQUANT_BYTES / std::mem::size_of::<f32>()) }
            .map_err(Error::wrap)?;
        let mut workspace = unsafe { stream.alloc::<u8>(BLAS_BYTES) }.map_err(Error::wrap)?;
        {
            let (ptr, _guard) = workspace.device_ptr_mut(&stream);
            unsafe {
                blas_sys::cublasSetMathMode(
                    *blas.handle(),
                    blas_sys::cublasMath_t::CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION,
                )
                .result()
                .map_err(Error::wrap)?;
                blas_sys::cublasSetWorkspace_v2(*blas.handle(), ptr as *mut c_void, BLAS_BYTES)
                    .result()
                    .map_err(Error::wrap)?;
            }
        }
        let completion = stream
            .context()
            .new_event(Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING))
            .map_err(Error::wrap)?;
        let split_words = unsafe { mistralrs_v100_gguf_iq_split_words() } as usize;
        assert!(
            dsv41_dense::split_words() <= split_words,
            "the DeepSeek-V4.1 dense kernels need a bigger split workspace than the lane's"
        );
        let split = stream
            .alloc_zeros::<u32>(split_words)
            .map_err(Error::wrap)?;
        let lane = Arc::new(DenseLane {
            stream,
            completion,
            mapped_staging: Mutex::default(),
            resident_overlap: std::env::var(RESIDENT_EXPERT_OVERLAP_ENV).as_deref() == Ok("1"),
            resident_schedule: ResidentSchedule {
                compact_grid: std::env::var(RESIDENT_EXPERT_COMPACT_GRID_ENV).as_deref() == Ok("1"),
                whole_overlap: std::env::var(RESIDENT_WHOLE_EXPERT_OVERLAP_ENV).as_deref()
                    == Ok("1"),
                wide192_gate_up: std::env::var(RESIDENT_WIDE192_GATE_UP_ENV).as_deref() == Ok("1"),
                packed_b64: std::env::var(RESIDENT_PACKED_B64_ENV).as_deref() == Ok("1"),
                packed_b128: std::env::var(RESIDENT_PACKED_B128_ENV).as_deref() == Ok("1"),
                packed_b192: std::env::var(RESIDENT_PACKED_B192_ENV).as_deref() == Ok("1"),
                packed_tail: std::env::var(RESIDENT_PACKED_TAIL_ENV).as_deref() == Ok("1"),
                packed_glu: std::env::var(RESIDENT_PACKED_GLU_ENV).as_deref() != Ok("0"),
            },
            state: Mutex::new(DenseState {
                blas,
                decoded,
                workspace,
                capture: None,
                wide_decoded: None,
                split,
                prefill: None,
                resident_prefill: None,
                packed_prefill: None,
                moe: None,
            }),
        });
        lanes.insert(key, Arc::downgrade(&lane));
        Ok(lane)
    }
}

impl DenseLane {
    fn reserve_prefill(&self, elements: usize) -> Result<()> {
        let mut state = self.state.lock().unwrap();
        if state
            .prefill
            .as_ref()
            .is_none_or(|buffer| buffer.len() < elements)
        {
            state.prefill =
                Some(unsafe { self.stream.alloc::<f16>(elements) }.map_err(Error::wrap)?);
        }
        Ok(())
    }

    fn reserve_packed_prefill(&self, bytes: usize) -> Result<()> {
        let mut state = self.state.lock().unwrap();
        if state
            .packed_prefill
            .as_ref()
            .is_none_or(|buffer| buffer.len() < bytes)
        {
            state.packed_prefill =
                Some(unsafe { self.stream.alloc::<u8>(bytes) }.map_err(Error::wrap)?);
        }
        Ok(())
    }

    /// The prefill slab for a stack's expert copies, and the GEMM stream of the pipelined MoE calls.
    fn reserve_experts(&self, elements: usize, compact_workspace: Option<usize>) -> Result<()> {
        self.reserve_prefill(elements.max(compact_workspace.unwrap_or(0)))?;
        let mut state = self.state.lock().unwrap();
        if state.moe.is_none() {
            state.moe = Some(MoeStreams::new(self.stream.context())?);
            if let Some(requested) = compact_workspace {
                tracing::info!(
                    requested_bytes = requested * std::mem::size_of::<f16>(),
                    reserved_bytes =
                        state.prefill.as_ref().unwrap().len() * std::mem::size_of::<f16>(),
                    "V100 compact expert workspace configured"
                );
            }
        }
        Ok(())
    }
}

fn stable_dense_prefill_env(name: &str) -> Option<&'static str> {
    if name.ends_with(".attn_output_a.weight") || name.ends_with(".attn_output_b.weight") {
        Some(STABLE_ATTN_OUTPUT_ENV)
    } else if [
        ".ffn_gate_shexp.weight",
        ".ffn_up_shexp.weight",
        ".ffn_down_shexp.weight",
    ]
    .iter()
    .any(|suffix| name.ends_with(suffix))
    {
        Some(STABLE_SHARED_EXPERT_ENV)
    } else {
        None
    }
}

fn compact_expert_workspace_elements() -> Result<Option<usize>> {
    let value = match std::env::var(COMPACT_EXPERT_WORKSPACE_MIB_ENV) {
        Ok(value) => value,
        Err(std::env::VarError::NotPresent) => return Ok(None),
        Err(error) => return Err(Error::wrap(error)),
    };
    let mib = value.parse::<usize>().map_err(Error::wrap)?;
    let minimum = COMPACT_EXPERT_PREFILL_BYTES / MIB_BYTES;
    if !(minimum..=MAX_COMPACT_EXPERT_WORKSPACE_MIB).contains(&mib) {
        candle_core::bail!(
            "{COMPACT_EXPERT_WORKSPACE_MIB_ENV} must be in {minimum}..={MAX_COMPACT_EXPERT_WORKSPACE_MIB}"
        );
    }
    Ok(Some(mib * MIB_BYTES / std::mem::size_of::<f16>()))
}

// Rows of one prefill slab of a [n, k] weight.
fn prefill_rows(n: usize, k: usize, bytes: usize) -> usize {
    n.min(bytes / (k * std::mem::size_of::<f16>()))
}

// Experts of a [experts, n, k] stack whose F16 copy fits one prefill slab, at least one.
fn prefill_experts(experts: usize, n: usize, k: usize, bytes: usize) -> usize {
    (bytes / (n * k * std::mem::size_of::<f16>())).clamp(1, experts)
}

// F16 elements of the expert slab `slab` asks for a [experts, n, k] stack.
fn expert_slab_elements(
    experts: usize,
    n: usize,
    k: usize,
    slab: ExpertSlab,
    bytes: usize,
) -> usize {
    prefill_experts(experts, n, k, bytes) * n * k * slab.multiple()
}

impl Drop for DenseLane {
    fn drop(&mut self) {
        if let Err(error) = self.completion.synchronize() {
            tracing::error!("IQ reference lane completion failed: {error}");
        }
    }
}

#[repr(C)]
struct Args {
    weight: *const u8,
    input: *const c_void,
    ids: *const u32,
    output: *mut c_void,
    scratch: *mut f32,
    split: *mut u32,
    row_bytes: u64,
    dtype: i32,
    n: i32,
    k: i32,
    column_offset: i32,
    experts: i32,
    tokens: i32,
    topk: i32,
    input_slots: i32,
    f32_output: i32,
    tiled: i32,
    splits: i32,
}

extern "C" {
    fn mistralrs_v100_gguf_iq_matmul(args: *const Args, stream: CUstream) -> i32;
    fn mistralrs_v100_gguf_iq_mma(args: *const Args, stream: CUstream) -> i32;
    fn mistralrs_v100_gguf_iq_head(args: *const Args, stream: CUstream) -> i32;
    fn mistralrs_v100_gguf_iq_dense_gemv(args: *const Args, stream: CUstream) -> i32;
    fn mistralrs_v100_gguf_iq_dense_q4_chunks(args: *const Args, stream: CUstream) -> i32;
    fn mistralrs_v100_gguf_iq_split_words() -> i32;
    fn mistralrs_v100_gguf_iq_expert_gemv(args: *const Args, stream: CUstream) -> i32;
    fn mistralrs_v100_gguf_iq_expert_group(args: *const Args, stream: CUstream) -> i32;
    fn mistralrs_v100_gguf_iq_tile_gemm(args: *const Args, stream: CUstream) -> i32;
    fn mistralrs_v100_gguf_iq_expert_f16(
        args: *const Args,
        copy: ExpertCopy,
        workspace: *mut c_void,
        workspace_bytes: u64,
        stream: CUstream,
    ) -> i32;
    fn mistralrs_v100_gguf_iq_expert_compact_f16(
        args: *const Args,
        copy: ExpertCopy,
        workspace: *mut c_void,
        workspace_bytes: u64,
        stream: CUstream,
    ) -> i32;
    fn mistralrs_v100_gguf_iq_expert_overlap_f16(
        args: *const Args,
        copy: ExpertCopy,
        workspace: *mut c_void,
        workspace_bytes: u64,
        overlap: *mut c_void,
        overlap_bytes: u64,
        streams: *const MoeHandles,
        stream: CUstream,
    ) -> i32;
    fn mistralrs_v100_gguf_iq_expert_whole_overlap_f16(
        args: *const Args,
        copy: ExpertCopy,
        workspace: *mut c_void,
        workspace_bytes: u64,
        overlap: *mut ExpertOverlap,
        stream: CUstream,
    ) -> i32;
    fn mistralrs_v100_gguf_iq_expert_whole_overlap_wide192_f16(
        args: *const Args,
        copy: ExpertCopy,
        workspace: *mut c_void,
        workspace_bytes: u64,
        overlap: *mut ExpertOverlap,
        stream: CUstream,
    ) -> i32;
    fn mistralrs_v100_gguf_iq_expert_whole_overlap_packed_b64_f16(
        args: *const Args,
        copy: ExpertCopy,
        workspace: *mut c_void,
        workspace_bytes: u64,
        overlap: *mut ExpertOverlap,
        stream: CUstream,
    ) -> i32;
    fn mistralrs_v100_gguf_iq_expert_whole_overlap_packed_b128_f16(
        args: *const Args,
        copy: ExpertCopy,
        workspace: *mut c_void,
        workspace_bytes: u64,
        overlap: *mut ExpertOverlap,
        stream: CUstream,
    ) -> i32;
    fn mistralrs_v100_gguf_iq_expert_whole_overlap_packed_b192_f16(
        args: *const Args,
        copy: ExpertCopy,
        workspace: *mut c_void,
        workspace_bytes: u64,
        overlap: *mut ExpertOverlap,
        stream: CUstream,
    ) -> i32;
    fn mistralrs_v100_gguf_iq_expert_whole_overlap_packed_tail_b64_f16(
        args: *const Args,
        copy: ExpertCopy,
        workspace: *mut c_void,
        workspace_bytes: u64,
        overlap: *mut ExpertOverlap,
        stream: CUstream,
    ) -> i32;
    fn mistralrs_v100_gguf_iq_expert_whole_overlap_packed_tail_b128_f16(
        args: *const Args,
        copy: ExpertCopy,
        workspace: *mut c_void,
        workspace_bytes: u64,
        overlap: *mut ExpertOverlap,
        stream: CUstream,
    ) -> i32;
    fn mistralrs_v100_gguf_iq_expert_packed_glu_f16(
        gate: *const Args,
        up_weight: *const u8,
        route_weights: *const f32,
        copy: ExpertCopy,
        packed_rows: i32,
        tail: i32,
        stream: CUstream,
    ) -> i32;
    fn mistralrs_v100_gguf_expert_glu_supported(n: i32) -> bool;
    fn mistralrs_v100_gguf_iq_expert_glu_f16(
        gate: *const Args,
        up: *const Args,
        copy: ExpertCopy,
        workspace: *mut c_void,
        workspace_bytes: u64,
        stream: CUstream,
    ) -> i32;
    fn mistralrs_v100_gguf_iq_expert_moe_f16(
        gate: *const Args,
        up: *const Args,
        down: *const Args,
        copy: ExpertCopy,
        down_copy: ExpertCopy,
        schedule: MoeSchedule,
        workspace: *mut c_void,
        workspace_bytes: u64,
        streams: *const MoeHandles,
        stream: CUstream,
    ) -> i32;
    fn mistralrs_v100_gguf_tile_supported(dtype: i32, n: i32, k: i32, column_offset: i32) -> bool;
    fn mistralrs_v100_gguf_dequant_supported(
        dtype: i32,
        k: i32,
        column_offset: i32,
        tiled: i32,
    ) -> bool;
    fn mistralrs_v100_gguf_iq_dequant_tiled(
        args: *const Args,
        start: i32,
        rows: i32,
        stream: CUstream,
    ) -> i32;
    fn mistralrs_v100_gguf_iq_embedding(args: *const Args, stream: CUstream) -> i32;
    fn mistralrs_v100_gguf_iq_dequant(
        args: *const Args,
        start: i32,
        rows: i32,
        stream: CUstream,
    ) -> i32;
}

#[derive(Debug)]
pub(crate) struct PackedGpu {
    raw: Plane,
    shape: Vec<usize>,
    dtype: i32,
    row_bytes: usize,
    column_offset: usize,
    lane: Arc<DenseLane>,
    backend: Backend,
    tiled: bool,
    audit: bool,
    small_head: bool,
    dense_gemv: Option<DenseGemv>,
    /// The dense GEMV calls this plane's shapes take run the DeepSeek-V4.1 kernels.
    dsv41_dense: bool,
    /// The planes' bytes as the DeepSeek-V4.1 Q5_K kernels read them; the planes stay for prefill.
    dsv41_chunks: Option<Tensor>,
    q4_chunks: Option<Tensor>,
    dense_prefill: Option<DensePrefill>,
    stable_dense_prefill: bool,
    tile_gemm: Option<TileGemm>,
    /// The prefill dequantization has a format-templated kernel for this plane.
    dequant_tiled: bool,
    /// Routed calls may go through an F16 copy of the experts.
    expert_f16: bool,
    expert_gemv: Option<ExpertSchedule>,
    split_k: bool,
    replay: Option<Mutex<dense::Replay>>,
    reference: Option<Arc<Self>>,
}

/// A row-tiled weight plane: per 32-row tile, byte b of row r sits at `b * 32 + r % 32` (see `PackedGpu::new`).
pub(crate) struct TiledPlane<'a> {
    pub(crate) raw: &'a Plane,
    /// The lane-contiguous chunk copy the DeepSeek-V4.1 Q5_K kernels read, when the plane has one.
    pub(crate) chunks: Option<&'a Tensor>,
    pub(crate) q4_chunks: Option<&'a Tensor>,
    pub(crate) shape: &'a [usize],
    pub(crate) dtype: i32,
    pub(crate) row_bytes: usize,
    pub(crate) column_offset: usize,
}

struct Launch<'a> {
    input: Option<&'a Tensor>,
    ids: Option<&'a Tensor>,
    shape: Vec<usize>,
    tokens: usize,
    topk: usize,
    input_slots: usize,
    resident_expert_f16: bool,
    resident_schedule: ResidentSchedule,
}

/// A fused routed call of `[experts, n, k]` gate and up stacks over `tokens` x `topk` routes.
struct RoutedCall {
    experts: usize,
    n: usize,
    k: usize,
    tokens: usize,
    topk: usize,
    input: Tensor,
    ids: Tensor,
}

impl RoutedCall {
    /// Sorted offsets, route order and tile starts.
    fn tables(&self, device: &Device) -> Result<Tensor> {
        unsafe {
            Tensor::empty(
                2 * (self.experts + 1) + self.tokens * self.topk,
                DType::U32,
                device,
            )
        }
    }

    /// The kernel arguments of `weight` in gate's routed shape, reading `slots` rows of `input` per token.
    fn args(
        &self,
        weight: &PackedGpu,
        input: &Tensor,
        output: &Tensor,
        tables: &Tensor,
        slots: usize,
    ) -> Result<Args> {
        self.args_with_weight(weight, weight.raw.ptr()?, input, output, tables, slots)
    }

    fn args_with_weight(
        &self,
        weight: &PackedGpu,
        raw_weight: u64,
        input: &Tensor,
        output: &Tensor,
        tables: &Tensor,
        slots: usize,
    ) -> Result<Args> {
        Ok(Args {
            weight: raw_weight as *const u8,
            input: crate::v100::device_ptr::<f16>(input)? as *const c_void,
            ids: crate::v100::device_ptr::<u32>(&self.ids)? as *const u32,
            output: crate::v100::device_ptr::<f16>(output)? as *mut c_void,
            scratch: crate::v100::device_ptr::<u32>(tables)? as *mut f32,
            split: std::ptr::null_mut(),
            row_bytes: weight.row_bytes as u64,
            dtype: weight.dtype,
            n: self.n as i32,
            k: self.k as i32,
            column_offset: weight.column_offset as i32,
            experts: self.experts as i32,
            tokens: self.tokens as i32,
            topk: self.topk as i32,
            input_slots: slots as i32,
            f32_output: 0,
            tiled: 1,
            splits: 1,
        })
    }
}

fn materialize_expert_rows(rows: GgufExpertRows<'_>) -> Result<PackedWeight> {
    let info = rows.data.info();
    PackedWeight::from_slice_shard(
        info.dtype(),
        info.shape().to_vec(),
        rows.data.bytes(),
        (1, rows.rows.start, rows.rows.len()),
    )
}

fn upload_expert_rows(rows: &GgufExpertRows<'_>, device: &Device) -> Result<Tensor> {
    let device = device.as_cuda_device()?;
    let stream = device.cuda_stream();
    let experts = rows.data.info().shape()[0];
    let expert_bytes = rows.expert_tiled_len();
    let batch_bytes = RESIDENT_UPLOAD_EXPERTS * expert_bytes;
    let bytes = rows.tiled_len();
    debug_assert!(experts.is_multiple_of(RESIDENT_UPLOAD_EXPERTS));
    let mut bank = unsafe { stream.alloc::<u8>(bytes) }.map_err(Error::wrap)?;
    let mut staging = unsafe {
        stream
            .context()
            .alloc_pinned_with_flags::<u8>(batch_bytes, 0)
    }
    .map_err(Error::wrap)?;
    // CUDA leaves the slab uninitialized; initialize it before borrowing a mutable slice.
    unsafe {
        staging
            .as_mut_ptr()
            .map_err(Error::wrap)?
            .write_bytes(0, batch_bytes)
    };
    for first in (0..experts).step_by(RESIDENT_UPLOAD_EXPERTS) {
        let end = first + RESIDENT_UPLOAD_EXPERTS;
        rows.row_tiled_range_into(first..end, staging.as_mut_slice().map_err(Error::wrap)?)?;
        let copy = {
            let mut dest = bank.slice_mut(first * expert_bytes..end * expert_bytes);
            stream.memcpy_htod(&staging, &mut dest)
        };
        if let Err(error) = stream.synchronize() {
            // A recorded event error can skip the fence before the driver is called.
            if unsafe { driver_result::stream::synchronize(stream.cu_stream()) }.is_err() {
                std::mem::forget(staging);
                std::mem::forget(bank);
            }
            return Err(Error::wrap(error));
        }
        copy.map_err(Error::wrap)?;
    }
    tracing::debug!(
        tensor = rows.data.info().name(),
        bytes,
        staging_bytes = batch_bytes,
        "V100 bounded resident expert upload"
    );
    Ok(Tensor::from((
        Storage::Cuda(CudaStorage::wrap_cuda_slice(bank, device.clone())),
        Shape::from(bytes),
    )))
}

impl PackedGpu {
    pub(crate) fn mapped_staging(&self) -> Result<Arc<Mutex<raw::Ring>>> {
        let mut staging = self.lane.mapped_staging.lock().unwrap();
        if let Some(staging) = staging.as_ref() {
            return Ok(staging.clone());
        }
        let ring = Arc::new(Mutex::new(raw::Ring::new(
            self.lane.stream.context().clone(),
        )?));
        *staging = Some(ring.clone());
        Ok(ring)
    }

    pub(crate) fn new(
        weight: &PackedWeight,
        device: &Device,
        context: &Context,
        source_name: Option<&str>,
        residency: ExpertResidency,
    ) -> Result<Arc<Self>> {
        Self::new_with_rows(weight, device, context, source_name, residency, None, None)
    }

    pub(crate) fn new_with_rows(
        weight: &PackedWeight,
        device: &Device,
        context: &Context,
        source_name: Option<&str>,
        residency: ExpertResidency,
        mut expert_rows: Option<GgufExpertRows<'_>>,
        mapped_rows: Option<MappedExpertRows>,
    ) -> Result<Arc<Self>> {
        if (residency == ExpertResidency::HostMappedRows) != mapped_rows.is_some() {
            candle_core::bail!("mapped expert residency requires an owned GGUF row source");
        }
        if !super::super::sm70(device) {
            candle_core::bail!("GGUF IQ CUDA execution requires enabled V100 support on SM70");
        }
        if weight.shape().iter().any(|&size| size > i32::MAX as usize) {
            candle_core::bail!("GGUF IQ CUDA dimensions exceed i32");
        }
        super::uncaptured(&device.as_cuda_device()?.cuda_stream())?;
        if weight.cols() > DEQUANT_BYTES / std::mem::size_of::<f32>() {
            candle_core::bail!("IQ reference row exceeds the dequantization budget");
        }
        let route = context.policy.route(
            weight.dtype(),
            IqRole::of(weight.shape().len(), source_name),
        );
        let backend = if route.tensor_core {
            Backend::TensorCore
        } else {
            Backend::Reference
        };
        let whole_blocks = weight.column_offset == 0
            && weight
                .dtype()
                .block_size()
                .is_some_and(|block| weight.cols().is_multiple_of(block));
        let dense_gemv = route.dense_gemv.filter(|_| whole_blocks);
        let expert_gemv = route.expert_gemv.filter(|_| whole_blocks);
        let shape = weight.shape();
        let tile_gemm = route.tile_gemm.filter(|_| {
            shape.len() >= 2
                && unsafe {
                    mistralrs_v100_gguf_tile_supported(
                        weight.dtype().raw() as i32,
                        shape[shape.len() - 2] as i32,
                        weight.cols() as i32,
                        weight.column_offset as i32,
                    )
                }
        });
        let tiled = backend == Backend::TensorCore
            || dense_gemv.is_some()
            || expert_gemv.is_some()
            || tile_gemm.is_some();
        let dequant_tiled = route.dense_prefill.is_some()
            && unsafe {
                mistralrs_v100_gguf_dequant_supported(
                    weight.dtype().raw() as i32,
                    weight.cols() as i32,
                    weight.column_offset as i32,
                    i32::from(tiled),
                )
            };
        let expert_f16 = tile_gemm.is_some()
            && shape.len() == 3
            && unsafe {
                mistralrs_v100_gguf_dequant_supported(
                    weight.dtype().raw() as i32,
                    weight.cols() as i32,
                    weight.column_offset as i32,
                    1,
                )
            };
        if residency.on_host() && (shape.len() != 3 || route.reference_bank) {
            candle_core::bail!(
                "host-pinned GGUF planes are for routed expert stacks without a reference bank"
            );
        }
        let fallback =
            if residency == ExpertResidency::DeviceOnly && (!tiled || route.reference_bank) {
                expert_rows
                    .take()
                    .map(materialize_expert_rows)
                    .transpose()?
            } else {
                None
            };
        let weight = fallback.as_ref().unwrap_or(weight);
        let mut raw = if let Some(rows) = mapped_rows {
            if !tiled || !expert_f16 {
                candle_core::bail!("mapped GGUF rows require the V100 tiled expert backend");
            }
            Plane::MappedRows(rows, device.clone())
        } else if residency.on_host() {
            let pages = &context.host_pages;
            let plane = match expert_rows {
                Some(rows) if tiled => {
                    HostPlane::fill(rows.tiled_len(), tiled, device, pages, |plane| {
                        rows.row_tiled_into(plane)
                    })?
                }
                Some(rows) => {
                    let encoded = materialize_expert_rows(rows)?;
                    HostPlane::new(&encoded, tiled, device, pages)?
                }
                None => HostPlane::new(weight, tiled, device, pages)?,
            };
            Plane::Host(plane)
        } else if let Some(rows) = expert_rows {
            Plane::Device(upload_expert_rows(&rows, device)?)
        } else if tiled {
            let bytes = weight.row_tiled();
            Plane::Device(Tensor::from_slice(&bytes, bytes.len(), device)?)
        } else {
            Plane::Device(Tensor::from_slice(
                weight.data.as_ref(),
                weight.storage_bytes(),
                device,
            )?)
        };
        let lane = context.lane(device)?;
        let dsv41_chunks = match raw.tensor() {
            Some(raw) if route.dense_kernel == DenseKernel::Dsv41 && tiled && whole_blocks => {
                dsv41_dense::chunk_planes(
                    raw,
                    device,
                    weight.dtype().raw() as i32,
                    weight.shape(),
                    weight.row_bytes,
                )?
            }
            _ => None,
        };
        let q4_chunks = if q4_chunks::eligible(weight, &route) {
            q4_chunks::prepare(
                raw.tensor().expect("dense Q4_K planes are device resident"),
                weight,
                &context.q4_chunks_budget,
            )?
        } else {
            None
        };
        if context.policy.compact_memory() && dsv41_chunks.is_some() {
            device.synchronize()?;
            // Pinned, not freed: launch() and the dense() calls no chunk kernel covers still read it through UVA.
            // Base pages keep the host-pages policy, and its AnonHugePages check, to the routed-expert planes.
            let pages = HostPageChoice::new(HostPages::Base);
            raw = Plane::Host(HostPlane::new(weight, tiled, device, &pages)?);
            let stream = device.as_cuda_device()?.cuda_stream();
            stream.synchronize().map_err(Error::wrap)?;
            if stream.context().has_async_alloc() {
                let mut pool = std::ptr::null_mut();
                unsafe { sys::cuDeviceGetMemPool(&mut pool, stream.context().cu_device()) }
                    .result()
                    .map_err(Error::wrap)?;
                unsafe { sys::cuMemPoolTrimTo(pool, COMPACT_POOL_RETAIN_BYTES) }
                    .result()
                    .map_err(Error::wrap)?;
            }
        }
        if route.dense_prefill.is_some() && weight.shape().len() == 2 {
            let bytes = if dsv41_chunks.is_some() {
                EXPERT_PREFILL_BYTES
            } else {
                PREFILL_BYTES
            };
            lane.reserve_prefill(
                prefill_rows(weight.rows(), weight.cols(), bytes) * weight.cols(),
            )?;
            if context.policy.compact_memory() && dsv41_chunks.is_some() {
                lane.reserve_packed_prefill(weight.storage_bytes())?;
            }
        }
        if expert_f16 {
            let (experts, n, k) = (shape[0], shape[1], weight.cols());
            let slab = tile_gemm.map_or(ExpertSlab::Single, TileGemm::expert_slab);
            let bytes = if context.policy.compact_memory() {
                COMPACT_EXPERT_PREFILL_BYTES
            } else {
                EXPERT_PREFILL_BYTES
            };
            let elements = expert_slab_elements(experts, n, k, slab, bytes);
            let workspace = if context.policy.compact_memory() {
                compact_expert_workspace_elements()?
            } else {
                None
            };
            lane.reserve_experts(elements, workspace)?;
        }
        let reference = if route.reference_bank {
            Some(Arc::new(Self {
                raw: if tiled {
                    Plane::Device(Tensor::from_slice(
                        weight.data.as_ref(),
                        weight.storage_bytes(),
                        device,
                    )?)
                } else {
                    raw.clone()
                },
                shape: weight.shape().to_vec(),
                dtype: weight.dtype().raw() as i32,
                row_bytes: weight.row_bytes,
                column_offset: weight.column_offset,
                lane: lane.clone(),
                backend: Backend::Reference,
                tiled: false,
                audit: false,
                small_head: false,
                dense_gemv: None,
                dsv41_dense: false,
                dsv41_chunks: None,
                q4_chunks: None,
                dense_prefill: None,
                stable_dense_prefill: false,
                tile_gemm: None,
                dequant_tiled: false,
                expert_f16: false,
                expert_gemv: None,
                split_k: false,
                replay: None,
                reference: None,
            }))
        } else {
            None
        };
        let mut gpu = Self {
            raw,
            shape: weight.shape().to_vec(),
            dtype: weight.dtype().raw() as i32,
            row_bytes: weight.row_bytes,
            column_offset: weight.column_offset,
            lane,
            backend,
            tiled,
            audit: route.audit,
            small_head: route.head_gemv,
            dense_gemv,
            dsv41_dense: dsv41_chunks.is_some(),
            dsv41_chunks,
            q4_chunks,
            dense_prefill: route.dense_prefill,
            stable_dense_prefill: weight.dtype() == GgufDType::Q5_K
                && source_name
                    .and_then(stable_dense_prefill_env)
                    .is_some_and(|env| std::env::var(env).as_deref() == Ok("1")),
            tile_gemm,
            dequant_tiled,
            expert_f16,
            expert_gemv,
            split_k: route.replay == Some(IqReplay::SplitK),
            replay: None,
            reference,
        };
        // A batched GEMV covers every token count of a decode call, so such a weight never reaches the strict replay.
        let replay = route
            .replay
            .filter(|_| gpu.dense_gemv != Some(DenseGemv::Batched));
        if let Some(replay) = replay {
            gpu.replay = Some(Mutex::new(dense::Replay::prepare(&gpu, replay)?));
        }
        Ok(Arc::new(gpu))
    }

    pub(crate) fn forward(
        self: &Arc<Self>,
        input: &Tensor,
        ids: Option<&Tensor>,
        partial: bool,
    ) -> Result<Tensor> {
        self.forward_inner(input, ids, partial, false, ResidentSchedule::default())
    }

    pub(crate) fn forward_resident(
        self: &Arc<Self>,
        input: &Tensor,
        ids: &Tensor,
    ) -> Result<Tensor> {
        self.forward_inner(input, Some(ids), false, true, self.lane.resident_schedule)
    }

    pub(crate) fn forward_resident_with_scratch(
        self: &Arc<Self>,
        input: &Tensor,
        ids: &Tensor,
        scratch: Option<CudaSlice<u32>>,
    ) -> Result<Tensor> {
        self.forward_inner_with_scratch(
            input,
            Some(ids),
            false,
            true,
            self.lane.resident_schedule,
            scratch,
        )
        .map(|(out, _)| out)
    }

    pub(crate) fn same_resident_tables(&self, other: &Self) -> bool {
        self.expert_copy() == other.expert_copy()
            && self.tiled == other.tiled
            && self.column_offset == other.column_offset
            && self.shape.first() == other.shape.first()
    }

    pub(crate) fn forward_resident_glu_with_scratch(
        gate: &Arc<Self>,
        up: &Arc<Self>,
        input: &Tensor,
        ids: &Tensor,
        route_weights: &Tensor,
    ) -> Result<Option<(Tensor, Option<CudaSlice<u32>>)>> {
        if !gate.lane.resident_schedule.packed_glu
            || gate.reference_run().is_some()
            || up.reference_run().is_some()
            || gate.audit
            || up.audit
            || !gate.expert_f16
            || !up.expert_f16
            || gate.dtype != up.dtype
            || gate.shape != up.shape
            || gate.row_bytes != up.row_bytes
            || gate.column_offset != up.column_offset
            || gate.expert_copy() != up.expert_copy()
            || !gate.raw.device().same_device(up.raw.device())
        {
            return Ok(None);
        }
        let &[experts, n, k] = gate.shape.as_slice() else {
            return Ok(None);
        };
        let (tokens, topk) = ids.dims2()?;
        let (input_tokens, slots, input_k) = input.dims3()?;
        if tokens == 0
            || topk == 0
            || input_tokens != tokens
            || slots != 1
            || input_k != k
            || input.dtype() != DType::F16
            || ids.dtype() != DType::U32
            || route_weights.dims() != [tokens, topk]
            || !input.device().same_device(gate.raw.device())
            || !ids.device().same_device(gate.raw.device())
            || !route_weights.device().same_device(gate.raw.device())
            || tokens
                .checked_mul(topk)
                .and_then(|r| r.checked_mul(n))
                .is_none_or(|c| c > i32::MAX as usize)
        {
            return Ok(None);
        }
        let probe_args = Args {
            weight: std::ptr::null(),
            input: std::ptr::null(),
            ids: std::ptr::null(),
            output: std::ptr::null_mut(),
            scratch: std::ptr::null_mut(),
            split: std::ptr::null_mut(),
            row_bytes: gate.row_bytes as u64,
            dtype: gate.dtype,
            n: n as i32,
            k: k as i32,
            column_offset: gate.column_offset as i32,
            experts: experts as i32,
            tokens: tokens as i32,
            topk: topk as i32,
            input_slots: slots as i32,
            f32_output: 0,
            tiled: i32::from(gate.tiled),
            splits: 1,
        };
        let (packed_rows, tail) = match gate
            .lane
            .resident_schedule
            .overlap_kernel(&probe_args, gate.expert_copy())
        {
            ResidentOverlapKernel::PackedB64(PackedProjection::GateUp) => {
                (RESIDENT_PACKED_ROWS_B64, false)
            }
            ResidentOverlapKernel::PackedB128(PackedProjection::GateUp) => {
                (RESIDENT_PACKED_ROWS_B128, false)
            }
            ResidentOverlapKernel::PackedB192(PackedProjection::GateUp) => {
                (RESIDENT_PACKED_ROWS_B192, false)
            }
            ResidentOverlapKernel::PackedTailB64(PackedProjection::GateUp) => {
                (RESIDENT_PACKED_ROWS_B64, true)
            }
            ResidentOverlapKernel::PackedTailB128(PackedProjection::GateUp) => {
                (RESIDENT_PACKED_ROWS_B128, true)
            }
            _ => return Ok(None),
        };
        let device = gate.raw.device().as_cuda_device()?;
        let stream = device.cuda_stream();
        let capturing =
            super::runtime::retain_iq(gate, &stream)? | super::runtime::retain_iq(up, &stream)?;
        if capturing {
            return Ok(None);
        }
        stream.context().bind_to_thread().map_err(Error::wrap)?;
        let input = input.contiguous()?;
        let input = if input.layout().start_offset() % ACTIVATION_ALIGN_HALVES == 0 {
            input
        } else {
            input.force_contiguous()?
        };
        let ids = ids.contiguous()?;
        let route_weights = route_weights.to_dtype(DType::F32)?.contiguous()?;
        let count = tokens * topk * n;
        let mut output = unsafe { stream.alloc::<f16>(count) }.map_err(Error::wrap)?;
        let group_len = 2 * (experts + 1) + tokens * topk;
        let mut group_scratch = unsafe { stream.alloc::<u32>(group_len) }.map_err(Error::wrap)?;
        let status = {
            let gate_weight = gate.raw.ptr()?;
            let up_weight = up.raw.ptr()?;
            let input_ptr = crate::v100::device_ptr::<f16>(&input)?;
            let ids_ptr = crate::v100::device_ptr::<u32>(&ids)?;
            let weights_ptr = crate::v100::device_ptr::<f32>(&route_weights)?;
            let (output_ptr, _og) = output.device_ptr_mut(&stream);
            let (scratch_ptr, _sg) = group_scratch.device_ptr_mut(&stream);
            let args = Args {
                weight: gate_weight as *const u8,
                input: input_ptr as *const c_void,
                ids: ids_ptr as *const u32,
                output: output_ptr as *mut c_void,
                scratch: scratch_ptr as *mut f32,
                ..probe_args
            };
            unsafe {
                mistralrs_v100_gguf_iq_expert_packed_glu_f16(
                    &args,
                    up_weight as *const u8,
                    weights_ptr as *const f32,
                    gate.expert_copy(),
                    packed_rows,
                    i32::from(tail),
                    stream.cu_stream(),
                )
            }
        };
        if status != 0 {
            candle_core::bail!(
                "V100 GGUF resident packed GLU kernel failed with CUDA status {status}"
            );
        }
        if !PACKED_GLU_REPORTED.load(Ordering::Relaxed)
            && !PACKED_GLU_REPORTED.swap(true, Ordering::Relaxed)
        {
            tracing::info!(
                n,
                k,
                tokens,
                topk,
                dtype = gate.dtype,
                packed_rows,
                tail,
                "V100 resident packed GLU launched"
            );
        }
        let tensor = Tensor::from((
            Storage::Cuda(CudaStorage::wrap_cuda_slice(output, device.clone())),
            Shape::from((tokens, topk, n)),
        ));
        Ok(Some((tensor, Some(group_scratch))))
    }

    pub(crate) fn forward_resident_pair_with_scratch(
        gate: &Arc<Self>,
        up: &Arc<Self>,
        input: &Tensor,
        ids: &Tensor,
    ) -> Result<(Tensor, Tensor, Option<CudaSlice<u32>>)> {
        if gate.dtype != up.dtype
            || gate.shape != up.shape
            || gate.row_bytes != up.row_bytes
            || gate.column_offset != up.column_offset
            || gate.expert_copy() != up.expert_copy()
        {
            return Ok((
                gate.forward_resident(input, ids)?,
                up.forward_resident(input, ids)?,
                None,
            ));
        }
        let (gate_out, scratch) = gate.forward_inner_with_scratch(
            input,
            Some(ids),
            false,
            true,
            gate.lane.resident_schedule,
            None,
        )?;
        let (up_out, scratch) = up.forward_inner_with_scratch(
            input,
            Some(ids),
            false,
            true,
            up.lane.resident_schedule,
            scratch,
        )?;
        Ok((gate_out, up_out, scratch))
    }

    fn forward_inner(
        self: &Arc<Self>,
        input: &Tensor,
        ids: Option<&Tensor>,
        partial: bool,
        resident_expert_f16: bool,
        resident_schedule: ResidentSchedule,
    ) -> Result<Tensor> {
        self.forward_inner_with_scratch(
            input,
            ids,
            partial,
            resident_expert_f16,
            resident_schedule,
            None,
        )
        .map(|(out, _)| out)
    }

    fn forward_inner_with_scratch(
        self: &Arc<Self>,
        input: &Tensor,
        ids: Option<&Tensor>,
        partial: bool,
        resident_expert_f16: bool,
        resident_schedule: ResidentSchedule,
        existing_scratch: Option<CudaSlice<u32>>,
    ) -> Result<(Tensor, Option<CudaSlice<u32>>)> {
        if let Some(reference) = self.reference_run() {
            return Ok((reference.forward(input, ids, partial)?, None));
        }
        if self.audit {
            return Ok((self.audit_forward(input, ids, partial)?, None));
        }
        let k = *self.shape.last().unwrap();
        if input.dtype() != DType::F16
            || !input.device().same_device(self.raw.device())
            || input.dims().last().copied() != Some(k)
            || input.elem_count() == 0
        {
            candle_core::bail!("GGUF IQ CUDA input requires nonempty F16 activations with K={k} on the weight device");
        }
        let input = input.contiguous()?;
        // Tensor::copy keeps the view's offset; only a forced contiguous copy starts on a fresh allocation.
        let input = if input.layout().start_offset() % ACTIVATION_ALIGN_HALVES == 0 {
            input
        } else {
            input.force_contiguous()?
        };
        let ids = ids.map(Tensor::contiguous).transpose()?;
        let (tokens, topk, slots, shape) = if let Some(ids) = &ids {
            let (tokens, topk) = ids.dims2()?;
            let (input_tokens, slots, _) = input.dims3()?;
            if self.shape.len() != 3
                || tokens != input_tokens
                || !(slots == 1 || slots == topk)
                || ids.dtype() != DType::U32
                || !ids.device().same_device(self.raw.device())
                || topk == 0
            {
                candle_core::bail!("invalid GGUF IQ CUDA expert routing shape, dtype, or device");
            }
            (tokens, topk, slots, vec![tokens, topk, self.shape[1]])
        } else {
            if self.shape.len() != 2 {
                candle_core::bail!("stacked GGUF IQ experts require gather_forward");
            }
            let mut shape = input.dims().to_vec();
            *shape.last_mut().unwrap() = self.shape[0];
            (input.elem_count() / k, 1, 1, shape)
        };
        let launch = Launch {
            input: Some(&input),
            ids: ids.as_ref(),
            shape,
            tokens,
            topk,
            input_slots: slots,
            resident_expert_f16,
            resident_schedule,
        };
        if launch.ids.is_none() {
            let stable = self.stable_dense_prefill
                && self
                    .dense_prefill
                    .is_some_and(|prefill| prefill.covers(tokens));
            let small = self.backend == Backend::TensorCore
                && tokens <= MMA_DENSE_ROWS
                && !(self.small_head && partial);
            let gemv = self
                .dense_gemv
                .is_some_and(|gemv| gemv.covers(tokens, partial));
            if stable || !(small || gemv || self.tile_covers(tokens, false)) {
                return Ok((self.dense(launch, partial)?, None));
            }
        }
        if partial {
            self.launch_with_scratch::<f32>(launch, existing_scratch)
        } else {
            self.launch_with_scratch::<f16>(launch, existing_scratch)
        }
    }

    pub(crate) fn device_prefill_supported(&self) -> bool {
        self.expert_f16 && !self.audit && self.reference_run().is_none()
    }

    pub(crate) fn device_prefill(
        self: &Arc<Self>,
        packed: &Tensor,
        input: &Tensor,
        ids: &Tensor,
    ) -> Result<Tensor> {
        self.device_prefill_inner(packed, input, ids, None, false)
            .map(|(out, _)| out)
    }

    pub(crate) fn device_prefill_with_tables(
        self: &Arc<Self>,
        packed: &Tensor,
        input: &Tensor,
        ids: &Tensor,
        tables: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        self.device_prefill_inner(packed, input, ids, tables, false)
    }

    fn device_prefill_inner(
        self: &Arc<Self>,
        packed: &Tensor,
        input: &Tensor,
        ids: &Tensor,
        existing_tables: Option<&Tensor>,
        overlap: bool,
    ) -> Result<(Tensor, Tensor)> {
        let (experts, bytes) = packed.dims2()?;
        let (tokens, topk) = ids.dims2()?;
        let (n, k) = (self.shape[1], self.shape[2]);
        if !self.device_prefill_supported()
            || packed.dtype() != DType::U8
            || bytes != n * self.row_bytes
            || experts == 0
            || experts > self.shape[0]
            || input.dtype() != DType::F16
            || ids.dtype() != DType::U32
            || topk != 1
            || tokens == 0
            || tokens > i32::MAX as usize / n
            || input.dims() != [tokens, 1, k]
            || !packed.device().same_device(self.raw.device())
            || !input.device().same_device(packed.device())
            || !ids.device().same_device(packed.device())
        {
            candle_core::bail!("unsupported device expert prefill call");
        }
        let stream = input.device().as_cuda_device()?.cuda_stream();
        super::uncaptured(&stream)?;
        super::runtime::retain_iq(self, &stream)?;
        stream.context().bind_to_thread().map_err(Error::wrap)?;
        let input = input.contiguous()?;
        let input = if input.layout().start_offset() % ACTIVATION_ALIGN_HALVES == 0 {
            input
        } else {
            input.force_contiguous()?
        };
        let packed = packed.contiguous()?;
        let call = RoutedCall {
            experts,
            n,
            k,
            tokens,
            topk,
            input,
            ids: ids.contiguous()?,
        };
        let output = unsafe { Tensor::empty((tokens, topk, n), DType::F16, packed.device())? };
        let (tables, sort_ids) = match existing_tables {
            Some(tables) => (tables.clone(), false),
            None => (call.tables(packed.device())?, true),
        };
        let mut args = call.args_with_weight(
            self,
            crate::v100::device_ptr::<u8>(&packed)?,
            &call.input,
            &output,
            &tables,
            1,
        )?;
        if !sort_ids {
            args.ids = std::ptr::null();
        }
        self.lane.reserve_prefill(n * k)?;
        let status = {
            let mut state = self.lane.state.lock().unwrap();
            let DenseState {
                prefill,
                resident_prefill,
                moe,
                ..
            } = &mut *state;
            let slab = prefill.as_mut().expect("reserved expert prefill slab");
            let bytes = slab.len() * std::mem::size_of::<f16>();
            let overlap = overlap && bytes <= MAX_COMPACT_EXPERT_WORKSPACE_MIB * MIB_BYTES;
            if overlap && resident_prefill.is_none() {
                *resident_prefill =
                    Some(unsafe { stream.alloc::<f16>(slab.len()) }.map_err(Error::wrap)?);
                tracing::info!(
                    overlap_bytes = bytes,
                    "V100 resident expert overlap workspace allocated"
                );
            }
            let (workspace, _guard) = slab.device_ptr_mut(&stream);
            if let Some(overlap_slab) = resident_prefill.as_mut().filter(|_| overlap) {
                let overlap_bytes = overlap_slab.len() * std::mem::size_of::<f16>();
                let (overlap_ptr, _guard) = overlap_slab.device_ptr_mut(&stream);
                let handles = moe.as_ref().expect("reserved MoE streams").handles();
                unsafe {
                    mistralrs_v100_gguf_iq_expert_overlap_f16(
                        &args,
                        self.expert_copy(),
                        workspace as *mut c_void,
                        bytes as u64,
                        overlap_ptr as *mut c_void,
                        overlap_bytes as u64,
                        &handles,
                        stream.cu_stream(),
                    )
                }
            } else if self.lane.resident_schedule.compact_grid {
                unsafe {
                    mistralrs_v100_gguf_iq_expert_compact_f16(
                        &args,
                        self.expert_copy(),
                        workspace as *mut c_void,
                        bytes as u64,
                        stream.cu_stream(),
                    )
                }
            } else {
                unsafe {
                    mistralrs_v100_gguf_iq_expert_f16(
                        &args,
                        self.expert_copy(),
                        workspace as *mut c_void,
                        bytes as u64,
                        stream.cu_stream(),
                    )
                }
            }
        };
        if status != 0 {
            candle_core::bail!("device expert prefill failed with CUDA status {status}");
        }
        Ok((output, tables))
    }

    /// silu(gate) * up of one routed call through the F16 copies of this gate stack and `up`, bit for bit the two
    /// gather calls followed by candle's f16 silu and mul: `[tokens, topk, n]` f16 for `input: [tokens, 1, k]` and u32
    /// `ids: [tokens, topk]`, or `None` when the F16 route does not take the call.
    pub(crate) fn expert_glu(
        self: &Arc<Self>,
        up: &Arc<Self>,
        input: &Tensor,
        ids: &Tensor,
    ) -> Result<Option<Tensor>> {
        let Some(call) = self.glu_call(up, input, ids)? else {
            return Ok(None);
        };
        let device = self.raw.device();
        let stream = device.as_cuda_device()?.cuda_stream();
        let capturing =
            super::runtime::retain_iq(self, &stream)? | super::runtime::retain_iq(up, &stream)?;
        stream.context().bind_to_thread().map_err(Error::wrap)?;
        // Safety: the kernel writes every route's row.
        let output =
            unsafe { Tensor::empty((call.tokens, call.topk, call.n), DType::F16, device)? };
        let tables = call.tables(device)?;
        let gate_args = call.args(self, &call.input, &output, &tables, 1)?;
        let up_args = call.args(up, &call.input, &output, &tables, 1)?;
        let status = {
            let mut state = self.lane.state.lock().unwrap();
            let Some(slab) = state.prefill.as_mut() else {
                return Ok(None);
            };
            let bytes = slab.len() * std::mem::size_of::<f16>();
            let (workspace, _guard) = slab.device_ptr_mut(&stream);
            unsafe {
                mistralrs_v100_gguf_iq_expert_glu_f16(
                    &gate_args,
                    &up_args,
                    self.expert_copy(),
                    workspace as *mut c_void,
                    bytes as u64,
                    stream.cu_stream(),
                )
            }
        };
        if status != 0 {
            candle_core::bail!("V100 GGUF expert GLU kernel failed with CUDA status {status}");
        }
        if capturing {
            for tensor in [&call.input, &call.ids, &output, &tables] {
                super::runtime::retain_iq_tensor(tensor)?;
            }
        }
        Ok(Some(output))
    }

    /// down of silu(gate) * up of one routed call through the copies of this gate stack, `up` and `down` under one
    /// expert sort, bit for bit `expert_glu` followed by down's gather call: `[tokens, topk, k]` f16 for
    /// `input: [tokens, 1, k]` and u32 `ids: [tokens, topk]`, or `None` when the copy route does not take the call.
    pub(crate) fn expert_moe(
        self: &Arc<Self>,
        up: &Arc<Self>,
        down: &Arc<Self>,
        input: &Tensor,
        ids: &Tensor,
    ) -> Result<Option<Tensor>> {
        let Some(call) = self.glu_call(up, input, ids)? else {
            return Ok(None);
        };
        let (n, k, tokens, topk) = (call.n, call.k, call.tokens, call.topk);
        if down.shape != [call.experts, k, n]
            || !down.expert_f16
            || down.audit
            || down.reference_run().is_some()
            || !down.raw.device().same_device(self.raw.device())
            || !down.tile_gemm.is_some_and(|tile| tile.routed_f16(tokens))
            || tokens * topk * k > i32::MAX as usize
        {
            return Ok(None);
        }
        let device = self.raw.device();
        let stream = device.as_cuda_device()?.cuda_stream();
        let capturing = super::runtime::retain_iq(self, &stream)?
            | super::runtime::retain_iq(up, &stream)?
            | super::runtime::retain_iq(down, &stream)?;
        stream.context().bind_to_thread().map_err(Error::wrap)?;
        // Safety: the GLU GEMM writes every route's row of `act`, down's GEMM every row of `output`.
        let act = unsafe { Tensor::empty((tokens, topk, n), DType::F16, device)? };
        let output = unsafe { Tensor::empty((tokens, topk, k), DType::F16, device)? };
        let tables = call.tables(device)?;
        let gate_args = call.args(self, &call.input, &act, &tables, 1)?;
        let up_args = call.args(up, &call.input, &act, &tables, 1)?;
        let down_args = Args {
            n: k as i32,
            k: n as i32,
            ..call.args(down, &act, &output, &tables, topk)?
        };
        let schedule = self
            .tile_gemm
            .map_or(MoeSchedule::Serial, TileGemm::moe_schedule);
        let status = {
            let mut state = self.lane.state.lock().unwrap();
            let DenseState { prefill, moe, .. } = &mut *state;
            let Some(slab) = prefill.as_mut() else {
                return Ok(None);
            };
            let handles = moe.as_ref().map(MoeStreams::handles);
            let (schedule, handles) = match &handles {
                Some(handles) => (schedule, handles as *const MoeHandles),
                None => (MoeSchedule::Serial, std::ptr::null()),
            };
            let bytes = slab.len() * std::mem::size_of::<f16>();
            let (workspace, _guard) = slab.device_ptr_mut(&stream);
            unsafe {
                mistralrs_v100_gguf_iq_expert_moe_f16(
                    &gate_args,
                    &up_args,
                    &down_args,
                    self.expert_copy(),
                    down.expert_copy(),
                    schedule,
                    workspace as *mut c_void,
                    bytes as u64,
                    handles,
                    stream.cu_stream(),
                )
            }
        };
        if status != 0 {
            candle_core::bail!("V100 GGUF expert MoE kernels failed with CUDA status {status}");
        }
        if capturing {
            for tensor in [&call.input, &call.ids, &act, &output, &tables] {
                super::runtime::retain_iq_tensor(tensor)?;
            }
        }
        Ok(Some(output))
    }

    /// The routed call of a fused GLU of this gate stack with `up`, its activations aligned and contiguous; `None` when
    /// the copy route does not take it.
    fn glu_call(&self, up: &Self, input: &Tensor, ids: &Tensor) -> Result<Option<RoutedCall>> {
        let &[experts, n, k] = self.shape.as_slice() else {
            return Ok(None);
        };
        let (tokens, topk) = ids.dims2()?;
        if !(self.expert_f16 && up.expert_f16)
            || !unsafe { mistralrs_v100_gguf_expert_glu_supported(n as i32) }
            || self.audit
            || up.audit
            || self.reference_run().is_some()
            || up.reference_run().is_some()
            || (&up.shape, up.dtype, up.row_bytes, up.column_offset)
                != (&self.shape, self.dtype, self.row_bytes, self.column_offset)
            || !up.raw.device().same_device(self.raw.device())
            || !self.tile_gemm.is_some_and(|tile| tile.routed_f16(tokens))
            || input.dtype() != DType::F16
            || ids.dtype() != DType::U32
            || input.dims() != [tokens, 1, k]
            || !input.device().same_device(self.raw.device())
            || tokens * topk * n > i32::MAX as usize
        {
            return Ok(None);
        }
        let input = input.contiguous()?;
        let input = if input.layout().start_offset() % ACTIVATION_ALIGN_HALVES == 0 {
            input
        } else {
            input.force_contiguous()?
        };
        Ok(Some(RoutedCall {
            experts,
            n,
            k,
            tokens,
            topk,
            input,
            ids: ids.contiguous()?,
        }))
    }

    /// The copy this stack's routed prefill calls go through.
    fn expert_copy(&self) -> ExpertCopy {
        self.tile_gemm
            .map_or(ExpertCopy::F16, TileGemm::expert_copy)
    }

    /// Whether the tile GEMM takes a call of this many tokens (dense) or tokens routed to experts.
    fn tile_covers(&self, tokens: usize, routed: bool) -> bool {
        self.tile_gemm.is_some_and(|tile| {
            if routed {
                tile.covers_routed(tokens)
            } else {
                tile.covers_dense(tokens)
            }
        })
    }

    /// Whether this plane's dense GEMV calls take the DeepSeek-V4.1 kernels where they cover the shape.
    pub(crate) fn uses_dsv41_dense(&self) -> bool {
        self.dsv41_dense
    }

    /// This weight's row-tiled plane for a fused kernel to read in place; `None` when it is not tiled, or when a
    /// benchmark reference or audit run must see every call.
    pub(crate) fn tiled_plane(&self) -> Option<TiledPlane<'_>> {
        (self.tiled && !self.audit && self.reference_run().is_none()).then_some(TiledPlane {
            raw: &self.raw,
            chunks: self.dsv41_chunks.as_ref(),
            q4_chunks: self.q4_chunks.as_ref(),
            shape: &self.shape,
            dtype: self.dtype,
            row_bytes: self.row_bytes,
            column_offset: self.column_offset,
        })
    }

    /// Runs `f` with the split workspace of this weight's stream lane, held for the launch; its kernels leave the
    /// counters zeroed after every call.
    pub(crate) fn with_split_workspace<R>(
        &self,
        stream: &Arc<CudaStream>,
        f: impl FnOnce(*mut u32) -> Result<R>,
    ) -> Result<R> {
        let mut state = self.lane.state.lock().unwrap();
        let (ptr, _guard) = state.split.device_ptr_mut(stream);
        f(ptr as *mut u32)
    }

    fn reference_run(&self) -> Option<&Arc<Self>> {
        self.reference
            .as_ref()
            .filter(|_| BENCH_REFERENCE.load(Ordering::Acquire))
    }

    fn audit_forward(
        self: &Arc<Self>,
        input: &Tensor,
        ids: Option<&Tensor>,
        partial: bool,
    ) -> Result<Tensor> {
        super::uncaptured(&self.lane.stream)?;
        let projection = |backend| {
            Arc::new(Self {
                raw: self.raw.clone(),
                shape: self.shape.clone(),
                dtype: self.dtype,
                row_bytes: self.row_bytes,
                column_offset: self.column_offset,
                lane: self.lane.clone(),
                backend,
                tiled: self.tiled,
                audit: false,
                small_head: false,
                dense_gemv: None,
                dsv41_dense: false,
                dsv41_chunks: None,
                q4_chunks: None,
                dense_prefill: None,
                stable_dense_prefill: false,
                tile_gemm: None,
                dequant_tiled: false,
                expert_f16: false,
                expert_gemv: None,
                split_k: false,
                replay: None,
                reference: None,
            })
        };
        let expected = projection(Backend::Reference).forward(input, ids, partial)?;
        let actual = projection(Backend::TensorCore).forward(input, ids, partial)?;
        let values = |tensor: &Tensor| tensor.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>();
        let expected_values = values(&expected)?;
        let actual_values = values(&actual)?;
        let norm = expected_values
            .iter()
            .map(|&x| f64::from(x).powi(2))
            .sum::<f64>();
        let delta = expected_values
            .iter()
            .zip(&actual_values)
            .map(|(&a, &b)| f64::from(a - b).powi(2))
            .sum::<f64>();
        let maximum = expected_values
            .iter()
            .zip(&actual_values)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0f32, f32::max);
        let changed = expected_values
            .iter()
            .zip(&actual_values)
            .filter(|(a, b)| a != b)
            .count();
        let record = serde_json::json!({"device":self.lane.stream.context().ordinal(),"dtype":self.dtype,"shape":self.shape,"input":input.dims(),"partial":partial,"normalized_l2":(delta / norm.max(f64::MIN_POSITIVE)).sqrt(),"maximum_absolute_error":maximum,"changed":changed,"elements":expected_values.len()});
        std::io::stderr()
            .lock()
            .write_all(format!("IQ_AUDIT {record}\n").as_bytes())
            .map_err(Error::wrap)?;
        Ok(expected)
    }

    pub(super) fn memory(&self) -> super::moe::PlaneMemory {
        let (device_plane_bytes, host_plane_bytes) = match &self.raw {
            Plane::Device(tensor) => (tensor.elem_count(), 0),
            Plane::Host(plane) => (0, plane.bytes()),
            Plane::MappedRows(..) => (0, 0),
        };
        let state = self.lane.state.lock().unwrap();
        super::moe::PlaneMemory {
            device_plane_bytes,
            host_plane_bytes,
            decode_copy_bytes: self.dsv41_chunks.as_ref().map_or(0, Tensor::elem_count)
                + self.q4_chunks.as_ref().map_or(0, Tensor::elem_count),
            prefill_workspace_bytes: state
                .prefill
                .as_ref()
                .map_or(0, |slab| slab.len() * std::mem::size_of::<f16>())
                + state.packed_prefill.as_ref().map_or(0, CudaSlice::len),
        }
    }

    fn dense(self: &Arc<Self>, launch: Launch<'_>, partial: bool) -> Result<Tensor> {
        let stream = &self.lane.stream;
        let capturing = super::runtime::retain_iq(self, stream)?;
        stream.context().bind_to_thread().map_err(Error::wrap)?;
        let n = self.shape[0];
        let k = self.shape[1];
        let m = launch.tokens;
        if m > i32::MAX as usize
            || m.checked_mul(n)
                .is_none_or(|count| count > i32::MAX as usize)
        {
            candle_core::bail!("IQ reference output exceeds supported dimensions");
        }
        if !capturing && m == 1 {
            if let Some(replay) = &self.replay {
                return replay.lock().unwrap().forward(
                    launch.input.unwrap(),
                    Shape::from(launch.shape),
                    partial,
                );
            }
        }
        let prefill = self.dense_prefill.is_some_and(|prefill| prefill.covers(m));
        let tensorcore = prefill
            || (self.backend == Backend::TensorCore
                && !(self.small_head && (partial || m > MMA_DENSE_ROWS)));
        let half_output = prefill && !partial;
        let tile = (self.stable_dense_prefill && prefill && !capturing)
            .then_some(STABLE_DENSE_PREFILL_ROWS);
        let padded = tile.map_or(m, |tile| m.next_multiple_of(tile));
        let input =
            launch
                .input
                .unwrap()
                .to_dtype(if tensorcore { DType::F16 } else { DType::F32 })?;
        let input = if padded == m {
            input
        } else {
            let tail = Tensor::zeros((padded - m, k), input.dtype(), input.device())?;
            Tensor::cat(&[input.reshape((m, k))?, tail], 0)?
        };
        let mut output32 = (!half_output)
            .then(|| unsafe { stream.alloc::<f32>(padded * n) })
            .transpose()
            .map_err(Error::wrap)?;
        let mut output16 = half_output
            .then(|| unsafe { stream.alloc::<f16>(padded * n) })
            .transpose()
            .map_err(Error::wrap)?;
        {
            let mut state = self.lane.state.lock().unwrap();
            if !capturing {
                stream.wait(&self.lane.completion).map_err(Error::wrap)?;
            }
            let DenseState {
                blas,
                decoded,
                workspace,
                prefill: prefill_slab,
                packed_prefill,
                ..
            } = &mut *state;
            let weights = self.raw.tensor().map(Tensor::storage_and_layout);
            let weight_slice = weights
                .as_ref()
                .map(|(storage, _)| {
                    let Storage::Cuda(storage) = &**storage else {
                        unreachable!()
                    };
                    storage.as_cuda_slice::<u8>()
                })
                .transpose()?;
            let weight_pointer = weight_slice.as_ref().map(|slice| slice.device_ptr(stream));
            let restored = packed_prefill
                .as_mut()
                .filter(|_| prefill && weight_pointer.is_none())
                .zip(self.dsv41_chunks.as_ref());
            let restored_ptr = restored
                .map(|(slab, chunks)| {
                    let (pointer, guard) = slab.device_ptr_mut(stream);
                    dsv41_dense::restore_planes(chunks, pointer, self.row_bytes, n, k)?;
                    Ok::<_, Error>((pointer, guard))
                })
                .transpose()?;
            let weight_ptr = match (&weight_pointer, &restored_ptr) {
                (Some((pointer, _)), _) | (_, Some((pointer, _))) => *pointer,
                _ => self.raw.ptr()?,
            };
            let (input_storage, input_layout) = input.storage_and_layout();
            let Storage::Cuda(input_storage) = &*input_storage else {
                unreachable!()
            };
            let (input_ptr, _ig) = if tensorcore {
                input_storage.as_cuda_slice::<f16>()?.device_ptr(stream)
            } else {
                input_storage.as_cuda_slice::<f32>()?.device_ptr(stream)
            };
            let input_ptr =
                input_ptr + (input_layout.start_offset() * input.dtype().size_in_bytes()) as u64;
            let (output_ptr, _og) = match (&mut output32, &mut output16) {
                (Some(output), _) => output.device_ptr_mut(stream),
                (None, Some(output)) => output.device_ptr_mut(stream),
                (None, None) => unreachable!(),
            };
            let (decoded_ptr, decoded_len, max_rows, _dg) = if prefill {
                let slab = prefill_slab
                    .as_mut()
                    .expect("dense prefill slab is reserved at load");
                let len = slab.len();
                let (ptr, guard) = slab.device_ptr_mut(stream);
                // Shared expert allocations must not choose the dense GEMM's row tiling.
                let rows = if self.dsv41_dense {
                    prefill_rows(n, k, EXPERT_PREFILL_BYTES)
                } else {
                    n
                };
                (ptr, len, rows, guard)
            } else {
                let len = decoded.len();
                let (ptr, guard) = decoded.device_ptr_mut(stream);
                (ptr, len, SLAB_ROWS, guard)
            };
            let (_workspace_ptr, _bg) = workspace.device_ptr_mut(stream);
            let args = Args {
                weight: weight_ptr as *const u8,
                input: std::ptr::null(),
                ids: std::ptr::null(),
                output: decoded_ptr as *mut c_void,
                scratch: std::ptr::null_mut(),
                split: std::ptr::null_mut(),
                row_bytes: self.row_bytes as u64,
                dtype: self.dtype,
                n: n as i32,
                k: k as i32,
                column_offset: self.column_offset as i32,
                experts: 1,
                tokens: padded as i32,
                topk: 1,
                input_slots: 1,
                f32_output: i32::from(!tensorcore),
                tiled: i32::from(self.tiled),
                splits: 1,
            };
            dense::Dispatch {
                args,
                input: input_ptr,
                output: output_ptr,
                max_rows,
                decoded_len,
                split_k: self.split_k,
                half_output,
                token_tile: tile,
                tiled_dequant: prefill && self.dequant_tiled,
            }
            .enqueue(blas, stream)?;
            if !capturing {
                self.lane.completion.record(stream).map_err(Error::wrap)?;
            }
        }
        let device = self.raw.device().as_cuda_device()?.clone();
        let storage = match (output32, output16) {
            (Some(output), _) => CudaStorage::wrap_cuda_slice(output, device),
            (None, Some(output)) => CudaStorage::wrap_cuda_slice(output, device),
            (None, None) => unreachable!(),
        };
        let tensor = if padded == m {
            Tensor::from((Storage::Cuda(storage), Shape::from(launch.shape)))
        } else {
            Tensor::from((Storage::Cuda(storage), Shape::from((padded, n))))
                .narrow(0, 0, m)?
                .force_contiguous()?
                .reshape(launch.shape)?
        };
        if capturing {
            super::runtime::retain_iq_tensor(launch.input.unwrap())?;
            super::runtime::retain_iq_tensor(&input)?;
            super::runtime::retain_iq_tensor(&tensor)?;
        }
        if partial || half_output {
            Ok(tensor)
        } else {
            let output = tensor.to_dtype(DType::F16)?;
            if capturing {
                super::runtime::retain_iq_tensor(&output)?;
            }
            Ok(output)
        }
    }

    pub(crate) fn embedding(self: &Arc<Self>, ids: &Tensor) -> Result<Tensor> {
        if let Some(reference) = self.reference_run() {
            return reference.embedding(ids);
        }
        if self.shape.len() != 2
            || ids.dtype() != DType::U32
            || ids.elem_count() == 0
            || !ids.device().same_device(self.raw.device())
        {
            candle_core::bail!(
                "GGUF IQ CUDA embedding requires nonempty U32 ids on the weight device"
            );
        }
        let ids = ids.contiguous()?;
        let mut shape = ids.dims().to_vec();
        shape.push(self.shape[1]);
        self.launch::<f16>(Launch {
            input: None,
            ids: Some(&ids),
            shape,
            tokens: ids.elem_count(),
            topk: 1,
            input_slots: 1,
            resident_expert_f16: false,
            resident_schedule: ResidentSchedule::default(),
        })
    }

    fn launch<T: WithDType + DeviceRepr + candle_core::cuda_backend::CudaDType>(
        self: &Arc<Self>,
        launch: Launch<'_>,
    ) -> Result<Tensor> {
        self.launch_with_scratch::<T>(launch, None)
            .map(|(out, _)| out)
    }

    fn launch_with_scratch<T: WithDType + DeviceRepr + candle_core::cuda_backend::CudaDType>(
        self: &Arc<Self>,
        launch: Launch<'_>,
        existing_scratch: Option<CudaSlice<u32>>,
    ) -> Result<(Tensor, Option<CudaSlice<u32>>)> {
        let device = self.raw.device().as_cuda_device()?;
        let stream = device.cuda_stream();
        let capturing = super::runtime::retain_iq(self, &stream)?;
        if capturing {
            if let Some(input) = launch.input {
                super::runtime::retain_iq_tensor(input)?;
            }
            if let Some(ids) = launch.ids {
                super::runtime::retain_iq_tensor(ids)?;
            }
        }
        stream.context().bind_to_thread().map_err(Error::wrap)?;
        let count = launch
            .shape
            .iter()
            .try_fold(1usize, |n, &dim| n.checked_mul(dim))
            .ok_or_else(|| Error::msg("GGUF IQ output shape overflow"))?;
        if launch.tokens > i32::MAX as usize
            || launch.topk > i32::MAX as usize
            || count > i32::MAX as usize
        {
            candle_core::bail!("GGUF IQ launch exceeds supported dimensions");
        }
        let mut output = unsafe { stream.alloc::<T>(count) }.map_err(Error::wrap)?;
        let grouped = launch.ids.is_some()
            && T::DTYPE == DType::F16
            && !launch.resident_expert_f16
            && self
                .expert_gemv
                .is_some_and(|schedule| schedule.grouped(launch.tokens));
        let tile = launch.input.is_some()
            && (launch.resident_expert_f16
                || self.tile_covers(launch.tokens, launch.ids.is_some()))
            && (launch.ids.is_none() || T::DTYPE == DType::F16);
        let expert_f16 = tile
            && launch.ids.is_some()
            && self.expert_f16
            && (launch.resident_expert_f16
                || self
                    .tile_gemm
                    .is_some_and(|tile| tile.routed_f16(launch.tokens)));
        // Sorted offsets, route order and tile starts of the grouped kernels.
        let group_len = 2 * (self.shape[0] + 1) + launch.tokens * launch.topk;
        let reuse_tables = existing_scratch.is_some() && expert_f16 && !capturing;
        let mut group_scratch = match existing_scratch.filter(|_| reuse_tables) {
            Some(scratch) => Some(scratch),
            None => (grouped || (tile && launch.ids.is_some()))
                .then(|| unsafe { stream.alloc::<u32>(group_len) })
                .transpose()
                .map_err(Error::wrap)?,
        };
        {
            let raw_storage = self.raw.tensor().map(Tensor::storage_and_layout);
            let raw_slice = raw_storage
                .as_ref()
                .map(|(storage, _)| {
                    let Storage::Cuda(storage) = &**storage else {
                        unreachable!()
                    };
                    storage.as_cuda_slice::<u8>()
                })
                .transpose()?;
            let raw_pointer = raw_slice.as_ref().map(|slice| slice.device_ptr(&stream));
            let weight_ptr = match &raw_pointer {
                Some((ptr, _)) => *ptr,
                None => self.raw.ptr()?,
            };
            let input_storage = launch.input.map(Tensor::storage_and_layout);
            let input_slice = input_storage
                .as_ref()
                .map(|(storage, _)| {
                    let Storage::Cuda(storage) = &**storage else {
                        unreachable!()
                    };
                    storage.as_cuda_slice::<f16>()
                })
                .transpose()?;
            let input_pointer = input_slice.as_ref().map(|slice| slice.device_ptr(&stream));
            let ids_storage = launch.ids.map(Tensor::storage_and_layout);
            let ids_slice = ids_storage
                .as_ref()
                .map(|(storage, _)| {
                    let Storage::Cuda(storage) = &**storage else {
                        unreachable!()
                    };
                    storage.as_cuda_slice::<u32>()
                })
                .transpose()?;
            let ids_pointer = ids_slice.as_ref().map(|slice| slice.device_ptr(&stream));
            let (output_ptr, _og) = output.device_ptr_mut(&stream);
            let n = self.shape[self.shape.len() - 2];
            let k = *self.shape.last().unwrap();
            let blocks = n.div_ceil(PACKED_ROWS)
                * if launch.ids.is_some() {
                    launch.tokens * launch.topk
                } else {
                    launch.tokens.div_ceil(MMA_DENSE_ROWS)
                };
            let splits = if !tile
                && self.backend == Backend::TensorCore
                && launch.input.is_some()
                && k >= MMA_SPLIT_MIN_K
                && blocks < MMA_MIN_BLOCKS
                && count <= DEQUANT_BYTES / std::mem::size_of::<f32>() / MMA_SPLITS
            {
                MMA_SPLITS
            } else {
                1
            };
            let head = !tile && self.small_head && launch.tokens == 1 && T::DTYPE == DType::F16;
            let dense_gemv = !tile
                && launch.input.is_some()
                && launch.ids.is_none()
                && !head
                && self
                    .dense_gemv
                    .is_some_and(|gemv| gemv.covers(launch.tokens, T::DTYPE == DType::F32));
            let mut lane_state =
                (splits > 1 || dense_gemv || expert_f16).then(|| self.lane.state.lock().unwrap());
            let (scratch_pointer, split_pointer, copy_pointer, overlap) = match lane_state.as_mut()
            {
                Some(state) => {
                    let DenseState {
                        decoded,
                        split,
                        prefill,
                        resident_prefill,
                        moe,
                        ..
                    } = &mut **state;
                    let scratch = if splits > 1 {
                        Some(decoded.device_ptr_mut(&stream))
                    } else {
                        None
                    };
                    let split = if dense_gemv {
                        Some(split.device_ptr_mut(&stream))
                    } else {
                        None
                    };
                    let overlap =
                        if launch.resident_schedule.whole_overlap && !capturing && expert_f16 {
                            let halves = prefill
                                .as_ref()
                                .expect("reserved expert prefill slab")
                                .len();
                            let bytes = halves * std::mem::size_of::<f16>();
                            if bytes <= MAX_COMPACT_EXPERT_WORKSPACE_MIB * MIB_BYTES {
                                if resident_prefill
                                    .as_ref()
                                    .is_none_or(|slab| slab.len() < halves)
                                {
                                    *resident_prefill = Some(
                                        unsafe { stream.alloc::<f16>(halves) }
                                            .map_err(Error::wrap)?,
                                    );
                                }
                                let slab = resident_prefill.as_mut().unwrap();
                                let bytes = slab.len() * std::mem::size_of::<f16>();
                                let handles = moe.as_ref().expect("reserved MoE streams").handles();
                                Some((slab.device_ptr_mut(&stream), bytes, handles))
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                    // The slab reserved at load for this lane's largest F16 copy of a group of experts.
                    let copy = prefill.as_mut().filter(|_| expert_f16).map(|slab| {
                        let halves = slab.len();
                        (slab.device_ptr_mut(&stream), halves)
                    });
                    (scratch, split, copy, overlap)
                }
                None => (None, None, None, None),
            };
            let group_pointer = group_scratch
                .as_mut()
                .map(|slice| slice.device_ptr_mut(&stream));
            let scratch = match (&scratch_pointer, &group_pointer) {
                (Some((ptr, _)), _) | (None, Some((ptr, _))) => *ptr as *mut f32,
                (None, None) => std::ptr::null_mut(),
            };
            let args = Args {
                weight: weight_ptr as *const u8,
                input: input_pointer.as_ref().map_or(std::ptr::null(), |(ptr, _)| {
                    (*ptr
                        + (input_storage.as_ref().unwrap().1.start_offset()
                            * std::mem::size_of::<f16>()) as u64)
                        as *const c_void
                }),
                ids: if reuse_tables && copy_pointer.is_some() {
                    std::ptr::null()
                } else {
                    ids_pointer.as_ref().map_or(std::ptr::null(), |(ptr, _)| {
                        (*ptr
                            + (ids_storage.as_ref().unwrap().1.start_offset()
                                * std::mem::size_of::<u32>()) as u64)
                            as *const u32
                    })
                },
                output: output_ptr as *mut c_void,
                scratch,
                split: split_pointer
                    .as_ref()
                    .map_or(std::ptr::null_mut(), |(ptr, _)| *ptr as *mut u32),
                row_bytes: self.row_bytes as u64,
                dtype: self.dtype,
                n: self.shape[self.shape.len() - 2] as i32,
                k: *self.shape.last().unwrap() as i32,
                column_offset: self.column_offset as i32,
                experts: if self.shape.len() == 3 {
                    self.shape[0] as i32
                } else {
                    1
                },
                tokens: launch.tokens as i32,
                topk: launch.topk as i32,
                input_slots: launch.input_slots as i32,
                f32_output: i32::from(T::DTYPE == DType::F32),
                tiled: i32::from(self.tiled),
                splits: splits as i32,
            };
            let status = unsafe {
                if launch.input.is_some() {
                    if let Some(((copy, _), halves)) = &copy_pointer {
                        let compact = launch.resident_schedule.compact_grid;
                        if compact && !COMPACT_GRID_REPORTED.swap(true, Ordering::Relaxed) {
                            tracing::info!(n, k, "V100 resident expert compact grid requested");
                        }
                        let bytes = (*halves * std::mem::size_of::<f16>()) as u64;
                        if let Some(((other, _), extra_bytes, handles)) = &overlap {
                            let mut plan = ExpertOverlap {
                                workspace: *other as *mut c_void,
                                bytes: *extra_bytes as u64,
                                streams: handles,
                                compact_grid: i32::from(compact),
                                groups: 0,
                            };
                            let expert_copy = self.expert_copy();
                            let kernel =
                                launch.resident_schedule.overlap_kernel(&args, expert_copy);
                            let execute = match kernel {
                                ResidentOverlapKernel::PackedTailB64(_) => {
                                    mistralrs_v100_gguf_iq_expert_whole_overlap_packed_tail_b64_f16
                                }
                                ResidentOverlapKernel::PackedTailB128(_) => {
                                    mistralrs_v100_gguf_iq_expert_whole_overlap_packed_tail_b128_f16
                                }
                                ResidentOverlapKernel::PackedB192(_) => {
                                    mistralrs_v100_gguf_iq_expert_whole_overlap_packed_b192_f16
                                }
                                ResidentOverlapKernel::PackedB128(_) => {
                                    mistralrs_v100_gguf_iq_expert_whole_overlap_packed_b128_f16
                                }
                                ResidentOverlapKernel::PackedB64(_) => {
                                    mistralrs_v100_gguf_iq_expert_whole_overlap_packed_b64_f16
                                }
                                ResidentOverlapKernel::Wide192 => {
                                    mistralrs_v100_gguf_iq_expert_whole_overlap_wide192_f16
                                }
                                ResidentOverlapKernel::Slab => {
                                    mistralrs_v100_gguf_iq_expert_whole_overlap_f16
                                }
                            };
                            let status = execute(
                                &args,
                                expert_copy,
                                *copy as *mut c_void,
                                bytes,
                                &mut plan,
                                stream.cu_stream(),
                            );
                            if status == 0 && plan.groups > 1 {
                                match kernel {
                                    ResidentOverlapKernel::PackedTailB64(projection) => {
                                        projection.report_tail(&args, plan.groups, 64);
                                    }
                                    ResidentOverlapKernel::PackedTailB128(projection) => {
                                        projection.report_tail(&args, plan.groups, 128);
                                    }
                                    ResidentOverlapKernel::PackedB192(projection) => {
                                        projection.report_b192(&args, plan.groups);
                                    }
                                    ResidentOverlapKernel::PackedB128(projection) => {
                                        projection.report_b128(&args, plan.groups);
                                    }
                                    ResidentOverlapKernel::PackedB64(projection) => {
                                        projection.report_b64(&args, plan.groups);
                                    }
                                    ResidentOverlapKernel::Wide192
                                        if !WIDE192_GATE_UP_REPORTED
                                            .swap(true, Ordering::Relaxed) =>
                                    {
                                        tracing::info!(
                                            n,
                                            k,
                                            tokens = args.tokens,
                                            topk = args.topk,
                                            dtype = args.dtype,
                                            groups = plan.groups,
                                            "V100 resident wide192 gate/up launched"
                                        );
                                    }
                                    _ => {}
                                }
                            }
                            if plan.groups > 1
                                && !WHOLE_OVERLAP_REPORTED.swap(true, Ordering::Relaxed)
                            {
                                tracing::info!(
                                    n,
                                    k,
                                    groups = plan.groups,
                                    extra_workspace_bytes = *extra_bytes,
                                    compact_grid = compact,
                                    "V100 whole-stack resident expert overlap active"
                                );
                            }
                            status
                        } else {
                            let execute = if compact {
                                mistralrs_v100_gguf_iq_expert_compact_f16
                            } else {
                                mistralrs_v100_gguf_iq_expert_f16
                            };
                            execute(
                                &args,
                                self.expert_copy(),
                                *copy as *mut c_void,
                                bytes,
                                stream.cu_stream(),
                            )
                        }
                    } else if tile {
                        mistralrs_v100_gguf_iq_tile_gemm(&args, stream.cu_stream())
                    } else if head {
                        mistralrs_v100_gguf_iq_head(&args, stream.cu_stream())
                    } else if dense_gemv {
                        let chunks = self
                            .dsv41_chunks
                            .as_ref()
                            .filter(|_| dsv41_dense::q5k_dense_covers(n, k, launch.tokens));
                        if let Some(chunks) = &self.q4_chunks {
                            let args = Args {
                                weight: crate::v100::device_ptr::<u8>(chunks)? as *const u8,
                                ..args
                            };
                            mistralrs_v100_gguf_iq_dense_q4_chunks(&args, stream.cu_stream())
                        } else if let Some(chunks) = chunks {
                            dsv41_dense::q5k_dense(
                                &dsv41_dense::DenseCall {
                                    weight: crate::v100::device_ptr::<u8>(chunks)? as *const u8,
                                    input: args.input,
                                    output: args.output,
                                    split: args.split,
                                    row_bytes: self.row_bytes as u64,
                                    n,
                                    k,
                                    tokens: launch.tokens,
                                    f32_output: T::DTYPE == DType::F32,
                                },
                                stream.cu_stream(),
                            )
                        } else {
                            mistralrs_v100_gguf_iq_dense_gemv(&args, stream.cu_stream())
                        }
                    } else if grouped {
                        mistralrs_v100_gguf_iq_expert_group(&args, stream.cu_stream())
                    } else if self.expert_gemv.is_some()
                        && launch.ids.is_some()
                        && T::DTYPE == DType::F16
                    {
                        mistralrs_v100_gguf_iq_expert_gemv(&args, stream.cu_stream())
                    } else if self.backend == Backend::TensorCore
                        && launch.tokens * launch.topk <= MMA_MAX_ROUTES
                    {
                        mistralrs_v100_gguf_iq_mma(&args, stream.cu_stream())
                    } else {
                        mistralrs_v100_gguf_iq_matmul(&args, stream.cu_stream())
                    }
                } else {
                    mistralrs_v100_gguf_iq_embedding(&args, stream.cu_stream())
                }
            };
            if status != 0 {
                candle_core::bail!("V100 GGUF IQ kernel failed with CUDA status {status}");
            }
        }
        let tensor = Tensor::from((
            Storage::Cuda(CudaStorage::wrap_cuda_slice(output, device.clone())),
            Shape::from(launch.shape),
        ));
        if capturing {
            super::runtime::retain_iq_tensor(&tensor)?;
            if let Some(slice) = group_scratch.take() {
                super::runtime::retain_iq_tensor(&Tensor::from((
                    Storage::Cuda(CudaStorage::wrap_cuda_slice(slice, device.clone())),
                    Shape::from(group_len),
                )))?;
            }
        }
        Ok((tensor, group_scratch.filter(|_| expert_f16 && !capturing)))
    }
}

impl Drop for PackedGpu {
    fn drop(&mut self) {
        if let Err(error) = self.raw.device().synchronize() {
            tracing::error!("GGUF IQ completion failed during drop: {error}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{
        archive::GgufDType,
        capability::{IqProfile, PrefillGemm},
    };

    const PROJECTION_ROWS: usize = 6400;
    const PROJECTION_COLS: usize = 6144;
    const Q5_BLOCK_COLS: usize = 256;
    const Q5_BLOCK_BYTES: usize = 176;
    const SCALE_BYTES: [u8; 4] = [0x00, 0x24, 0x00, 0x20];
    const TOKEN_COUNTS: [usize; 3] = [10, 26, 96];
    const RNG_SEED: u64 = 0x15f2_a0c7_9473_b8de;
    const INPUT_SCALE: f32 = 0.05;
    const RANDOM_DENOMINATOR: f32 = 16_777_216.0;
    const OVERLAP_EXPERTS: usize = 5;
    const OVERLAP_ROWS: usize = 64;
    const OVERLAP_COLS: usize = 256;
    const OVERLAP_TOKENS: usize = 193;
    const IQ2_XXS_BLOCK_BYTES: usize = 66;
    const GRID_EXPERTS: usize = 5;
    const GRID_ROWS: usize = 1280;
    const GRID_COLS: usize = 2304;
    const GRID_TOKENS: usize = 2633;
    const GRID_TOPK: usize = 2;
    const SHARED_SHORT_ROWS: usize = 378;
    const SHARED_LONG_OFFSET: usize = 2048;

    fn packed_args((n, k, input_slots): (i32, i32, i32), dtype: GgufDType) -> Args {
        Args {
            weight: std::ptr::null(),
            input: std::ptr::null(),
            ids: std::ptr::null(),
            output: std::ptr::null_mut(),
            scratch: std::ptr::null_mut(),
            split: std::ptr::null_mut(),
            row_bytes: (k as usize / dtype.block_size().unwrap() * dtype.type_size().unwrap())
                as u64,
            dtype: dtype.raw() as i32,
            n,
            k,
            column_offset: 0,
            experts: RESIDENT_PACKED_EXPERTS,
            tokens: RESIDENT_PACKED_TOKENS,
            topk: RESIDENT_PACKED_TOPK,
            input_slots,
            f32_output: 0,
            tiled: 1,
            splits: 1,
        }
    }

    #[test]
    fn resident_packed_b128_dispatch_and_precedence() {
        use ResidentOverlapKernel::{PackedB128, PackedB192, PackedB64, Slab, Wide192};

        let default = ResidentSchedule {
            compact_grid: true,
            whole_overlap: true,
            ..ResidentSchedule::default()
        };
        let wide = ResidentSchedule {
            wide192_gate_up: true,
            ..default
        };
        let b64 = ResidentSchedule {
            packed_b64: true,
            ..wide
        };
        let b128 = ResidentSchedule {
            packed_b128: true,
            ..default
        };
        let all = ResidentSchedule {
            packed_b128: true,
            ..b64
        };
        let b192 = ResidentSchedule {
            packed_b192: true,
            ..default
        };
        let all_with_b192 = ResidentSchedule {
            packed_b192: true,
            ..all
        };
        let gate = packed_args(RESIDENT_PACKED_GATE_UP, GgufDType::IQ2_XS);
        assert_eq!(default.overlap_kernel(&gate, ExpertCopy::I8), Slab);
        assert_eq!(wide.overlap_kernel(&gate, ExpertCopy::I8), Wide192);
        for dtype in [GgufDType::IQ2_XXS, GgufDType::IQ2_XS, GgufDType::IQ1_M] {
            for (shape, projection) in [
                (RESIDENT_PACKED_GATE_UP, PackedProjection::GateUp),
                (RESIDENT_PACKED_GATE_UP_TP8, PackedProjection::GateUp),
                ((256, 5120, 1), PackedProjection::GateUp),
                ((512, 5120, 1), PackedProjection::GateUp),
                ((768, 5120, 1), PackedProjection::GateUp),
                (RESIDENT_PACKED_DOWN, PackedProjection::Down),
                (RESIDENT_PACKED_DOWN_TP8, PackedProjection::Down),
                ((5120, 256, RESIDENT_PACKED_TOPK), PackedProjection::Down),
                ((5120, 512, RESIDENT_PACKED_TOPK), PackedProjection::Down),
                ((5120, 768, RESIDENT_PACKED_TOPK), PackedProjection::Down),
            ] {
                let args = packed_args(shape, dtype);
                assert_eq!(
                    b64.overlap_kernel(&args, ExpertCopy::I8),
                    PackedB64(projection)
                );
                assert_eq!(
                    b128.overlap_kernel(&args, ExpertCopy::I8),
                    PackedB128(projection)
                );
                assert_eq!(
                    all.overlap_kernel(&args, ExpertCopy::I8),
                    PackedB128(projection)
                );
                for schedule in [b192, all_with_b192] {
                    assert_eq!(
                        schedule.overlap_kernel(&args, ExpertCopy::I8),
                        PackedB192(projection)
                    );
                }
            }
        }
        let tail = Args {
            tokens: gate.tokens - 1,
            ..gate
        };
        assert_eq!(all.overlap_kernel(&tail, ExpertCopy::I8), Wide192);
        assert_eq!(b128.overlap_kernel(&tail, ExpertCopy::I8), Slab);
        assert_eq!(all_with_b192.overlap_kernel(&tail, ExpertCopy::I8), Wide192);
        assert_eq!(b192.overlap_kernel(&tail, ExpertCopy::I8), Slab);
        let down_tail = Args {
            tokens: tail.tokens,
            ..packed_args(RESIDENT_PACKED_DOWN, GgufDType::IQ1_M)
        };
        assert_eq!(all.overlap_kernel(&down_tail, ExpertCopy::I8), Slab);
    }

    #[test]
    fn resident_packed_tail_keeps_full_chunk_and_fallback_dispatch() {
        use ResidentOverlapKernel::{PackedB192, PackedTailB128, PackedTailB64, Slab};

        let baseline = ResidentSchedule {
            compact_grid: true,
            whole_overlap: true,
            packed_b64: true,
            ..ResidentSchedule::default()
        };
        let b64 = ResidentSchedule {
            packed_tail: true,
            ..baseline
        };
        let b128_b192 = ResidentSchedule {
            packed_b128: true,
            packed_b192: true,
            ..b64
        };
        let b192_only = ResidentSchedule {
            packed_b64: false,
            packed_b128: false,
            ..b128_b192
        };
        for dtype in [GgufDType::IQ2_XXS, GgufDType::IQ2_XS, GgufDType::IQ1_M] {
            for (shape, projection) in [
                (RESIDENT_PACKED_GATE_UP, PackedProjection::GateUp),
                (RESIDENT_PACKED_GATE_UP_TP8, PackedProjection::GateUp),
                ((256, 5120, 1), PackedProjection::GateUp),
                ((512, 5120, 1), PackedProjection::GateUp),
                ((768, 5120, 1), PackedProjection::GateUp),
                (RESIDENT_PACKED_DOWN, PackedProjection::Down),
                (RESIDENT_PACKED_DOWN_TP8, PackedProjection::Down),
                ((5120, 256, RESIDENT_PACKED_TOPK), PackedProjection::Down),
                ((5120, 512, RESIDENT_PACKED_TOPK), PackedProjection::Down),
                ((5120, 768, RESIDENT_PACKED_TOPK), PackedProjection::Down),
            ] {
                let full = packed_args(shape, dtype);
                assert_eq!(
                    b128_b192.overlap_kernel(&full, ExpertCopy::I8),
                    PackedB192(projection)
                );
                for tokens in [
                    RESIDENT_PACKED_TAIL_MIN_TOKENS,
                    2666,
                    RESIDENT_PACKED_TOKENS - 1,
                ] {
                    let tail = Args { tokens, ..full };
                    assert_eq!(baseline.overlap_kernel(&tail, ExpertCopy::I8), Slab);
                    assert_eq!(b192_only.overlap_kernel(&tail, ExpertCopy::I8), Slab);
                    assert_eq!(
                        b64.overlap_kernel(&tail, ExpertCopy::I8),
                        PackedTailB64(projection)
                    );
                    assert_eq!(
                        b128_b192.overlap_kernel(&tail, ExpertCopy::I8),
                        PackedTailB128(projection)
                    );
                    let invalid = Args {
                        row_bytes: tail.row_bytes + 1,
                        ..tail
                    };
                    assert_eq!(b128_b192.overlap_kernel(&invalid, ExpertCopy::I8), Slab);
                }
                let too_short = Args {
                    tokens: RESIDENT_PACKED_TAIL_MIN_TOKENS - 1,
                    ..full
                };
                assert_eq!(b128_b192.overlap_kernel(&too_short, ExpertCopy::I8), Slab);
                let too_long = Args {
                    tokens: RESIDENT_PACKED_TOKENS + 1,
                    ..full
                };
                assert_eq!(b128_b192.overlap_kernel(&too_long, ExpertCopy::I8), Slab);
            }
        }
    }

    #[test]
    fn resident_packed_b128_rejects_unsupported_contracts() {
        let schedule = ResidentSchedule {
            compact_grid: true,
            whole_overlap: true,
            packed_b128: true,
            ..ResidentSchedule::default()
        };
        let b192 = ResidentSchedule {
            packed_b128: false,
            packed_b192: true,
            ..schedule
        };
        let gate = packed_args(RESIDENT_PACKED_GATE_UP, GgufDType::IQ2_XXS);
        for args in [
            Args {
                experts: gate.experts - 1,
                ..gate
            },
            Args {
                topk: gate.topk - 1,
                ..gate
            },
            Args {
                n: gate.n - 1,
                ..gate
            },
            Args {
                input_slots: gate.topk,
                ..gate
            },
            Args { tiled: 0, ..gate },
            Args {
                f32_output: 1,
                ..gate
            },
            Args {
                column_offset: 1,
                ..gate
            },
            Args {
                row_bytes: gate.row_bytes + 1,
                ..gate
            },
            packed_args(RESIDENT_PACKED_GATE_UP, GgufDType::IQ3_XXS),
        ] {
            for schedule in [schedule, b192] {
                assert_eq!(
                    schedule.overlap_kernel(&args, ExpertCopy::I8),
                    ResidentOverlapKernel::Slab
                );
            }
        }
        for schedule in [schedule, b192] {
            assert_eq!(
                schedule.overlap_kernel(&gate, ExpertCopy::F16),
                ResidentOverlapKernel::Slab
            );
            for schedule in [
                ResidentSchedule {
                    compact_grid: false,
                    ..schedule
                },
                ResidentSchedule {
                    whole_overlap: false,
                    ..schedule
                },
            ] {
                assert_eq!(
                    schedule.overlap_kernel(&gate, ExpertCopy::I8),
                    ResidentOverlapKernel::Slab
                );
            }
        }
    }

    fn random(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    fn bits(tensor: Tensor) -> Result<Vec<u32>> {
        Ok(tensor
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .map(f32::to_bits)
            .collect())
    }

    fn resident_grid_fixture() -> Result<(Arc<PackedGpu>, Tensor, Tensor)> {
        let device = Device::new_cuda(0)?;
        let mut seed = RNG_SEED;
        let mut bytes =
            vec![0; GRID_EXPERTS * GRID_ROWS * (GRID_COLS / Q5_BLOCK_COLS) * IQ2_XXS_BLOCK_BYTES];
        for block in bytes.chunks_exact_mut(IQ2_XXS_BLOCK_BYTES) {
            let (scale, quants) = block.split_at_mut(std::mem::size_of::<f16>());
            scale.copy_from_slice(&SCALE_BYTES[..scale.len()]);
            for byte in quants {
                *byte = random(&mut seed) as u8;
            }
        }
        let weight = PackedWeight::new(
            GgufDType::IQ2_XXS,
            vec![GRID_EXPERTS, GRID_ROWS, GRID_COLS],
            bytes,
        )?;
        let policy = IqPolicy::new(IqProfile::TensorCoreGemvAll).with_expert_copy(ExpertCopy::I8);
        let expert = PackedGpu::new(
            &weight,
            &device,
            &Context::new(policy),
            Some("blk.1.ffn_down_exps.weight"),
            ExpertResidency::Device,
        )?;
        assert_eq!(expert.expert_copy(), ExpertCopy::I8);
        assert!(expert.device_prefill_supported() && expert.tile_covers(GRID_TOKENS, true));
        let input = (0..GRID_TOKENS * GRID_TOPK * GRID_COLS)
            .map(|_| {
                let unit = (random(&mut seed) >> 40) as f32 / RANDOM_DENOMINATOR;
                f16::from_f32((unit - 0.5) * INPUT_SCALE)
            })
            .collect::<Vec<_>>();
        let input = Tensor::from_vec(input, (GRID_TOKENS, GRID_TOPK, GRID_COLS), &device)?;
        let ids = [0u32, (GRID_EXPERTS - 1) as u32].repeat(GRID_TOKENS);
        let ids = Tensor::from_vec(ids, (GRID_TOKENS, GRID_TOPK), &device)?;
        let stream = device.as_cuda_device()?.cuda_stream();
        // One expert per slab gives empty groups and 42 M tiles in both occupied groups.
        expert.lane.state.lock().unwrap().prefill =
            Some(unsafe { stream.alloc::<f16>(GRID_ROWS * GRID_COLS) }.map_err(Error::wrap)?);
        Ok((expert, input, ids))
    }

    #[test]
    fn resident_i8_compact_grid_matches_wide_grid() -> Result<()> {
        let (expert, input, ids) = resident_grid_fixture()?;
        let expected = bits(expert.forward(&input, Some(&ids), false)?)?;
        assert!(expected
            .iter()
            .any(|&value| f32::from_bits(value).abs() > 0.0));
        assert_eq!(
            bits(expert.forward_inner(
                &input,
                Some(&ids),
                false,
                false,
                ResidentSchedule {
                    compact_grid: true,
                    ..ResidentSchedule::default()
                },
            )?)?,
            expected
        );
        Ok(())
    }

    #[test]
    fn resident_i8_whole_stack_overlap_matches_serial() -> Result<()> {
        let (expert, input, ids) = resident_grid_fixture()?;
        for input in [input.narrow(1, 0, 1)?.contiguous()?, input] {
            let expected = bits(expert.forward(&input, Some(&ids), false)?)?;
            let overlap = expert.forward_inner(
                &input,
                Some(&ids),
                false,
                false,
                ResidentSchedule {
                    whole_overlap: true,
                    ..ResidentSchedule::default()
                },
            )?;
            let compact_overlap = expert.forward_inner(
                &input,
                Some(&ids),
                false,
                false,
                ResidentSchedule {
                    compact_grid: true,
                    whole_overlap: true,
                    ..ResidentSchedule::default()
                },
            )?;
            assert_eq!(bits(overlap)?, expected);
            assert_eq!(bits(compact_overlap)?, expected);
        }
        let state = expert.lane.state.lock().unwrap();
        assert_eq!(
            state.resident_prefill.as_ref().unwrap().len(),
            GRID_ROWS * GRID_COLS
        );
        Ok(())
    }

    #[test]
    fn resident_i8_expert_overlap_matches_serial() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let mut seed = RNG_SEED;
        let mut bytes = vec![0; OVERLAP_EXPERTS * OVERLAP_ROWS * IQ2_XXS_BLOCK_BYTES];
        for block in bytes.chunks_exact_mut(IQ2_XXS_BLOCK_BYTES) {
            let (scale, quants) = block.split_at_mut(std::mem::size_of::<f16>());
            scale.copy_from_slice(&SCALE_BYTES[..scale.len()]);
            for byte in quants {
                *byte = random(&mut seed) as u8;
            }
        }
        let weight = PackedWeight::new(
            GgufDType::IQ2_XXS,
            vec![OVERLAP_EXPERTS, OVERLAP_ROWS, OVERLAP_COLS],
            bytes,
        )?;
        let policy = IqPolicy::new(IqProfile::TensorCoreGemvAll).with_expert_copy(ExpertCopy::I8);
        let expert = PackedGpu::new(
            &weight,
            &device,
            &Context::new(policy),
            Some("blk.1.ffn_gate_exps.weight"),
            ExpertResidency::Device,
        )?;
        let packed = expert
            .raw
            .tensor()
            .unwrap()
            .reshape((OVERLAP_EXPERTS, OVERLAP_ROWS * expert.row_bytes))?;
        let input = (0..OVERLAP_TOKENS * OVERLAP_COLS)
            .map(|_| {
                let unit = (random(&mut seed) >> 40) as f32 / RANDOM_DENOMINATOR;
                f16::from_f32((unit - 0.5) * INPUT_SCALE)
            })
            .collect::<Vec<_>>();
        let input = Tensor::from_vec(input, (OVERLAP_TOKENS, 1, OVERLAP_COLS), &device)?;
        let ids = (0..OVERLAP_TOKENS)
            .map(|_| (random(&mut seed) % OVERLAP_EXPERTS as u64) as u32)
            .collect::<Vec<_>>();
        let ids = Tensor::from_vec(ids, (OVERLAP_TOKENS, 1), &device)?;
        let stream = device.as_cuda_device()?.cuda_stream();
        // The slab holds one I8 expert so the call reuses each of the two regions.
        expert.lane.state.lock().unwrap().prefill =
            Some(unsafe { stream.alloc::<f16>(OVERLAP_ROWS * OVERLAP_COLS) }.map_err(Error::wrap)?);
        let expected = bits(expert.device_prefill(&packed, &input, &ids)?)?;
        assert!(expected
            .iter()
            .any(|&value| f32::from_bits(value).abs() > 0.0));
        let first = expert
            .device_prefill_inner(&packed, &input, &ids, None, true)?
            .0;
        let second = expert
            .device_prefill_inner(&packed, &input, &ids, None, true)?
            .0;
        for output in [first, second] {
            assert_eq!(bits(output)?, expected);
        }
        Ok(())
    }

    #[test]
    fn dsv41_stable_attention_output_handles_ragged_rows() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let mut seed = RNG_SEED;
        let policy = IqPolicy::new(IqProfile::TensorCoreGemvAll)
            .with_dense_kernel(DenseKernel::Generic)
            .with_prefill(PrefillGemm::Tile);
        let context = Context::new(policy);
        for (name, n, k, partial, ragged) in [
            ("blk.0.attn_output_a.weight", 1024, 4096, false, 378),
            ("blk.0.attn_output_b.weight", 5120, 2048, true, 2666),
        ] {
            let mut bytes = vec![0; n * k / Q5_BLOCK_COLS * Q5_BLOCK_BYTES];
            for block in bytes.chunks_exact_mut(Q5_BLOCK_BYTES) {
                block[..SCALE_BYTES.len()].copy_from_slice(&SCALE_BYTES);
                for byte in &mut block[SCALE_BYTES.len()..] {
                    *byte = random(&mut seed) as u8;
                }
            }
            let weight = PackedWeight::new(GgufDType::Q5_K, vec![n, k], bytes)?;
            let mut packed = PackedGpu::new(
                &weight,
                &device,
                &context,
                Some(name),
                ExpertResidency::Device,
            )?;
            Arc::get_mut(&mut packed).unwrap().stable_dense_prefill = true;
            let tokens = 3072;
            let values = (0..tokens * k)
                .map(|_| {
                    let unit = (random(&mut seed) >> 40) as f32 / RANDOM_DENOMINATOR;
                    f16::from_f32((unit - 0.5) * INPUT_SCALE)
                })
                .collect::<Vec<_>>();
            let input = Tensor::from_vec(values, (tokens, k), &device)?;
            let reference = packed.forward(&input, None, partial)?;
            let start = 67;
            let output = packed.forward(&input.narrow(0, start, ragged)?, None, partial)?;
            assert_eq!(
                output.dtype(),
                if partial { DType::F32 } else { DType::F16 }
            );
            assert!(
                bits(output)? == bits(reference.narrow(0, start, ragged)?)?,
                "{name}"
            );
        }
        Ok(())
    }

    #[test]
    fn dsv41_stable_shared_q5_prefill_handles_ragged_rows() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let mut seed = RNG_SEED;
        let policy = IqPolicy::new(IqProfile::TensorCoreGemvAll)
            .with_dense_kernel(DenseKernel::Generic)
            .with_prefill(PrefillGemm::Tile)
            .with_dense_dequant_from(SHARED_LONG_OFFSET);
        let context = Context::new(policy);
        let tokens = SHARED_LONG_OFFSET + SHARED_SHORT_ROWS;
        for (name, n, k) in [
            ("blk.0.ffn_gate_shexp.weight", 576, 5120),
            ("blk.0.ffn_up_shexp.weight", 576, 5120),
            ("blk.0.ffn_down_shexp.weight", 1280, 2304),
        ] {
            assert_eq!(
                stable_dense_prefill_env(name),
                Some(STABLE_SHARED_EXPERT_ENV)
            );
            let mut bytes = vec![0; n * k / Q5_BLOCK_COLS * Q5_BLOCK_BYTES];
            for block in bytes.chunks_exact_mut(Q5_BLOCK_BYTES) {
                block[..SCALE_BYTES.len()].copy_from_slice(&SCALE_BYTES);
                for byte in &mut block[SCALE_BYTES.len()..] {
                    *byte = random(&mut seed) as u8;
                }
            }
            let weight = PackedWeight::new(GgufDType::Q5_K, vec![n, k], bytes)?;
            let mut packed = PackedGpu::new(
                &weight,
                &device,
                &context,
                Some(name),
                ExpertResidency::Device,
            )?;
            Arc::get_mut(&mut packed).unwrap().stable_dense_prefill = true;
            assert!(
                packed.tile_covers(SHARED_SHORT_ROWS, false) && !packed.tile_covers(tokens, false)
            );
            let values = (0..tokens * k)
                .map(|_| {
                    let unit = (random(&mut seed) >> 40) as f32 / RANDOM_DENOMINATOR;
                    f16::from_f32((unit - 0.5) * INPUT_SCALE)
                })
                .collect::<Vec<_>>();
            let input = Tensor::from_vec(values, (tokens, k), &device)?;
            let reference = packed.forward(&input, None, false)?;
            let short = input.narrow(0, SHARED_LONG_OFFSET, SHARED_SHORT_ROWS)?;
            let output = packed.forward(&short, None, false)?;
            assert_eq!(output.dtype(), DType::F16);
            assert!(
                bits(output)?
                    == bits(reference.narrow(0, SHARED_LONG_OFFSET, SHARED_SHORT_ROWS)?)?,
                "{name}"
            );
        }
        Ok(())
    }

    #[test]
    fn dsv41_prefill_is_independent_of_shared_workspace() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let mut seed = RNG_SEED;
        let mut bytes = vec![0; PROJECTION_ROWS * PROJECTION_COLS / Q5_BLOCK_COLS * Q5_BLOCK_BYTES];
        for block in bytes.chunks_exact_mut(Q5_BLOCK_BYTES) {
            block[..SCALE_BYTES.len()].copy_from_slice(&SCALE_BYTES);
            for byte in &mut block[SCALE_BYTES.len()..] {
                *byte = random(&mut seed) as u8;
            }
        }
        let weight = PackedWeight::new(
            GgufDType::Q5_K,
            vec![PROJECTION_ROWS, PROJECTION_COLS],
            bytes,
        )?;
        let policy = IqPolicy::new(IqProfile::TensorCoreGemvAll)
            .with_dense_kernel(DenseKernel::Dsv41)
            .with_prefill(PrefillGemm::Tile);
        let context = Context::new(policy.clone());
        let resident = PackedGpu::new(
            &weight,
            &device,
            &context,
            Some("blk.1.engram_wkv.weight"),
            ExpertResidency::Device,
        )?;
        let mut inputs = Vec::new();
        let mut expected = Vec::new();
        for tokens in TOKEN_COUNTS {
            let values = (0..tokens * PROJECTION_COLS)
                .map(|_| {
                    let unit = (random(&mut seed) >> 40) as f32 / RANDOM_DENOMINATOR;
                    f16::from_f32((unit - 0.5) * INPUT_SCALE)
                })
                .collect::<Vec<_>>();
            let input = Tensor::from_vec(values, (tokens, PROJECTION_COLS), &device)?;
            expected.push([
                bits(resident.forward(&input, None, false)?)?,
                bits(resident.forward(&input, None, true)?)?,
            ]);
            inputs.push(input);
        }
        resident
            .lane
            .reserve_experts(EXPERT_PREFILL_BYTES / std::mem::size_of::<f16>(), None)?;
        let compact = PackedGpu::new(
            &weight,
            &device,
            &Context::new(policy.with_compact_memory(true)),
            Some("blk.1.engram_wkv.weight"),
            ExpertResidency::Device,
        )?;
        for (input, expected) in inputs.iter().zip(expected) {
            for (index, partial) in [false, true].into_iter().enumerate() {
                assert_eq!(
                    bits(resident.forward(input, None, partial)?)?,
                    expected[index],
                    "expert workspace grew, tokens={} partial={partial}",
                    input.dim(0)?
                );
                assert_eq!(
                    bits(compact.forward(input, None, partial)?)?,
                    expected[index],
                    "compact workspace, tokens={} partial={partial}",
                    input.dim(0)?
                );
            }
        }
        Ok(())
    }
}
