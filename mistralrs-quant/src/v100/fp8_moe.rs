//! SM70 W8A16 blockwise [128, 128] FP8 MoE runtime: lane-major repack, fused decode, grouped decode, and PTX prefill.

use std::{
    collections::HashMap,
    sync::{Mutex, OnceLock},
};

use candle_core::cuda::cudarc::driver::{result::stream as cu_stream, sys};
use candle_core::cuda_backend::CudaDevice;
use candle_core::{DType, Device, DeviceLocation, Result, Tensor};
use float8::F8E4M3;
use half::f16;

use super::device_ptr;
use super::gguf::runtime::retain_graph_tensors;
use super::nvfp4::{
    decode_acc_buf, take_front_handoff, FrontHandoffQuery, MatchedFrontHandoff, SharedExpert,
    DECODE_ATOMIC_MAX_TOKENS, GEMV_MAX_ROUTES, K_ALIGN,
};

pub(crate) const FP8_BLOCK: usize = 128;

const X_ALIGN_HALVES: usize = 8;
const DECODE_TILE_BYTES: usize = 32;
const MAX_DECODE_EXPERTS: usize = 1024;
const ACC_BUF_HANDOFF_MAX_TOKENS: usize = 8;
const PREFILL_MAX_EXPERTS: usize = 1024;
const PREFILL_WORKSPACE_INIT_TOKENS: usize = 20_480;
const PREFILL_WORKSPACE_MIN_COLS: usize = 512;
const PREFILL_WORKSPACE_WARM_MIN_FREE_BYTES: usize = 4 << 30;

mod ffi {
    use candle_core::cuda::cudarc::driver::sys::CUstream;

    #[repr(C)]
    pub(super) struct Fp8MoeDecodeArgs {
        pub(super) x: *const core::ffi::c_void,
        pub(super) weight: [*const u8; 3],
        pub(super) scales: [*const f32; 3],
        pub(super) ids: *const u32,
        pub(super) topk_weights: *const f32,
        pub(super) shared_out: *const core::ffi::c_void,
        pub(super) shared_gate_weight: *const core::ffi::c_void,
        pub(super) shared_gate: *mut core::ffi::c_void,
        pub(super) act: *mut core::ffi::c_void,
        pub(super) acc_buf: *mut f32,
        pub(super) ys: *mut core::ffi::c_void,
        pub(super) tiles: *mut core::ffi::c_void,
        pub(super) num_tiles: *mut i32,
        pub(super) out: *mut core::ffi::c_void,
        pub(super) tokens: i32,
        pub(super) experts: i32,
        pub(super) topk: i32,
        pub(super) hidden: i32,
        pub(super) inter: i32,
        pub(super) expert_base: i32,
        pub(super) prebinned: i32,
        pub(super) skip_finalize: i32,
    }

    #[repr(C)]
    pub(super) struct Fp8MoePrefillArgs {
        pub(super) x: *const core::ffi::c_void,
        pub(super) weight: [*const u8; 3],
        pub(super) scales: [*const f32; 3],
        pub(super) ids: *const u32,
        pub(super) topk_weights: *const f32,
        pub(super) shared_out: *const core::ffi::c_void,
        pub(super) shared_gate_weight: *const core::ffi::c_void,
        pub(super) shared_gate: *mut f32,
        pub(super) act: *mut core::ffi::c_void,
        pub(super) slice_buf: *mut f32,
        pub(super) expert_counts: *mut i32,
        pub(super) expert_bounds: *mut i32,
        pub(super) sorted_routes: *mut i32,
        pub(super) tile_expert: *mut i32,
        pub(super) tile_m_start: *mut i32,
        pub(super) tile_m_count: *mut i32,
        pub(super) num_tiles: *mut i32,
        pub(super) out: *mut core::ffi::c_void,
        pub(super) tokens: i32,
        pub(super) local_experts: i32,
        pub(super) expert_base: i32,
        pub(super) topk: i32,
        pub(super) hidden: i32,
        pub(super) inter: i32,
        pub(super) slice_buf_floats: i64,
    }

    extern "C" {
        pub(super) fn mistralrs_v100_fp8_lane_major(
            weight: *const u8,
            weight_out: *mut u8,
            rows: i64,
            k: i32,
            stream: CUstream,
        ) -> i32;
        pub(super) fn mistralrs_v100_fp8_from_lane_major(
            weight: *const u8,
            weight_out: *mut u8,
            rows: i64,
            k: i32,
            stream: CUstream,
        ) -> i32;
        pub(super) fn mistralrs_v100_fp8_moe_gemv(
            x: *const core::ffi::c_void,
            x_per_route: i32,
            weight: *const u8,
            scales: *const f32,
            ids: *const u32,
            out: *mut core::ffi::c_void,
            routes: i32,
            topk: i32,
            n: i32,
            k: i32,
            stream: CUstream,
        ) -> i32;
        pub(super) fn mistralrs_v100_fp8_moe_decode_supported(
            topk: i32,
            hidden: i32,
            inter: i32,
        ) -> bool;
        pub(super) fn mistralrs_v100_fp8_moe_decode(
            args: *const Fp8MoeDecodeArgs,
            stream: CUstream,
        ) -> i32;
        pub(super) fn mistralrs_v100_fp8_moe_prefill_slice_floats(
            tokens: i32,
            topk: i32,
            hidden: i32,
        ) -> i64;
        pub(super) fn mistralrs_v100_fp8_moe_prefill_max_tiles(
            routes: i32,
            local_experts: i32,
        ) -> i32;
        pub(super) fn mistralrs_v100_fp8_moe_prefill_w13(
            args: *const Fp8MoePrefillArgs,
            stream: CUstream,
        ) -> i32;
        pub(super) fn mistralrs_v100_fp8_moe_prefill_w2_band(
            args: *const Fp8MoePrefillArgs,
            col_base: i32,
            col_count: i32,
            band_out: *mut core::ffi::c_void,
            stream: CUstream,
        ) -> i32;
        pub(super) fn mistralrs_v100_fp8_moe_prefill_fused(
            args: *const Fp8MoePrefillArgs,
            stream: CUstream,
        ) -> i32;
    }
}

pub(crate) struct Fp8Experts<'a> {
    pub(crate) weight: &'a Tensor,
    pub(crate) scales: &'a Tensor,
}

pub(crate) struct Fp8ExpertMlp<'a> {
    pub(crate) gate: Fp8Experts<'a>,
    pub(crate) up: Fp8Experts<'a>,
    pub(crate) down: Fp8Experts<'a>,
}

fn repack_lane_major(weight: &Tensor, to_lane: bool) -> Result<Tensor> {
    let weight = weight.contiguous()?;
    let (experts, n, k) = weight.dims3()?;
    if weight.dtype() != DType::F8E4M3 {
        candle_core::bail!(
            "v100 FP8 lane-major repack requires F8E4M3, got {:?}",
            weight.dtype()
        );
    }
    if !n.is_multiple_of(K_ALIGN) || !k.is_multiple_of(K_ALIGN) {
        candle_core::bail!(
            "v100 FP8 experts need rows and k in multiples of {K_ALIGN}, got weight {:?}",
            weight.dims()
        );
    }
    let Device::Cuda(dev) = weight.device() else {
        candle_core::bail!("v100 FP8 experts must live on CUDA");
    };
    let out = unsafe { Tensor::empty(weight.shape(), DType::F8E4M3, weight.device())? };
    let status = unsafe {
        if to_lane {
            ffi::mistralrs_v100_fp8_lane_major(
                device_ptr::<F8E4M3>(&weight)? as *const u8,
                device_ptr::<F8E4M3>(&out)? as *mut u8,
                (experts * n) as i64,
                k as i32,
                dev.cuda_stream().cu_stream(),
            )
        } else {
            ffi::mistralrs_v100_fp8_from_lane_major(
                device_ptr::<F8E4M3>(&weight)? as *const u8,
                device_ptr::<F8E4M3>(&out)? as *mut u8,
                (experts * n) as i64,
                k as i32,
                dev.cuda_stream().cu_stream(),
            )
        }
    };
    if status != 0 {
        candle_core::bail!("v100 FP8 lane-major repack failed with CUDA status {status}");
    }
    Ok(out)
}

pub(crate) fn lane_major(weight: &Tensor) -> Result<Tensor> {
    repack_lane_major(weight, true)
}

pub(crate) fn from_lane_major(weight: &Tensor) -> Result<Tensor> {
    repack_lane_major(weight, false)
}

fn f16_rows(x: &Tensor) -> Result<Tensor> {
    let x = x.to_dtype(DType::F16)?.contiguous()?;
    if x.layout().start_offset().is_multiple_of(X_ALIGN_HALVES) {
        Ok(x)
    } else {
        x.copy()
    }
}

fn scales_match(weight: &Tensor, scales: &Tensor) -> Result<bool> {
    if weight.dtype() != DType::F8E4M3
        || scales.dtype() != DType::F32
        || !weight.is_contiguous()
        || !scales.is_contiguous()
    {
        return Ok(false);
    }
    let (Ok((e, n, k)), Ok((se, sn, sk))) = (weight.dims3(), scales.dims3()) else {
        return Ok(false);
    };
    Ok(e == se && sn == n.div_ceil(FP8_BLOCK) && sk == k.div_ceil(FP8_BLOCK))
}

pub(crate) fn moe_gather(x: &Tensor, indices: &Tensor, experts: &Fp8Experts) -> Result<Tensor> {
    let orig_dtype = x.dtype();
    let (tokens, x_routes, k) = x.dims3()?;
    let (index_tokens, topk) = indices.dims2()?;
    let (_, n, wk) = experts.weight.dims3()?;
    if index_tokens != tokens
        || (x_routes != 1 && x_routes != topk)
        || wk != k
        || !n.is_multiple_of(K_ALIGN)
        || !k.is_multiple_of(K_ALIGN)
        || !scales_match(experts.weight, experts.scales)?
        || !x.device().is_cuda()
    {
        candle_core::bail!(
            "v100 FP8 MoE gather got x {:?}, indices {:?}, weight {:?}, scales {:?}",
            x.dims(),
            indices.dims(),
            experts.weight.dims(),
            experts.scales.dims()
        );
    }
    let Device::Cuda(dev) = x.device() else {
        candle_core::bail!("v100 FP8 MoE needs a CUDA device");
    };
    let x_f16 = f16_rows(x)?;
    let indices = indices.contiguous()?;
    let routes = tokens * topk;
    let out = unsafe { Tensor::empty((routes, n), DType::F16, x.device())? };
    retain_graph_tensors([&x_f16, &indices, experts.weight, experts.scales, &out])?;
    let status = unsafe {
        ffi::mistralrs_v100_fp8_moe_gemv(
            device_ptr::<f16>(&x_f16)? as *const core::ffi::c_void,
            i32::from(x_routes != 1),
            device_ptr::<F8E4M3>(experts.weight)? as *const u8,
            device_ptr::<f32>(experts.scales)? as *const f32,
            device_ptr::<u32>(&indices)? as *const u32,
            device_ptr::<f16>(&out)? as *mut core::ffi::c_void,
            routes as i32,
            topk as i32,
            n as i32,
            k as i32,
            dev.cuda_stream().cu_stream(),
        )
    };
    if status != 0 {
        candle_core::bail!("v100 FP8 MoE GEMV failed with CUDA status {status}");
    }
    let out = out.reshape((tokens, topk, n))?;
    if orig_dtype != DType::F16 {
        out.to_dtype(orig_dtype)
    } else {
        Ok(out)
    }
}

struct PrefillWorkspace {
    act: Tensor,
    slice_buf: Tensor,
    expert_counts: Tensor,
    expert_bounds: Tensor,
    sorted_routes: Tensor,
    tile_expert: Tensor,
    tile_m_start: Tensor,
    tile_m_count: Tensor,
    num_tiles: Tensor,
    shared_gate: Tensor,
}

#[derive(Clone, Copy)]
struct PrefillWorkspaceSpec {
    tokens: usize,
    routes: usize,
    inter: usize,
    num_experts: usize,
    cols: usize,
    max_tiles: usize,
    slice_floats: usize,
}

impl PrefillWorkspace {
    fn allocate(dev: &Device, spec: PrefillWorkspaceSpec) -> Result<Self> {
        let slice_buf = Tensor::zeros(spec.slice_floats, DType::F32, dev)?;
        let (
            act,
            expert_counts,
            expert_bounds,
            sorted_routes,
            tile_expert,
            tile_m_start,
            tile_m_count,
            num_tiles,
            shared_gate,
        ) = unsafe {
            (
                Tensor::empty(spec.routes * spec.inter, DType::F16, dev)?,
                Tensor::empty(spec.num_experts, DType::U32, dev)?,
                Tensor::empty(spec.num_experts + 1, DType::U32, dev)?,
                Tensor::empty(spec.routes, DType::U32, dev)?,
                Tensor::empty(spec.max_tiles, DType::U32, dev)?,
                Tensor::empty(spec.max_tiles, DType::U32, dev)?,
                Tensor::empty(spec.max_tiles, DType::U32, dev)?,
                Tensor::empty(1, DType::U32, dev)?,
                Tensor::empty(spec.tokens.max(1), DType::F32, dev)?,
            )
        };
        Ok(Self {
            act,
            slice_buf,
            expert_counts,
            expert_bounds,
            sorted_routes,
            tile_expert,
            tile_m_start,
            tile_m_count,
            num_tiles,
            shared_gate,
        })
    }

    fn ensure_capacity(&mut self, dev: &Device, spec: PrefillWorkspaceSpec) -> Result<()> {
        let act_elems = spec.routes * spec.inter;
        if self.act.elem_count() < act_elems {
            self.act = unsafe { Tensor::empty(act_elems, DType::F16, dev)? };
        }
        if self.slice_buf.elem_count() < spec.slice_floats {
            self.slice_buf = Tensor::zeros(spec.slice_floats, DType::F32, dev)?;
        }
        if self.expert_counts.elem_count() < spec.num_experts {
            self.expert_counts = unsafe { Tensor::empty(spec.num_experts, DType::U32, dev)? };
        }
        if self.expert_bounds.elem_count() < spec.num_experts + 1 {
            self.expert_bounds = unsafe { Tensor::empty(spec.num_experts + 1, DType::U32, dev)? };
        }
        if self.sorted_routes.elem_count() < spec.routes {
            self.sorted_routes = unsafe { Tensor::empty(spec.routes, DType::U32, dev)? };
        }
        if self.tile_expert.elem_count() < spec.max_tiles {
            unsafe {
                self.tile_expert = Tensor::empty(spec.max_tiles, DType::U32, dev)?;
                self.tile_m_start = Tensor::empty(spec.max_tiles, DType::U32, dev)?;
                self.tile_m_count = Tensor::empty(spec.max_tiles, DType::U32, dev)?;
            }
        }
        if self.shared_gate.elem_count() < spec.tokens {
            self.shared_gate = unsafe { Tensor::empty(spec.tokens, DType::F32, dev)? };
        }
        Ok(())
    }
}

type PrefillPoolMap = Mutex<HashMap<DeviceLocation, Vec<PrefillWorkspace>>>;

static PREFILL_WORKSPACE_POOL: OnceLock<PrefillPoolMap> = OnceLock::new();

fn prefill_workspace_pool() -> &'static PrefillPoolMap {
    PREFILL_WORKSPACE_POOL.get_or_init(|| Mutex::new(HashMap::new()))
}

pub(crate) fn purge_prefill_workspaces(device: &Device) {
    if let Some(pool) = PREFILL_WORKSPACE_POOL.get() {
        if let Ok(mut guard) = pool.lock() {
            guard.remove(&device.location());
        }
    }
}

struct PrefillWorkspaceLease {
    loc: DeviceLocation,
    ws: Option<PrefillWorkspace>,
    clean: bool,
}

impl PrefillWorkspaceLease {
    fn checkout(dev: &Device, spec: PrefillWorkspaceSpec) -> Result<Self> {
        let loc = dev.location();
        let existing = prefill_workspace_pool()
            .lock()
            .expect("FP8 prefill workspace pool lock")
            .get_mut(&loc)
            .and_then(Vec::pop);
        let ws = match existing {
            Some(mut ws) => {
                ws.ensure_capacity(dev, spec)?;
                ws
            }
            None => {
                let mut alloc_spec = spec;
                if let Device::Cuda(cuda_dev) = dev {
                    let free_ok = cuda_dev
                        .cuda_stream()
                        .context()
                        .bind_to_thread()
                        .ok()
                        .and_then(|()| {
                            candle_core::cuda::cudarc::driver::result::mem_get_info().ok()
                        })
                        .is_some_and(|(free, _)| free >= PREFILL_WORKSPACE_WARM_MIN_FREE_BYTES);
                    if free_ok
                        && spec.tokens > 0
                        && spec.tokens < PREFILL_WORKSPACE_INIT_TOKENS
                        && spec.cols >= PREFILL_WORKSPACE_MIN_COLS
                    {
                        let topk = spec.routes / spec.tokens;
                        let init_tokens = PREFILL_WORKSPACE_INIT_TOKENS;
                        let init_routes = init_tokens * topk;
                        let init_sf = unsafe {
                            ffi::mistralrs_v100_fp8_moe_prefill_slice_floats(
                                init_tokens as i32,
                                topk as i32,
                                spec.cols as i32,
                            )
                        };
                        if init_sf > 0 {
                            alloc_spec.tokens = init_tokens;
                            alloc_spec.routes = init_routes;
                            alloc_spec.max_tiles = unsafe {
                                ffi::mistralrs_v100_fp8_moe_prefill_max_tiles(
                                    init_routes as i32,
                                    spec.num_experts as i32,
                                )
                            } as usize;
                            alloc_spec.slice_floats = init_sf as usize;
                        }
                    }
                }
                PrefillWorkspace::allocate(dev, alloc_spec)?
            }
        };
        Ok(Self {
            loc,
            ws: Some(ws),
            clean: false,
        })
    }

    fn get(&self) -> &PrefillWorkspace {
        self.ws.as_ref().expect("leased FP8 prefill workspace")
    }

    fn mark_clean(&mut self) {
        self.clean = true;
    }
}

impl Drop for PrefillWorkspaceLease {
    fn drop(&mut self) {
        if self.clean {
            if let Some(ws) = self.ws.take() {
                if let Ok(mut guard) = prefill_workspace_pool().lock() {
                    guard.entry(self.loc).or_default().push(ws);
                }
            }
        }
    }
}

fn is_capturing(dev: &CudaDevice) -> bool {
    let status = unsafe { cu_stream::is_capturing(dev.cuda_stream().cu_stream()) };
    !matches!(
        status,
        Ok(sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE)
    )
}

fn validate_mlp(
    x: &Tensor,
    indices: &Tensor,
    topk_weights: &Tensor,
    mlp: &Fp8ExpertMlp,
) -> Result<Option<(usize, usize, usize, usize, usize)>> {
    let (tokens, hidden) = x.dims2()?;
    let (idx_tokens, topk) = indices.dims2()?;
    let (num_experts, inter, gate_k) = mlp.gate.weight.dims3()?;
    let (down_e, down_n, down_k) = mlp.down.weight.dims3()?;
    if idx_tokens != tokens
        || tokens == 0
        || topk == 0
        || gate_k != hidden
        || mlp.up.weight.dims() != mlp.gate.weight.dims()
        || down_e != num_experts
        || down_n != hidden
        || down_k != inter
        || topk_weights.dims() != indices.dims()
        || !hidden.is_multiple_of(K_ALIGN)
        || !inter.is_multiple_of(K_ALIGN)
        || !scales_match(mlp.gate.weight, mlp.gate.scales)?
        || !scales_match(mlp.up.weight, mlp.up.scales)?
        || !scales_match(mlp.down.weight, mlp.down.scales)?
        || !super::sm70(x.device())
    {
        return Ok(None);
    }
    Ok(Some((tokens, hidden, topk, num_experts, inter)))
}

enum Fp8MoeDecodeOutput {
    Finalized(Tensor),
    AccBuf(Tensor, Option<Tensor>),
}

pub(crate) fn moe_decode_ep(
    x: &Tensor,
    indices: &Tensor,
    topk_weights: &Tensor,
    mlp: &Fp8ExpertMlp,
    shared: Option<&SharedExpert>,
    expert_base: usize,
) -> Result<Option<Tensor>> {
    match moe_decode_ep_inner(x, indices, topk_weights, mlp, shared, expert_base, false)? {
        Some(Fp8MoeDecodeOutput::Finalized(out)) => Ok(Some(out)),
        _ => Ok(None),
    }
}

pub(crate) fn moe_decode_ep_acc_buf(
    x: &Tensor,
    indices: &Tensor,
    topk_weights: &Tensor,
    mlp: &Fp8ExpertMlp,
    shared: Option<&SharedExpert>,
    expert_base: usize,
) -> Result<Option<(Tensor, Option<Tensor>)>> {
    match moe_decode_ep_inner(x, indices, topk_weights, mlp, shared, expert_base, true)? {
        Some(Fp8MoeDecodeOutput::AccBuf(acc, sg)) => Ok(Some((acc, sg))),
        _ => Ok(None),
    }
}

fn moe_decode_ep_inner(
    x: &Tensor,
    indices: &Tensor,
    topk_weights: &Tensor,
    mlp: &Fp8ExpertMlp,
    shared: Option<&SharedExpert>,
    expert_base: usize,
    skip_finalize: bool,
) -> Result<Option<Fp8MoeDecodeOutput>> {
    let Some((tokens, hidden, topk, num_experts, inter)) =
        validate_mlp(x, indices, topk_weights, mlp)?
    else {
        return Ok(None);
    };
    let routes = tokens * topk;
    // Validate all skip_finalize constraints before touching FRONT_HANDOFF or acc_buf.
    if skip_finalize
        && (tokens > ACC_BUF_HANDOFF_MAX_TOKENS
            || routes > GEMV_MAX_ROUTES
            || num_experts > MAX_DECODE_EXPERTS)
    {
        return Ok(None);
    }
    if let Some(s) = shared {
        if s.out.dims() != [tokens, hidden]
            || s.gate_weight.elem_count() != hidden
            || s.out.dtype() != DType::F16
            || s.gate_weight.dtype() != DType::F16
        {
            return Ok(None);
        }
    }
    let supported = unsafe {
        ffi::mistralrs_v100_fp8_moe_decode_supported(topk as i32, hidden as i32, inter as i32)
    };
    if skip_finalize && !supported {
        return Ok(None);
    }
    let Device::Cuda(dev) = x.device() else {
        return Ok(None);
    };
    let raw_ids_ptr = if indices.is_contiguous() && indices.dtype() == DType::U32 {
        Some(device_ptr::<u32>(indices)?)
    } else {
        None
    };
    let raw_shared_ptrs = match shared {
        Some(s) if s.out.is_contiguous() && s.gate_weight.is_contiguous() => {
            Some((device_ptr::<f16>(s.out)?, device_ptr::<f16>(s.gate_weight)?))
        }
        _ => None,
    };
    let handoff = match raw_ids_ptr {
        Some(ids_ptr) => take_front_handoff(FrontHandoffQuery {
            device_loc: x.device().location(),
            ids_ptr,
            shared_ptrs: raw_shared_ptrs,
            tokens,
            topk,
            num_experts,
            expert_base,
        }),
        None => MatchedFrontHandoff {
            tiles: None,
            shared_gate: None,
        },
    };
    let precomputed_gate = match shared.and_then(|s| s.precomputed_gate) {
        Some(pg) if pg.dtype() == DType::F32 && pg.elem_count() == tokens => {
            Some(pg.contiguous()?.reshape(tokens)?)
        }
        _ => handoff.shared_gate,
    };
    let shared_pair = match shared {
        Some(s) => {
            let s_out = f16_rows(&s.out.reshape((tokens, 1, hidden))?)?;
            let gate_weight = f16_rows(&s.gate_weight.reshape((1, 1, hidden))?)?;
            Some((s_out, gate_weight))
        }
        None => None,
    };
    if routes > GEMV_MAX_ROUTES || num_experts > MAX_DECODE_EXPERTS {
        return moe_prefill_ep(
            x,
            indices,
            topk_weights,
            mlp,
            shared_pair.as_ref(),
            precomputed_gate.as_ref(),
            expert_base,
        )
        .map(|opt| opt.map(Fp8MoeDecodeOutput::Finalized));
    }
    if !supported {
        return Ok(None);
    }
    let stream = dev.cuda_stream().cu_stream();
    let x_f16 = f16_rows(&x.reshape((tokens, 1, hidden))?)?;
    let indices = indices.contiguous()?;
    let topk_weights = topk_weights.to_dtype(DType::F32)?.contiguous()?;
    let use_grouped = tokens > 1;
    let use_atomic_acc = tokens <= DECODE_ATOMIC_MAX_TOKENS;
    let use_m1_fused = tokens == 1;
    let acc_buf = if use_atomic_acc {
        Some(decode_acc_buf(x.device(), dev, tokens * hidden)?)
    } else {
        None
    };
    let ys = if use_grouped && !use_atomic_acc {
        Some(unsafe { Tensor::empty((routes, hidden), DType::F16, x.device())? })
    } else {
        None
    };
    let (tiles, num_tiles, prebinned) = if use_grouped {
        if let Some((t, nt)) = handoff.tiles {
            (Some(t), Some(nt), 1i32)
        } else {
            let (t, nt) = unsafe {
                (
                    Tensor::empty(routes * DECODE_TILE_BYTES, DType::U8, x.device())?,
                    Tensor::empty(1, DType::U32, x.device())?,
                )
            };
            (Some(t), Some(nt), 0i32)
        }
    } else {
        (None, None, 0i32)
    };
    let (act, out, shared_gate_scratch) = unsafe {
        (
            (!use_m1_fused)
                .then(|| Tensor::empty((routes, inter), DType::F16, x.device()))
                .transpose()?,
            (!skip_finalize)
                .then(|| Tensor::empty((tokens, hidden), DType::F16, x.device()))
                .transpose()?,
            (shared_pair.is_some()
                && precomputed_gate.is_none()
                && (!use_grouped || use_atomic_acc))
                .then(|| Tensor::empty(tokens, DType::F32, x.device()))
                .transpose()?,
        )
    };
    retain_graph_tensors([
        &x_f16,
        &indices,
        &topk_weights,
        mlp.gate.weight,
        mlp.gate.scales,
        mlp.up.weight,
        mlp.up.scales,
        mlp.down.weight,
        mlp.down.scales,
    ])?;
    if let Some((s_out, s_gw)) = &shared_pair {
        retain_graph_tensors([s_out, s_gw])?;
    }
    for opt in [
        &act,
        &out,
        &shared_gate_scratch,
        &precomputed_gate,
        &acc_buf,
        &ys,
        &tiles,
        &num_tiles,
    ] {
        if let Some(t) = opt {
            retain_graph_tensors([t])?;
        }
    }

    let experts = [&mlp.gate, &mlp.up, &mlp.down];
    let mut weight = [std::ptr::null(); 3];
    let mut scales = [std::ptr::null(); 3];
    for (i, e) in experts.iter().enumerate() {
        weight[i] = device_ptr::<F8E4M3>(e.weight)? as *const u8;
        scales[i] = device_ptr::<f32>(e.scales)? as *const f32;
    }
    let (sg_weight_ptr, sg_buf_ptr) = match (&shared_pair, &precomputed_gate, &shared_gate_scratch)
    {
        (Some(_), Some(pg), _) => (
            std::ptr::null(),
            device_ptr::<f32>(pg)? as *mut core::ffi::c_void,
        ),
        (Some((_, w)), None, Some(sg)) => (
            device_ptr::<f16>(w)? as *const core::ffi::c_void,
            device_ptr::<f32>(sg)? as *mut core::ffi::c_void,
        ),
        (Some((_, w)), None, None) => (
            device_ptr::<f16>(w)? as *const core::ffi::c_void,
            std::ptr::null_mut(),
        ),
        _ => (std::ptr::null(), std::ptr::null_mut()),
    };
    let args = ffi::Fp8MoeDecodeArgs {
        x: device_ptr::<f16>(&x_f16)? as *const core::ffi::c_void,
        weight,
        scales,
        ids: device_ptr::<u32>(&indices)? as *const u32,
        topk_weights: device_ptr::<f32>(&topk_weights)? as *const f32,
        shared_out: shared_pair
            .as_ref()
            .map_or(Ok(0), |(s_out, _)| device_ptr::<f16>(s_out))?
            as *const core::ffi::c_void,
        shared_gate_weight: sg_weight_ptr,
        shared_gate: sg_buf_ptr,
        act: act.as_ref().map_or(Ok(0), device_ptr::<f16>)? as *mut core::ffi::c_void,
        acc_buf: acc_buf.as_ref().map_or(Ok(0), device_ptr::<f32>)? as *mut f32,
        ys: ys.as_ref().map_or(Ok(0), device_ptr::<f16>)? as *mut core::ffi::c_void,
        tiles: tiles.as_ref().map_or(Ok(0), device_ptr::<u8>)? as *mut core::ffi::c_void,
        num_tiles: num_tiles.as_ref().map_or(Ok(0), device_ptr::<u32>)? as *mut i32,
        out: out.as_ref().map_or(Ok(0), device_ptr::<f16>)? as *mut core::ffi::c_void,
        tokens: tokens as i32,
        experts: num_experts as i32,
        topk: topk as i32,
        hidden: hidden as i32,
        inter: inter as i32,
        expert_base: expert_base as i32,
        prebinned,
        skip_finalize: i32::from(skip_finalize),
    };
    let status = unsafe { ffi::mistralrs_v100_fp8_moe_decode(&args, stream) };
    if status != 0 {
        candle_core::bail!("v100 FP8 MoE decode failed with CUDA status {status}");
    }
    if skip_finalize {
        let acc_view = acc_buf
            .expect("acc_buf")
            .narrow(0, 0, tokens * hidden)?
            .reshape((tokens, hidden))?;
        let sg_out = if shared_pair.is_some() {
            precomputed_gate.or(shared_gate_scratch)
        } else {
            None
        };
        Ok(Some(Fp8MoeDecodeOutput::AccBuf(acc_view, sg_out)))
    } else {
        Ok(Some(Fp8MoeDecodeOutput::Finalized(out.expect("out"))))
    }
}

pub(crate) fn moe_prefill_ep(
    x: &Tensor,
    indices: &Tensor,
    topk_weights: &Tensor,
    mlp: &Fp8ExpertMlp,
    shared: Option<&(Tensor, Tensor)>,
    precomputed_gate: Option<&Tensor>,
    expert_base: usize,
) -> Result<Option<Tensor>> {
    let Some((tokens, hidden, topk, num_experts, inter)) =
        validate_mlp(x, indices, topk_weights, mlp)?
    else {
        return Ok(None);
    };
    if num_experts > PREFILL_MAX_EXPERTS {
        return Ok(None);
    }
    let slice_floats = unsafe {
        ffi::mistralrs_v100_fp8_moe_prefill_slice_floats(tokens as i32, topk as i32, hidden as i32)
    };
    if slice_floats <= 0 {
        return Ok(None);
    }
    let Device::Cuda(dev) = x.device() else {
        return Ok(None);
    };
    let routes = tokens * topk;
    let max_tiles =
        unsafe { ffi::mistralrs_v100_fp8_moe_prefill_max_tiles(routes as i32, num_experts as i32) }
            as usize;
    let x_f16 = f16_rows(&x.reshape((tokens, 1, hidden))?)?;
    let indices = indices.contiguous()?;
    let topk_weights = topk_weights.to_dtype(DType::F32)?.contiguous()?;
    let out = unsafe { Tensor::empty((tokens, hidden), DType::F16, x.device())? };
    let spec = PrefillWorkspaceSpec {
        tokens,
        routes,
        inter,
        num_experts,
        cols: hidden,
        max_tiles,
        slice_floats: slice_floats as usize,
    };
    let capturing = is_capturing(dev);
    let mut lease = if capturing {
        None
    } else {
        Some(PrefillWorkspaceLease::checkout(x.device(), spec)?)
    };
    let capture_ws = if capturing {
        Some(PrefillWorkspace::allocate(x.device(), spec)?)
    } else {
        None
    };
    let ws = lease
        .as_ref()
        .map(PrefillWorkspaceLease::get)
        .or(capture_ws.as_ref())
        .expect("prefill workspace");
    if capturing {
        retain_graph_tensors([
            &x_f16,
            &indices,
            &topk_weights,
            &ws.act,
            &ws.slice_buf,
            &ws.expert_counts,
            &ws.expert_bounds,
            &ws.sorted_routes,
            &ws.tile_expert,
            &ws.tile_m_start,
            &ws.tile_m_count,
            &ws.num_tiles,
            &ws.shared_gate,
            &out,
            mlp.gate.weight,
            mlp.gate.scales,
            mlp.up.weight,
            mlp.up.scales,
            mlp.down.weight,
            mlp.down.scales,
        ])?;
        if let Some((s_out, s_gw)) = shared {
            retain_graph_tensors([s_out, s_gw])?;
        }
        if let Some(pg) = precomputed_gate {
            retain_graph_tensors([pg])?;
        }
    }
    let experts = [&mlp.gate, &mlp.up, &mlp.down];
    let mut weight = [std::ptr::null(); 3];
    let mut scales = [std::ptr::null(); 3];
    for (i, e) in experts.iter().enumerate() {
        weight[i] = device_ptr::<F8E4M3>(e.weight)? as *const u8;
        scales[i] = device_ptr::<f32>(e.scales)? as *const f32;
    }
    let (sg_weight_ptr, sg_buf_ptr) = match (shared, precomputed_gate) {
        (Some(_), Some(pg)) => (std::ptr::null(), device_ptr::<f32>(pg)? as *mut f32),
        (Some((_, s_gw)), None) => (
            device_ptr::<f16>(s_gw)? as *const core::ffi::c_void,
            device_ptr::<f32>(&ws.shared_gate)? as *mut f32,
        ),
        (None, _) => (std::ptr::null(), std::ptr::null_mut()),
    };
    let args = ffi::Fp8MoePrefillArgs {
        x: device_ptr::<f16>(&x_f16)? as *const core::ffi::c_void,
        weight,
        scales,
        ids: device_ptr::<u32>(&indices)? as *const u32,
        topk_weights: device_ptr::<f32>(&topk_weights)? as *const f32,
        shared_out: shared.map_or(Ok(0), |(s_out, _)| device_ptr::<f16>(s_out))?
            as *const core::ffi::c_void,
        shared_gate_weight: sg_weight_ptr,
        shared_gate: sg_buf_ptr,
        act: device_ptr::<f16>(&ws.act)? as *mut core::ffi::c_void,
        slice_buf: device_ptr::<f32>(&ws.slice_buf)? as *mut f32,
        expert_counts: device_ptr::<u32>(&ws.expert_counts)? as *mut i32,
        expert_bounds: device_ptr::<u32>(&ws.expert_bounds)? as *mut i32,
        sorted_routes: device_ptr::<u32>(&ws.sorted_routes)? as *mut i32,
        tile_expert: device_ptr::<u32>(&ws.tile_expert)? as *mut i32,
        tile_m_start: device_ptr::<u32>(&ws.tile_m_start)? as *mut i32,
        tile_m_count: device_ptr::<u32>(&ws.tile_m_count)? as *mut i32,
        num_tiles: device_ptr::<u32>(&ws.num_tiles)? as *mut i32,
        out: device_ptr::<f16>(&out)? as *mut core::ffi::c_void,
        tokens: tokens as i32,
        local_experts: num_experts as i32,
        expert_base: expert_base as i32,
        topk: topk as i32,
        hidden: hidden as i32,
        inter: inter as i32,
        slice_buf_floats: ws.slice_buf.elem_count() as i64,
    };
    let status =
        unsafe { ffi::mistralrs_v100_fp8_moe_prefill_fused(&args, dev.cuda_stream().cu_stream()) };
    if status != 0 {
        candle_core::bail!("v100 FP8 MoE fused prefill failed with CUDA status {status}");
    }
    if let Some(ref mut l) = lease {
        l.mark_clean();
    }
    Ok(Some(out))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_prefill_ep_col_bands(
    mlp: &Fp8ExpertMlp,
    x: &Tensor,
    indices: &Tensor,
    topk_weights: &Tensor,
    shared: Option<&SharedExpert>,
    expert_base: usize,
    num_bands: usize,
    mut on_band_ready: impl FnMut(usize, u64, usize, sys::CUstream) -> Result<bool>,
) -> Result<bool> {
    let Some((tokens, hidden, topk, num_experts, inter)) =
        validate_mlp(x, indices, topk_weights, mlp)?
    else {
        return Ok(false);
    };
    if num_bands == 0
        || !hidden.is_multiple_of(num_bands * K_ALIGN)
        || num_experts > PREFILL_MAX_EXPERTS
    {
        return Ok(false);
    }
    let Device::Cuda(dev) = x.device() else {
        return Ok(false);
    };
    let precomputed_gate = match shared.and_then(|s| s.precomputed_gate) {
        Some(pg) if pg.dtype() == DType::F32 && pg.elem_count() == tokens => Some(pg.contiguous()?),
        _ => None,
    };
    let shared_pair = match shared {
        Some(s)
            if s.out.dims() == [tokens, hidden]
                && s.gate_weight.elem_count() == hidden
                && s.out.dtype() == DType::F16
                && s.gate_weight.dtype() == DType::F16 =>
        {
            let gw = f16_rows(&s.gate_weight.reshape((1, 1, hidden))?)?;
            Some((s.out.contiguous()?, gw))
        }
        Some(_) => return Ok(false),
        None => None,
    };
    let band_cols = hidden / num_bands;
    let slice_floats = unsafe {
        ffi::mistralrs_v100_fp8_moe_prefill_slice_floats(
            tokens as i32,
            topk as i32,
            band_cols as i32,
        )
    };
    if slice_floats <= 0 {
        return Ok(false);
    }
    let routes = tokens * topk;
    let max_tiles =
        unsafe { ffi::mistralrs_v100_fp8_moe_prefill_max_tiles(routes as i32, num_experts as i32) }
            as usize;
    let x_f16 = f16_rows(&x.reshape((tokens, 1, hidden))?)?;
    let indices = indices.contiguous()?;
    let topk_weights = topk_weights.to_dtype(DType::F32)?.contiguous()?;
    let band_out = unsafe { Tensor::empty((tokens, band_cols), DType::F16, x.device())? };
    let spec = PrefillWorkspaceSpec {
        tokens,
        routes,
        inter,
        num_experts,
        cols: band_cols,
        max_tiles,
        slice_floats: slice_floats as usize,
    };
    let capturing = is_capturing(dev);
    let mut lease = if capturing {
        None
    } else {
        Some(PrefillWorkspaceLease::checkout(x.device(), spec)?)
    };
    let capture_ws = if capturing {
        Some(PrefillWorkspace::allocate(x.device(), spec)?)
    } else {
        None
    };
    let ws = lease
        .as_ref()
        .map(PrefillWorkspaceLease::get)
        .or(capture_ws.as_ref())
        .expect("prefill workspace");
    if capturing {
        retain_graph_tensors([
            &x_f16,
            &indices,
            &topk_weights,
            &ws.act,
            &ws.slice_buf,
            &ws.expert_counts,
            &ws.expert_bounds,
            &ws.sorted_routes,
            &ws.tile_expert,
            &ws.tile_m_start,
            &ws.tile_m_count,
            &ws.num_tiles,
            &ws.shared_gate,
            &band_out,
            mlp.gate.weight,
            mlp.gate.scales,
            mlp.up.weight,
            mlp.up.scales,
            mlp.down.weight,
            mlp.down.scales,
        ])?;
        if let Some((ref s_out, ref s_gw)) = shared_pair {
            retain_graph_tensors([s_out, s_gw])?;
        }
        if let Some(ref pg) = precomputed_gate {
            retain_graph_tensors([pg])?;
        }
    }
    let experts = [&mlp.gate, &mlp.up, &mlp.down];
    let mut weight = [std::ptr::null(); 3];
    let mut scales = [std::ptr::null(); 3];
    for (i, e) in experts.iter().enumerate() {
        weight[i] = device_ptr::<F8E4M3>(e.weight)? as *const u8;
        scales[i] = device_ptr::<f32>(e.scales)? as *const f32;
    }
    let band_ptr = device_ptr::<f16>(&band_out)?;
    let (sg_weight_ptr, sg_buf_ptr) = match (&shared_pair, &precomputed_gate) {
        (Some(_), Some(pg)) => (std::ptr::null(), device_ptr::<f32>(pg)? as *mut f32),
        (Some((_, s_gw)), None) => (
            device_ptr::<f16>(s_gw)? as *const core::ffi::c_void,
            device_ptr::<f32>(&ws.shared_gate)? as *mut f32,
        ),
        (None, _) => (std::ptr::null(), std::ptr::null_mut()),
    };
    let args = ffi::Fp8MoePrefillArgs {
        x: device_ptr::<f16>(&x_f16)? as *const core::ffi::c_void,
        weight,
        scales,
        ids: device_ptr::<u32>(&indices)? as *const u32,
        topk_weights: device_ptr::<f32>(&topk_weights)? as *const f32,
        shared_out: shared_pair
            .as_ref()
            .map_or(Ok(0), |(s_out, _)| device_ptr::<f16>(s_out))?
            as *const core::ffi::c_void,
        shared_gate_weight: sg_weight_ptr,
        shared_gate: sg_buf_ptr,
        act: device_ptr::<f16>(&ws.act)? as *mut core::ffi::c_void,
        slice_buf: device_ptr::<f32>(&ws.slice_buf)? as *mut f32,
        expert_counts: device_ptr::<u32>(&ws.expert_counts)? as *mut i32,
        expert_bounds: device_ptr::<u32>(&ws.expert_bounds)? as *mut i32,
        sorted_routes: device_ptr::<u32>(&ws.sorted_routes)? as *mut i32,
        tile_expert: device_ptr::<u32>(&ws.tile_expert)? as *mut i32,
        tile_m_start: device_ptr::<u32>(&ws.tile_m_start)? as *mut i32,
        tile_m_count: device_ptr::<u32>(&ws.tile_m_count)? as *mut i32,
        num_tiles: device_ptr::<u32>(&ws.num_tiles)? as *mut i32,
        out: band_ptr as *mut core::ffi::c_void,
        tokens: tokens as i32,
        local_experts: num_experts as i32,
        expert_base: expert_base as i32,
        topk: topk as i32,
        hidden: hidden as i32,
        inter: inter as i32,
        slice_buf_floats: ws.slice_buf.elem_count() as i64,
    };
    let stream = dev.cuda_stream().cu_stream();
    let w13_st = unsafe { ffi::mistralrs_v100_fp8_moe_prefill_w13(&args, stream) };
    if w13_st != 0 {
        candle_core::bail!("v100 FP8 MoE 4band prefill W13 failed with CUDA status {w13_st}");
    }
    let band_bytes = tokens * band_cols * DType::F16.size_in_bytes();
    for b in 0..num_bands {
        let col_base = (b * band_cols) as i32;
        let w2_st = unsafe {
            ffi::mistralrs_v100_fp8_moe_prefill_w2_band(
                &args,
                col_base,
                band_cols as i32,
                band_ptr as *mut core::ffi::c_void,
                stream,
            )
        };
        if w2_st != 0 {
            candle_core::bail!(
                "v100 FP8 MoE 4band prefill W2 band {b} failed with CUDA status {w2_st}"
            );
        }
        if !on_band_ready(b, band_ptr, band_bytes, stream)? {
            return Ok(false);
        }
    }
    if let Some(ref mut l) = lease {
        l.mark_clean();
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use candle_core::{backend::BackendDevice, DType, Device, Result, Tensor};
    use float8::F8E4M3;
    use half::{bf16, f16};

    use super::*;
    use crate::{blockwise_fp8_moe, fp8_blockwise_dequantize, Fp8ActivationScheme};

    struct Lcg(u64);

    impl Lcg {
        fn new(seed: u64) -> Self {
            Self(seed)
        }
        fn next_u32(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
            (self.0 >> 32) as u32
        }
        fn next_f32(&mut self, lo: f32, hi: f32) -> f32 {
            let u = (self.next_u32() as f32) / (u32::MAX as f32);
            lo + u * (hi - lo)
        }
        fn next_e4m3_byte(&mut self) -> u8 {
            // Finite E4M3FN byte excluding NaNs (0x7f, 0xff) and extreme 448 magnitudes.
            let sign = ((self.next_u32() & 1) as u8) << 7;
            let mag = (self.next_u32() % 0x60) as u8;
            sign | mag
        }
    }

    fn silu_f32(v: f32) -> f32 {
        v / (1.0 + (-v).exp())
    }

    struct MoeRefArgs<'a> {
        x: &'a [f16],
        gate_w: &'a [u8],
        gate_s: &'a [f32],
        up_w: &'a [u8],
        up_s: &'a [f32],
        down_w: &'a [u8],
        down_s: &'a [f32],
        ids: &'a [u32],
        topk_weights: &'a [f32],
        shared: Option<(&'a [f16], &'a [f16])>,
        tokens: usize,
        topk: usize,
        local_experts: usize,
        expert_base: usize,
        hidden: usize,
        inter: usize,
    }

    fn fp32_moe_reference(a: MoeRefArgs<'_>) -> Vec<f32> {
        let MoeRefArgs {
            x,
            gate_w,
            gate_s,
            up_w,
            up_s,
            down_w,
            down_s,
            ids,
            topk_weights,
            shared,
            tokens,
            topk,
            local_experts,
            expert_base,
            hidden,
            inter,
        } = a;
        let g_sn = inter.div_ceil(FP8_BLOCK);
        let g_sk = hidden.div_ceil(FP8_BLOCK);
        let d_sn = hidden.div_ceil(FP8_BLOCK);
        let d_sk = inter.div_ceil(FP8_BLOCK);
        let mut out = vec![0.0f32; tokens * hidden];
        let mut act = vec![0.0f32; inter];

        for t in 0..tokens {
            let x_row = &x[t * hidden..(t + 1) * hidden];
            let out_row = &mut out[t * hidden..(t + 1) * hidden];
            for k_idx in 0..topk {
                let route = t * topk + k_idx;
                let e_raw = ids[route] as usize;
                if e_raw < expert_base || e_raw - expert_base >= local_experts {
                    continue;
                }
                let e = e_raw - expert_base;
                let rw = topk_weights[route];
                let gw_base = e * inter * hidden;
                let gs_base = e * g_sn * g_sk;
                for i in 0..inter {
                    let sn = i / FP8_BLOCK;
                    let mut g_acc = 0.0f32;
                    let mut u_acc = 0.0f32;
                    for bk in 0..g_sk {
                        let k0 = bk * FP8_BLOCK;
                        let k1 = (k0 + FP8_BLOCK).min(hidden);
                        let mut gp = 0.0f32;
                        let mut up = 0.0f32;
                        for kk in k0..k1 {
                            let xv = x_row[kk].to_f32();
                            let off = gw_base + i * hidden + kk;
                            gp += xv * F8E4M3::from_bits(gate_w[off]).to_f32();
                            up += xv * F8E4M3::from_bits(up_w[off]).to_f32();
                        }
                        g_acc += gp * gate_s[gs_base + sn * g_sk + bk];
                        u_acc += up * up_s[gs_base + sn * g_sk + bk];
                    }
                    act[i] = silu_f32(g_acc) * u_acc;
                }
                let dw_base = e * hidden * inter;
                let ds_base = e * d_sn * d_sk;
                for h in 0..hidden {
                    let sn = h / FP8_BLOCK;
                    let mut d_acc = 0.0f32;
                    for bk in 0..d_sk {
                        let k0 = bk * FP8_BLOCK;
                        let k1 = (k0 + FP8_BLOCK).min(inter);
                        let mut dp = 0.0f32;
                        for kk in k0..k1 {
                            let off = dw_base + h * inter + kk;
                            dp += act[kk] * F8E4M3::from_bits(down_w[off]).to_f32();
                        }
                        d_acc += dp * down_s[ds_base + sn * d_sk + bk];
                    }
                    out_row[h] += rw * d_acc;
                }
            }
            if let Some((sh_out, sh_gw)) = shared {
                let mut logit = 0.0f32;
                for h in 0..hidden {
                    logit += x_row[h].to_f32() * sh_gw[h].to_f32();
                }
                let gate = 1.0f32 / (1.0f32 + (-logit).exp());
                let sh_row = &sh_out[t * hidden..(t + 1) * hidden];
                for h in 0..hidden {
                    out_row[h] += gate * sh_row[h].to_f32();
                }
            }
        }
        out
    }

    fn assert_close(got: &[f16], expected: &[f32], label: &str, max_rel_l2: f32, max_abs: f32) {
        assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
        let mut diff_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        let mut worst_abs = 0.0f32;
        for (&g, &e) in got.iter().zip(expected.iter()) {
            let gf = g.to_f32();
            assert!(gf.is_finite(), "{label}: non-finite output {gf}");
            let d = (gf - e).abs();
            if d > worst_abs {
                worst_abs = d;
            }
            diff_sq += f64::from(d) * f64::from(d);
            ref_sq += f64::from(e) * f64::from(e);
        }
        let rel_l2 = if ref_sq > 0.0 {
            (diff_sq.sqrt() / ref_sq.sqrt()) as f32
        } else {
            diff_sq.sqrt() as f32
        };
        assert!(
            rel_l2 <= max_rel_l2 && worst_abs <= max_abs,
            "{label}: rel_l2={rel_l2:.6} (limit {max_rel_l2}), max_abs={worst_abs:.6} (limit {max_abs})"
        );
    }

    fn make_fp8_tensor(bytes: &[u8], shape: &[usize], dev: &Device) -> Result<Tensor> {
        let vals: Vec<F8E4M3> = bytes.iter().copied().map(F8E4M3::from_bits).collect();
        Tensor::from_vec(vals, shape, &Device::Cpu)?.to_device(dev)
    }

    #[test]
    fn fp8_dequant_all_e4m3_values_and_rank3_parity() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        if !crate::v100::sm70(&dev) {
            return Ok(());
        }
        // All 256 E4M3FN encodings (254 finite incl. 28 subnormals + 2 NaNs).
        let all_bytes: Vec<u8> = (0u16..256).map(|v| v as u8).collect();
        let w2 = make_fp8_tensor(&all_bytes, &[16, 16], &dev)?;
        let s2_vals = vec![0.25f32, -1.5, 0.03125, 3.0];
        let s2 = Tensor::from_vec(s2_vals.clone(), &[2, 2], &Device::Cpu)?.to_device(&dev)?;

        let dq_f32 = fp8_blockwise_dequantize(&w2, &s2, vec![8, 8], DType::F32)?
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let dq_f16 = fp8_blockwise_dequantize(&w2, &s2, vec![8, 8], DType::F16)?
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f16>()?;
        let dq_bf16 = fp8_blockwise_dequantize(&w2, &s2, vec![8, 8], DType::BF16)?
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<bf16>()?;

        for r in 0..16 {
            for c in 0..16 {
                let idx = r * 16 + c;
                let byte = all_bytes[idx];
                let scale = s2_vals[(r / 8) * 2 + (c / 8)];
                if (byte & 0x7f) == 0x7f {
                    assert!(dq_f32[idx].is_nan(), "expected NaN for byte {byte:#x}");
                } else {
                    let expected = F8E4M3::from_bits(byte).to_f32() * scale;
                    assert_eq!(
                        dq_f32[idx].to_bits(),
                        expected.to_bits(),
                        "F32 mismatch for E4M3 byte {byte:#x}: got {} expected {expected}",
                        dq_f32[idx]
                    );
                    assert_eq!(dq_f16[idx].to_bits(), f16::from_f32(expected).to_bits());
                    assert_eq!(dq_bf16[idx].to_bits(), bf16::from_f32(expected).to_bits());
                }
            }
        }

        // Rank-3 [4, 130, 260] non-multiple of 128 parity vs CPU dequant.
        let mut rng = Lcg::new(0x1234_5678);
        let (e, h, w) = (4usize, 130usize, 260usize);
        let bytes3: Vec<u8> = (0..e * h * w).map(|_| rng.next_e4m3_byte()).collect();
        let scales3: Vec<f32> = (0..e * h.div_ceil(128) * w.div_ceil(128))
            .map(|_| rng.next_f32(-0.5, 0.5))
            .collect();
        let w3_cpu = Tensor::from_vec(
            bytes3
                .iter()
                .copied()
                .map(F8E4M3::from_bits)
                .collect::<Vec<_>>(),
            (e, h, w),
            &Device::Cpu,
        )?;
        let s3_cpu =
            Tensor::from_vec(scales3, (e, h.div_ceil(128), w.div_ceil(128)), &Device::Cpu)?;
        let ref_f32 = fp8_blockwise_dequantize(&w3_cpu, &s3_cpu, vec![128, 128], DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let gpu_f32 = fp8_blockwise_dequantize(
            &w3_cpu.to_device(&dev)?,
            &s3_cpu.to_device(&dev)?,
            vec![128, 128],
            DType::F32,
        )?
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
        assert_eq!(gpu_f32, ref_f32);
        Ok(())
    }

    #[test]
    fn fp8_lane_major_roundtrip() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        if !crate::v100::sm70(&dev) {
            return Ok(());
        }
        let mut rng = Lcg::new(0xdead_beef);
        for (e, n, k) in [(4usize, 128usize, 2048usize), (4, 2048, 128)] {
            let bytes: Vec<u8> = (0..e * n * k).map(|_| rng.next_e4m3_byte()).collect();
            let src = make_fp8_tensor(&bytes, &[e, n, k], &dev)?;
            let packed = lane_major(&src)?;
            let unpacked = from_lane_major(&packed)?
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<F8E4M3>()?;
            let got: Vec<u8> = unpacked.iter().map(F8E4M3::to_bits).collect();
            assert_eq!(got, bytes);
        }
        Ok(())
    }

    #[test]
    fn fp8_moe_qwen4_tp4_decode_grouped_prefill_parity() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        if !crate::v100::sm70(&dev) {
            return Ok(());
        }
        const EXPERTS: usize = 256;
        const TOPK: usize = 8;
        const HIDDEN: usize = 2048;
        const INTER: usize = 128;

        let mut rng = Lcg::new(0x4a11_cafe);
        let gate_bytes: Vec<u8> = (0..EXPERTS * INTER * HIDDEN)
            .map(|_| rng.next_e4m3_byte())
            .collect();
        let up_bytes: Vec<u8> = (0..EXPERTS * INTER * HIDDEN)
            .map(|_| rng.next_e4m3_byte())
            .collect();
        let down_bytes: Vec<u8> = (0..EXPERTS * HIDDEN * INTER)
            .map(|_| rng.next_e4m3_byte())
            .collect();

        let g_sn = INTER.div_ceil(FP8_BLOCK);
        let g_sk = HIDDEN.div_ceil(FP8_BLOCK);
        let d_sn = HIDDEN.div_ceil(FP8_BLOCK);
        let d_sk = INTER.div_ceil(FP8_BLOCK);
        let gate_scales_v: Vec<f32> = (0..EXPERTS * g_sn * g_sk)
            .map(|_| rng.next_f32(0.002, 0.01))
            .collect();
        let up_scales_v: Vec<f32> = (0..EXPERTS * g_sn * g_sk)
            .map(|_| rng.next_f32(0.002, 0.01))
            .collect();
        let down_scales_v: Vec<f32> = (0..EXPERTS * d_sn * d_sk)
            .map(|_| rng.next_f32(0.002, 0.01))
            .collect();

        let gate_w = lane_major(&make_fp8_tensor(
            &gate_bytes,
            &[EXPERTS, INTER, HIDDEN],
            &dev,
        )?)?;
        let up_w = lane_major(&make_fp8_tensor(
            &up_bytes,
            &[EXPERTS, INTER, HIDDEN],
            &dev,
        )?)?;
        let down_w = lane_major(&make_fp8_tensor(
            &down_bytes,
            &[EXPERTS, HIDDEN, INTER],
            &dev,
        )?)?;
        let gate_s = Tensor::from_vec(gate_scales_v.clone(), (EXPERTS, g_sn, g_sk), &Device::Cpu)?
            .to_device(&dev)?;
        let up_s = Tensor::from_vec(up_scales_v.clone(), (EXPERTS, g_sn, g_sk), &Device::Cpu)?
            .to_device(&dev)?;
        let down_s = Tensor::from_vec(down_scales_v.clone(), (EXPERTS, d_sn, d_sk), &Device::Cpu)?
            .to_device(&dev)?;
        let mlp = Fp8ExpertMlp {
            gate: Fp8Experts {
                weight: &gate_w,
                scales: &gate_s,
            },
            up: Fp8Experts {
                weight: &up_w,
                scales: &up_s,
            },
            down: Fp8Experts {
                weight: &down_w,
                scales: &down_s,
            },
        };

        let shared_gw_v: Vec<f16> = (0..HIDDEN)
            .map(|_| f16::from_f32(rng.next_f32(-0.1, 0.1)))
            .collect();
        let shared_gw_t =
            Tensor::from_vec(shared_gw_v.clone(), HIDDEN, &Device::Cpu)?.to_device(&dev)?;

        // Verify decode M=1, grouped M=8, prefill M=64 (fused + 4-band), and auto-prefill M=128.
        for tokens in [1usize, 8, 64, 128] {
            let x_v: Vec<f16> = (0..tokens * HIDDEN)
                .map(|_| f16::from_f32(rng.next_f32(-0.5, 0.5)))
                .collect();
            let sh_out_v: Vec<f16> = (0..tokens * HIDDEN)
                .map(|_| f16::from_f32(rng.next_f32(-0.25, 0.25)))
                .collect();
            let mut ids_v = Vec::with_capacity(tokens * TOPK);
            let mut tw_v = Vec::with_capacity(tokens * TOPK);
            for t in 0..tokens {
                let mut sum = 0.0f32;
                let base_e = (t * 7) % EXPERTS;
                for k_idx in 0..TOPK {
                    ids_v.push(((base_e + k_idx * 31) % EXPERTS) as u32);
                    let w = rng.next_f32(0.05, 0.3);
                    tw_v.push(w);
                    sum += w;
                }
                for w in &mut tw_v[t * TOPK..(t + 1) * TOPK] {
                    *w /= sum;
                }
            }

            let x_t =
                Tensor::from_vec(x_v.clone(), (tokens, HIDDEN), &Device::Cpu)?.to_device(&dev)?;
            let ids_t =
                Tensor::from_vec(ids_v.clone(), (tokens, TOPK), &Device::Cpu)?.to_device(&dev)?;
            let tw_t =
                Tensor::from_vec(tw_v.clone(), (tokens, TOPK), &Device::Cpu)?.to_device(&dev)?;
            let sh_out_t = Tensor::from_vec(sh_out_v.clone(), (tokens, HIDDEN), &Device::Cpu)?
                .to_device(&dev)?;
            let shared = SharedExpert {
                out: &sh_out_t,
                gate_weight: &shared_gw_t,
                precomputed_gate: None,
            };

            let ref_out = fp32_moe_reference(MoeRefArgs {
                x: &x_v,
                gate_w: &gate_bytes,
                gate_s: &gate_scales_v,
                up_w: &up_bytes,
                up_s: &up_scales_v,
                down_w: &down_bytes,
                down_s: &down_scales_v,
                ids: &ids_v,
                topk_weights: &tw_v,
                shared: Some((&sh_out_v, &shared_gw_v)),
                tokens,
                topk: TOPK,
                local_experts: EXPERTS,
                expert_base: 0,
                hidden: HIDDEN,
                inter: INTER,
            });

            let got = moe_decode_ep(&x_t, &ids_t, &tw_t, &mlp, Some(&shared), 0)?
                .expect("v100 FP8 moe_decode_ep supported")
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f16>()?;
            assert_close(
                &got,
                &ref_out,
                &format!("qwen4_tp4_M{tokens}_shared"),
                5e-3,
                5e-2,
            );

            if tokens == 64 {
                let shared_pair = (sh_out_t.clone(), shared_gw_t.reshape((1, 1, HIDDEN))?);
                let pref = moe_prefill_ep(&x_t, &ids_t, &tw_t, &mlp, Some(&shared_pair), None, 0)?
                    .expect("v100 FP8 moe_prefill_ep supported")
                    .to_device(&Device::Cpu)?
                    .flatten_all()?
                    .to_vec1::<f16>()?;
                assert_close(&pref, &ref_out, "qwen4_tp4_M64_prefill_direct", 5e-3, 5e-2);

                // 4-band HTP8 overlap on hidden=2048 (band_cols=512).
                let band_cols = HIDDEN / 4;
                let mut assembled = vec![f16::ZERO; tokens * HIDDEN];
                let ok = moe_prefill_ep_col_bands(
                    &mlp,
                    &x_t,
                    &ids_t,
                    &tw_t,
                    Some(&shared),
                    0,
                    4,
                    |band_idx, band_ptr, band_bytes, stream| {
                        assert_eq!(band_bytes, tokens * band_cols * 2);
                        let mut host_band = vec![f16::ZERO; tokens * band_cols];
                        let Device::Cuda(cdev) = &dev else {
                            unreachable!();
                        };
                        let st = unsafe {
                            sys::cuMemcpyDtoHAsync_v2(
                                host_band.as_mut_ptr().cast(),
                                band_ptr,
                                band_bytes,
                                stream,
                            )
                        };
                        if st != sys::cudaError_enum::CUDA_SUCCESS {
                            candle_core::bail!("cuMemcpyDtoHAsync_v2 failed: {st:?}");
                        }
                        cdev.synchronize()?;
                        for t in 0..tokens {
                            let dst = &mut assembled[t * HIDDEN + band_idx * band_cols
                                ..t * HIDDEN + (band_idx + 1) * band_cols];
                            dst.copy_from_slice(&host_band[t * band_cols..(t + 1) * band_cols]);
                        }
                        Ok(true)
                    },
                )?;
                assert!(ok, "4-band FP8 prefill failed");
                assert_close(&assembled, &ref_out, "qwen4_tp4_M64_4band", 5e-3, 5e-2);
            }
        }

        // EP2+TP4 slice: expert_base=128, local_experts=128, including an all-remote token.
        let ep_base = 128usize;
        let ep_local = 128usize;
        let ep_mlp = Fp8ExpertMlp {
            gate: Fp8Experts {
                weight: &gate_w.narrow(0, ep_base, ep_local)?.contiguous()?,
                scales: &gate_s.narrow(0, ep_base, ep_local)?.contiguous()?,
            },
            up: Fp8Experts {
                weight: &up_w.narrow(0, ep_base, ep_local)?.contiguous()?,
                scales: &up_s.narrow(0, ep_base, ep_local)?.contiguous()?,
            },
            down: Fp8Experts {
                weight: &down_w.narrow(0, ep_base, ep_local)?.contiguous()?,
                scales: &down_s.narrow(0, ep_base, ep_local)?.contiguous()?,
            },
        };
        let ep_gate_bytes = &gate_bytes[ep_base * INTER * HIDDEN..];
        let ep_up_bytes = &up_bytes[ep_base * INTER * HIDDEN..];
        let ep_down_bytes = &down_bytes[ep_base * HIDDEN * INTER..];
        let ep_gate_scales = &gate_scales_v[ep_base * g_sn * g_sk..];
        let ep_up_scales = &up_scales_v[ep_base * g_sn * g_sk..];
        let ep_down_scales = &down_scales_v[ep_base * d_sn * d_sk..];

        for tokens in [1usize, 8, 32] {
            let x_v: Vec<f16> = (0..tokens * HIDDEN)
                .map(|_| f16::from_f32(rng.next_f32(-0.5, 0.5)))
                .collect();
            let mut ids_v = Vec::with_capacity(tokens * TOPK);
            let mut tw_v = Vec::with_capacity(tokens * TOPK);
            for t in 0..tokens {
                for k_idx in 0..TOPK {
                    let e = if t == 0 {
                        // Force all-remote token 0 to exercise zero-contribution EP filtering.
                        (k_idx * 5) as u32
                    } else {
                        ((t * 19 + k_idx * 41) % EXPERTS) as u32
                    };
                    ids_v.push(e);
                    tw_v.push(1.0 / TOPK as f32);
                }
            }
            let x_t =
                Tensor::from_vec(x_v.clone(), (tokens, HIDDEN), &Device::Cpu)?.to_device(&dev)?;
            let ids_t =
                Tensor::from_vec(ids_v.clone(), (tokens, TOPK), &Device::Cpu)?.to_device(&dev)?;
            let tw_t =
                Tensor::from_vec(tw_v.clone(), (tokens, TOPK), &Device::Cpu)?.to_device(&dev)?;
            let ref_out = fp32_moe_reference(MoeRefArgs {
                x: &x_v,
                gate_w: ep_gate_bytes,
                gate_s: ep_gate_scales,
                up_w: ep_up_bytes,
                up_s: ep_up_scales,
                down_w: ep_down_bytes,
                down_s: ep_down_scales,
                ids: &ids_v,
                topk_weights: &tw_v,
                shared: None,
                tokens,
                topk: TOPK,
                local_experts: ep_local,
                expert_base: ep_base,
                hidden: HIDDEN,
                inter: INTER,
            });
            let got = if tokens == 32 {
                moe_prefill_ep(&x_t, &ids_t, &tw_t, &ep_mlp, None, None, ep_base)?
            } else {
                moe_decode_ep(&x_t, &ids_t, &tw_t, &ep_mlp, None, ep_base)?
            }
            .expect("v100 FP8 EP path supported")
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f16>()?;
            assert_close(&got, &ref_out, &format!("ep2_tp4_M{tokens}"), 5e-3, 5e-2);
        }

        purge_prefill_workspaces(&dev);
        Ok(())
    }

    #[test]
    fn fp8_moe_multi_k_block_and_blockwise_layer_parity() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        if !crate::v100::sm70(&dev) {
            return Ok(());
        }
        let mut rng = Lcg::new(0xbeef_1234);
        // Exercise inter=64 (TP8), inter=160 (preload multi-K), and inter=256 (streaming W2).
        for inter in [64usize, 160, 256] {
            let (experts, topk, hidden) = (16usize, 4usize, 512usize);
            let g_sn = inter.div_ceil(FP8_BLOCK);
            let g_sk = hidden.div_ceil(FP8_BLOCK);
            let d_sn = hidden.div_ceil(FP8_BLOCK);
            let d_sk = inter.div_ceil(FP8_BLOCK);

            let gate_b: Vec<u8> = (0..experts * inter * hidden)
                .map(|_| rng.next_e4m3_byte())
                .collect();
            let up_b: Vec<u8> = (0..experts * inter * hidden)
                .map(|_| rng.next_e4m3_byte())
                .collect();
            let down_b: Vec<u8> = (0..experts * hidden * inter)
                .map(|_| rng.next_e4m3_byte())
                .collect();
            let gate_sv: Vec<f32> = (0..experts * g_sn * g_sk)
                .map(|_| rng.next_f32(0.003, 0.02))
                .collect();
            let up_sv: Vec<f32> = (0..experts * g_sn * g_sk)
                .map(|_| rng.next_f32(0.003, 0.02))
                .collect();
            let down_sv: Vec<f32> = (0..experts * d_sn * d_sk)
                .map(|_| rng.next_f32(0.003, 0.02))
                .collect();

            let gate_layer = blockwise_fp8_moe(
                make_fp8_tensor(&gate_b, &[experts, inter, hidden], &dev)?,
                Tensor::from_vec(gate_sv.clone(), (experts, g_sn, g_sk), &Device::Cpu)?
                    .to_device(&dev)?,
                vec![128, 128],
                Some(Fp8ActivationScheme::Dynamic),
                DType::F16,
            )?;
            let up_layer = blockwise_fp8_moe(
                make_fp8_tensor(&up_b, &[experts, inter, hidden], &dev)?,
                Tensor::from_vec(up_sv.clone(), (experts, g_sn, g_sk), &Device::Cpu)?
                    .to_device(&dev)?,
                vec![128, 128],
                Some(Fp8ActivationScheme::Dynamic),
                DType::F16,
            )?;
            let down_layer = blockwise_fp8_moe(
                make_fp8_tensor(&down_b, &[experts, hidden, inter], &dev)?,
                Tensor::from_vec(down_sv.clone(), (experts, d_sn, d_sk), &Device::Cpu)?
                    .to_device(&dev)?,
                vec![128, 128],
                Some(Fp8ActivationScheme::Dynamic),
                DType::F16,
            )?;
            assert!(gate_layer.v100_nvfp4_experts().is_some());

            for tokens in [1usize, 8, 32] {
                let x_v: Vec<f16> = (0..tokens * hidden)
                    .map(|_| f16::from_f32(rng.next_f32(-0.5, 0.5)))
                    .collect();
                let ids_v: Vec<u32> = (0..tokens * topk)
                    .map(|i| ((i * 5 + 3) % experts) as u32)
                    .collect();
                let tw_v = vec![1.0 / topk as f32; tokens * topk];
                let x_t = Tensor::from_vec(x_v.clone(), (tokens, hidden), &Device::Cpu)?
                    .to_device(&dev)?;
                let ids_t = Tensor::from_vec(ids_v.clone(), (tokens, topk), &Device::Cpu)?
                    .to_device(&dev)?;
                let tw_t = Tensor::from_vec(tw_v.clone(), (tokens, topk), &Device::Cpu)?
                    .to_device(&dev)?;
                let ref_out = fp32_moe_reference(MoeRefArgs {
                    x: &x_v,
                    gate_w: &gate_b,
                    gate_s: &gate_sv,
                    up_w: &up_b,
                    up_s: &up_sv,
                    down_w: &down_b,
                    down_s: &down_sv,
                    ids: &ids_v,
                    topk_weights: &tw_v,
                    shared: None,
                    tokens,
                    topk,
                    local_experts: experts,
                    expert_base: 0,
                    hidden,
                    inter,
                });
                let got = if tokens == 32 {
                    let (gw, gs, _) = gate_layer.v100_nvfp4_experts().unwrap();
                    let (uw, us, _) = up_layer.v100_nvfp4_experts().unwrap();
                    let (dw, ds, _) = down_layer.v100_nvfp4_experts().unwrap();
                    moe_prefill_ep(
                        &x_t,
                        &ids_t,
                        &tw_t,
                        &Fp8ExpertMlp {
                            gate: Fp8Experts {
                                weight: gw,
                                scales: gs,
                            },
                            up: Fp8Experts {
                                weight: uw,
                                scales: us,
                            },
                            down: Fp8Experts {
                                weight: dw,
                                scales: ds,
                            },
                        },
                        None,
                        None,
                        0,
                    )?
                } else {
                    crate::v100::nvfp4::moe_decode_layers_ep(
                        gate_layer.as_ref(),
                        up_layer.as_ref(),
                        down_layer.as_ref(),
                        &x_t,
                        &ids_t,
                        &tw_t,
                        None,
                        0,
                    )?
                }
                .expect("v100 FP8 layer dispatch supported")
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f16>()?;
                assert_close(
                    &got,
                    &ref_out,
                    &format!("inter{inter}_M{tokens}"),
                    5e-3,
                    5e-2,
                );
            }

            // Exercise gather_forward fallback + dequantize_w on a repacked BlockwiseFP8Linear.
            let x_g = Tensor::from_vec(
                (0..2 * hidden)
                    .map(|_| f16::from_f32(rng.next_f32(-0.5, 0.5)))
                    .collect::<Vec<_>>(),
                (2, 1, hidden),
                &Device::Cpu,
            )?
            .to_device(&dev)?;
            let ids_g =
                Tensor::from_vec(vec![0u32, 3, 7, 11, 1, 2, 5, 9], (2, topk), &Device::Cpu)?
                    .to_device(&dev)?;
            let gathered = gate_layer.gather_forward(&x_g, &ids_g)?;
            assert_eq!(gathered.dims(), &[2, topk, inter]);
            let dq = gate_layer.dequantize_w()?;
            assert_eq!(dq.dims(), &[experts, inter, hidden]);
        }
        purge_prefill_workspaces(&dev);
        Ok(())
    }

    #[test]
    fn fp8_moe_qwen4_front_prebinned_l2_atomic_and_split16_parity() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        if !crate::v100::sm70(&dev) {
            return Ok(());
        }
        const EXPERTS: usize = 256;
        const TOPK: usize = 8;
        const HIDDEN: usize = 2048;
        const SHARED_INTER: usize = 128;

        let mut rng = Lcg::new(0x7c01_a55a);
        let make_f16 = |rng: &mut Lcg, shape: &[usize], scale: f32| -> Result<(Vec<f16>, Tensor)> {
            let n: usize = shape.iter().product();
            let v: Vec<f16> = (0..n)
                .map(|_| f16::from_f32(rng.next_f32(-scale, scale)))
                .collect();
            let t = Tensor::from_vec(v.clone(), shape, &Device::Cpu)?.to_device(&dev)?;
            Ok((v, t))
        };
        let (_, router_w) = make_f16(&mut rng, &[EXPERTS, HIDDEN], 0.06)?;
        let (_, sh_g) = make_f16(&mut rng, &[SHARED_INTER, HIDDEN], 0.05)?;
        let (_, sh_u) = make_f16(&mut rng, &[SHARED_INTER, HIDDEN], 0.05)?;
        let (_, sh_d) = make_f16(&mut rng, &[HIDDEN, SHARED_INTER], 0.08)?;
        let (sh_eg_v, sh_eg_t) = make_f16(&mut rng, &[1, HIDDEN], 0.08)?;
        let front_exec = crate::v100::nvfp4::V100MoeDecodeFront::new_with_shared_gate(
            &router_w, &sh_g, &sh_u, &sh_d, &sh_eg_t,
        )?
        .expect("SM70 front");

        // Cover inter in [64, 128, 256] (L2-atomic DOWN_KSPLIT=1, SINGLE_K_BLOCK true/false, SPLIT=16, m1 <4>/<8>).
        for inter in [64usize, 128, 256] {
            let g_sn = inter.div_ceil(FP8_BLOCK);
            let g_sk = HIDDEN.div_ceil(FP8_BLOCK);
            let d_sn = HIDDEN.div_ceil(FP8_BLOCK);
            let d_sk = inter.div_ceil(FP8_BLOCK);

            let gate_b: Vec<u8> = (0..EXPERTS * inter * HIDDEN)
                .map(|_| rng.next_e4m3_byte())
                .collect();
            let up_b: Vec<u8> = (0..EXPERTS * inter * HIDDEN)
                .map(|_| rng.next_e4m3_byte())
                .collect();
            let down_b: Vec<u8> = (0..EXPERTS * HIDDEN * inter)
                .map(|_| rng.next_e4m3_byte())
                .collect();
            let gate_sv: Vec<f32> = (0..EXPERTS * g_sn * g_sk)
                .map(|_| rng.next_f32(0.002, 0.01))
                .collect();
            let up_sv: Vec<f32> = (0..EXPERTS * g_sn * g_sk)
                .map(|_| rng.next_f32(0.002, 0.01))
                .collect();
            let down_sv: Vec<f32> = (0..EXPERTS * d_sn * d_sk)
                .map(|_| rng.next_f32(0.002, 0.01))
                .collect();

            let gate_w = lane_major(&make_fp8_tensor(&gate_b, &[EXPERTS, inter, HIDDEN], &dev)?)?;
            let up_w = lane_major(&make_fp8_tensor(&up_b, &[EXPERTS, inter, HIDDEN], &dev)?)?;
            let down_w = lane_major(&make_fp8_tensor(&down_b, &[EXPERTS, HIDDEN, inter], &dev)?)?;
            let gate_s = Tensor::from_vec(gate_sv.clone(), (EXPERTS, g_sn, g_sk), &Device::Cpu)?
                .to_device(&dev)?;
            let up_s = Tensor::from_vec(up_sv.clone(), (EXPERTS, g_sn, g_sk), &Device::Cpu)?
                .to_device(&dev)?;
            let down_s = Tensor::from_vec(down_sv.clone(), (EXPERTS, d_sn, d_sk), &Device::Cpu)?
                .to_device(&dev)?;
            let mlp = Fp8ExpertMlp {
                gate: Fp8Experts {
                    weight: &gate_w,
                    scales: &gate_s,
                },
                up: Fp8Experts {
                    weight: &up_w,
                    scales: &up_s,
                },
                down: Fp8Experts {
                    weight: &down_w,
                    scales: &down_s,
                },
            };

            for tokens in [1usize, 8, 16, 64] {
                let (x_v, x_t) = make_f16(&mut rng, &[tokens, HIDDEN], 0.5)?;
                let front = front_exec
                    .forward(&x_t, TOPK, true, 1.0)?
                    .expect("front supported");
                assert!(
                    front.shared_gate.is_some(),
                    "inter={inter} tokens={tokens}: folded shared_gate missing"
                );
                assert_eq!(
                    front.tiles.is_some(),
                    tokens == 8,
                    "inter={inter} tokens={tokens}: prebinned tiles mismatch"
                );
                let shared = SharedExpert {
                    out: &front.shared_out,
                    gate_weight: &sh_eg_t,
                    precomputed_gate: None,
                };
                let got = moe_decode_ep(&x_t, &front.ids, &front.weights, &mlp, Some(&shared), 0)?
                    .expect("fp8 moe_decode_ep supported")
                    .to_device(&Device::Cpu)?
                    .flatten_all()?
                    .to_vec1::<f16>()?;
                let ids_v = front
                    .ids
                    .to_device(&Device::Cpu)?
                    .flatten_all()?
                    .to_vec1::<u32>()?;
                let tw_v = front
                    .weights
                    .to_device(&Device::Cpu)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let sh_out_v = front
                    .shared_out
                    .to_device(&Device::Cpu)?
                    .flatten_all()?
                    .to_vec1::<f16>()?;
                let ref_out = fp32_moe_reference(MoeRefArgs {
                    x: &x_v,
                    gate_w: &gate_b,
                    gate_s: &gate_sv,
                    up_w: &up_b,
                    up_s: &up_sv,
                    down_w: &down_b,
                    down_s: &down_sv,
                    ids: &ids_v,
                    topk_weights: &tw_v,
                    shared: Some((&sh_out_v, &sh_eg_v)),
                    tokens,
                    topk: TOPK,
                    local_experts: EXPERTS,
                    expert_base: 0,
                    hidden: HIDDEN,
                    inter,
                });
                assert_close(
                    &got,
                    &ref_out,
                    &format!("fp8_front_inter{inter}_M{tokens}"),
                    5e-3,
                    5e-2,
                );

                // Second call without front handoff verifies prebinned=0 and acc_buf self-zeroing.
                let (x2_v, x2_t) = make_f16(&mut rng, &[tokens, HIDDEN], 0.5)?;
                let use_shared = !(inter == 128 && tokens == 8);
                let got2 = moe_decode_ep(
                    &x2_t,
                    &front.ids,
                    &front.weights,
                    &mlp,
                    use_shared.then_some(&shared),
                    0,
                )?
                .expect("fp8 moe_decode_ep second call")
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f16>()?;
                let ref_out2 = fp32_moe_reference(MoeRefArgs {
                    x: &x2_v,
                    gate_w: &gate_b,
                    gate_s: &gate_sv,
                    up_w: &up_b,
                    up_s: &up_sv,
                    down_w: &down_b,
                    down_s: &down_sv,
                    ids: &ids_v,
                    topk_weights: &tw_v,
                    shared: use_shared.then_some((sh_out_v.as_slice(), sh_eg_v.as_slice())),
                    tokens,
                    topk: TOPK,
                    local_experts: EXPERTS,
                    expert_base: 0,
                    hidden: HIDDEN,
                    inter,
                });
                assert_close(
                    &got2,
                    &ref_out2,
                    &format!("fp8_reuse_inter{inter}_M{tokens}"),
                    5e-3,
                    5e-2,
                );
            }
        }

        // Also cover inter=320 (> DOWN_ATOMIC_MAX_INTER) for DOWN_KSPLIT=2 L2-atomic acc_buf path.
        const W_EXP: usize = 16;
        const W_TOPK: usize = 4;
        const W_HIDDEN: usize = 512;
        const W_INTER: usize = 320;
        let g_sn = W_INTER.div_ceil(FP8_BLOCK);
        let g_sk = W_HIDDEN.div_ceil(FP8_BLOCK);
        let d_sn = W_HIDDEN.div_ceil(FP8_BLOCK);
        let d_sk = W_INTER.div_ceil(FP8_BLOCK);
        let gb: Vec<u8> = (0..W_EXP * W_INTER * W_HIDDEN)
            .map(|_| rng.next_e4m3_byte())
            .collect();
        let ub: Vec<u8> = (0..W_EXP * W_INTER * W_HIDDEN)
            .map(|_| rng.next_e4m3_byte())
            .collect();
        let db: Vec<u8> = (0..W_EXP * W_HIDDEN * W_INTER)
            .map(|_| rng.next_e4m3_byte())
            .collect();
        let gsv: Vec<f32> = (0..W_EXP * g_sn * g_sk)
            .map(|_| rng.next_f32(0.003, 0.015))
            .collect();
        let usv: Vec<f32> = (0..W_EXP * g_sn * g_sk)
            .map(|_| rng.next_f32(0.003, 0.015))
            .collect();
        let dsv: Vec<f32> = (0..W_EXP * d_sn * d_sk)
            .map(|_| rng.next_f32(0.003, 0.015))
            .collect();
        let gw = lane_major(&make_fp8_tensor(&gb, &[W_EXP, W_INTER, W_HIDDEN], &dev)?)?;
        let uw = lane_major(&make_fp8_tensor(&ub, &[W_EXP, W_INTER, W_HIDDEN], &dev)?)?;
        let dw = lane_major(&make_fp8_tensor(&db, &[W_EXP, W_HIDDEN, W_INTER], &dev)?)?;
        let gs =
            Tensor::from_vec(gsv.clone(), (W_EXP, g_sn, g_sk), &Device::Cpu)?.to_device(&dev)?;
        let us =
            Tensor::from_vec(usv.clone(), (W_EXP, g_sn, g_sk), &Device::Cpu)?.to_device(&dev)?;
        let ds =
            Tensor::from_vec(dsv.clone(), (W_EXP, d_sn, d_sk), &Device::Cpu)?.to_device(&dev)?;
        let w_mlp = Fp8ExpertMlp {
            gate: Fp8Experts {
                weight: &gw,
                scales: &gs,
            },
            up: Fp8Experts {
                weight: &uw,
                scales: &us,
            },
            down: Fp8Experts {
                weight: &dw,
                scales: &ds,
            },
        };
        let (xw_v, xw_t) = make_f16(&mut rng, &[8, W_HIDDEN], 0.5)?;
        let ids_w: Vec<u32> = (0..8 * W_TOPK)
            .map(|i| ((i * 5 + 1) % W_EXP) as u32)
            .collect();
        let tw_w = vec![1.0f32 / W_TOPK as f32; 8 * W_TOPK];
        let ids_wt = Tensor::from_vec(ids_w.clone(), (8, W_TOPK), &Device::Cpu)?.to_device(&dev)?;
        let tw_wt = Tensor::from_vec(tw_w.clone(), (8, W_TOPK), &Device::Cpu)?.to_device(&dev)?;
        let got_w = moe_decode_ep(&xw_t, &ids_wt, &tw_wt, &w_mlp, None, 0)?
            .expect("fp8 inter=320 decode")
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f16>()?;
        let ref_w = fp32_moe_reference(MoeRefArgs {
            x: &xw_v,
            gate_w: &gb,
            gate_s: &gsv,
            up_w: &ub,
            up_s: &usv,
            down_w: &db,
            down_s: &dsv,
            ids: &ids_w,
            topk_weights: &tw_w,
            shared: None,
            tokens: 8,
            topk: W_TOPK,
            local_experts: W_EXP,
            expert_base: 0,
            hidden: W_HIDDEN,
            inter: W_INTER,
        });
        assert_close(&got_w, &ref_w, "fp8_inter320_M8", 5e-3, 5e-2);
        purge_prefill_workspaces(&dev);
        Ok(())
    }

    #[test]
    fn fp8_fused_sram_and_acc_buf_handoff_parity() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        if !crate::v100::sm70(&dev) {
            return Ok(());
        }
        const EXPERTS: usize = 16;
        const TOPK: usize = 4;
        const HIDDEN: usize = 256;
        let mut rng = Lcg::new(0x4123_99cc);

        for inter in [32usize, 64, 96, 128, 256] {
            let g_sn = inter.div_ceil(FP8_BLOCK);
            let g_sk = HIDDEN.div_ceil(FP8_BLOCK);
            let d_sn = HIDDEN.div_ceil(FP8_BLOCK);
            let d_sk = inter.div_ceil(FP8_BLOCK);

            let gb: Vec<u8> = (0..EXPERTS * inter * HIDDEN)
                .map(|_| rng.next_e4m3_byte())
                .collect();
            let ub: Vec<u8> = (0..EXPERTS * inter * HIDDEN)
                .map(|_| rng.next_e4m3_byte())
                .collect();
            let db: Vec<u8> = (0..EXPERTS * HIDDEN * inter)
                .map(|_| rng.next_e4m3_byte())
                .collect();
            let gsv: Vec<f32> = (0..EXPERTS * g_sn * g_sk)
                .map(|_| rng.next_f32(0.005, 0.02))
                .collect();
            let usv: Vec<f32> = (0..EXPERTS * g_sn * g_sk)
                .map(|_| rng.next_f32(0.005, 0.02))
                .collect();
            let dsv: Vec<f32> = (0..EXPERTS * d_sn * d_sk)
                .map(|_| rng.next_f32(0.005, 0.02))
                .collect();

            let gw = lane_major(&make_fp8_tensor(&gb, &[EXPERTS, inter, HIDDEN], &dev)?)?;
            let uw = lane_major(&make_fp8_tensor(&ub, &[EXPERTS, inter, HIDDEN], &dev)?)?;
            let dw = lane_major(&make_fp8_tensor(&db, &[EXPERTS, HIDDEN, inter], &dev)?)?;
            let gs = Tensor::from_vec(gsv.clone(), (EXPERTS, g_sn, g_sk), &Device::Cpu)?
                .to_device(&dev)?;
            let us = Tensor::from_vec(usv.clone(), (EXPERTS, g_sn, g_sk), &Device::Cpu)?
                .to_device(&dev)?;
            let ds = Tensor::from_vec(dsv.clone(), (EXPERTS, d_sn, d_sk), &Device::Cpu)?
                .to_device(&dev)?;
            let mlp = Fp8ExpertMlp {
                gate: Fp8Experts {
                    weight: &gw,
                    scales: &gs,
                },
                up: Fp8Experts {
                    weight: &uw,
                    scales: &us,
                },
                down: Fp8Experts {
                    weight: &dw,
                    scales: &ds,
                },
            };

            for tokens in [1usize, 2, 8, 16, 64] {
                let x_v: Vec<f16> = (0..tokens * HIDDEN)
                    .map(|_| f16::from_f32(rng.next_f32(-0.5, 0.5)))
                    .collect();
                let ids_v: Vec<u32> = (0..tokens * TOPK)
                    .map(|i| ((i * 5 + 3) % EXPERTS) as u32)
                    .collect();
                let tw_v = vec![1.0f32 / TOPK as f32; tokens * TOPK];
                let x_t = Tensor::from_vec(x_v.clone(), (tokens, HIDDEN), &Device::Cpu)?
                    .to_device(&dev)?;
                let ids_t = Tensor::from_vec(ids_v.clone(), (tokens, TOPK), &Device::Cpu)?
                    .to_device(&dev)?;
                let tw_t = Tensor::from_vec(tw_v.clone(), (tokens, TOPK), &Device::Cpu)?
                    .to_device(&dev)?;

                let got = moe_decode_ep(&x_t, &ids_t, &tw_t, &mlp, None, 0)?
                    .expect("fp8 decode supported")
                    .to_device(&Device::Cpu)?
                    .flatten_all()?
                    .to_vec1::<f16>()?;
                let ref_out = fp32_moe_reference(MoeRefArgs {
                    x: &x_v,
                    gate_w: &gb,
                    gate_s: &gsv,
                    up_w: &ub,
                    up_s: &usv,
                    down_w: &db,
                    down_s: &dsv,
                    ids: &ids_v,
                    topk_weights: &tw_v,
                    shared: None,
                    tokens,
                    topk: TOPK,
                    local_experts: EXPERTS,
                    expert_base: 0,
                    hidden: HIDDEN,
                    inter,
                });
                assert_close(
                    &got,
                    &ref_out,
                    &format!("fp8_sram_inter{inter}_M{tokens}"),
                    5e-3,
                    5e-2,
                );
            }

            // Raw acc_buf handoff (skip_finalize) for tokens in [1, 2, 8] with EP offset + shared_gate.
            if matches!(inter, 64 | 128 | 256) {
                let sh_gw_v: Vec<f16> = (0..HIDDEN)
                    .map(|_| f16::from_f32(rng.next_f32(-0.08, 0.08)))
                    .collect();
                let sh_gw_t = Tensor::from_vec(sh_gw_v.clone(), (1, HIDDEN), &Device::Cpu)?
                    .to_device(&dev)?;
                for tokens in [1usize, 2, 8] {
                    let x_v: Vec<f16> = (0..tokens * HIDDEN)
                        .map(|_| f16::from_f32(rng.next_f32(-0.5, 0.5)))
                        .collect();
                    let ids_v: Vec<u32> = (0..tokens * TOPK)
                        .map(|i| (EXPERTS + (i * 3 + 1) % (EXPERTS * 2)) as u32)
                        .collect();
                    let tw_v = vec![1.0f32 / TOPK as f32; tokens * TOPK];
                    let x_t = Tensor::from_vec(x_v.clone(), (tokens, HIDDEN), &Device::Cpu)?
                        .to_device(&dev)?;
                    let ids_t = Tensor::from_vec(ids_v.clone(), (tokens, TOPK), &Device::Cpu)?
                        .to_device(&dev)?;
                    let tw_t = Tensor::from_vec(tw_v.clone(), (tokens, TOPK), &Device::Cpu)?
                        .to_device(&dev)?;
                    let sh_out_t = Tensor::zeros((tokens, HIDDEN), DType::F16, &dev)?;
                    let shared = SharedExpert {
                        out: &sh_out_t,
                        gate_weight: &sh_gw_t,
                        precomputed_gate: None,
                    };

                    let (acc, sg) =
                        moe_decode_ep_acc_buf(&x_t, &ids_t, &tw_t, &mlp, Some(&shared), EXPERTS)?
                            .expect("fp8 acc_buf handoff supported");
                    assert_eq!(acc.dims(), &[tokens, HIDDEN]);
                    assert_eq!(acc.dtype(), DType::F32);
                    assert_eq!(acc.layout().start_offset(), 0);
                    let got_f16: Vec<f16> = acc
                        .to_device(&Device::Cpu)?
                        .flatten_all()?
                        .to_vec1::<f32>()?
                        .into_iter()
                        .map(f16::from_f32)
                        .collect();
                    let ref_acc = fp32_moe_reference(MoeRefArgs {
                        x: &x_v,
                        gate_w: &gb,
                        gate_s: &gsv,
                        up_w: &ub,
                        up_s: &usv,
                        down_w: &db,
                        down_s: &dsv,
                        ids: &ids_v,
                        topk_weights: &tw_v,
                        shared: None,
                        tokens,
                        topk: TOPK,
                        local_experts: EXPERTS,
                        expert_base: EXPERTS,
                        hidden: HIDDEN,
                        inter,
                    });
                    assert_close(
                        &got_f16,
                        &ref_acc,
                        &format!("fp8_acc_buf_inter{inter}_M{tokens}"),
                        5e-3,
                        5e-2,
                    );
                    let sg_v = sg
                        .expect("shared_gate returned")
                        .to_device(&Device::Cpu)?
                        .to_vec1::<f32>()?;
                    assert_eq!(sg_v.len(), tokens);
                    for (t, &g) in sg_v.iter().enumerate() {
                        let logit: f32 = x_v[t * HIDDEN..(t + 1) * HIDDEN]
                            .iter()
                            .zip(&sh_gw_v)
                            .map(|(&xv, &gw)| xv.to_f32() * gw.to_f32())
                            .sum();
                        let want_sg = 1.0f32 / (1.0f32 + (-logit).exp());
                        assert!((g - want_sg).abs() <= 2e-2, "sg mismatch: {g} vs {want_sg}");
                    }
                    crate::v100::nvfp4::zero_acc_buf_for_test(&acc)?;
                    let got_fin = moe_decode_ep(&x_t, &ids_t, &tw_t, &mlp, None, EXPERTS)?
                        .expect("fp8 decode after zeroing")
                        .to_device(&Device::Cpu)?
                        .flatten_all()?
                        .to_vec1::<f16>()?;
                    assert_close(
                        &got_fin,
                        &ref_acc,
                        &format!("fp8_post_zero_inter{inter}_M{tokens}"),
                        5e-3,
                        5e-2,
                    );
                }
                let x9 = Tensor::zeros((9, HIDDEN), DType::F16, &dev)?;
                let ids9 = Tensor::zeros((9, TOPK), DType::U32, &dev)?;
                let tw9 = Tensor::zeros((9, TOPK), DType::F32, &dev)?;
                assert!(moe_decode_ep_acc_buf(&x9, &ids9, &tw9, &mlp, None, 0)?.is_none());
            }
        }
        Ok(())
    }
}
