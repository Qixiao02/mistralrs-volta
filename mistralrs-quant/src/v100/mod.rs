//! V100 (Volta / SM70) kernels for formats whose upstream CUDA paths need newer GPUs.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use candle_core::cuda::cudarc::driver::sys::CUdevice_attribute;
use candle_core::cuda::cudarc::driver::DevicePtr;
use candle_core::cuda_backend::CudaDType;
use candle_core::{Device, Result, Storage, Tensor};

pub(crate) mod argmax;
pub(crate) mod fp8_moe;
pub(crate) mod gemv;
pub(crate) mod gguf;
#[cfg(feature = "nccl")]
pub(crate) mod island_allreduce;
pub(crate) mod moe_front;
pub(crate) mod nvfp4;
#[cfg(feature = "nccl")]
pub(crate) mod push_allreduce;
#[cfg(feature = "nccl")]
pub(crate) mod push_allreduce_inproc;
pub(crate) mod topology;

pub use argmax::{argmax_last_dim, try_argmax_last_dim};

const SM70: (i32, i32) = (7, 0);
/// `0` (or `off`/`false`) switches every V100 path off at startup; unset or anything else leaves them on for SM70.
pub const ENABLE_ENV: &str = "MISTRALRS_V100";

static ENABLED: OnceLock<bool> = OnceLock::new();

/// Decides the switch ahead of [`ENABLE_ENV`], e.g. from a CLI flag; only a call before the first [`enabled`] counts.
pub fn set_enabled(on: bool) {
    let _ = ENABLED.set(on);
}

/// Whether the V100 paths may run in this process; each still requires an SM70 device.
pub fn enabled() -> bool {
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var(ENABLE_ENV).as_deref(),
            Ok("0" | "off" | "false")
        )
    })
}

/// Batches past this many rows are prompt-sized: they take the unfused ops rather than hundreds of small fused launches.
pub const DECODE_CHUNK_MAX_ROWS: usize = 64;

/// The largest row count up to `tokens` the fused kernels take (a family caps the rows of one launch), or `None` when they take none
/// or the batch is prompt-sized.
pub fn decode_chunk_tokens(tokens: usize, supported: impl Fn(usize) -> bool) -> Option<usize> {
    if tokens > DECODE_CHUNK_MAX_ROWS {
        return None;
    }
    (1..=tokens).rev().find(|&rows| supported(rows))
}

/// Batches of at most this many rows are decode-sized; a fallback past it is usually the expected prompt path.
pub const DECODE_WARN_MAX_ROWS: usize = 32;

/// Logs a silent fallback once per site and batch class, so an expected prompt fallback cannot hide a decode one.
pub fn warn_fallback_once(site: &'static str, rows: usize, detail: impl FnOnce() -> String) {
    static WARNED: OnceLock<Mutex<std::collections::HashSet<(&'static str, bool)>>> =
        OnceLock::new();
    let decode = rows <= DECODE_WARN_MAX_ROWS;
    let first = WARNED
        .get_or_init(Default::default)
        .lock()
        .unwrap()
        .insert((site, decode));
    if first {
        if decode {
            tracing::warn!(
                "[v100] {site} fell back on a {rows}-row decode batch: {}",
                detail()
            );
        } else {
            tracing::debug!(
                "[v100] {site} fell back on a {rows}-row prompt batch: {}",
                detail()
            );
        }
    }
}

/// Rank capacity of [`V100GatherPeers`], matching the kernels' `MAX_RANKS`.
pub const MAX_GATHER_RANKS: usize = 8;

/// Peers for all-gathers fused into other kernels, laid out as those kernels' argument struct. Narrow packets are
/// u32 `generation tag << 16 | 16-bit payload`, wide packets `(32-bit tag, 32-bit payload)`; a packet's generation
/// selects slot `generation & 1`. Every rank must launch the same such kernels with the same grids in the same
/// order.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct V100GatherPeers {
    /// Each rank's narrow packet area as mapped here: `[2][world][slot_elems]` u32.
    pub packets: [u64; MAX_GATHER_RANKS],
    /// Each rank's wide packet area as mapped here: `[2][world][wide_elems]` 8-byte packets.
    pub wide: [u64; MAX_GATHER_RANKS],
    /// This rank's per-CTA generation counters.
    pub counters: u64,
    /// This rank's call-level counters, `max_globals` u32 shared by the kernels that use them.
    pub globals: u64,
    pub rank: i32,
    pub world: i32,
    pub slot_elems: i32,
    pub wide_elems: i32,
    pub max_ctas: i32,
    pub max_globals: i32,
}

pub fn device_ptr<T: CudaDType>(t: &Tensor) -> Result<u64> {
    let (storage, layout) = t.storage_and_layout();
    let Storage::Cuda(storage) = &*storage else {
        candle_core::bail!("v100 kernels expect CUDA tensors");
    };
    let slice = storage.as_cuda_slice::<T>()?;
    let (ptr, _guard) = slice.device_ptr(slice.stream());
    Ok(ptr + (layout.start_offset() * std::mem::size_of::<T>()) as u64)
}

pub(crate) fn sm70_cuda(cuda: &candle_core::CudaDevice) -> bool {
    if !enabled() {
        return false;
    }
    static CACHE: OnceLock<Mutex<HashMap<usize, bool>>> = OnceLock::new();
    let stream = cuda.cuda_stream();
    let context = stream.context();
    let mut cache = CACHE
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap();
    *cache.entry(context.ordinal()).or_insert_with(|| {
        let major =
            context.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR);
        let minor =
            context.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR);
        matches!((major, minor), (Ok(maj), Ok(min)) if (maj, min) == SM70)
    })
}

pub fn sm70(device: &Device) -> bool {
    let Device::Cuda(cuda) = device else {
        return false;
    };
    sm70_cuda(cuda)
}

extern "C" {
    fn mistralrs_v100_transpose_wrc_16b(
        src: *const std::ffi::c_void,
        dst: *mut std::ffi::c_void,
        world: u32,
        rows: u32,
        cols_bytes: u32,
        stream: *mut std::ffi::c_void,
    ) -> i32;
    fn mistralrs_v100_gather_peers_wrc_16b(
        rank_ptrs: *const u64,
        dst: *mut std::ffi::c_void,
        world: u32,
        local_rows: u32,
        packet_offset: u32,
        cols_bytes: u32,
        stream: *mut std::ffi::c_void,
    ) -> i32;
    fn mistralrs_v100_ordered_sum_f32(
        rank_ptrs: *const u64,
        dst: *mut f32,
        world: u32,
        local_rows: u32,
        packet_offset: u32,
        width: u32,
        stream: *mut std::ffi::c_void,
    ) -> i32;
}

fn transpose_wrc_16b_typed<T: CudaDType + candle_core::cuda::cudarc::driver::DeviceRepr>(
    stacked: &Tensor,
    world: usize,
    rows: usize,
    cols: usize,
) -> Result<Tensor> {
    let cuda = stacked.device().as_cuda_device()?;
    let dst_slice = unsafe { cuda.alloc::<T>(world * rows * cols)? };
    let src_ptr = device_ptr::<T>(stacked)?;
    let dst_ptr = {
        let (ptr, _guard) = dst_slice.device_ptr(dst_slice.stream());
        ptr
    };
    let cols_bytes = cols * std::mem::size_of::<T>();
    let status = unsafe {
        mistralrs_v100_transpose_wrc_16b(
            src_ptr as *const std::ffi::c_void,
            dst_ptr as *mut std::ffi::c_void,
            world as u32,
            rows as u32,
            cols_bytes as u32,
            cuda.cuda_stream().cu_stream() as *mut std::ffi::c_void,
        )
    };
    if status != 0 {
        candle_core::bail!("mistralrs_v100_transpose_wrc_16b failed with CUDA error {status}");
    }
    Ok(Tensor::from((
        Storage::Cuda(candle_core::CudaStorage::wrap_cuda_slice(
            dst_slice,
            cuda.clone(),
        )),
        (rows, world * cols),
    )))
}

pub fn transpose_wrc_16b(
    stacked: &Tensor,
    world: usize,
    rows: usize,
    cols: usize,
) -> Result<Option<Tensor>> {
    if !sm70(stacked.device()) || world <= 1 || rows == 0 || cols == 0 {
        return Ok(None);
    }
    let cols_bytes = cols * stacked.dtype().size_in_bytes();
    if cols_bytes % 16 != 0 {
        return Ok(None);
    }
    match stacked.dtype() {
        candle_core::DType::F16 => {
            transpose_wrc_16b_typed::<half::f16>(stacked, world, rows, cols).map(Some)
        }
        candle_core::DType::BF16 => {
            transpose_wrc_16b_typed::<half::bf16>(stacked, world, rows, cols).map(Some)
        }
        candle_core::DType::F32 => {
            transpose_wrc_16b_typed::<f32>(stacked, world, rows, cols).map(Some)
        }
        candle_core::DType::U32 => {
            transpose_wrc_16b_typed::<u32>(stacked, world, rows, cols).map(Some)
        }
        _ => Ok(None),
    }
}

pub fn gather_peers_wrc_16b_ptrs<T: CudaDType + candle_core::cuda::cudarc::driver::DeviceRepr>(
    own: &Tensor,
    rank_ptrs: &[u64],
    local_rows: usize,
    packet_offset: usize,
    cols: usize,
) -> Result<Option<Tensor>> {
    let world = rank_ptrs.len();
    if !sm70(own.device()) || world == 0 || world > MAX_GATHER_RANKS || local_rows == 0 || cols == 0
    {
        return Ok(None);
    }
    let cols_bytes = cols * std::mem::size_of::<T>();
    if cols_bytes % 16 != 0 {
        return Ok(None);
    }
    let cuda = own.device().as_cuda_device()?;
    let mut ptrs = [0u64; MAX_GATHER_RANKS];
    ptrs[..world].copy_from_slice(rank_ptrs);
    let dst_slice = unsafe { cuda.alloc::<T>(local_rows * world * cols)? };
    let dst_ptr = {
        let (ptr, _guard) = dst_slice.device_ptr(dst_slice.stream());
        ptr
    };
    let status = unsafe {
        mistralrs_v100_gather_peers_wrc_16b(
            ptrs.as_ptr(),
            dst_ptr as *mut std::ffi::c_void,
            world as u32,
            local_rows as u32,
            packet_offset as u32,
            cols_bytes as u32,
            cuda.cuda_stream().cu_stream() as *mut std::ffi::c_void,
        )
    };
    if status != 0 {
        candle_core::bail!("mistralrs_v100_gather_peers_wrc_16b failed with CUDA error {status}");
    }
    Ok(Some(Tensor::from((
        Storage::Cuda(candle_core::CudaStorage::wrap_cuda_slice(
            dst_slice,
            cuda.clone(),
        )),
        (local_rows, world * cols),
    ))))
}

pub fn ordered_sum_f32_into(
    own: &Tensor,
    rank_ptrs: &[u64],
    dst: &mut candle_core::cuda::cudarc::driver::CudaSlice<f32>,
    local_rows: usize,
    packet_offset: usize,
    width: usize,
) -> Result<bool> {
    let world = rank_ptrs.len();
    if !sm70(own.device())
        || world == 0
        || world > MAX_GATHER_RANKS
        || local_rows == 0
        || width == 0
        || width % 4 != 0
    {
        return Ok(false);
    }
    let cuda = own.device().as_cuda_device()?;
    let mut ptrs = [0u64; MAX_GATHER_RANKS];
    ptrs[..world].copy_from_slice(rank_ptrs);
    let dst_ptr = {
        let (ptr, _guard) = dst.device_ptr(dst.stream());
        ptr
    };
    let status = unsafe {
        mistralrs_v100_ordered_sum_f32(
            ptrs.as_ptr(),
            dst_ptr as *mut f32,
            world as u32,
            local_rows as u32,
            packet_offset as u32,
            width as u32,
            cuda.cuda_stream().cu_stream() as *mut std::ffi::c_void,
        )
    };
    if status != 0 {
        candle_core::bail!("mistralrs_v100_ordered_sum_f32 failed with CUDA error {status}");
    }
    Ok(true)
}

pub fn ordered_sum_f32_ptrs(
    own: &Tensor,
    rank_ptrs: &[u64],
    local_rows: usize,
    packet_offset: usize,
    width: usize,
) -> Result<Option<Tensor>> {
    let world = rank_ptrs.len();
    if !sm70(own.device())
        || world == 0
        || world > MAX_GATHER_RANKS
        || local_rows == 0
        || width == 0
        || width % 4 != 0
    {
        return Ok(None);
    }
    let cuda = own.device().as_cuda_device()?;
    let mut dst_slice = unsafe { cuda.alloc::<f32>(local_rows * width)? };
    if !ordered_sum_f32_into(
        own,
        rank_ptrs,
        &mut dst_slice,
        local_rows,
        packet_offset,
        width,
    )? {
        return Ok(None);
    }
    Ok(Some(Tensor::from((
        Storage::Cuda(candle_core::CudaStorage::wrap_cuda_slice(
            dst_slice,
            cuda.clone(),
        )),
        (local_rows, width),
    ))))
}

pub fn gather_peers_wrc_16b<T: CudaDType + candle_core::cuda::cudarc::driver::DeviceRepr>(
    own: &Tensor,
    received: &[Option<candle_core::cuda::cudarc::driver::CudaSlice<T>>],
    world: usize,
    local_rows: usize,
    packet_offset: usize,
    cols: usize,
) -> Result<Option<Tensor>> {
    if !sm70(own.device()) || world == 0 || world > MAX_GATHER_RANKS || local_rows == 0 || cols == 0
    {
        return Ok(None);
    }
    let cols_bytes = cols * std::mem::size_of::<T>();
    if cols_bytes % 16 != 0 {
        return Ok(None);
    }
    let cuda = own.device().as_cuda_device()?;
    let own_ptr = device_ptr::<T>(own)?;
    let mut rank_ptrs = [0u64; MAX_GATHER_RANKS];
    for (w, slot) in received.iter().enumerate().take(world) {
        rank_ptrs[w] = match slot {
            Some(slice) => {
                let (ptr, _guard) = slice.device_ptr(slice.stream());
                ptr
            }
            None => own_ptr,
        };
    }
    let dst_slice = unsafe { cuda.alloc::<T>(local_rows * world * cols)? };
    let dst_ptr = {
        let (ptr, _guard) = dst_slice.device_ptr(dst_slice.stream());
        ptr
    };
    let status = unsafe {
        mistralrs_v100_gather_peers_wrc_16b(
            rank_ptrs.as_ptr(),
            dst_ptr as *mut std::ffi::c_void,
            world as u32,
            local_rows as u32,
            packet_offset as u32,
            cols_bytes as u32,
            cuda.cuda_stream().cu_stream() as *mut std::ffi::c_void,
        )
    };
    if status != 0 {
        candle_core::bail!("mistralrs_v100_gather_peers_wrc_16b failed with CUDA error {status}");
    }
    Ok(Some(Tensor::from((
        Storage::Cuda(candle_core::CudaStorage::wrap_cuda_slice(
            dst_slice,
            cuda.clone(),
        )),
        (local_rows, world * cols),
    ))))
}

pub fn ordered_sum_f32(
    own: &Tensor,
    received: &[Option<candle_core::cuda::cudarc::driver::CudaSlice<f32>>],
    world: usize,
    local_rows: usize,
    packet_offset: usize,
    width: usize,
) -> Result<Option<Tensor>> {
    if !sm70(own.device())
        || world == 0
        || world > MAX_GATHER_RANKS
        || local_rows == 0
        || width == 0
        || width % 4 != 0
    {
        return Ok(None);
    }
    let cuda = own.device().as_cuda_device()?;
    let own_ptr = device_ptr::<f32>(own)?;
    let mut rank_ptrs = [0u64; MAX_GATHER_RANKS];
    for (w, slot) in received.iter().enumerate().take(world) {
        rank_ptrs[w] = match slot {
            Some(slice) => {
                let (ptr, _guard) = slice.device_ptr(slice.stream());
                ptr
            }
            None => own_ptr,
        };
    }
    let dst_slice = unsafe { cuda.alloc::<f32>(local_rows * width)? };
    let dst_ptr = {
        let (ptr, _guard) = dst_slice.device_ptr(dst_slice.stream());
        ptr
    };
    let status = unsafe {
        mistralrs_v100_ordered_sum_f32(
            rank_ptrs.as_ptr(),
            dst_ptr as *mut f32,
            world as u32,
            local_rows as u32,
            packet_offset as u32,
            width as u32,
            cuda.cuda_stream().cu_stream() as *mut std::ffi::c_void,
        )
    };
    if status != 0 {
        candle_core::bail!("mistralrs_v100_ordered_sum_f32 failed with CUDA error {status}");
    }
    Ok(Some(Tensor::from((
        Storage::Cuda(candle_core::CudaStorage::wrap_cuda_slice(
            dst_slice,
            cuda.clone(),
        )),
        (local_rows, width),
    ))))
}
