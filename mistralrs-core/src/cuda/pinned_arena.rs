#![allow(clippy::cast_possible_truncation)]

use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use candle_core::cuda_backend::cudarc::driver::{result, sys, CudaContext, DevicePtr};
use candle_core::{DType, Device, Result, Storage, Tensor};
use sysinfo::System;

pub(crate) const SUPER_SLAB_BYTES: usize = 64 << 20;
pub(crate) const FRAME_BYTES: usize = 2 << 20;
pub(crate) const FRAMES_PER_SLAB: usize = SUPER_SLAB_BYTES / FRAME_BYTES;
pub(crate) const BOUNCE_RING_SLOTS: usize = 2;
pub(crate) const BOUNCE_SLOT_BYTES: usize = 16 << 20;

const PAGE_STRIDE_BYTES: usize = 4096;
const MIB_BYTES: usize = 1 << 20;
const ENV_PINNED_HOST_MIB: &str = "GLM5_PINNED_HOST_MIB";
const DEFAULT_PINNED_FALLBACK_BYTES: usize = 4 << 30;
const MIN_AUTO_PINNED_BYTES: usize = 256 << 20;
const MAX_AUTO_PINNED_BYTES: usize = 16 << 30;
const HOST_RAM_PINNED_DIVISOR: usize = 8;
const COMPLETION_RING_LEN: usize = 512;
const WORKER_COUNT_ENVS: &[&str] = &[
    "MISTRALRS_LOCAL_WORLD_SIZE",
    "MISTRALRS_MN_LOCAL_WORLD_SIZE",
    "MISTRALRS_TP_WORLD_SIZE",
    "WORLD_SIZE",
    "NCCL_WORLD_SIZE",
];

static PINNED_FALLBACK_WARNED: AtomicBool = AtomicBool::new(false);

pub(crate) fn tensor_device_ptr(t: &Tensor) -> Result<u64> {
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
        DType::BF16 => ptr!(half::bf16),
        DType::F16 => ptr!(half::f16),
        DType::F32 => ptr!(f32),
        DType::F64 => ptr!(f64),
        DType::U32 => ptr!(u32),
        DType::I16 => ptr!(i16),
        DType::I32 => ptr!(i32),
        DType::I64 => ptr!(i64),
        DType::U8 => ptr!(u8),
        DType::F8E4M3 => ptr!(float8::F8E4M3),
        other => candle_core::bail!("unsupported dtype {other:?} for raw CUDA device pointer"),
    })
}

pub(crate) fn compute_cu_stream(device: &Device) -> Result<sys::CUstream> {
    Ok(device.as_cuda_device()?.cuda_stream().cu_stream())
}

pub(crate) fn cuda_context(device: &Device) -> Result<Arc<CudaContext>> {
    Ok(device.as_cuda_device()?.cuda_stream().context().clone())
}

fn count_cuda_visible_devices(raw: &str) -> usize {
    raw.split(',').filter(|s| !s.trim().is_empty()).count()
}

fn detected_local_workers() -> usize {
    if let Some(n) = WORKER_COUNT_ENVS
        .iter()
        .find_map(|k| std::env::var(k).ok())
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
    {
        return n;
    }
    let distributed = std::env::var_os("MISTRALRS_IS_DAEMON").is_some()
        || std::env::var_os(crate::distributed::IS_DAEMON_FLAG).is_some()
        || crate::distributed::is_daemon()
        || crate::distributed::use_nccl();
    if distributed {
        if let Ok(visible) = std::env::var("CUDA_VISIBLE_DEVICES") {
            let count = count_cuda_visible_devices(&visible);
            if count > 0 {
                return count;
            }
        }
        if crate::distributed::use_nccl() {
            return crate::distributed::tensor_parallel_size().max(1);
        }
    }
    1
}

pub(crate) fn budget_for_ram_and_workers(
    total_ram: Option<usize>,
    workers: usize,
    requested: Option<usize>,
) -> usize {
    let workers = workers.max(1);
    let auto_cap = total_ram
        .filter(|&b| b > 0)
        .map(|total| {
            (total / HOST_RAM_PINNED_DIVISOR).clamp(MIN_AUTO_PINNED_BYTES, MAX_AUTO_PINNED_BYTES)
        })
        .unwrap_or(DEFAULT_PINNED_FALLBACK_BYTES);
    let per_worker_cap = (auto_cap / workers).max(MIN_AUTO_PINNED_BYTES);
    let target = match requested {
        Some(0) => return 0,
        Some(req) => req.min(per_worker_cap),
        None => per_worker_cap,
    };
    target
        .div_ceil(SUPER_SLAB_BYTES)
        .saturating_mul(SUPER_SLAB_BYTES)
}

pub(crate) fn default_pinned_budget_bytes(requested_cap_bytes: Option<usize>) -> usize {
    if let Ok(raw) = std::env::var(ENV_PINNED_HOST_MIB) {
        if let Ok(mib) = raw.trim().parse::<usize>() {
            return mib.saturating_mul(MIB_BYTES);
        }
    }
    let mut sys_mem = System::new();
    sys_mem.refresh_memory();
    let total_ram = usize::try_from(sys_mem.total_memory()).ok();
    budget_for_ram_and_workers(total_ram, detected_local_workers(), requested_cap_bytes)
}

#[derive(Debug)]
pub(crate) struct RawDmaEvent {
    raw: sys::CUevent,
    context: Arc<CudaContext>,
}

// Safety: `CUevent` handles belong to `context` and may be recorded/waited across streams of that context.
unsafe impl Send for RawDmaEvent {}
// Safety: CUDA driver event query/wait calls are thread-safe on an initialized event handle.
unsafe impl Sync for RawDmaEvent {}

impl RawDmaEvent {
    pub(crate) fn new(context: &Arc<CudaContext>) -> Result<Self> {
        context.bind_to_thread().map_err(candle_core::Error::wrap)?;
        let raw = result::event::create(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING)
            .map_err(candle_core::Error::wrap)?;
        Ok(Self {
            raw,
            context: context.clone(),
        })
    }

    pub(crate) fn as_raw(&self) -> sys::CUevent {
        self.raw
    }

    pub(crate) fn as_usize(&self) -> usize {
        self.raw as usize
    }

    pub(crate) fn record(&self, stream: sys::CUstream) -> Result<()> {
        // Safety: `self.raw` and `stream` belong to `self.context`, which the caller bound.
        unsafe { sys::cuEventRecord(self.raw, stream) }
            .result()
            .map_err(candle_core::Error::wrap)
    }

    pub(crate) fn wait_on(&self, stream: sys::CUstream) -> Result<()> {
        // Safety: both handles belong to `self.context`.
        unsafe { sys::cuStreamWaitEvent(stream, self.raw, 0) }
            .result()
            .map_err(candle_core::Error::wrap)
    }

    pub(crate) fn is_complete(&self) -> Result<bool> {
        // Safety: `self.raw` is a valid event handle until `Drop`.
        let status = unsafe { sys::cuEventQuery(self.raw) };
        match status {
            sys::CUresult::CUDA_SUCCESS => Ok(true),
            sys::CUresult::CUDA_ERROR_NOT_READY => Ok(false),
            err => err
                .result()
                .map(|()| true)
                .map_err(candle_core::Error::wrap),
        }
    }

    pub(crate) fn synchronize(&self) -> Result<()> {
        self.context
            .bind_to_thread()
            .map_err(candle_core::Error::wrap)?;
        // Safety: `self.raw` is a valid event handle; synchronizing an unrecorded event succeeds immediately.
        unsafe { sys::cuEventSynchronize(self.raw) }
            .result()
            .map_err(candle_core::Error::wrap)
    }
}

impl Drop for RawDmaEvent {
    fn drop(&mut self) {
        let _ = self.context.bind_to_thread();
        // Safety: `self.raw` was created in `new` and is destroyed once here.
        unsafe {
            let _ = result::event::destroy(self.raw);
        }
    }
}

#[derive(Debug)]
struct BounceSlot {
    ptr: NonNull<u8>,
    ready: RawDmaEvent,
    context: Arc<CudaContext>,
}

// Safety: `ptr` is page-locked host memory owned exclusively by `BounceSlot`.
unsafe impl Send for BounceSlot {}
// Safety: `BounceSlot` is only mutated behind `&mut RawDmaStream`.
unsafe impl Sync for BounceSlot {}

impl BounceSlot {
    fn new(context: &Arc<CudaContext>) -> Result<Self> {
        context.bind_to_thread().map_err(candle_core::Error::wrap)?;
        let mut raw: *mut c_void = std::ptr::null_mut();
        // DMA bounce copies only; omit DEVICEMAP to avoid strict-IOMMU UVA mappings.
        let flags = sys::CU_MEMHOSTALLOC_PORTABLE;
        // Safety: allocates `BOUNCE_SLOT_BYTES` of page-locked host memory owned by `Self`.
        unsafe { sys::cuMemHostAlloc(&mut raw, BOUNCE_SLOT_BYTES, flags) }
            .result()
            .map_err(candle_core::Error::wrap)?;
        let Some(ptr) = NonNull::new(raw.cast::<u8>()) else {
            candle_core::bail!("cuMemHostAlloc returned null for bounce slot");
        };
        prefault_pages(ptr.as_ptr(), BOUNCE_SLOT_BYTES);
        let ready = match RawDmaEvent::new(context) {
            Ok(ev) => ev,
            Err(err) => {
                // Safety: `ptr` was allocated by `cuMemHostAlloc` above and is not shared yet.
                unsafe {
                    let _ = sys::cuMemFreeHost(ptr.as_ptr().cast());
                }
                return Err(err);
            }
        };
        Ok(Self {
            ptr,
            ready,
            context: context.clone(),
        })
    }

    fn as_mut_slice(&mut self, len: usize) -> &mut [u8] {
        debug_assert!(len <= BOUNCE_SLOT_BYTES);
        // Safety: `self.ptr` points to `BOUNCE_SLOT_BYTES` bytes and caller synchronized `self.ready`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), len) }
    }

    fn as_slice(&self, len: usize) -> &[u8] {
        debug_assert!(len <= BOUNCE_SLOT_BYTES);
        // Safety: `self.ptr` points to `BOUNCE_SLOT_BYTES` bytes and caller synchronized `self.ready`.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), len) }
    }
}

impl Drop for BounceSlot {
    fn drop(&mut self) {
        let _ = self.context.bind_to_thread();
        let _ = self.ready.synchronize();
        // Safety: `self.ptr` was allocated via `cuMemHostAlloc` and any in-flight DMA has completed.
        unsafe {
            let _ = sys::cuMemFreeHost(self.ptr.as_ptr().cast());
        }
    }
}

#[derive(Debug)]
pub(crate) struct RawDmaStream {
    stream: sys::CUstream,
    context: Arc<CudaContext>,
    compute_ready: RawDmaEvent,
    xfer_done: RawDmaEvent,
    completion_ring: Vec<(u64, RawDmaEvent)>,
    next_seq: u64,
    completed_seq: u64,
    bounce: Option<[BounceSlot; BOUNCE_RING_SLOTS]>,
    bounce_cursor: usize,
}

// Safety: `stream` and events belong to `context` and are mutated only through `&mut RawDmaStream`.
unsafe impl Send for RawDmaStream {}
// Safety: shared access does not issue unguarded driver mutations.
unsafe impl Sync for RawDmaStream {}

fn create_low_priority_stream() -> Result<sys::CUstream> {
    let mut least: core::ffi::c_int = 0;
    let mut greatest: core::ffi::c_int = 0;
    let mut stream: sys::CUstream = std::ptr::null_mut();
    // Safety: priority query and creation run on the caller-bound CUDA context.
    let rc = unsafe {
        let pr = sys::cuCtxGetStreamPriorityRange(&mut least, &mut greatest);
        if pr == sys::CUresult::CUDA_SUCCESS {
            sys::cuStreamCreateWithPriority(
                &mut stream,
                sys::CUstream_flags::CU_STREAM_NON_BLOCKING as u32,
                least,
            )
        } else {
            pr
        }
    };
    if rc == sys::CUresult::CUDA_SUCCESS && !stream.is_null() {
        return Ok(stream);
    }
    result::stream::create(result::stream::StreamKind::NonBlocking)
        .map_err(candle_core::Error::wrap)
}

impl RawDmaStream {
    // Low-priority non-blocking stream keeps background DMA from preempting AllReduce/compute.
    pub(crate) fn new(device: &Device) -> Result<Self> {
        let context = cuda_context(device)?;
        context.bind_to_thread().map_err(candle_core::Error::wrap)?;
        let stream = create_low_priority_stream()?;
        let init = (|| -> Result<Self> {
            let compute_ready = RawDmaEvent::new(&context)?;
            let xfer_done = RawDmaEvent::new(&context)?;
            let mut completion_ring = Vec::with_capacity(COMPLETION_RING_LEN);
            for _ in 0..COMPLETION_RING_LEN {
                completion_ring.push((0u64, RawDmaEvent::new(&context)?));
            }
            Ok(Self {
                stream,
                context: context.clone(),
                compute_ready,
                xfer_done,
                completion_ring,
                next_seq: 0,
                completed_seq: 0,
                bounce: None,
                bounce_cursor: 0,
            })
        })();
        if init.is_err() {
            // Safety: `stream` was just created above and is not shared on error.
            unsafe {
                let _ = result::stream::destroy(stream);
            }
        }
        init
    }

    pub(crate) fn bind(&self) -> Result<()> {
        self.context
            .bind_to_thread()
            .map_err(candle_core::Error::wrap)
    }

    pub(crate) fn raw_stream(&self) -> sys::CUstream {
        self.stream
    }

    pub(crate) fn context(&self) -> &Arc<CudaContext> {
        &self.context
    }

    pub(crate) fn wait_compute(&self, device: &Device) -> Result<()> {
        self.bind()?;
        let compute_stream = compute_cu_stream(device)?;
        self.compute_ready.record(compute_stream)?;
        self.compute_ready.wait_on(self.stream)
    }

    pub(crate) fn make_compute_wait(&self, device: &Device) -> Result<()> {
        self.bind()?;
        let compute_stream = compute_cu_stream(device)?;
        self.xfer_done.record(self.stream)?;
        self.xfer_done.wait_on(compute_stream)
    }

    pub(crate) fn record_xfer_done(&self) -> Result<()> {
        self.bind()?;
        self.xfer_done.record(self.stream)?;
        record_pending_cache_dma_event(&self.context, self.xfer_done.as_raw());
        Ok(())
    }

    pub(crate) fn synchronize(&mut self) -> Result<()> {
        self.bind()?;
        // Safety: `self.stream` is a valid non-blocking CUDA stream owned by `Self`.
        unsafe { sys::cuStreamSynchronize(self.stream) }
            .result()
            .map_err(candle_core::Error::wrap)?;
        self.completed_seq = self.next_seq;
        Ok(())
    }

    pub(crate) fn record_completion_ticket(&mut self) -> Result<u64> {
        self.bind()?;
        let next = self.next_seq + 1;
        let idx = (next as usize) % COMPLETION_RING_LEN;
        let prev_seq = self.completion_ring[idx].0;
        if prev_seq > self.completed_seq {
            if !self.completion_ring[idx].1.is_complete()? {
                self.completion_ring[idx].1.synchronize()?;
            }
            self.completed_seq = self.completed_seq.max(prev_seq);
        }
        self.completion_ring[idx].1.record(self.stream)?;
        self.completion_ring[idx].0 = next;
        self.next_seq = next;
        Ok(next)
    }

    pub(crate) fn is_ticket_complete(&mut self, seq: u64) -> Result<bool> {
        if seq <= self.completed_seq {
            return Ok(true);
        }
        self.bind()?;
        let idx = (seq as usize) % COMPLETION_RING_LEN;
        let (slot_seq, ref ev) = self.completion_ring[idx];
        if slot_seq > seq {
            return Ok(true);
        }
        if slot_seq == seq && ev.is_complete()? {
            self.completed_seq = self.completed_seq.max(seq);
            return Ok(true);
        }
        Ok(false)
    }

    pub(crate) fn wait_ticket_host(&mut self, seq: u64) -> Result<()> {
        if seq <= self.completed_seq {
            return Ok(());
        }
        self.bind()?;
        let idx = (seq as usize) % COMPLETION_RING_LEN;
        let (slot_seq, ref ev) = self.completion_ring[idx];
        if slot_seq == seq {
            if !ev.is_complete()? {
                ev.synchronize()?;
            }
            self.completed_seq = self.completed_seq.max(seq);
        }
        Ok(())
    }

    pub(crate) unsafe fn dtoh_pinned_async(
        &self,
        dst_host: *mut u8,
        src_dev: u64,
        bytes: usize,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        sys::cuMemcpyDtoHAsync_v2(dst_host.cast(), src_dev, bytes, self.stream)
            .result()
            .map_err(candle_core::Error::wrap)
    }

    pub(crate) unsafe fn htod_pinned_async(
        &self,
        dst_dev: u64,
        src_host: *const u8,
        bytes: usize,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        sys::cuMemcpyHtoDAsync_v2(dst_dev, src_host.cast(), bytes, self.stream)
            .result()
            .map_err(candle_core::Error::wrap)
    }

    pub(crate) unsafe fn dtod_async(
        dst_dev: u64,
        src_dev: u64,
        bytes: usize,
        stream: sys::CUstream,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        sys::cuMemcpyDtoDAsync_v2(dst_dev, src_dev, bytes, stream)
            .result()
            .map_err(candle_core::Error::wrap)
    }

    fn ensure_bounce(&mut self) -> Result<&mut [BounceSlot; BOUNCE_RING_SLOTS]> {
        if self.bounce.is_none() {
            let s0 = BounceSlot::new(&self.context)?;
            let s1 = BounceSlot::new(&self.context)?;
            self.bounce = Some([s0, s1]);
        }
        Ok(self.bounce.as_mut().expect("bounce slots initialized"))
    }

    pub(crate) fn dtoh_pageable(&mut self, dst: &mut [u8], src_dev: u64) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        self.bind()?;
        let stream = self.stream;
        if self.bounce.is_none() && self.ensure_bounce().is_err() {
            unsafe {
                sys::cuStreamSynchronize(stream)
                    .result()
                    .map_err(candle_core::Error::wrap)?;
                sys::cuMemcpyDtoH_v2(dst.as_mut_ptr().cast(), src_dev, dst.len())
                    .result()
                    .map_err(candle_core::Error::wrap)?;
            }
            return Ok(());
        }
        let total = dst.len();
        let mut pending: Option<(usize, usize, usize)> = None;
        let mut offset = 0usize;
        while offset < total {
            let chunk = (total - offset).min(BOUNCE_SLOT_BYTES);
            let slot_idx = self.bounce_cursor % BOUNCE_RING_SLOTS;
            self.bounce_cursor = self.bounce_cursor.wrapping_add(1);
            let slots = self.bounce.as_mut().expect("bounce initialized");
            slots[slot_idx].ready.synchronize()?;
            if let Some((prev_slot, prev_off, prev_len)) = pending.take() {
                slots[prev_slot].ready.synchronize()?;
                dst[prev_off..prev_off + prev_len]
                    .copy_from_slice(slots[prev_slot].as_slice(prev_len));
            }
            let bounce_ptr = slots[slot_idx].ptr.as_ptr();
            // Safety: `bounce_ptr` is page-locked for `BOUNCE_SLOT_BYTES` and `src_dev + offset` is valid for `chunk`.
            unsafe {
                sys::cuMemcpyDtoHAsync_v2(bounce_ptr.cast(), src_dev + offset as u64, chunk, stream)
            }
            .result()
            .map_err(candle_core::Error::wrap)?;
            slots[slot_idx].ready.record(stream)?;
            pending = Some((slot_idx, offset, chunk));
            offset += chunk;
        }
        if let Some((prev_slot, prev_off, prev_len)) = pending {
            let slots = self.bounce.as_mut().expect("bounce initialized");
            slots[prev_slot].ready.synchronize()?;
            dst[prev_off..prev_off + prev_len].copy_from_slice(slots[prev_slot].as_slice(prev_len));
        }
        Ok(())
    }

    pub(crate) fn htod_pageable(&mut self, dst_dev: u64, src: &[u8]) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        self.bind()?;
        let stream = self.stream;
        if self.bounce.is_none() && self.ensure_bounce().is_err() {
            unsafe {
                sys::cuStreamSynchronize(stream)
                    .result()
                    .map_err(candle_core::Error::wrap)?;
                sys::cuMemcpyHtoD_v2(dst_dev, src.as_ptr().cast(), src.len())
                    .result()
                    .map_err(candle_core::Error::wrap)?;
            }
            return Ok(());
        }
        let mut offset = 0usize;
        while offset < src.len() {
            let chunk = (src.len() - offset).min(BOUNCE_SLOT_BYTES);
            let slot_idx = self.bounce_cursor % BOUNCE_RING_SLOTS;
            self.bounce_cursor = self.bounce_cursor.wrapping_add(1);
            let slots = self.bounce.as_mut().expect("bounce initialized");
            slots[slot_idx].ready.synchronize()?;
            slots[slot_idx]
                .as_mut_slice(chunk)
                .copy_from_slice(&src[offset..offset + chunk]);
            let bounce_ptr = slots[slot_idx].ptr.as_ptr();
            // Safety: `bounce_ptr` holds `chunk` bytes until `ready` completes on `stream`.
            unsafe {
                sys::cuMemcpyHtoDAsync_v2(dst_dev + offset as u64, bounce_ptr.cast(), chunk, stream)
            }
            .result()
            .map_err(candle_core::Error::wrap)?;
            slots[slot_idx].ready.record(stream)?;
            offset += chunk;
        }
        Ok(())
    }
}

impl Drop for RawDmaStream {
    fn drop(&mut self) {
        let _ = self.context.bind_to_thread();
        // Safety: drain stream before freeing bounce buffers or destroying events.
        unsafe {
            let _ = sys::cuStreamSynchronize(self.stream);
        }
        self.bounce = None;
        self.completion_ring.clear();
        // Safety: `self.stream` was created in `new` and is destroyed once here.
        unsafe {
            let _ = result::stream::destroy(self.stream);
        }
    }
}

fn prefault_pages(base: *mut u8, bytes: usize) {
    let mut off = 0usize;
    while off < bytes {
        // Safety: `base` owns `[0..bytes)` and volatile byte writes fault each OS page on the calling NUMA node.
        unsafe {
            std::ptr::write_volatile(base.add(off), 0u8);
        }
        off += PAGE_STRIDE_BYTES;
    }
    if bytes > 0 {
        // Safety: touch the final byte in case `bytes` is not page-multiple.
        unsafe {
            std::ptr::write_volatile(base.add(bytes - 1), 0u8);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SlabBacking {
    #[cfg(unix)]
    Posix { registered: bool },
    #[cfg(not(unix))]
    CudaHostAlloc,
    #[cfg(not(unix))]
    RustLayout,
}

#[derive(Debug)]
struct SuperSlab {
    ptr: NonNull<u8>,
    pinned: bool,
    backing: SlabBacking,
    context: Arc<CudaContext>,
}

// Safety: `SuperSlab` owns a `SUPER_SLAB_BYTES` host region whose frames are handed out disjointly.
unsafe impl Send for SuperSlab {}
// Safety: disjoint frame ownership is enforced by `PinnedSlabArena` and `&mut OwnedArenaBuffer`.
unsafe impl Sync for SuperSlab {}

impl SuperSlab {
    #[cfg(unix)]
    fn allocate(context: &Arc<CudaContext>, want_pinned: bool) -> Result<Self> {
        let mut raw: *mut c_void = std::ptr::null_mut();
        // Safety: `FRAME_BYTES` is a power-of-two multiple of `sizeof(void*)`.
        let rc = unsafe { libc::posix_memalign(&mut raw, FRAME_BYTES, SUPER_SLAB_BYTES) };
        if rc != 0 || raw.is_null() {
            candle_core::bail!("posix_memalign failed for 64 MiB arena slab with errno {rc}");
        }
        #[cfg(target_os = "linux")]
        // Safety: `raw` is `SUPER_SLAB_BYTES` page-aligned anonymous memory; disabling THP avoids khugepaged lock stalls.
        unsafe {
            let _ = libc::madvise(raw, SUPER_SLAB_BYTES, libc::MADV_NOHUGEPAGE);
        }
        let ptr = NonNull::new(raw.cast::<u8>()).expect("checked non-null above");
        prefault_pages(ptr.as_ptr(), SUPER_SLAB_BYTES);

        let mut registered = false;
        if want_pinned && context.bind_to_thread().is_ok() {
            // DMA copies only; omit DEVICEMAP so strict IOMMU never builds GPU UVA mappings for host slabs.
            let mut status = unsafe {
                sys::cuMemHostRegister_v2(raw, SUPER_SLAB_BYTES, sys::CU_MEMHOSTREGISTER_PORTABLE)
            };
            if status != sys::CUresult::CUDA_SUCCESS {
                status = unsafe { sys::cuMemHostRegister_v2(raw, SUPER_SLAB_BYTES, 0) };
            }
            if status == sys::CUresult::CUDA_SUCCESS {
                registered = true;
            } else if !PINNED_FALLBACK_WARNED.swap(true, Ordering::Relaxed) {
                tracing::warn!(
                    "cuMemHostRegister_v2 hit OS/driver limit ({status:?}); seamlessly falling back to pre-faulted pageable slabs + bounce DMA"
                );
            }
        }
        Ok(Self {
            ptr,
            pinned: registered,
            backing: SlabBacking::Posix { registered },
            context: context.clone(),
        })
    }

    #[cfg(not(unix))]
    fn allocate(context: &Arc<CudaContext>, want_pinned: bool) -> Result<Self> {
        if want_pinned && context.bind_to_thread().is_ok() {
            let mut raw: *mut c_void = std::ptr::null_mut();
            let flags = sys::CU_MEMHOSTALLOC_PORTABLE | sys::CU_MEMHOSTALLOC_DEVICEMAP;
            // Safety: allocates `SUPER_SLAB_BYTES` of pinned host RAM when driver/OS quota permits.
            let status = unsafe { sys::cuMemHostAlloc(&mut raw, SUPER_SLAB_BYTES, flags) };
            if status == sys::CUresult::CUDA_SUCCESS && !raw.is_null() {
                let ptr = NonNull::new(raw.cast::<u8>()).expect("checked non-null");
                prefault_pages(ptr.as_ptr(), SUPER_SLAB_BYTES);
                return Ok(Self {
                    ptr,
                    pinned: true,
                    backing: SlabBacking::CudaHostAlloc,
                    context: context.clone(),
                });
            }
            if !PINNED_FALLBACK_WARNED.swap(true, Ordering::Relaxed) {
                tracing::warn!(
                    "cuMemHostAlloc hit OS/driver limit ({status:?}); seamlessly falling back to pre-faulted pageable slabs + bounce DMA"
                );
            }
        }
        let layout = std::alloc::Layout::from_size_align(SUPER_SLAB_BYTES, FRAME_BYTES)
            .map_err(candle_core::Error::wrap)?;
        // Safety: `SUPER_SLAB_BYTES > 0` and layout alignment is valid.
        let raw = unsafe { std::alloc::alloc(layout) };
        let Some(ptr) = NonNull::new(raw) else {
            candle_core::bail!("host allocation failed for 64 MiB pageable fallback slab");
        };
        prefault_pages(ptr.as_ptr(), SUPER_SLAB_BYTES);
        Ok(Self {
            ptr,
            pinned: false,
            backing: SlabBacking::RustLayout,
            context: context.clone(),
        })
    }
}

impl Drop for SuperSlab {
    fn drop(&mut self) {
        match self.backing {
            #[cfg(unix)]
            SlabBacking::Posix { registered } => {
                if registered {
                    let _ = self.context.bind_to_thread();
                    // Safety: `self.ptr` was registered with `cuMemHostRegister_v2` and outlived all DMA streams using it.
                    unsafe {
                        let _ = sys::cuMemHostUnregister(self.ptr.as_ptr().cast());
                    }
                }
                // Safety: `self.ptr` was allocated with `posix_memalign`.
                unsafe {
                    libc::free(self.ptr.as_ptr().cast());
                }
            }
            #[cfg(not(unix))]
            SlabBacking::CudaHostAlloc => {
                let _ = self.context.bind_to_thread();
                // Safety: `self.ptr` was allocated with `cuMemHostAlloc`.
                unsafe {
                    let _ = sys::cuMemFreeHost(self.ptr.as_ptr().cast());
                }
            }
            #[cfg(not(unix))]
            SlabBacking::RustLayout => {
                if let Ok(layout) =
                    std::alloc::Layout::from_size_align(SUPER_SLAB_BYTES, FRAME_BYTES)
                {
                    // Safety: `self.ptr` was allocated with `std::alloc::alloc(layout)`.
                    unsafe {
                        std::alloc::dealloc(self.ptr.as_ptr(), layout);
                    }
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct FrameId(pub(crate) u32);

impl FrameId {
    #[inline]
    fn slab_index(self) -> usize {
        (self.0 as usize) / FRAMES_PER_SLAB
    }

    #[inline]
    fn frame_in_slab(self) -> usize {
        (self.0 as usize) % FRAMES_PER_SLAB
    }

    #[inline]
    fn is_adjacent_in_slab(self, next: Self) -> bool {
        self.slab_index() == next.slab_index() && next.0 == self.0 + 1
    }
}

#[derive(Debug, Clone, Copy)]
struct FrameSpan {
    ptr: *mut u8,
    pinned: bool,
    bytes: usize,
}

#[derive(Debug)]
pub(crate) struct PinnedSlabArena {
    context: Arc<CudaContext>,
    slabs: Vec<SuperSlab>,
    free_pinned: Vec<FrameId>,
    free_pageable: Vec<FrameId>,
    frame_dtoh_seq: Vec<u64>,
    max_pinned_bytes: usize,
    pinned_slab_bytes: usize,
    pinned_exhausted: bool,
}

impl PinnedSlabArena {
    pub(crate) fn new(device: &Device, requested_max_pinned_bytes: Option<usize>) -> Result<Self> {
        let context = cuda_context(device)?;
        let max_pinned_bytes = default_pinned_budget_bytes(requested_max_pinned_bytes);
        Ok(Self {
            context,
            slabs: Vec::new(),
            free_pinned: Vec::new(),
            free_pageable: Vec::new(),
            frame_dtoh_seq: Vec::new(),
            max_pinned_bytes,
            pinned_slab_bytes: 0,
            pinned_exhausted: false,
        })
    }

    pub(crate) fn prewarm_pinned(&mut self, target_bytes: usize) {
        let cap = target_bytes.min(self.max_pinned_bytes);
        while !self.pinned_exhausted
            && self.pinned_slab_bytes.saturating_add(SUPER_SLAB_BYTES) <= cap
        {
            if self.grow_one_slab(true).is_err() {
                break;
            }
        }
    }

    pub(crate) fn max_pinned_bytes(&self) -> usize {
        self.max_pinned_bytes
    }

    pub(crate) fn pinned_slab_bytes(&self) -> usize {
        self.pinned_slab_bytes
    }

    pub(crate) fn free_pinned_bytes(&self) -> usize {
        self.free_pinned.len() * FRAME_BYTES
            + self.max_pinned_bytes.saturating_sub(self.pinned_slab_bytes)
    }

    pub(crate) fn can_allocate_pinned(&self, bytes: usize) -> bool {
        if self.pinned_exhausted {
            return bytes <= self.free_pinned.len() * FRAME_BYTES;
        }
        let needed_frames = bytes.div_ceil(FRAME_BYTES);
        if needed_frames <= self.free_pinned.len() {
            return true;
        }
        let extra_frames = needed_frames - self.free_pinned.len();
        let extra_slabs = extra_frames.div_ceil(FRAMES_PER_SLAB);
        extra_slabs
            .checked_mul(SUPER_SLAB_BYTES)
            .and_then(|needed| self.pinned_slab_bytes.checked_add(needed))
            .is_some_and(|total| total <= self.max_pinned_bytes)
    }

    fn grow_one_slab(&mut self, prefer_pinned: bool) -> Result<()> {
        let can_pin = prefer_pinned
            && !self.pinned_exhausted
            && self
                .pinned_slab_bytes
                .checked_add(SUPER_SLAB_BYTES)
                .is_some_and(|total| total <= self.max_pinned_bytes);
        let slab = SuperSlab::allocate(&self.context, can_pin)?;
        let slab_idx = self.slabs.len();
        let base_id = slab_idx
            .checked_mul(FRAMES_PER_SLAB)
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| candle_core::Error::msg("pinned arena frame index overflow"))?;
        if can_pin && !slab.pinned {
            self.pinned_exhausted = true;
        }
        if slab.pinned {
            self.pinned_slab_bytes += SUPER_SLAB_BYTES;
            for f in (0..FRAMES_PER_SLAB as u32).rev() {
                self.free_pinned.push(FrameId(base_id + f));
            }
        } else {
            for f in (0..FRAMES_PER_SLAB as u32).rev() {
                self.free_pageable.push(FrameId(base_id + f));
            }
        }
        self.frame_dtoh_seq
            .resize((slab_idx + 1) * FRAMES_PER_SLAB, 0);
        self.slabs.push(slab);
        Ok(())
    }

    fn alloc_one_frame(&mut self, prefer_pinned: bool) -> Result<FrameId> {
        if prefer_pinned {
            if let Some(id) = self.free_pinned.pop() {
                return Ok(id);
            }
            let can_grow_pinned = !self.pinned_exhausted
                && self
                    .pinned_slab_bytes
                    .checked_add(SUPER_SLAB_BYTES)
                    .is_some_and(|total| total <= self.max_pinned_bytes);
            if can_grow_pinned {
                self.grow_one_slab(true)?;
                return Ok(self
                    .free_pinned
                    .pop()
                    .or_else(|| self.free_pageable.pop())
                    .expect("slab just grown"));
            }
        }
        if let Some(id) = self.free_pageable.pop() {
            return Ok(id);
        }
        self.grow_one_slab(false)?;
        Ok(self
            .free_pageable
            .pop()
            .or_else(|| self.free_pinned.pop())
            .expect("slab just grown"))
    }

    fn alloc_frames(
        &mut self,
        bytes: usize,
        prefer_pinned: bool,
    ) -> Result<(Vec<FrameId>, bool, u64)> {
        if bytes == 0 {
            return Ok((Vec::new(), true, 0));
        }
        let needed = bytes.div_ceil(FRAME_BYTES);
        let mut frames = Vec::with_capacity(needed);
        let mut all_pinned = true;
        let mut max_inherited_seq = 0u64;

        for _ in 0..needed {
            let fid = match self.alloc_one_frame(prefer_pinned) {
                Ok(id) => id,
                Err(err) => {
                    self.release_frames(&frames, max_inherited_seq);
                    return Err(err);
                }
            };
            if !self.is_frame_pinned(fid) {
                all_pinned = false;
            }
            max_inherited_seq = max_inherited_seq.max(self.frame_dtoh_seq[fid.0 as usize]);
            frames.push(fid);
        }
        Ok((frames, all_pinned, max_inherited_seq))
    }

    fn release_frames(&mut self, frames: &[FrameId], pending_dtoh_seq: u64) {
        for &fid in frames.iter().rev() {
            let idx = fid.0 as usize;
            if idx < self.frame_dtoh_seq.len() {
                self.frame_dtoh_seq[idx] = self.frame_dtoh_seq[idx].max(pending_dtoh_seq);
            }
            if self.is_frame_pinned(fid) {
                self.free_pinned.push(fid);
            } else {
                self.free_pageable.push(fid);
            }
        }
    }

    #[inline]
    fn is_frame_pinned(&self, fid: FrameId) -> bool {
        self.slabs[fid.slab_index()].pinned
    }

    #[inline]
    fn frame_ptr(&self, fid: FrameId) -> *mut u8 {
        let slab = &self.slabs[fid.slab_index()];
        // Safety: `frame_in_slab() < FRAMES_PER_SLAB` so offset is within `SUPER_SLAB_BYTES`.
        unsafe { slab.ptr.as_ptr().add(fid.frame_in_slab() * FRAME_BYTES) }
    }

    fn resolve_spans(
        &self,
        frames: &[FrameId],
        offset: usize,
        len: usize,
    ) -> Result<Vec<FrameSpan>> {
        if len == 0 {
            return Ok(Vec::new());
        }
        let cap = frames
            .len()
            .checked_mul(FRAME_BYTES)
            .ok_or_else(|| candle_core::Error::msg("arena capacity overflow"))?;
        if offset.checked_add(len).is_none_or(|end| end > cap) {
            candle_core::bail!(
                "arena range {offset}..{} exceeds allocation capacity {cap}",
                offset.saturating_add(len)
            );
        }
        let mut spans = Vec::new();
        let mut cur_off = offset;
        let mut rem = len;
        while rem > 0 {
            let f_idx = cur_off / FRAME_BYTES;
            let in_off = cur_off % FRAME_BYTES;
            let fid = frames[f_idx];
            let pinned = self.is_frame_pinned(fid);
            let mut avail = FRAME_BYTES - in_off;
            let mut next_idx = f_idx + 1;
            while rem > avail
                && next_idx < frames.len()
                && frames[next_idx - 1].is_adjacent_in_slab(frames[next_idx])
            {
                avail += FRAME_BYTES;
                next_idx += 1;
            }
            let chunk = rem.min(avail);
            // Safety: `in_off < FRAME_BYTES` and `chunk` stays within coalesced contiguous slab frames.
            let ptr = unsafe { self.frame_ptr(fid).add(in_off) };
            spans.push(FrameSpan {
                ptr,
                pinned,
                bytes: chunk,
            });
            cur_off += chunk;
            rem -= chunk;
        }
        Ok(spans)
    }
}

#[derive(Debug)]
pub(crate) struct OwnedArenaBuffer {
    arena: Arc<Mutex<PinnedSlabArena>>,
    frames: Vec<FrameId>,
    len_bytes: usize,
    all_pinned: bool,
    inherited_dtoh_seq: u64,
    pending_dtoh_seq: AtomicU64,
}

// Safety: `OwnedArenaBuffer` has exclusive ownership of `frames` until `Drop` returns them to `arena`.
unsafe impl Send for OwnedArenaBuffer {}
// Safety: mutations require `&mut OwnedArenaBuffer` or synchronized DMA ordering.
unsafe impl Sync for OwnedArenaBuffer {}

impl OwnedArenaBuffer {
    pub(crate) fn allocate(
        arena: &Arc<Mutex<PinnedSlabArena>>,
        len_bytes: usize,
        prefer_pinned: bool,
    ) -> Result<Self> {
        let (frames, all_pinned, inherited_dtoh_seq) = arena
            .lock()
            .expect("pinned slab arena lock")
            .alloc_frames(len_bytes, prefer_pinned)?;
        Ok(Self {
            arena: arena.clone(),
            frames,
            len_bytes,
            all_pinned,
            inherited_dtoh_seq,
            pending_dtoh_seq: AtomicU64::new(0),
        })
    }

    pub(crate) fn len_bytes(&self) -> usize {
        self.len_bytes
    }

    pub(crate) fn capacity_bytes(&self) -> usize {
        self.frames.len() * FRAME_BYTES
    }

    pub(crate) fn is_all_pinned(&self) -> bool {
        self.all_pinned
    }

    pub(crate) fn pending_dtoh_seq(&self) -> u64 {
        self.pending_dtoh_seq.load(Ordering::Acquire)
    }

    pub(crate) fn set_pending_dtoh_seq(&self, seq: u64) {
        self.pending_dtoh_seq.fetch_max(seq, Ordering::AcqRel);
    }

    pub(crate) fn wait_host_ready(&mut self, dma: &mut RawDmaStream) -> Result<()> {
        let wait_seq = self.pending_dtoh_seq().max(self.inherited_dtoh_seq);
        if wait_seq > 0 {
            dma.wait_ticket_host(wait_seq)?;
            self.pending_dtoh_seq.store(0, Ordering::Release);
            self.inherited_dtoh_seq = 0;
        }
        Ok(())
    }

    fn check_logical_range(&self, op: &str, offset: usize, len: usize) -> Result<()> {
        if offset
            .checked_add(len)
            .is_none_or(|end| end > self.len_bytes)
        {
            candle_core::bail!(
                "{op} {offset}..{} exceeds logical len {}",
                offset.saturating_add(len),
                self.len_bytes
            );
        }
        Ok(())
    }

    fn finish_pinned_dma(
        &self,
        enqueued_pinned: bool,
        copy_res: Result<()>,
        dma: &mut RawDmaStream,
    ) -> Result<()> {
        if enqueued_pinned {
            match dma.record_completion_ticket() {
                Ok(seq) => self.set_pending_dtoh_seq(seq),
                Err(ticket_err) => {
                    let _ = dma.synchronize();
                    if copy_res.is_ok() {
                        return Err(ticket_err);
                    }
                }
            }
        }
        copy_res
    }

    pub(crate) fn dtoh_ranges_async(
        &mut self,
        sources: &[(u64, usize, usize)],
        dma: &mut RawDmaStream,
    ) -> Result<()> {
        if sources.is_empty() {
            return Ok(());
        }
        if !self.all_pinned && self.inherited_dtoh_seq > 0 {
            dma.wait_ticket_host(self.inherited_dtoh_seq)?;
            self.inherited_dtoh_seq = 0;
        }
        dma.bind()?;
        let mut enqueued_pinned = false;
        let copy_res = (|| -> Result<()> {
            for &(src_dev, offset, len) in sources {
                if len == 0 {
                    continue;
                }
                self.check_logical_range("dtoh_ranges_async", offset, len)?;
                let spans = self
                    .arena
                    .lock()
                    .expect("pinned slab arena lock")
                    .resolve_spans(&self.frames, offset, len)?;
                let mut cur_dev = src_dev;
                for span in spans {
                    if span.pinned {
                        // Safety: `span.ptr` is pinned for `span.bytes` and owned exclusively by `self`.
                        unsafe { dma.dtoh_pinned_async(span.ptr, cur_dev, span.bytes)? };
                        enqueued_pinned = true;
                    } else {
                        // Safety: `span.ptr` is pageable memory owned exclusively by `self` and any inherited DMA completed above.
                        let dst = unsafe { std::slice::from_raw_parts_mut(span.ptr, span.bytes) };
                        dma.dtoh_pageable(dst, cur_dev)?;
                    }
                    cur_dev += span.bytes as u64;
                }
            }
            Ok(())
        })();
        self.finish_pinned_dma(enqueued_pinned, copy_res, dma)
    }

    pub(crate) fn dtoh_range_async(
        &mut self,
        offset: usize,
        len: usize,
        src_dev: u64,
        dma: &mut RawDmaStream,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        self.check_logical_range("dtoh_range_async", offset, len)?;
        if !self.all_pinned && self.inherited_dtoh_seq > 0 {
            dma.wait_ticket_host(self.inherited_dtoh_seq)?;
            self.inherited_dtoh_seq = 0;
        }
        let spans = self
            .arena
            .lock()
            .expect("pinned slab arena lock")
            .resolve_spans(&self.frames, offset, len)?;
        dma.bind()?;
        let mut cur_dev = src_dev;
        let mut enqueued_pinned = false;
        let copy_res = (|| -> Result<()> {
            for span in spans {
                if span.pinned {
                    // Safety: `span.ptr` is pinned for `span.bytes` and owned exclusively by `self`.
                    unsafe { dma.dtoh_pinned_async(span.ptr, cur_dev, span.bytes)? };
                    enqueued_pinned = true;
                } else {
                    // Safety: `span.ptr` is pageable memory owned exclusively by `self` and any inherited DMA completed above.
                    let dst = unsafe { std::slice::from_raw_parts_mut(span.ptr, span.bytes) };
                    dma.dtoh_pageable(dst, cur_dev)?;
                }
                cur_dev += span.bytes as u64;
            }
            Ok(())
        })();
        self.finish_pinned_dma(enqueued_pinned, copy_res, dma)
    }

    pub(crate) fn htod_range_async(
        &self,
        offset: usize,
        len: usize,
        dst_dev: u64,
        dma: &mut RawDmaStream,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        self.check_logical_range("htod_range_async", offset, len)?;
        let wait_seq = self.pending_dtoh_seq().max(self.inherited_dtoh_seq);
        if !self.all_pinned && wait_seq > 0 {
            dma.wait_ticket_host(wait_seq)?;
        }
        let spans = self
            .arena
            .lock()
            .expect("pinned slab arena lock")
            .resolve_spans(&self.frames, offset, len)?;
        dma.bind()?;
        let mut cur_dev = dst_dev;
        let mut enqueued_pinned = false;
        let copy_res = (|| -> Result<()> {
            for span in spans {
                if span.pinned {
                    // Safety: `span.ptr` is pinned for `span.bytes`; any prior DtoH on `dma` into `self` is FIFO stream-ordered.
                    unsafe { dma.htod_pinned_async(cur_dev, span.ptr.cast_const(), span.bytes)? };
                    enqueued_pinned = true;
                } else {
                    // Safety: `span.ptr` is initialized host memory of `span.bytes` and not concurrently mutated.
                    let src =
                        unsafe { std::slice::from_raw_parts(span.ptr.cast_const(), span.bytes) };
                    dma.htod_pageable(cur_dev, src)?;
                }
                cur_dev += span.bytes as u64;
            }
            Ok(())
        })();
        self.finish_pinned_dma(enqueued_pinned, copy_res, dma)
    }

    pub(crate) fn write_host_bytes(
        &mut self,
        offset: usize,
        src: &[u8],
        mut dma: Option<&mut RawDmaStream>,
    ) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        self.check_logical_range("write_host_bytes", offset, src.len())?;
        if let Some(ref mut d) = dma {
            self.wait_host_ready(d)?;
        }
        let spans = self
            .arena
            .lock()
            .expect("pinned slab arena lock")
            .resolve_spans(&self.frames, offset, src.len())?;
        let mut pos = 0usize;
        for span in spans {
            // Safety: `span.ptr` is exclusively owned by `self` and valid for `span.bytes`.
            let dst = unsafe { std::slice::from_raw_parts_mut(span.ptr, span.bytes) };
            dst.copy_from_slice(&src[pos..pos + span.bytes]);
            pos += span.bytes;
        }
        Ok(())
    }

    pub(crate) fn read_host_bytes(
        &self,
        offset: usize,
        len: usize,
        mut dma: Option<&mut RawDmaStream>,
    ) -> Result<Vec<u8>> {
        if len == 0 {
            return Ok(Vec::new());
        }
        self.check_logical_range("read_host_bytes", offset, len)?;
        if let Some(ref mut d) = dma {
            let wait_seq = self.pending_dtoh_seq().max(self.inherited_dtoh_seq);
            if wait_seq > 0 {
                d.wait_ticket_host(wait_seq)?;
            }
        }
        let spans = self
            .arena
            .lock()
            .expect("pinned slab arena lock")
            .resolve_spans(&self.frames, offset, len)?;
        let mut out = vec![0u8; len];
        let mut pos = 0usize;
        for span in spans {
            // Safety: `span.ptr` is valid for `span.bytes` and any pending DtoH was synchronized above.
            let src = unsafe { std::slice::from_raw_parts(span.ptr.cast_const(), span.bytes) };
            out[pos..pos + span.bytes].copy_from_slice(src);
            pos += span.bytes;
        }
        Ok(out)
    }
}

impl Drop for OwnedArenaBuffer {
    fn drop(&mut self) {
        if !self.frames.is_empty() {
            let seq = self.pending_dtoh_seq().max(self.inherited_dtoh_seq);
            if let Ok(mut arena) = self.arena.lock() {
                arena.release_frames(&self.frames, seq);
            }
        }
    }
}

pub(crate) struct SharedDeviceDma {
    pub(crate) stream: Mutex<RawDmaStream>,
    pub(crate) arena: Arc<Mutex<PinnedSlabArena>>,
}

impl SharedDeviceDma {
    fn new(device: &Device) -> Result<Self> {
        Ok(Self {
            stream: Mutex::new(RawDmaStream::new(device)?),
            arena: Arc::new(Mutex::new(PinnedSlabArena::new(device, None)?)),
        })
    }
}

struct PendingCacheDmaEvent {
    raw: usize,
}

static PENDING_CACHE_DMA: OnceLock<Mutex<HashMap<usize, PendingCacheDmaEvent>>> = OnceLock::new();

fn record_pending_cache_dma_event(context: &Arc<CudaContext>, ev: sys::CUevent) {
    let map = PENDING_CACHE_DMA.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(mut guard) = map.lock() {
        guard.insert(context.ordinal(), PendingCacheDmaEvent { raw: ev as usize });
    }
}

pub(crate) fn clear_pending_cache_dma(context: &Arc<CudaContext>) {
    if let Some(map) = PENDING_CACHE_DMA.get() {
        if let Ok(mut guard) = map.lock() {
            guard.remove(&context.ordinal());
        }
    }
}

pub(crate) fn order_compute_after_pending_cache_dma(device: &Device) -> Result<()> {
    let Ok(cuda) = device.as_cuda_device() else {
        return Ok(());
    };
    let ordinal = cuda.cuda_stream().context().ordinal();
    let Some(map) = PENDING_CACHE_DMA.get() else {
        return Ok(());
    };
    let ev_raw = map
        .lock()
        .ok()
        .and_then(|mut guard| guard.remove(&ordinal))
        .map(|entry| entry.raw);
    if let Some(raw) = ev_raw {
        cuda.cuda_stream()
            .context()
            .bind_to_thread()
            .map_err(candle_core::Error::wrap)?;
        let stream = cuda.cuda_stream().cu_stream();
        // Safety: `raw` is a live `xfer_done` CUevent owned by CudaDmaState on this ordinal.
        unsafe { sys::cuStreamWaitEvent(stream, raw as sys::CUevent, 0) }
            .result()
            .map_err(candle_core::Error::wrap)?;
    }
    Ok(())
}

static SHARED_DEVICE_DMA: OnceLock<Mutex<HashMap<usize, Arc<SharedDeviceDma>>>> = OnceLock::new();

pub(crate) fn shared_device_dma(device: &Device) -> Result<Arc<SharedDeviceDma>> {
    let ordinal = device.as_cuda_device()?.cuda_stream().context().ordinal();
    let map_lock = SHARED_DEVICE_DMA.get_or_init(|| Mutex::new(HashMap::new()));
    let mut map = map_lock.lock().expect("shared device dma map lock");
    if let Some(existing) = map.get(&ordinal) {
        return Ok(existing.clone());
    }
    let created = Arc::new(SharedDeviceDma::new(device)?);
    map.insert(ordinal, created.clone());
    Ok(created)
}

#[derive(Debug)]
pub(crate) struct PinnedRecurrentLayerMeta {
    pub(crate) rec_layer_idx: usize,
    pub(crate) state_layout_tag: u8,
    pub(crate) conv_row_dims: Vec<usize>,
    pub(crate) conv_dtype: DType,
    pub(crate) conv_offset: usize,
    pub(crate) conv_bytes: usize,
    pub(crate) recurrent_row_dims: Vec<usize>,
    pub(crate) recurrent_dtype: DType,
    pub(crate) recurrent_offset: usize,
    pub(crate) recurrent_bytes: usize,
}

#[derive(Debug)]
pub(crate) struct PinnedRecurrentDeviceBatch {
    pub(crate) device: Device,
    pub(crate) layers: Vec<PinnedRecurrentLayerMeta>,
    pub(crate) buf: OwnedArenaBuffer,
}

#[derive(Debug)]
pub(crate) struct PinnedRecurrentSwap {
    pub(crate) num_recurrent_layers: usize,
    pub(crate) bytes: usize,
    pub(crate) devices: Vec<PinnedRecurrentDeviceBatch>,
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: usize = 1 << 30;

    #[test]
    fn budget_scales_down_by_local_worker_count() {
        assert_eq!(
            budget_for_ram_and_workers(Some(128 * GIB), 1, None),
            16 * GIB
        );
        assert_eq!(
            budget_for_ram_and_workers(Some(128 * GIB), 8, None),
            2 * GIB
        );
        assert_eq!(
            budget_for_ram_and_workers(Some(256 * GIB), 1, None),
            16 * GIB
        );
        assert_eq!(
            budget_for_ram_and_workers(Some(256 * GIB), 8, None),
            2 * GIB
        );
        assert_eq!(
            budget_for_ram_and_workers(Some(GIB), 8, None),
            MIN_AUTO_PINNED_BYTES
        );
        assert_eq!(budget_for_ram_and_workers(Some(128 * GIB), 8, Some(0)), 0);
        assert_eq!(
            budget_for_ram_and_workers(Some(128 * GIB), 8, Some(GIB)),
            GIB
        );
        assert_eq!(
            budget_for_ram_and_workers(Some(128 * GIB), 8, Some(8 * GIB)),
            2 * GIB
        );
        assert_eq!(budget_for_ram_and_workers(None, 8, None), 512 * MIB_BYTES);
    }

    #[test]
    fn visible_device_count_parses_comma_lists() {
        assert_eq!(count_cuda_visible_devices("0,1,2,3,4,5,6,7"), 8);
        assert_eq!(count_cuda_visible_devices(" 0 , 2 "), 2);
        assert_eq!(count_cuda_visible_devices(""), 0);
    }
}
