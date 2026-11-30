//! Routed-expert planes in page-locked host memory. The fused decode, the per-route GEMV and the expert copies of the wide GEMM
//! read them over PCIe through UVA exactly as they read a device plane, so a plane is just bytes at an address the device can
//! reach; the pinned allocation lives as long as any holder of the plane.

pub(crate) mod raw;

use std::{
    fs::File,
    io,
    mem::ManuallyDrop,
    ops::Range,
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, LazyLock, Mutex,
    },
    time::{Duration, Instant},
};

use candle_core::{
    cuda::cudarc::driver::{sys, CudaContext, PinnedHostSlice},
    Device, Error, Result, Tensor,
};

use crate::gguf::{
    host_pages::{
        lock_host_pages_job, mapping_pages, populate_batches, registered_base_len, CollapseBudget,
        HostPages, HUGE_PAGE_BYTES, POPULATE_BATCH_BYTES,
    },
    packed::PackedWeight,
    residency::check_host_pin_budget,
};

/// Visible to every context of the process and mapped into the device address space.
const PIN_FLAGS: u32 = sys::CU_MEMHOSTALLOC_PORTABLE | sys::CU_MEMHOSTALLOC_DEVICEMAP;
const REGISTER_FLAGS: u32 = sys::CU_MEMHOSTREGISTER_PORTABLE | sys::CU_MEMHOSTREGISTER_DEVICEMAP;
const HOST_PAGES_OBSERVE_ENV: &str = "DSV41_HOST_PAGES_OBSERVE";
const HOST_PAGES_JOB_LOCK_ENV: &str = "DSV41_HOST_PAGES_JOB_LOCK";
const HOST_PAGES_REGISTER_BASE_ENV: &str = "DSV41_HOST_PAGES_REGISTER_BASE";
static REGISTERED_BASE_SMAPS_SAMPLED: AtomicBool = AtomicBool::new(false);
static HOST_PAGE_BYTES: LazyLock<usize> = LazyLock::new(|| {
    let bytes = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    assert!(bytes > 0, "the host page size must be available");
    bytes as usize
});

enum HugeAllocationError {
    JobLock(Error),
    Backing(Error),
}

impl From<Error> for HugeAllocationError {
    fn from(error: Error) -> Self {
        Self::Backing(error)
    }
}

#[derive(Debug, Default)]
struct HostPageLoad {
    collapse: CollapseBudget,
    planes: usize,
    mapped_bytes: u64,
    measured_bytes: u64,
    smaps_anon_huge_bytes: u64,
    base_planes: usize,
    base_bytes: u64,
}

/// The pages host planes get: the policy's, until a huge-page plane fails and every later plane takes base pages.
#[derive(Debug)]
pub(crate) struct HostPageChoice {
    policy: HostPages,
    observe: bool,
    register_base: bool,
    job_lock: Option<PathBuf>,
    demoted: AtomicBool,
    loading: Mutex<HostPageLoad>,
}

impl HostPageChoice {
    pub(crate) fn new(policy: HostPages) -> Self {
        Self {
            policy,
            observe: std::env::var(HOST_PAGES_OBSERVE_ENV).is_ok_and(|value| value == "1"),
            register_base: policy == HostPages::Base
                && std::env::var(HOST_PAGES_REGISTER_BASE_ENV).is_ok_and(|value| value == "1"),
            job_lock: std::env::var_os(HOST_PAGES_JOB_LOCK_ENV).map(PathBuf::from),
            demoted: AtomicBool::new(false),
            loading: Mutex::default(),
        }
    }

    /// Bytes a plane of `bytes` may pin under the policy.
    pub(crate) fn pinned_bytes(&self, bytes: usize) -> usize {
        if self.register_base {
            registered_base_len(bytes, *HOST_PAGE_BYTES)
                .expect("encoded host plane length must fit a host-page allocation")
        } else {
            self.policy.pinned_bytes(bytes)
        }
    }

    fn current(&self) -> HostPages {
        if self.demoted.load(Ordering::Relaxed) {
            HostPages::Base
        } else {
            self.policy
        }
    }

    fn demote(&self, error: &Error) {
        if !self.demoted.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                "2 MB host pages failed ({error}); this and every later host plane use base pinned pages"
            );
        }
    }

    fn lock_job(&self) -> Result<Option<File>> {
        self.job_lock
            .as_ref()
            .map(|path| {
                lock_host_pages_job(path).map_err(|error| {
                    Error::msg(format!(
                        "requested host pages job lock {} failed: {error}",
                        path.display()
                    ))
                })
            })
            .transpose()
    }

    fn allocate(
        &self,
        bytes: usize,
        context: &Arc<CudaContext>,
    ) -> std::result::Result<Registered, HugeAllocationError> {
        let mut load = self.loading.lock().unwrap();
        let lock_started = (self.observe && self.job_lock.is_some()).then(Instant::now);
        let job_lock = self.lock_job().map_err(HugeAllocationError::JobLock)?;
        let lock_wait = lock_started
            .map(|start| start.elapsed())
            .unwrap_or_default();
        let len = HostPages::Huge.pinned_bytes(bytes);
        let mapping = HostMapping::huge(len, &mut load.collapse, self.observe)?;
        let before = self
            .observe
            .then(|| mapping_pages(mapping.ptr as usize, len))
            .flatten();
        let register_started = self.observe.then(Instant::now);
        let registered = Registered::new(mapping, context)?;
        let register_elapsed = register_started
            .map(|start| start.elapsed())
            .unwrap_or_default();
        drop(job_lock);
        if self.observe {
            let mapping = &registered.mapping;
            let after = mapping_pages(mapping.ptr as usize, len);
            load.planes += 1;
            load.mapped_bytes += len as u64;
            if let Some(after) = &after {
                load.measured_bytes += len as u64;
                load.smaps_anon_huge_bytes += after.smaps_anon_huge_bytes;
            }
            tracing::info!(
                "host expert plane {}: mapped_bytes={len}, smaps_anon_huge_before_bytes={:?}, smaps_anon_huge_after_bytes={:?}, rss_before_bytes={:?}, rss_after_bytes={:?}, collapse_attempted_bytes={}, collapse_bytes={}, collapse_failures={}, collapse_errno={:?}, collapse_s={:.3}, collapse_stop={:?}, measured_bytes={}, measured_smaps_anon_huge_bytes={}, registered_bytes={}, job_lock={}, job_lock_wait_s={:.3}, populate_s={:.3}, register_s={:.3}",
                load.planes,
                before.as_ref().map(|p| p.smaps_anon_huge_bytes),
                after.as_ref().map(|p| p.smaps_anon_huge_bytes),
                before.as_ref().map(|p| p.rss_bytes),
                after.as_ref().map(|p| p.rss_bytes),
                mapping.collapse.attempted_bytes,
                mapping.collapse.successful_bytes,
                mapping.collapse.failed_batches,
                mapping.collapse.last_errno,
                mapping.collapse.elapsed.as_secs_f64(),
                load.collapse.stopped(),
                load.measured_bytes,
                load.smaps_anon_huge_bytes,
                load.mapped_bytes,
                self.job_lock.is_some(),
                lock_wait.as_secs_f64(),
                mapping.populate_elapsed.as_secs_f64(),
                register_elapsed.as_secs_f64(),
            );
        }
        Ok(registered)
    }

    fn record_base(&self, bytes: usize) {
        if self.policy != HostPages::Huge || !self.observe {
            return;
        }
        let mut load = self.loading.lock().unwrap();
        load.base_planes += 1;
        load.base_bytes += bytes as u64;
        tracing::info!(
            "host expert plane uses base fallback: plane_bytes={bytes}, base_planes={}, base_bytes={}",
            load.base_planes,
            load.base_bytes
        );
    }
}

#[derive(Default)]
struct CollapseStats {
    attempted_bytes: usize,
    successful_bytes: usize,
    failed_batches: usize,
    last_errno: Option<i32>,
    elapsed: Duration,
}

/// An aligned anonymous mapping; the reservation is unmapped after its registration ends.
struct HostMapping {
    reservation: *mut u8,
    reserved: usize,
    ptr: *mut u8,
    len: usize,
    pages: HostPages,
    collapse: CollapseStats,
    populate_elapsed: Duration,
}

// Safety: plain memory owned by this value; it is written only before its plane is shared.
unsafe impl Send for HostMapping {}
unsafe impl Sync for HostMapping {}

impl HostMapping {
    fn reserve(len: usize, alignment: usize, pages: HostPages) -> Result<Self> {
        let reserved = len
            .checked_add(2 * alignment)
            .ok_or_else(|| Error::msg("host plane reservation length overflow"))?;
        // Safety: a fresh private anonymous mapping aliases nothing.
        let base = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                reserved,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if base == libc::MAP_FAILED {
            return Err(Error::msg(format!(
                "mmap of {reserved} bytes failed: {}",
                std::io::Error::last_os_error()
            )));
        }
        let reservation = base.cast::<u8>();
        let mapping = Self {
            reservation,
            reserved,
            ptr: unsafe { reservation.add(alignment - base as usize % alignment) },
            len,
            pages,
            collapse: CollapseStats::default(),
            populate_elapsed: Duration::ZERO,
        };
        // Guards keep this plane's smaps counters separate from neighbouring anonymous allocations.
        if unsafe { libc::mprotect(mapping.ptr.cast(), len, libc::PROT_READ | libc::PROT_WRITE) }
            != 0
        {
            return Err(Error::wrap(io::Error::last_os_error()));
        }
        Ok(mapping)
    }

    fn base(bytes: usize, observe: bool) -> Result<Self> {
        let page_bytes = *HOST_PAGE_BYTES;
        let len = registered_base_len(bytes, page_bytes)
            .ok_or_else(|| Error::msg("registered base plane length overflow"))?;
        let mut mapping = Self::reserve(len, page_bytes, HostPages::Base)?;
        mapping.advise(libc::MADV_NOHUGEPAGE, 0..len)?;
        mapping.advise(libc::MADV_DONTFORK, 0..len)?;
        for batch in populate_batches(len, POPULATE_BATCH_BYTES) {
            let started = observe.then(Instant::now);
            mapping.advise(libc::MADV_POPULATE_WRITE, batch)?;
            if let Some(started) = started {
                mapping.populate_elapsed += started.elapsed();
            }
        }
        Ok(mapping)
    }

    fn huge(len: usize, budget: &mut CollapseBudget, observe: bool) -> Result<Self> {
        let mut mapping = Self::reserve(len, HUGE_PAGE_BYTES, HostPages::Huge)?;
        mapping.advise(libc::MADV_HUGEPAGE, 0..len)?;
        // Keeps a fork (the sandbox's pre_exec spawn) from copying or COW-sharing the pinned pages.
        mapping.advise(libc::MADV_DONTFORK, 0..len)?;
        for batch in populate_batches(len, POPULATE_BATCH_BYTES) {
            let populate_started = observe.then(Instant::now);
            mapping.advise(libc::MADV_POPULATE_WRITE, batch.clone())?;
            if let Some(started) = populate_started {
                mapping.populate_elapsed += started.elapsed();
            }
            if budget.enabled() {
                // Long-term pins prevent later collapse, so finish it before registering this plane.
                let started = Instant::now();
                let result = mapping.advise_raw(libc::MADV_COLLAPSE, batch.clone());
                let elapsed = started.elapsed();
                mapping.collapse.attempted_bytes += batch.len();
                mapping.collapse.elapsed += elapsed;
                if let Err(error) = &result {
                    mapping.collapse.failed_batches += 1;
                    mapping.collapse.last_errno = error.raw_os_error();
                } else {
                    mapping.collapse.successful_bytes += batch.len();
                }
                budget.record(elapsed, result.as_ref().err().map(io::Error::kind));
                if let Some(reason) = budget.stopped() {
                    tracing::warn!("stopping extra host expert collapse after {reason}, errno={:?}; registering current page backing", mapping.collapse.last_errno);
                }
            }
        }
        Ok(mapping)
    }

    fn advise(&self, advice: libc::c_int, range: Range<usize>) -> Result<()> {
        self.advise_raw(advice, range.clone()).map_err(|error| {
            Error::msg(format!(
                "madvise({advice}) of {:#x}..{:#x} in a {}-byte mapping failed: {error}",
                range.start, range.end, self.len,
            ))
        })
    }

    fn advise_raw(&self, advice: libc::c_int, range: Range<usize>) -> io::Result<()> {
        // Safety: the range lies inside the mapping.
        let status =
            unsafe { libc::madvise(self.ptr.add(range.start).cast(), range.len(), advice) };
        if status != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
}

impl Drop for HostMapping {
    fn drop(&mut self) {
        // Safety: the mapping is this value's and any registration of it has ended.
        if unsafe { libc::munmap(self.reservation.cast(), self.reserved) } != 0 {
            tracing::error!(
                "unmapping a registered host plane failed: {}",
                std::io::Error::last_os_error()
            );
        }
    }
}

/// An anonymous mapping the driver keeps page-locked and mapped into the device address space.
struct Registered {
    mapping: ManuallyDrop<HostMapping>,
    context: Arc<CudaContext>,
}

impl Registered {
    fn new(mapping: HostMapping, context: &Arc<CudaContext>) -> Result<Self> {
        context.bind_to_thread().map_err(Error::wrap)?;
        // Safety: the mapping outlives the registration, which this value's drop ends before the unmap.
        unsafe { sys::cuMemHostRegister_v2(mapping.ptr.cast(), mapping.len, REGISTER_FLAGS) }
            .result()
            .map_err(Error::wrap)?;
        Ok(Self {
            mapping: ManuallyDrop::new(mapping),
            context: context.clone(),
        })
    }
}

impl Drop for Registered {
    fn drop(&mut self) {
        let result = self
            .context
            .bind_to_thread()
            .and_then(|()| unsafe { sys::cuMemHostUnregister(self.mapping.ptr.cast()).result() });
        if let Err(error) = result {
            tracing::error!("unregistering a host plane failed; retaining its mapping: {error}");
            return;
        }
        unsafe { ManuallyDrop::drop(&mut self.mapping) };
    }
}

enum Pinned {
    Allocated(PinnedHostSlice<u8>),
    Registered(Registered),
}

struct HostBuffer {
    pinned: Pinned,
    device_ptr: u64,
    bytes: usize,
}

impl HostBuffer {
    fn allocated(context: &Arc<CudaContext>, bytes: usize) -> Result<Self> {
        let pinned = unsafe { context.alloc_pinned_with_flags::<u8>(bytes, PIN_FLAGS) }
            .map_err(Error::wrap)?;
        let device_ptr = device_pointer(context, pinned.as_ptr().map_err(Error::wrap)?)?;
        Ok(Self {
            pinned: Pinned::Allocated(pinned),
            device_ptr,
            bytes,
        })
    }

    fn huge(
        context: &Arc<CudaContext>,
        bytes: usize,
        pages: &HostPageChoice,
    ) -> std::result::Result<Self, HugeAllocationError> {
        let registered = pages.allocate(bytes, context)?;
        let device_ptr = device_pointer(context, registered.mapping.ptr)?;
        Ok(Self {
            pinned: Pinned::Registered(registered),
            device_ptr,
            bytes,
        })
    }

    fn registered_base(context: &Arc<CudaContext>, bytes: usize, observe: bool) -> Result<Self> {
        let mapping = HostMapping::base(bytes, observe)?;
        let smaps_sampled = observe && !REGISTERED_BASE_SMAPS_SAMPLED.swap(true, Ordering::Relaxed);
        let before = smaps_sampled
            .then(|| mapping_pages(mapping.ptr as usize, mapping.len))
            .flatten();
        let started = observe.then(Instant::now);
        let registered = Registered::new(mapping, context)?;
        let register_elapsed = started.map(|start| start.elapsed()).unwrap_or_default();
        let pointer_started = observe.then(Instant::now);
        let device_ptr = device_pointer(context, registered.mapping.ptr)?;
        let pointer_elapsed = pointer_started
            .map(|start| start.elapsed())
            .unwrap_or_default();
        if observe {
            let after = smaps_sampled
                .then(|| mapping_pages(registered.mapping.ptr as usize, registered.mapping.len))
                .flatten();
            tracing::info!(
                pid = std::process::id(),
                logical_bytes = bytes,
                mapped_bytes = registered.mapping.len,
                host_page_bytes = *HOST_PAGE_BYTES,
                smaps_sampled,
                populate_s = registered.mapping.populate_elapsed.as_secs_f64(),
                register_s = register_elapsed.as_secs_f64(),
                get_device_pointer_s = pointer_elapsed.as_secs_f64(),
                smaps_anon_huge_before_bytes = before.as_ref().map(|p| p.smaps_anon_huge_bytes),
                smaps_anon_huge_after_bytes = after.as_ref().map(|p| p.smaps_anon_huge_bytes),
                rss_before_bytes = before.as_ref().map(|p| p.rss_bytes),
                rss_after_bytes = after.as_ref().map(|p| p.rss_bytes),
                "host expert registered-base plane enabled"
            );
        }
        Ok(Self {
            pinned: Pinned::Registered(registered),
            device_ptr,
            bytes,
        })
    }

    fn pages(&self) -> HostPages {
        match self.pinned {
            Pinned::Allocated(_) => HostPages::Base,
            Pinned::Registered(ref registered) => registered.mapping.pages,
        }
    }

    fn host_ptr(&self) -> Result<*const u8> {
        match &self.pinned {
            Pinned::Allocated(pinned) => pinned.as_ptr().map_err(Error::wrap),
            Pinned::Registered(registered) => Ok(registered.mapping.ptr.cast_const()),
        }
    }

    fn as_mut_slice(&mut self) -> Result<&mut [u8]> {
        let bytes = self.bytes;
        match &mut self.pinned {
            Pinned::Allocated(pinned) => pinned.as_mut_slice().map_err(Error::wrap),
            // Safety: the mapping holds at least `bytes` and the buffer is not shared yet.
            Pinned::Registered(registered) => {
                Ok(unsafe { std::slice::from_raw_parts_mut(registered.mapping.ptr, bytes) })
            }
        }
    }
}

impl Drop for HostBuffer {
    fn drop(&mut self) {
        // The pinned slice frees, and a registration ends, on the context current to the dropping thread.
        let context = match &self.pinned {
            Pinned::Allocated(pinned) => pinned.context(),
            Pinned::Registered(registered) => &registered.context,
        };
        if let Err(error) = context.bind_to_thread() {
            tracing::error!("pinned expert plane teardown could not bind its context: {error}");
        }
    }
}

fn device_pointer(context: &Arc<CudaContext>, host: *const u8) -> Result<u64> {
    let mut device_ptr: sys::CUdeviceptr = 0;
    context.bind_to_thread().map_err(Error::wrap)?;
    unsafe { sys::cuMemHostGetDevicePointer_v2(&mut device_ptr, host as *mut _, 0) }
        .result()
        .map_err(Error::wrap)?;
    Ok(device_ptr)
}

/// A weight plane's bytes: a device tensor, or pinned host memory the device reads over PCIe.
#[derive(Clone, Debug)]
pub(crate) enum Plane {
    Device(Tensor),
    Host(HostPlane),
    MappedRows(crate::gguf::archive::MappedExpertRows, Device),
}

impl Plane {
    pub(crate) fn device(&self) -> &Device {
        match self {
            Self::Device(tensor) => tensor.device(),
            Self::Host(plane) => plane.device(),
            Self::MappedRows(_, device) => device,
        }
    }

    /// The address kernels read the plane at.
    pub(crate) fn ptr(&self) -> Result<u64> {
        match self {
            Self::Device(tensor) => crate::v100::device_ptr::<u8>(tensor),
            Self::Host(plane) => Ok(plane.ptr()),
            Self::MappedRows(..) => {
                candle_core::bail!("mapped GGUF rows need an explicit tiled device bank")
            }
        }
    }

    /// The device tensor holding the plane, for the kernels that copy or capture it; `None` for a host plane.
    pub(crate) fn tensor(&self) -> Option<&Tensor> {
        match self {
            Self::Device(tensor) => Some(tensor),
            Self::Host(_) | Self::MappedRows(..) => None,
        }
    }
}

/// A plane's bytes in pinned host memory, with the address kernels read them at.
#[derive(Clone)]
pub(crate) struct HostPlane {
    buffer: Arc<HostBuffer>,
    device: Device,
}

impl std::fmt::Debug for HostPlane {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HostPlane")
            .field("bytes", &self.bytes())
            .field("pages", &self.buffer.pages())
            .finish()
    }
}

impl HostPlane {
    /// The plane of `weight` on `device`: its row-tiled bytes when `tiled`, else the encoded rows as they are, in the pages
    /// `pages` picks. The copy runs on the current rayon pool.
    pub(crate) fn new(
        weight: &PackedWeight,
        tiled: bool,
        device: &Device,
        pages: &HostPageChoice,
    ) -> Result<Self> {
        let bytes = if tiled {
            weight.row_tiled_len()
        } else {
            weight.storage_bytes()
        };
        Self::fill(bytes, tiled, device, pages, |plane| {
            if tiled {
                weight.row_tiled_into(plane);
            } else {
                plane.copy_from_slice(&weight.data);
            }
            Ok(())
        })
    }

    pub(crate) fn fill(
        bytes: usize,
        tiled: bool,
        device: &Device,
        pages: &HostPageChoice,
        write: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Result<Self> {
        let context = device.as_cuda_device()?.cuda_stream().context().clone();
        check_host_pin_budget(pages.pinned_bytes(bytes) as u64, 1)?;
        let policy = pages.current();
        let lock_started = (pages.observe && policy == HostPages::Base && pages.job_lock.is_some())
            .then(Instant::now);
        let job_lock = if policy == HostPages::Base {
            pages.lock_job()?
        } else {
            None
        };
        let lock_wait = lock_started
            .map(|start| start.elapsed())
            .unwrap_or_default();
        let base_started = (pages.observe && job_lock.is_some()).then(Instant::now);
        if base_started.is_some() {
            tracing::info!(
                pid = std::process::id(),
                job_lock = %pages.job_lock.as_ref().unwrap().display(),
                plane_bytes = bytes,
                tiled,
                backend = if pages.register_base { "registered-base" } else { "driver-allocated" },
                wait_s = lock_wait.as_secs_f64(),
                "host expert base plane job lock acquired"
            );
        }
        let mut buffer = match policy {
            HostPages::Base if pages.register_base => {
                HostBuffer::registered_base(&context, bytes, pages.observe)?
            }
            HostPages::Base => HostBuffer::allocated(&context, bytes)?,
            HostPages::Huge => match HostBuffer::huge(&context, bytes, pages) {
                Ok(buffer) => buffer,
                Err(HugeAllocationError::JobLock(error)) => return Err(error),
                Err(HugeAllocationError::Backing(error)) => {
                    pages.demote(&error);
                    HostBuffer::allocated(&context, bytes)?
                }
            },
        };
        if let Some(started) = base_started {
            tracing::info!(
                pid = std::process::id(),
                job_lock = %pages.job_lock.as_ref().unwrap().display(),
                plane_bytes = bytes,
                tiled,
                backend = if pages.register_base { "registered-base" } else { "driver-allocated" },
                allocation_s = started.elapsed().as_secs_f64(),
                "host expert base plane job lock allocation-complete"
            );
        }
        drop(job_lock);
        if buffer.pages() == HostPages::Base {
            pages.record_base(bytes);
        }
        write(buffer.as_mut_slice()?)?;
        Ok(Self {
            buffer: Arc::new(buffer),
            device: device.clone(),
        })
    }

    pub(crate) fn device(&self) -> &Device {
        &self.device
    }

    /// The address the device reads the plane at.
    pub(crate) fn ptr(&self) -> u64 {
        self.buffer.device_ptr
    }

    pub(crate) fn host_ptr(&self) -> Result<*const u8> {
        self.buffer.host_ptr()
    }

    pub(crate) fn bytes(&self) -> usize {
        self.buffer.bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::v100::device_ptr;
    use candle_core::DType;

    const LOGICAL_TAIL_BYTES: usize = 144;
    const PATTERN_MULTIPLIER: usize = 37;

    #[test]
    #[ignore = "run alone with registered Base enabled and the precreated host pages job lock"]
    fn registered_base_alias_padding_and_drop() -> Result<()> {
        assert_eq!(
            std::env::var(HOST_PAGES_REGISTER_BASE_ENV).as_deref(),
            Ok("1")
        );
        let pages = HostPageChoice::new(HostPages::Base);
        assert!(pages.register_base && pages.job_lock.is_some());
        assert!(!HostPageChoice::new(HostPages::Huge).register_base);
        let device = Device::new_cuda(0)?;
        let stream = device.as_cuda_device()?.cuda_stream();
        let context = stream.context().clone();
        let logical = *HOST_PAGE_BYTES + LOGICAL_TAIL_BYTES;
        let lock = pages.lock_job()?;
        let mut buffer = HostBuffer::registered_base(&context, logical, pages.observe)?;
        drop(lock);
        let Pinned::Registered(registered) = &buffer.pinned else {
            candle_core::bail!("the requested Base backend was not registered");
        };
        let host = registered.mapping.ptr;
        let mapped = registered.mapping.len;
        assert_eq!(buffer.pages(), HostPages::Base);
        assert_eq!(host as usize % *HOST_PAGE_BYTES, 0);
        assert_eq!(
            mapped,
            registered_base_len(logical, *HOST_PAGE_BYTES).unwrap()
        );
        assert_eq!(pages.pinned_bytes(logical), mapped);
        assert!(logical < mapped && mapped - logical < *HOST_PAGE_BYTES);
        assert_eq!(buffer.as_mut_slice()?.len(), logical);
        let expected: Vec<_> = (0..logical)
            .map(|index| (index.wrapping_mul(PATTERN_MULTIPLIER) ^ index.rotate_left(7)) as u8)
            .collect();
        buffer.as_mut_slice()?.copy_from_slice(&expected);
        let plane = HostPlane {
            buffer: Arc::new(buffer),
            device: device.clone(),
        };
        let retained = plane.clone();
        drop(plane);
        assert_eq!(retained.bytes(), logical);
        let gpu = Tensor::zeros(logical, DType::U8, &device)?;
        unsafe {
            sys::cuMemcpyAsync(
                device_ptr::<u8>(&gpu)?,
                retained.ptr(),
                logical,
                stream.cu_stream(),
            )
        }
        .result()
        .map_err(Error::wrap)?;
        stream.synchronize().map_err(Error::wrap)?;
        assert_eq!(gpu.to_vec1::<u8>()?, expected);
        let replacement: Vec<_> = expected.iter().map(|byte| !byte).collect();
        let source = Tensor::from_vec(replacement.clone(), logical, &device)?;
        unsafe {
            sys::cuMemcpyAsync(
                retained.ptr(),
                device_ptr::<u8>(&source)?,
                logical,
                stream.cu_stream(),
            )
        }
        .result()
        .map_err(Error::wrap)?;
        stream.synchronize().map_err(Error::wrap)?;
        assert_eq!(
            unsafe { std::slice::from_raw_parts(retained.host_ptr()?, logical) },
            replacement
        );
        assert!(
            unsafe { std::slice::from_raw_parts(host.add(logical), mapped - logical) }
                .iter()
                .all(|&byte| byte == 0)
        );
        drop(retained);
        let mut resident = 0u8;
        let status = unsafe { libc::mincore(host.cast(), *HOST_PAGE_BYTES, &mut resident) };
        let error = io::Error::last_os_error().raw_os_error();
        assert_eq!(
            status, -1,
            "the final HostPlane owner must release its mapping"
        );
        assert_eq!(error, Some(libc::ENOMEM));
        eprintln!("registered-base native alias/padding/clone/drop verified");
        Ok(())
    }
}
