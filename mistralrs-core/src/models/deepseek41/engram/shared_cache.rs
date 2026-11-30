//! Cross-process shared-memory 4-way set-associative Engram row cache and HTP8 pair-split handoff.

use std::{
    alloc::{self, Layout},
    ops::Range,
    ptr::NonNull,
    sync::{
        atomic::{fence, AtomicU32, AtomicU64, Ordering},
        Arc, Mutex, MutexGuard,
    },
    time::{Duration, Instant},
};

#[cfg(unix)]
use std::ffi::CString;

use anyhow::{bail, ensure, Context, Result};
use candle_core::Device;
#[cfg(unix)]
use candle_core::{DType, Tensor};
use mistralrs_quant::Comm;
#[cfg(unix)]
use mistralrs_quant::SumAllReduce;

const CACHE_MAGIC: u64 = 0x4453_5634_3145_4E47;
const CACHE_VERSION: u32 = 1;
const CACHE_WAYS: usize = 4;
const CACHE_LINE_BYTES: usize = 64;
const PAGE_BYTES: usize = 4096;
const EMPTY_KEY: u64 = 0;
const MAX_HITS: u32 = 15;
const MAX_GET_RETRIES: usize = 2;
const SPIN_BEFORE_YIELD: u32 = 64;

const PAIR_MAGIC: u64 = 0x4453_5634_3150_4152;
const PAIR_VERSION: u32 = 1;
const PAIR_RING: usize = 2;
const PAIR_SIDES: usize = 2;
const PAIR_STATUS_OK: u32 = 0;
const PAIR_STATUS_ERR: u32 = 1;
const PAIR_SPIN_LIMIT: u32 = 2048;
const PAIR_WAIT_TIMEOUT: Duration = Duration::from_secs(120);
const PAIR_DATA_OFFSET: usize = PAGE_BYTES;
/// Default max unique rows per side in HTP8 pair-split (covers 10240 * 24 / 4 = 61,440 lookups).
pub(crate) const PAIR_MAX_HALF_ROWS: usize = 32_768;
// Exceeds max decode batch (8 seqs * 6 cols = 48 rows/rank) so decode stays lock-free on SharedRowCache.
pub(crate) const PAIR_MIN_UNIQUE_ROWS: usize = 64;

#[cfg(unix)]
const SHM_SYNC_MAGIC: u32 = 0x454E_4752;
#[cfg(unix)]
const SHM_TOKEN_BYTES: usize = 16;
#[cfg(unix)]
const SHM_MIX_CONST: u64 = 0x9e37_79b9_7f4a_7c15;
#[cfg(unix)]
const HTP8_WORLD: usize = 8;
#[cfg(unix)]
const HTP8_ISLAND_WORLD: usize = 4;

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;

#[repr(C, align(64))]
struct SharedCacheHeader {
    magic: AtomicU64,
    version: AtomicU32,
    ways: AtomicU32,
    row_bytes: AtomicU64,
    words_per_row: AtomicU64,
    num_sets: AtomicU64,
    approx_rows: AtomicU64,
    _pad: [u64; 2],
}

#[repr(C)]
struct WayMeta {
    key: AtomicU64,
    seq: AtomicU32,
    hits: AtomicU32,
}

#[repr(C, align(64))]
struct PairHeader {
    magic: AtomicU64,
    version: AtomicU32,
    _pad0: AtomicU32,
    row_bytes: AtomicU64,
    max_half_rows: AtomicU64,
    slot_bytes: AtomicU64,
    _pad1: [u64; 3],
}

#[repr(C, align(64))]
struct PairPublishMeta {
    ready_gen: AtomicU64,
    count: AtomicU64,
    checksum: AtomicU64,
    status: AtomicU32,
    _pad: [u32; 9],
}

#[repr(C, align(64))]
struct PairDoneMeta {
    done_gen: AtomicU64,
    _pad: [u64; 7],
}

const _: () = assert!(std::mem::size_of::<SharedCacheHeader>() == CACHE_LINE_BYTES);
const _: () = assert!(std::mem::size_of::<WayMeta>() == 16);
const _: () = assert!(std::mem::align_of::<WayMeta>() == 8);
const _: () = assert!(std::mem::size_of::<WayMeta>() * CACHE_WAYS == CACHE_LINE_BYTES);
const _: () = assert!(std::mem::size_of::<PairHeader>() == CACHE_LINE_BYTES);
const _: () = assert!(std::mem::size_of::<PairPublishMeta>() == CACHE_LINE_BYTES);
const _: () = assert!(std::mem::size_of::<PairDoneMeta>() == CACHE_LINE_BYTES);
const _: () = assert!(
    std::mem::size_of::<PairHeader>()
        + PAIR_RING * PAIR_SIDES * std::mem::size_of::<PairPublishMeta>()
        + PAIR_SIDES * std::mem::size_of::<PairDoneMeta>()
        <= PAIR_DATA_OFFSET
);

#[inline]
const fn align_up(value: usize, align: usize) -> Option<usize> {
    let rem = value % align;
    if rem == 0 {
        Some(value)
    } else {
        value.checked_add(align - rem)
    }
}

#[inline]
fn hash64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn set_index(offset: u64, num_sets: usize) -> usize {
    ((u128::from(hash64(offset)) * (num_sets as u128)) >> 64) as usize
}

pub(crate) fn checksum_offsets(offsets: &[u64]) -> u64 {
    let mut acc = FNV_OFFSET_BASIS ^ (offsets.len() as u64);
    for &off in offsets {
        acc = (acc ^ off).wrapping_mul(FNV_PRIME);
    }
    acc
}

enum RegionBacking {
    Heap {
        ptr: NonNull<u8>,
        layout: Layout,
    },
    #[cfg(unix)]
    Shm {
        ptr: NonNull<u8>,
        len: usize,
    },
}

impl RegionBacking {
    fn new_heap_zeroed(len: usize) -> Result<Self> {
        ensure!(len > 0, "shared cache region must be non-empty");
        let align = CACHE_LINE_BYTES.max(std::mem::align_of::<usize>());
        let layout = Layout::from_size_align(len, align).context("shared cache heap layout")?;
        // Safety: `len > 0` checked above and layout is valid.
        let ptr = unsafe { alloc::alloc_zeroed(layout) };
        Ok(Self::Heap {
            ptr: NonNull::new(ptr).unwrap_or_else(|| alloc::handle_alloc_error(layout)),
            layout,
        })
    }

    #[inline]
    fn as_ptr(&self) -> *mut u8 {
        match self {
            Self::Heap { ptr, .. } => ptr.as_ptr(),
            #[cfg(unix)]
            Self::Shm { ptr, .. } => ptr.as_ptr(),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Heap { layout, .. } => layout.size(),
            #[cfg(unix)]
            Self::Shm { len, .. } => *len,
        }
    }
}

impl Drop for RegionBacking {
    fn drop(&mut self) {
        match self {
            Self::Heap { ptr, layout } => {
                // Safety: allocated in `new_heap_zeroed` with this layout.
                unsafe { alloc::dealloc(ptr.as_ptr(), *layout) };
            }
            #[cfg(unix)]
            Self::Shm { ptr, len } => {
                // Safety: mapped in `open_shm_region` with this exact length.
                unsafe {
                    let _ = libc::munmap(ptr.as_ptr().cast(), *len);
                }
            }
        }
    }
}

// Safety: all shared-memory accesses use atomics or generation-synchronized exclusive handoff slots.
unsafe impl Send for RegionBacking {}
unsafe impl Sync for RegionBacking {}

#[cfg(unix)]
struct ShmUnlinkGuard {
    name: Option<CString>,
}

#[cfg(unix)]
impl ShmUnlinkGuard {
    fn new(name: CString) -> Self {
        Self { name: Some(name) }
    }

    fn unlink_now(&mut self) {
        if let Some(name) = self.name.take() {
            // Safety: `name` is a valid NUL-terminated POSIX shm name owned by this guard.
            unsafe {
                let _ = libc::shm_unlink(name.as_ptr());
            }
        }
    }
}

#[cfg(unix)]
impl Drop for ShmUnlinkGuard {
    fn drop(&mut self) {
        self.unlink_now();
    }
}

#[cfg(unix)]
fn next_shm_token() -> u64 {
    static SHM_SEQ: AtomicU64 = AtomicU64::new(1);
    let seq = SHM_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = u64::from(std::process::id());
    let ns = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    hash64(ns ^ seq.wrapping_mul(SHM_MIX_CONST) ^ (pid << 32))
}

#[cfg(unix)]
fn open_shm_region(
    name: &CString,
    bytes: usize,
    create: bool,
) -> Result<(RegionBacking, Option<ShmUnlinkGuard>)> {
    let flags = if create {
        libc::O_CREAT | libc::O_EXCL | libc::O_RDWR
    } else {
        libc::O_RDWR
    };
    // Safety: `name` is NUL-terminated and flags/mode follow POSIX shm_open.
    let fd = unsafe { libc::shm_open(name.as_ptr(), flags, 0o600) };
    if fd < 0 {
        let err = std::io::Error::last_os_error();
        bail!("shm_open({name:?}, create={create}) failed: {err}");
    }
    let unlink_guard = create.then(|| ShmUnlinkGuard::new(name.clone()));
    if create {
        let off = libc::off_t::try_from(bytes)
            .with_context(|| format!("shm size {bytes} overflows off_t"))?;
        // Safety: `fd` is a valid open shm file descriptor.
        if unsafe { libc::ftruncate(fd, off) } != 0 {
            let err = std::io::Error::last_os_error();
            unsafe {
                let _ = libc::close(fd);
            }
            bail!("ftruncate({name:?}, {bytes}) failed: {err}");
        }
    }
    // Safety: `fd` is sized to `bytes`; MAP_SHARED maps zero-filled tmpfs pages lazily on touch.
    let ptr = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            bytes,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED,
            fd,
            0,
        )
    };
    // Safety: closing fd keeps active mmap valid.
    unsafe {
        let _ = libc::close(fd);
    }
    if ptr == libc::MAP_FAILED || ptr.is_null() {
        let err = std::io::Error::last_os_error();
        bail!("mmap({name:?}, {bytes}) failed: {err}");
    }
    #[cfg(target_os = "linux")]
    // Safety: `ptr..ptr+bytes` is a live mmap; MADV_NOHUGEPAGE avoids 2 MiB THP bloat on sparse rows.
    unsafe {
        let _ = libc::madvise(ptr, bytes, libc::MADV_NOHUGEPAGE);
    }
    let backing = RegionBacking::Shm {
        ptr: NonNull::new(ptr.cast::<u8>()).expect("mmap returned non-null"),
        len: bytes,
    };
    Ok((backing, unlink_guard))
}

#[cfg(unix)]
fn barrier_all_ok(comm: &Arc<Comm>, device: &Device, ok: bool) -> Result<bool> {
    let world = comm.world_size();
    if world <= 1 {
        return Ok(ok);
    }
    let ready = if ok { 1.0f32 } else { 0.0f32 };
    let tensor = Tensor::new(&[ready], device)?.to_dtype(DType::F32)?;
    let summed = SumAllReduce::new(comm).sum_all_reduce(&tensor)?;
    let vals = summed.to_vec1::<f32>()?;
    Ok(vals
        .first()
        .copied()
        .is_some_and(|total| (total - world as f32).abs() < 0.5))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CacheLayout {
    row_bytes: usize,
    words_per_row: usize,
    num_sets: usize,
    locks_off: usize,
    ways_off: usize,
    data_off: usize,
    total_bytes: usize,
}

impl CacheLayout {
    fn for_sets(row_bytes: usize, num_sets: usize) -> Result<Self> {
        ensure!(row_bytes > 0, "SharedRowCache row_bytes must be positive");
        ensure!(num_sets > 0, "SharedRowCache num_sets must be positive");
        let words_per_row = row_bytes.div_ceil(std::mem::size_of::<u64>());
        let locks_off = std::mem::size_of::<SharedCacheHeader>();
        let locks_bytes = num_sets
            .checked_mul(std::mem::size_of::<AtomicU32>())
            .context("SharedRowCache locks size overflow")?;
        let ways_off = locks_off
            .checked_add(locks_bytes)
            .and_then(|v| align_up(v, CACHE_LINE_BYTES))
            .context("SharedRowCache ways offset overflow")?;
        let ways_bytes = num_sets
            .checked_mul(CACHE_WAYS)
            .and_then(|v| v.checked_mul(std::mem::size_of::<WayMeta>()))
            .context("SharedRowCache ways size overflow")?;
        let data_off = ways_off
            .checked_add(ways_bytes)
            .and_then(|v| align_up(v, CACHE_LINE_BYTES))
            .context("SharedRowCache data offset overflow")?;
        let data_bytes = num_sets
            .checked_mul(CACHE_WAYS)
            .and_then(|v| v.checked_mul(words_per_row))
            .and_then(|v| v.checked_mul(std::mem::size_of::<AtomicU64>()))
            .context("SharedRowCache data size overflow")?;
        let total_bytes = data_off
            .checked_add(data_bytes)
            .and_then(|v| align_up(v, PAGE_BYTES))
            .context("SharedRowCache total size overflow")?;
        Ok(Self {
            row_bytes,
            words_per_row,
            num_sets,
            locks_off,
            ways_off,
            data_off,
            total_bytes,
        })
    }

    fn from_budget(row_bytes: usize, budget_bytes: usize) -> Result<Self> {
        ensure!(row_bytes > 0, "SharedRowCache row_bytes must be positive");
        let words_per_row = row_bytes.div_ceil(std::mem::size_of::<u64>());
        let bytes_per_set = std::mem::size_of::<AtomicU32>()
            + CACHE_WAYS * std::mem::size_of::<WayMeta>()
            + CACHE_WAYS * words_per_row * std::mem::size_of::<AtomicU64>();
        let min_layout = Self::for_sets(row_bytes, 1)?;
        ensure!(
            budget_bytes >= min_layout.total_bytes,
            "Engram SharedRowCache budget of {budget_bytes} bytes is smaller than minimum {} bytes for {row_bytes}-byte rows",
            min_layout.total_bytes
        );
        let usable = budget_bytes.saturating_sub(std::mem::size_of::<SharedCacheHeader>());
        let mut num_sets = (usable / bytes_per_set).max(1);
        loop {
            let layout = Self::for_sets(row_bytes, num_sets)?;
            if layout.total_bytes <= budget_bytes {
                return Ok(layout);
            }
            ensure!(
                num_sets > 1,
                "Engram SharedRowCache budget of {budget_bytes} bytes cannot fit one set"
            );
            let excess = layout.total_bytes - budget_bytes;
            let drop_sets = excess.div_ceil(bytes_per_set).max(1);
            num_sets = num_sets.saturating_sub(drop_sets).max(1);
        }
    }
}

struct SetLockGuard<'a> {
    lock: &'a AtomicU32,
}

impl<'a> SetLockGuard<'a> {
    fn acquire(lock: &'a AtomicU32) -> Self {
        let mut spins = 0u32;
        while lock
            .compare_exchange_weak(0, 1, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            while lock.load(Ordering::Relaxed) != 0 {
                spins = spins.wrapping_add(1);
                if spins & (SPIN_BEFORE_YIELD - 1) == 0 {
                    std::thread::yield_now();
                } else {
                    core::hint::spin_loop();
                }
            }
        }
        Self { lock }
    }
}

impl Drop for SetLockGuard<'_> {
    fn drop(&mut self) {
        self.lock.store(0, Ordering::Release);
    }
}

/// 4-way set-associative seqlock row cache backed by cross-process `/dev/shm` or heap memory.
pub struct SharedRowCache {
    backing: RegionBacking,
    layout: CacheLayout,
}

impl SharedRowCache {
    pub(crate) fn new_in_process(row_bytes: usize, budget_bytes: usize) -> Result<Arc<Self>> {
        let layout = CacheLayout::from_budget(row_bytes, budget_bytes)?;
        let backing = RegionBacking::new_heap_zeroed(layout.total_bytes)?;
        Self::init_header(&backing, layout);
        Ok(Arc::new(Self { backing, layout }))
    }

    #[cfg(test)]
    fn new_with_sets(row_bytes: usize, num_sets: usize) -> Result<Arc<Self>> {
        let layout = CacheLayout::for_sets(row_bytes, num_sets)?;
        let backing = RegionBacking::new_heap_zeroed(layout.total_bytes)?;
        Self::init_header(&backing, layout);
        Ok(Arc::new(Self { backing, layout }))
    }

    pub(crate) fn open_distributed(
        comm: &Arc<Comm>,
        device: &Device,
        row_bytes: usize,
        budget_bytes: usize,
        reader_idx: usize,
    ) -> Result<Arc<Self>> {
        if comm.world_size() <= 1 {
            return Self::new_in_process(row_bytes, budget_bytes);
        }
        #[cfg(not(unix))]
        {
            let _ = (device, reader_idx);
            tracing::warn!(
                "Engram SharedRowCache cross-process shm is unavailable on this OS; using in-process cache"
            );
            Self::new_in_process(row_bytes, budget_bytes)
        }
        #[cfg(unix)]
        {
            let layout = CacheLayout::from_budget(row_bytes, budget_bytes)?;
            let rank = comm.rank();
            let mut local_err: Option<anyhow::Error> = None;
            let mut unlink_guard: Option<ShmUnlinkGuard> = None;
            let mut local_backing: Option<RegionBacking> = None;
            let mut payload = [0u8; SHM_TOKEN_BYTES];

            if rank == 0 {
                let token = next_shm_token();
                let name_str = format!("/ms_ec_{token:016x}_{reader_idx}");
                match CString::new(name_str)
                    .context("invalid Engram shared cache shm name")
                    .and_then(|c_name| open_shm_region(&c_name, layout.total_bytes, true))
                {
                    Ok((backing, guard)) => {
                        // Touch only the 64-byte header; remaining tmpfs pages stay sparse until populated.
                        Self::init_header(&backing, layout);
                        payload[0..4].copy_from_slice(&SHM_SYNC_MAGIC.to_le_bytes());
                        payload[8..16].copy_from_slice(&token.to_le_bytes());
                        local_backing = Some(backing);
                        unlink_guard = guard;
                    }
                    Err(err) => {
                        local_err = Some(err);
                    }
                }
            }

            let synced = comm
                .broadcast_bytes_from_rank0(device, &payload)
                .context("Engram SharedRowCache token broadcast failed")?;
            if rank != 0 {
                let magic = synced
                    .get(0..4)
                    .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .unwrap_or(0);
                if magic != SHM_SYNC_MAGIC || synced.len() < SHM_TOKEN_BYTES {
                    local_err = Some(anyhow::anyhow!(
                        "rank 0 failed to create Engram SharedRowCache or communicator did not broadcast token"
                    ));
                } else {
                    let token = u64::from_le_bytes(synced[8..16].try_into().expect("8-byte token"));
                    let name_str = format!("/ms_ec_{token:016x}_{reader_idx}");
                    match CString::new(name_str)
                        .context("invalid Engram shared cache shm name")
                        .and_then(|c_name| open_shm_region(&c_name, layout.total_bytes, false))
                        .and_then(|(backing, _)| {
                            Self::validate_header(&backing, layout)?;
                            Ok(backing)
                        }) {
                        Ok(backing) => local_backing = Some(backing),
                        Err(err) => local_err = Some(err),
                    }
                }
            }

            let all_ok = barrier_all_ok(comm, device, local_backing.is_some());
            // Unlink immediately after all ranks have mmapped so SIGKILL leaks zero /dev/shm memory.
            drop(unlink_guard);
            let all_ok = all_ok.context("Engram SharedRowCache sync barrier failed")?;
            if !all_ok || local_backing.is_none() {
                if let Some(err) = local_err {
                    return Err(err);
                }
                bail!("a peer rank failed to attach Engram SharedRowCache");
            }
            Ok(Arc::new(Self {
                backing: local_backing.expect("checked is_some"),
                layout,
            }))
        }
    }

    fn init_header(backing: &RegionBacking, layout: CacheLayout) {
        // Safety: offset 0 is 64-byte aligned inside a live backing of at least `total_bytes`.
        let header = unsafe { &*(backing.as_ptr() as *const SharedCacheHeader) };
        header.version.store(CACHE_VERSION, Ordering::Relaxed);
        header.ways.store(CACHE_WAYS as u32, Ordering::Relaxed);
        header
            .row_bytes
            .store(layout.row_bytes as u64, Ordering::Relaxed);
        header
            .words_per_row
            .store(layout.words_per_row as u64, Ordering::Relaxed);
        header
            .num_sets
            .store(layout.num_sets as u64, Ordering::Relaxed);
        header.approx_rows.store(0, Ordering::Relaxed);
        header.magic.store(CACHE_MAGIC, Ordering::Release);
    }

    #[cfg(unix)]
    fn validate_header(backing: &RegionBacking, expected: CacheLayout) -> Result<()> {
        // Safety: offset 0 is 64-byte aligned inside a live backing of at least `total_bytes`.
        let header = unsafe { &*(backing.as_ptr() as *const SharedCacheHeader) };
        let magic = header.magic.load(Ordering::Acquire);
        ensure!(
            magic == CACHE_MAGIC,
            "Engram SharedRowCache header magic mismatch: got {magic:#x}"
        );
        let version = header.version.load(Ordering::Relaxed);
        ensure!(
            version == CACHE_VERSION,
            "Engram SharedRowCache header version mismatch: got {version}"
        );
        let ways = header.ways.load(Ordering::Relaxed) as usize;
        let row_bytes = header.row_bytes.load(Ordering::Relaxed) as usize;
        let words_per_row = header.words_per_row.load(Ordering::Relaxed) as usize;
        let num_sets = header.num_sets.load(Ordering::Relaxed) as usize;
        ensure!(
            ways == CACHE_WAYS
                && row_bytes == expected.row_bytes
                && words_per_row == expected.words_per_row
                && num_sets == expected.num_sets,
            "Engram SharedRowCache geometry mismatch: got ways={ways} row_bytes={row_bytes} words={words_per_row} sets={num_sets}"
        );
        Ok(())
    }

    #[inline]
    fn header(&self) -> &SharedCacheHeader {
        // Safety: offset 0 is 64-byte aligned and valid for the lifetime of `self.backing`.
        unsafe { &*(self.backing.as_ptr() as *const SharedCacheHeader) }
    }

    #[inline]
    fn set_lock(&self, set: usize) -> &AtomicU32 {
        debug_assert!(set < self.layout.num_sets);
        // Safety: `locks_off` is 64-byte aligned and `set < num_sets`.
        unsafe {
            let base = self.backing.as_ptr().add(self.layout.locks_off) as *const AtomicU32;
            &*base.add(set)
        }
    }

    #[inline]
    fn way_meta(&self, set: usize, way: usize) -> &WayMeta {
        debug_assert!(set < self.layout.num_sets && way < CACHE_WAYS);
        // Safety: `ways_off` is 64-byte aligned and `set * CACHE_WAYS + way` is in bounds.
        unsafe {
            let base = self.backing.as_ptr().add(self.layout.ways_off) as *const WayMeta;
            &*base.add(set * CACHE_WAYS + way)
        }
    }

    #[inline]
    fn way_data(&self, set: usize, way: usize) -> &[AtomicU64] {
        debug_assert!(set < self.layout.num_sets && way < CACHE_WAYS);
        let words = self.layout.words_per_row;
        let slot = (set * CACHE_WAYS + way) * words;
        // Safety: `data_off` is 64-byte aligned and `slot..slot+words` lies inside `self.backing`.
        unsafe {
            let base = self.backing.as_ptr().add(self.layout.data_off) as *const AtomicU64;
            std::slice::from_raw_parts(base.add(slot), words)
        }
    }

    pub fn row_bytes(&self) -> usize {
        self.layout.row_bytes
    }

    pub fn capacity(&self) -> usize {
        self.layout.num_sets * CACHE_WAYS
    }

    pub fn allocated_bytes(&self) -> usize {
        self.backing.len()
    }

    pub fn approx_len(&self) -> usize {
        (self.header().approx_rows.load(Ordering::Relaxed) as usize).min(self.capacity())
    }

    /// Lock-free seqlock probe; returns `true` iff an untorn matching row was copied into `dst`.
    pub fn get(&self, offset: u64, dst: &mut [u8]) -> bool {
        let Some(target_key) = offset.checked_add(1) else {
            return false;
        };
        let row_bytes = self.layout.row_bytes;
        debug_assert_eq!(dst.len(), row_bytes);
        let set = set_index(offset, self.layout.num_sets);
        let full_words = row_bytes / std::mem::size_of::<u64>();
        let rem = row_bytes % std::mem::size_of::<u64>();

        for _attempt in 0..=MAX_GET_RETRIES {
            let mut saw_contention = false;
            for way in 0..CACHE_WAYS {
                let meta = self.way_meta(set, way);
                let s1 = meta.seq.load(Ordering::Acquire);
                if (s1 & 1) != 0 {
                    saw_contention = true;
                    continue;
                }
                if meta.key.load(Ordering::Relaxed) != target_key {
                    continue;
                }
                let data = self.way_data(set, way);
                for (slot_word, dst_chunk) in data.iter().zip(dst.chunks_exact_mut(8)) {
                    dst_chunk.copy_from_slice(&slot_word.load(Ordering::Relaxed).to_le_bytes());
                }
                if rem != 0 {
                    let tail = data[full_words].load(Ordering::Relaxed).to_le_bytes();
                    dst[full_words * 8..row_bytes].copy_from_slice(&tail[..rem]);
                }
                // Pairs with writer's Release fence after odd seq store to detect torn reads.
                fence(Ordering::Acquire);
                let s2 = meta.seq.load(Ordering::Relaxed);
                if s1 == s2 {
                    if meta.hits.load(Ordering::Relaxed) < MAX_HITS {
                        meta.hits.fetch_add(1, Ordering::Relaxed);
                    }
                    return true;
                }
                saw_contention = true;
            }
            if !saw_contention {
                return false;
            }
            core::hint::spin_loop();
        }
        false
    }

    /// Inserts a row under the per-set spinlock using aging-LFU eviction.
    pub fn insert(&self, offset: u64, src: &[u8]) {
        let Some(new_key) = offset.checked_add(1) else {
            return;
        };
        let row_bytes = self.layout.row_bytes;
        debug_assert_eq!(src.len(), row_bytes);
        let set = set_index(offset, self.layout.num_sets);
        let _guard = SetLockGuard::acquire(self.set_lock(set));

        let mut empty_way: Option<usize> = None;
        let mut min_way = 0usize;
        let mut min_hits = u32::MAX;
        for way in 0..CACHE_WAYS {
            let meta = self.way_meta(set, way);
            let k = meta.key.load(Ordering::Relaxed);
            if k == new_key {
                return;
            }
            if k == EMPTY_KEY {
                empty_way.get_or_insert(way);
            } else {
                let h = meta.hits.load(Ordering::Relaxed);
                if h < min_hits {
                    min_hits = h;
                    min_way = way;
                }
            }
        }

        let (victim_way, was_empty) = match empty_way {
            Some(w) => (w, true),
            None => {
                // Aging-LFU: halve surviving ways on eviction so one-shot scans do not evict hot rows.
                for way in 0..CACHE_WAYS {
                    if way != min_way {
                        let meta = self.way_meta(set, way);
                        let h = meta.hits.load(Ordering::Relaxed);
                        meta.hits.store(h >> 1, Ordering::Relaxed);
                    }
                }
                (min_way, false)
            }
        };

        let meta = self.way_meta(set, victim_way);
        let s = meta.seq.load(Ordering::Relaxed);
        meta.seq.store(s.wrapping_add(1), Ordering::Relaxed);
        // Fence ensures odd seq is globally visible before key/payload mutations.
        fence(Ordering::Release);
        meta.key.store(new_key, Ordering::Relaxed);

        let data = self.way_data(set, victim_way);
        let full_words = row_bytes / std::mem::size_of::<u64>();
        for (slot_word, src_chunk) in data.iter().zip(src.chunks_exact(8)) {
            let word = u64::from_le_bytes(src_chunk.try_into().expect("8-byte word"));
            slot_word.store(word, Ordering::Relaxed);
        }
        let rem = row_bytes % std::mem::size_of::<u64>();
        if rem != 0 {
            let mut tail = [0u8; 8];
            tail[..rem].copy_from_slice(&src[full_words * 8..row_bytes]);
            data[full_words].store(u64::from_le_bytes(tail), Ordering::Relaxed);
        }
        meta.hits.store(1, Ordering::Relaxed);
        meta.seq.store(s.wrapping_add(2), Ordering::Release);

        if was_empty {
            self.header().approx_rows.fetch_add(1, Ordering::Relaxed);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PairLayout {
    row_bytes: usize,
    max_half_rows: usize,
    slot_bytes: usize,
    total_bytes: usize,
}

impl PairLayout {
    fn new(row_bytes: usize, max_half_rows: usize) -> Result<Self> {
        ensure!(row_bytes > 0, "PairHandoff row_bytes must be positive");
        ensure!(
            max_half_rows > 0,
            "PairHandoff max_half_rows must be positive"
        );
        let slot_bytes = max_half_rows
            .checked_mul(row_bytes)
            .and_then(|v| align_up(v, CACHE_LINE_BYTES))
            .context("PairHandoff slot byte size overflow")?;
        let payload_bytes = slot_bytes
            .checked_mul(PAIR_RING * PAIR_SIDES)
            .context("PairHandoff payload byte size overflow")?;
        let total_bytes = PAIR_DATA_OFFSET
            .checked_add(payload_bytes)
            .and_then(|v| align_up(v, PAGE_BYTES))
            .context("PairHandoff total byte size overflow")?;
        Ok(Self {
            row_bytes,
            max_half_rows,
            slot_bytes,
            total_bytes,
        })
    }
}

/// Double-buffered cross-island handoff splitting unique Engram disk reads 50/50 across `(r, r ^ 4)`.
pub struct PairHandoff {
    backing: Arc<RegionBacking>,
    layout: PairLayout,
    pair_rank: usize,
    min_unique_rows: usize,
    local_gen: Mutex<u64>,
    wait_timeout: Duration,
}

impl PairHandoff {
    #[cfg(test)]
    pub(crate) fn new_in_process_pair(
        row_bytes: usize,
        max_half_rows: usize,
    ) -> Result<(Arc<Self>, Arc<Self>)> {
        Self::new_in_process_pair_with_timeout(row_bytes, max_half_rows, PAIR_WAIT_TIMEOUT)
    }

    #[cfg(test)]
    pub(crate) fn new_in_process_pair_with_timeout(
        row_bytes: usize,
        max_half_rows: usize,
        wait_timeout: Duration,
    ) -> Result<(Arc<Self>, Arc<Self>)> {
        let layout = PairLayout::new(row_bytes, max_half_rows)?;
        let backing = Arc::new(RegionBacking::new_heap_zeroed(layout.total_bytes)?);
        Self::init_header(&backing, layout);
        let side0 = Arc::new(Self {
            backing: backing.clone(),
            layout,
            pair_rank: 0,
            min_unique_rows: PAIR_SIDES,
            local_gen: Mutex::new(0),
            wait_timeout,
        });
        let side1 = Arc::new(Self {
            backing,
            layout,
            pair_rank: 1,
            min_unique_rows: PAIR_SIDES,
            local_gen: Mutex::new(0),
            wait_timeout,
        });
        Ok((side0, side1))
    }

    pub(crate) fn open_htp8(
        comm: &Arc<Comm>,
        device: &Device,
        island: usize,
        lane: usize,
        row_bytes: usize,
        reader_idx: usize,
    ) -> Result<Option<Arc<Self>>> {
        #[cfg(not(unix))]
        {
            let _ = (comm, device, island, lane, row_bytes, reader_idx);
            Ok(None)
        }
        #[cfg(unix)]
        {
            if comm.world_size() != HTP8_WORLD || island >= PAIR_SIDES || lane >= HTP8_ISLAND_WORLD
            {
                return Ok(None);
            }
            let layout = PairLayout::new(row_bytes, PAIR_MAX_HALF_ROWS)?;
            let mut payload = [0u8; SHM_TOKEN_BYTES];
            if comm.rank() == 0 {
                let token = next_shm_token();
                payload[0..4].copy_from_slice(&SHM_SYNC_MAGIC.to_le_bytes());
                payload[8..16].copy_from_slice(&token.to_le_bytes());
            }
            let synced = comm
                .broadcast_bytes_from_rank0(device, &payload)
                .context("Engram PairHandoff token broadcast failed")?;
            let magic = synced
                .get(0..4)
                .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .unwrap_or(0);
            let token_ok = magic == SHM_SYNC_MAGIC && synced.len() >= SHM_TOKEN_BYTES;
            let token = if token_ok {
                u64::from_le_bytes(synced[8..16].try_into().expect("8-byte token"))
            } else {
                0
            };

            let name_str = format!("/ms_ep_{token:016x}_{reader_idx}_{lane}");
            let mut local_err: Option<anyhow::Error> = None;
            let mut unlink_guard: Option<ShmUnlinkGuard> = None;
            let mut local_backing: Option<RegionBacking> = None;

            if !token_ok {
                local_err = Some(anyhow::anyhow!(
                    "Engram PairHandoff failed to receive shm token from rank 0"
                ));
            } else if island == 0 {
                match CString::new(name_str.clone())
                    .context("invalid Engram PairHandoff shm name")
                    .and_then(|c_name| open_shm_region(&c_name, layout.total_bytes, true))
                {
                    Ok((backing, guard)) => {
                        // Zero only the 4 KiB control page; payload pages remain sparse until written.
                        // Safety: `backing` has length `layout.total_bytes >= PAIR_DATA_OFFSET`.
                        unsafe {
                            std::ptr::write_bytes(backing.as_ptr(), 0, PAIR_DATA_OFFSET);
                        }
                        Self::init_header(&backing, layout);
                        local_backing = Some(backing);
                        unlink_guard = guard;
                    }
                    Err(err) => local_err = Some(err),
                }
            }

            let creator_ready = token_ok && (island == 1 || local_backing.is_some());
            let creators_ok = barrier_all_ok(comm, device, creator_ready)
                .context("Engram PairHandoff creator barrier failed")?;
            if !creators_ok {
                drop(unlink_guard);
                if let Some(err) = local_err {
                    return Err(err);
                }
                bail!("an island-0 rank failed to create Engram PairHandoff shm");
            }

            if island == 1 {
                match CString::new(name_str)
                    .context("invalid Engram PairHandoff shm name")
                    .and_then(|c_name| open_shm_region(&c_name, layout.total_bytes, false))
                    .and_then(|(backing, _)| {
                        Self::validate_header(&backing, layout)?;
                        Ok(backing)
                    }) {
                    Ok(backing) => local_backing = Some(backing),
                    Err(err) => local_err = Some(err),
                }
            }

            let all_ok = barrier_all_ok(comm, device, local_backing.is_some());
            // Unlink immediately after both peers have mmapped so SIGKILL leaks zero /dev/shm memory.
            drop(unlink_guard);
            let all_ok = all_ok.context("Engram PairHandoff attach barrier failed")?;
            if !all_ok || local_backing.is_none() {
                if let Some(err) = local_err {
                    return Err(err);
                }
                bail!("a peer rank failed to attach Engram PairHandoff shm");
            }

            Ok(Some(Arc::new(Self {
                backing: Arc::new(local_backing.expect("checked is_some")),
                layout,
                pair_rank: island,
                min_unique_rows: PAIR_MIN_UNIQUE_ROWS,
                local_gen: Mutex::new(0),
                wait_timeout: PAIR_WAIT_TIMEOUT,
            })))
        }
    }

    fn init_header(backing: &RegionBacking, layout: PairLayout) {
        // Safety: offset 0 is 64-byte aligned inside a live backing of at least `PAIR_DATA_OFFSET`.
        let header = unsafe { &*(backing.as_ptr() as *const PairHeader) };
        header.version.store(PAIR_VERSION, Ordering::Relaxed);
        header
            .row_bytes
            .store(layout.row_bytes as u64, Ordering::Relaxed);
        header
            .max_half_rows
            .store(layout.max_half_rows as u64, Ordering::Relaxed);
        header
            .slot_bytes
            .store(layout.slot_bytes as u64, Ordering::Relaxed);
        header.magic.store(PAIR_MAGIC, Ordering::Release);
    }

    #[cfg(unix)]
    fn validate_header(backing: &RegionBacking, expected: PairLayout) -> Result<()> {
        // Safety: offset 0 is 64-byte aligned inside a live backing of at least `PAIR_DATA_OFFSET`.
        let header = unsafe { &*(backing.as_ptr() as *const PairHeader) };
        let magic = header.magic.load(Ordering::Acquire);
        ensure!(
            magic == PAIR_MAGIC,
            "Engram PairHandoff header magic mismatch: got {magic:#x}"
        );
        let version = header.version.load(Ordering::Relaxed);
        ensure!(
            version == PAIR_VERSION,
            "Engram PairHandoff header version mismatch: got {version}"
        );
        let row_bytes = header.row_bytes.load(Ordering::Relaxed) as usize;
        let max_half_rows = header.max_half_rows.load(Ordering::Relaxed) as usize;
        let slot_bytes = header.slot_bytes.load(Ordering::Relaxed) as usize;
        ensure!(
            row_bytes == expected.row_bytes
                && max_half_rows == expected.max_half_rows
                && slot_bytes == expected.slot_bytes,
            "Engram PairHandoff geometry mismatch: got row_bytes={row_bytes} max_half={max_half_rows} slot_bytes={slot_bytes}"
        );
        Ok(())
    }

    pub(crate) fn max_half_rows(&self) -> usize {
        self.layout.max_half_rows
    }

    pub(crate) fn min_unique_rows(&self) -> usize {
        self.min_unique_rows
    }

    #[inline]
    fn publish_meta(&self, ring: usize, side: usize) -> &PairPublishMeta {
        debug_assert!(ring < PAIR_RING && side < PAIR_SIDES);
        let off = std::mem::size_of::<PairHeader>()
            + (ring * PAIR_SIDES + side) * std::mem::size_of::<PairPublishMeta>();
        // Safety: `off` is 64-byte aligned and within `PAIR_DATA_OFFSET`.
        unsafe { &*(self.backing.as_ptr().add(off) as *const PairPublishMeta) }
    }

    #[inline]
    fn done_meta(&self, side: usize) -> &PairDoneMeta {
        debug_assert!(side < PAIR_SIDES);
        let off = std::mem::size_of::<PairHeader>()
            + PAIR_RING * PAIR_SIDES * std::mem::size_of::<PairPublishMeta>()
            + side * std::mem::size_of::<PairDoneMeta>();
        // Safety: `off` is 64-byte aligned and within `PAIR_DATA_OFFSET`.
        unsafe { &*(self.backing.as_ptr().add(off) as *const PairDoneMeta) }
    }

    #[inline]
    fn slot_ptr(&self, ring: usize, side: usize) -> *mut u8 {
        debug_assert!(ring < PAIR_RING && side < PAIR_SIDES);
        let off = PAIR_DATA_OFFSET + (ring * PAIR_SIDES + side) * self.layout.slot_bytes;
        // Safety: `off + slot_bytes <= total_bytes`.
        unsafe { self.backing.as_ptr().add(off) }
    }

    fn wait_atomic_ge(&self, atom: &AtomicU64, target: u64, label: &str) -> Result<()> {
        if atom.load(Ordering::Acquire) >= target {
            return Ok(());
        }
        let deadline = Instant::now() + self.wait_timeout;
        let mut spins = 0u32;
        while atom.load(Ordering::Acquire) < target {
            spins = spins.saturating_add(1);
            if spins < PAIR_SPIN_LIMIT {
                core::hint::spin_loop();
            } else {
                if Instant::now() >= deadline {
                    bail!(
                        "Engram PairHandoff timed out waiting for peer {label} (target gen {target}, side {})",
                        self.pair_rank
                    );
                }
                std::thread::yield_now();
            }
        }
        Ok(())
    }

    /// Starts a pair-split generation or returns `Ok(None)` when the batch falls back to solo read.
    pub(crate) fn begin(
        &self,
        unique_len: usize,
        checksum: u64,
    ) -> Result<Option<(PairSlot<'_>, Range<usize>, Range<usize>)>> {
        if unique_len < 2 || unique_len > 2 * self.layout.max_half_rows {
            return Ok(None);
        }
        let mut guard = self.local_gen.lock().expect("Engram PairHandoff lock");
        let next_gen = *guard + 1;
        let peer_side = 1 - self.pair_rank;
        // With PAIR_RING = 2, slot `next_gen & 1` was last read by peer at `next_gen - 2`.
        let needed_peer_done = next_gen.saturating_sub(PAIR_RING as u64);
        if needed_peer_done > 0 {
            self.wait_atomic_ge(
                &self.done_meta(peer_side).done_gen,
                needed_peer_done,
                "done_gen",
            )?;
        }
        *guard = next_gen;
        let ring = (next_gen as usize) & 1;
        let mid = unique_len / 2;
        let (my_range, peer_range) = if self.pair_rank == 0 {
            (0..mid, mid..unique_len)
        } else {
            (mid..unique_len, 0..mid)
        };
        let slot = PairSlot {
            handoff: self,
            _guard: guard,
            generation: next_gen,
            ring,
            my_count: my_range.len(),
            peer_count: peer_range.len(),
            checksum,
            published: false,
            finished: false,
        };
        Ok(Some((slot, my_range, peer_range)))
    }
}

pub(crate) struct PairSlot<'a> {
    handoff: &'a PairHandoff,
    _guard: MutexGuard<'a, u64>,
    generation: u64,
    ring: usize,
    my_count: usize,
    peer_count: usize,
    checksum: u64,
    published: bool,
    finished: bool,
}

impl<'a> PairSlot<'a> {
    pub(crate) fn my_buf_mut(&mut self) -> &mut [u8] {
        assert!(!self.published, "PairSlot buffer mutated after publish");
        let bytes = self.my_count * self.handoff.layout.row_bytes;
        // Safety: `done_gen >= generation - 2` ensures exclusive access to `(ring, pair_rank)` until `publish`.
        unsafe {
            std::slice::from_raw_parts_mut(
                self.handoff.slot_ptr(self.ring, self.handoff.pair_rank),
                bytes,
            )
        }
    }

    pub(crate) fn publish_ok(&mut self) {
        assert!(!self.published, "PairSlot published twice");
        let meta = self.handoff.publish_meta(self.ring, self.handoff.pair_rank);
        meta.count.store(self.my_count as u64, Ordering::Relaxed);
        meta.checksum.store(self.checksum, Ordering::Relaxed);
        meta.status.store(PAIR_STATUS_OK, Ordering::Relaxed);
        meta.ready_gen.store(self.generation, Ordering::Release);
        self.published = true;
    }

    pub(crate) fn publish_err_and_finish(&mut self) {
        if !self.published {
            let meta = self.handoff.publish_meta(self.ring, self.handoff.pair_rank);
            meta.count.store(self.my_count as u64, Ordering::Relaxed);
            meta.checksum.store(self.checksum, Ordering::Relaxed);
            meta.status.store(PAIR_STATUS_ERR, Ordering::Relaxed);
            meta.ready_gen.store(self.generation, Ordering::Release);
            self.published = true;
        }
        if !self.finished {
            self.handoff
                .done_meta(self.handoff.pair_rank)
                .done_gen
                .store(self.generation, Ordering::Release);
            self.finished = true;
        }
    }

    pub(crate) fn my_buf(&self) -> &[u8] {
        assert!(self.published, "PairSlot read before publish");
        let bytes = self.my_count * self.handoff.layout.row_bytes;
        // Safety: immutable after publish; only this side can reuse `(ring, pair_rank)` on `generation + 2`.
        unsafe {
            std::slice::from_raw_parts(
                self.handoff.slot_ptr(self.ring, self.handoff.pair_rank),
                bytes,
            )
        }
    }

    pub(crate) fn wait_peer(&self) -> Result<&[u8]> {
        assert!(self.published, "PairSlot wait_peer called before publish");
        let peer_side = 1 - self.handoff.pair_rank;
        let meta = self.handoff.publish_meta(self.ring, peer_side);
        self.handoff
            .wait_atomic_ge(&meta.ready_gen, self.generation, "ready_gen")?;
        let status = meta.status.load(Ordering::Relaxed);
        ensure!(
            status == PAIR_STATUS_OK,
            "Engram PairHandoff peer rank (side {peer_side}) reported disk read error at gen {}",
            self.generation
        );
        let peer_count = meta.count.load(Ordering::Relaxed) as usize;
        let peer_checksum = meta.checksum.load(Ordering::Relaxed);
        ensure!(
            peer_count == self.peer_count && peer_checksum == self.checksum,
            "Engram PairHandoff mismatch at gen {}: peer count={peer_count} (expected {}), checksum={peer_checksum:#x} (expected {:#x})",
            self.generation,
            self.peer_count,
            self.checksum
        );
        let bytes = self.peer_count * self.handoff.layout.row_bytes;
        // Safety: peer published with Release and will not overwrite `(ring, peer_side)` until `done_gen >= generation`.
        Ok(unsafe {
            std::slice::from_raw_parts(self.handoff.slot_ptr(self.ring, peer_side), bytes)
        })
    }

    pub(crate) fn finish(mut self) {
        if !self.finished {
            self.handoff
                .done_meta(self.handoff.pair_rank)
                .done_gen
                .store(self.generation, Ordering::Release);
            self.finished = true;
        }
    }
}

impl Drop for PairSlot<'_> {
    fn drop(&mut self) {
        if !self.published {
            self.publish_err_and_finish();
        } else if !self.finished {
            self.handoff
                .done_meta(self.handoff.pair_rank)
                .done_gen
                .store(self.generation, Ordering::Release);
            self.finished = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_row_cache_layout_bounds_and_non_multiple_of_eight_rows() -> Result<()> {
        assert!(SharedRowCache::new_in_process(256, 1024).is_err());
        for row_bytes in [18usize, 137, 144, 256] {
            let budget = 64 * 1024;
            let cache = SharedRowCache::new_in_process(row_bytes, budget)?;
            assert!(cache.allocated_bytes() <= budget);
            assert!(cache.capacity() >= CACHE_WAYS);
            assert_eq!(cache.approx_len(), 0);

            // Offset 0 exercises the offset + 1 sentinel key.
            let row0: Vec<u8> = (0..row_bytes).map(|i| ((i * 7 + 3) % 251) as u8).collect();
            let row1: Vec<u8> = (0..row_bytes).map(|i| ((i * 13 + 9) % 241) as u8).collect();
            let mut dst = vec![0xAAu8; row_bytes];
            assert!(!cache.get(0, &mut dst));
            assert!(dst.iter().all(|&b| b == 0xAA));

            cache.insert(0, &row0);
            cache.insert(4096, &row1);
            assert_eq!(cache.approx_len(), 2);

            assert!(cache.get(0, &mut dst));
            assert_eq!(dst, row0);
            assert!(cache.get(4096, &mut dst));
            assert_eq!(dst, row1);
            assert!(!cache.get(8192, &mut dst));
        }
        Ok(())
    }

    #[test]
    fn shared_row_cache_aging_lfu_preserves_hot_rows_under_scan() -> Result<()> {
        // Exactly 1 set (4 ways) so every insert collides into set 0.
        let cache = SharedRowCache::new_with_sets(64, 1)?;
        assert_eq!(cache.capacity(), CACHE_WAYS);

        let make_row = |k: u64| [k as u8; 64];
        let mut dst = [0u8; 64];
        cache.insert(10, &make_row(10));
        cache.insert(20, &make_row(20));
        // Warm keys 10 and 20 up to MAX_HITS.
        for _ in 0..MAX_HITS {
            assert!(cache.get(10, &mut dst));
            assert!(cache.get(20, &mut dst));
        }
        cache.insert(30, &make_row(30));
        cache.insert(40, &make_row(40));

        // Stream one-shot scan keys; cold keys 30/40 are evicted while hot keys 10/20 survive.
        cache.insert(100, &make_row(100));
        assert!(!cache.get(30, &mut dst));
        assert!(cache.get(10, &mut dst));
        assert_eq!(dst, make_row(10));
        assert!(cache.get(20, &mut dst));
        assert_eq!(dst, make_row(20));
        assert!(cache.get(100, &mut dst));
        assert_eq!(dst, make_row(100));
        Ok(())
    }

    #[test]
    fn shared_row_cache_concurrent_readers_never_observe_torn_rows() -> Result<()> {
        const ROW_BYTES: usize = 137;
        const KEYS: u64 = 512;
        // Small cache forces heavy eviction + seqlock contention across threads.
        let cache = SharedRowCache::new_in_process(ROW_BYTES, 16 * 1024)?;

        let expected_row = |key: u64| -> [u8; ROW_BYTES] {
            let mut buf = [0u8; ROW_BYTES];
            let kbytes = key.to_le_bytes();
            for (i, b) in buf.iter_mut().enumerate() {
                *b = kbytes[i % 8] ^ ((i as u8).wrapping_mul(31));
            }
            buf
        };

        std::thread::scope(|scope| {
            for writer_id in 0..4u64 {
                let cache = cache.clone();
                scope.spawn(move || {
                    for round in 0..2000u64 {
                        let key = (round * 17 + writer_id * 13) % KEYS;
                        let row = expected_row(key);
                        cache.insert(key, &row);
                    }
                });
            }
            for reader_id in 0..4u64 {
                let cache = cache.clone();
                scope.spawn(move || {
                    let mut dst = [0u8; ROW_BYTES];
                    for round in 0..4000u64 {
                        let key = (round * 11 + reader_id * 7) % KEYS;
                        if cache.get(key, &mut dst) {
                            assert_eq!(dst, expected_row(key), "torn row for key {key}");
                        }
                    }
                });
            }
        });
        Ok(())
    }

    #[test]
    fn pair_handoff_detects_checksum_mismatch_and_recovers() -> Result<()> {
        let (p0, p1) = PairHandoff::new_in_process_pair(16, 8)?;
        let (r0, r1) = std::thread::scope(|scope| {
            let h0 = scope.spawn(|| -> Result<()> {
                let (mut slot, _, _) = p0.begin(4, 0x1111)?.expect("pair active");
                slot.my_buf_mut().fill(1);
                slot.publish_ok();
                let _ = slot.wait_peer()?;
                slot.finish();
                Ok(())
            });
            let h1 = scope.spawn(|| -> Result<()> {
                let (mut slot, _, _) = p1.begin(4, 0x2222)?.expect("pair active");
                slot.my_buf_mut().fill(2);
                slot.publish_ok();
                let _ = slot.wait_peer()?;
                slot.finish();
                Ok(())
            });
            (h0.join().unwrap(), h1.join().unwrap())
        });
        assert!(r0.is_err());
        assert!(r1.is_err());

        // Subsequent matching generation still works cleanly after both slots dropped/finished.
        let (ok0, ok1) = std::thread::scope(|scope| {
            let h0 = scope.spawn(|| -> Result<Vec<u8>> {
                let (mut slot, _, _) = p0.begin(4, 0xABCD)?.expect("pair active");
                slot.my_buf_mut().fill(0x33);
                slot.publish_ok();
                let peer = slot.wait_peer()?.to_vec();
                slot.finish();
                Ok(peer)
            });
            let h1 = scope.spawn(|| -> Result<Vec<u8>> {
                let (mut slot, _, _) = p1.begin(4, 0xABCD)?.expect("pair active");
                slot.my_buf_mut().fill(0x77);
                slot.publish_ok();
                let peer = slot.wait_peer()?.to_vec();
                slot.finish();
                Ok(peer)
            });
            (h0.join().unwrap(), h1.join().unwrap())
        });
        assert_eq!(ok0?, vec![0x77; 2 * 16]);
        assert_eq!(ok1?, vec![0x33; 2 * 16]);
        Ok(())
    }
}
