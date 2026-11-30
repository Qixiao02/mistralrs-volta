//! A bounded raw-row cache over concurrent aligned reads, with O_DIRECT where the file system supports it.

use std::{
    alloc::{self, Layout},
    collections::VecDeque,
    fmt,
    fs::File,
    hash::Hasher,
    io::ErrorKind,
    ops::Range,
    panic::{catch_unwind, AssertUnwindSafe},
    path::Path,
    ptr::NonNull,
    sync::{
        atomic::{AtomicU64, AtomicUsize, Ordering},
        Arc, Condvar, Mutex,
    },
    thread::JoinHandle,
};

use anyhow::{anyhow, ensure, Context, Result};
use rustc_hash::FxHasher;

use super::shared_cache::{checksum_offsets, PairHandoff, SharedRowCache};

const FALLBACK_DIO_ALIGNMENT: DioAlignment = DioAlignment {
    mem: 4096,
    offset: 4096,
};
/// Needed blocks that touch are merged into one read up to this size.
pub const MAX_READ_BYTES: usize = 64 * 1024;
/// Reads in flight per rank: four ranks at this depth sit at the 4 x QD32 fio point of the Engram disk (317K IOPS).
pub const IO_WORKERS: usize = 32;
pub const ROW_CACHE_BUDGET_BYTES: usize = 128 * 1024 * 1024;
const NO_ENTRY: u32 = u32::MAX;
const CACHE_COUNTER_BYTES: usize =
    std::mem::size_of::<ReadCounters>() + 2 * std::mem::size_of::<AtomicUsize>();

pub(crate) const fn per_row_cache_bytes(row_bytes: usize) -> usize {
    row_bytes + std::mem::size_of::<CacheEntry>() + 2 * std::mem::size_of::<u32>()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DioAlignment {
    pub mem: usize,
    pub offset: usize,
}

impl DioAlignment {
    #[cfg(any(target_os = "linux", test))]
    fn reported(known: bool, mem: usize, offset: usize) -> Result<Self> {
        if !known {
            return Ok(FALLBACK_DIO_ALIGNMENT);
        }
        ensure!(
            mem != 0 && offset != 0,
            "this file does not support O_DIRECT"
        );
        ensure!(
            mem.is_power_of_two(),
            "invalid O_DIRECT memory alignment {mem}"
        );
        ensure!(
            offset <= MAX_READ_BYTES,
            "O_DIRECT offset alignment {offset} exceeds the read cap"
        );
        Layout::from_size_align(MAX_READ_BYTES, mem.max(std::mem::align_of::<usize>()))
            .context("O_DIRECT buffer layout")?;
        Ok(Self { mem, offset })
    }

    fn can_resume(self, filled: usize) -> bool {
        filled.is_multiple_of(self.mem) && filled.is_multiple_of(self.offset)
    }
}

#[derive(Clone, Copy)]
struct CacheEntry {
    offset: u64,
    hash_next: u32,
    prev: u32,
    next: u32,
}

impl CacheEntry {
    const EMPTY: Self = Self {
        offset: 0,
        hash_next: NO_ENTRY,
        prev: NO_ENTRY,
        next: NO_ENTRY,
    };
}

struct RowCache {
    data: Box<[u8]>,
    entries: Box<[CacheEntry]>,
    buckets: Box<[u32]>,
    row_bytes: usize,
    len: usize,
    head: u32,
    tail: u32,
}

impl RowCache {
    fn capacity_for(row_bytes: usize) -> usize {
        Self::capacity_for_budget(row_bytes, ROW_CACHE_BUDGET_BYTES)
            .expect("default Engram cache budget holds at least one row")
    }

    fn capacity_for_budget(row_bytes: usize, budget_bytes: usize) -> Result<usize> {
        let fixed = std::mem::size_of::<Mutex<Self>>() + CACHE_COUNTER_BYTES;
        let per_row = per_row_cache_bytes(row_bytes);
        let limit = budget_bytes.saturating_sub(fixed) / per_row;
        ensure!(
            limit >= 1,
            "Engram cache budget of {budget_bytes} bytes cannot hold one {row_bytes}-byte row"
        );
        Ok(1usize << limit.ilog2())
    }

    fn new(row_bytes: usize, capacity: usize) -> Self {
        Self {
            data: vec![0; capacity * row_bytes].into_boxed_slice(),
            entries: vec![CacheEntry::EMPTY; capacity].into_boxed_slice(),
            buckets: vec![NO_ENTRY; 2 * capacity].into_boxed_slice(),
            row_bytes,
            len: 0,
            head: NO_ENTRY,
            tail: NO_ENTRY,
        }
    }

    fn allocated_bytes(&self) -> usize {
        self.data.len()
            + std::mem::size_of_val(&*self.entries)
            + std::mem::size_of_val(&*self.buckets)
            + std::mem::size_of::<Mutex<Self>>()
            + CACHE_COUNTER_BYTES
    }

    fn bucket(&self, offset: u64) -> usize {
        let mut hash = FxHasher::default();
        hash.write_u64(offset);
        hash.finish() as usize & (self.buckets.len() - 1)
    }

    fn find(&self, offset: u64) -> u32 {
        let mut index = self.buckets[self.bucket(offset)];
        while index != NO_ENTRY {
            let entry = &self.entries[index as usize];
            if entry.offset == offset {
                return index;
            }
            index = entry.hash_next;
        }
        NO_ENTRY
    }

    fn unlink(&mut self, index: u32) {
        let entry = self.entries[index as usize];
        if entry.prev == NO_ENTRY {
            self.head = entry.next;
        } else {
            self.entries[entry.prev as usize].next = entry.next;
        }
        if entry.next == NO_ENTRY {
            self.tail = entry.prev;
        } else {
            self.entries[entry.next as usize].prev = entry.prev;
        }
    }

    fn prepend(&mut self, index: u32) {
        let entry = &mut self.entries[index as usize];
        entry.prev = NO_ENTRY;
        entry.next = self.head;
        if self.head != NO_ENTRY {
            self.entries[self.head as usize].prev = index;
        } else {
            self.tail = index;
        }
        self.head = index;
    }

    fn get(&mut self, offset: u64, dst: &mut [u8]) -> bool {
        let index = self.find(offset);
        if index == NO_ENTRY {
            return false;
        }
        let start = index as usize * self.row_bytes;
        dst.copy_from_slice(&self.data[start..start + self.row_bytes]);
        self.unlink(index);
        self.prepend(index);
        true
    }

    fn insert(&mut self, offset: u64, row: &[u8]) {
        let existing = self.find(offset);
        if existing != NO_ENTRY {
            self.unlink(existing);
            self.prepend(existing);
            return;
        }
        let index = if self.len < self.entries.len() {
            let index = self.len as u32;
            self.len += 1;
            index
        } else {
            let index = self.tail;
            self.unlink(index);
            let bucket = self.bucket(self.entries[index as usize].offset);
            let next = self.entries[index as usize].hash_next;
            let mut link = &mut self.buckets[bucket];
            while *link != index {
                link = &mut self.entries[*link as usize].hash_next;
            }
            *link = next;
            index
        };
        let start = index as usize * self.row_bytes;
        self.data[start..start + self.row_bytes].copy_from_slice(row);
        let bucket = self.bucket(offset);
        self.entries[index as usize] = CacheEntry {
            offset,
            hash_next: self.buckets[bucket],
            ..CacheEntry::EMPTY
        };
        self.buckets[bucket] = index;
        self.prepend(index);
    }
}

#[derive(Default)]
struct ReadCounters {
    hits: AtomicU64,
    misses: AtomicU64,
    unique_misses: AtomicU64,
    read_ops: AtomicU64,
    read_bytes: AtomicU64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub unique_misses: u64,
    pub read_ops: u64,
    pub read_bytes: u64,
    pub rows: usize,
    pub capacity: usize,
    pub allocated_bytes: usize,
}

/// How a table's rows reach memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowPath {
    /// O_DIRECT reads of whole blocks, past the page cache.
    Direct,
    /// Buffered reads through the page cache, where the OS or file system has no O_DIRECT.
    PageCache,
}

impl fmt::Display for RowPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Direct => "O_DIRECT",
            Self::PageCache => "the page cache",
        })
    }
}

/// One aligned read and the wanted rows inside it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockRead {
    /// File offset aligned to this file's direct I/O offset requirement.
    pub start: u64,
    /// Aligned to the same requirement as `start`.
    pub len: usize,
    /// The span of [`ReadPlan::order`] whose rows lie inside this read.
    pub rows: Range<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReadPlan {
    /// Indices of the wanted rows by file offset.
    pub order: Vec<usize>,
    pub reads: Vec<BlockRead>,
}

/// Bytes of the longest read one row can need: it may start in the last byte of a block.
pub const fn row_span(row_bytes: usize, offset_align: usize) -> usize {
    (row_bytes + offset_align - 1).div_ceil(offset_align) * offset_align
}

/// Aligned reads for rows of `row_bytes` at file byte `offsets`: duplicates and rows sharing a block share one read, and a
/// read grows only over blocks some row needs, up to `max_read` bytes (a row crossing that cap rereads its first block).
pub fn plan_reads(
    offsets: &[u64],
    row_bytes: usize,
    offset_align: usize,
    max_read: usize,
) -> ReadPlan {
    let block = offset_align as u64;
    let mut order: Vec<usize> = (0..offsets.len()).collect();
    order.sort_by_key(|&i| offsets[i]);
    let mut reads: Vec<BlockRead> = Vec::new();
    for (k, &i) in order.iter().enumerate() {
        let first = offsets[i] / block * block;
        let end = (offsets[i] + row_bytes as u64).div_ceil(block) * block;
        match reads.last_mut() {
            Some(read)
                if first <= read.start + read.len as u64 && end - read.start <= max_read as u64 =>
            {
                read.len = (end - read.start) as usize;
                read.rows.end = k + 1;
            }
            _ => reads.push(BlockRead {
                start: first,
                len: (end - first) as usize,
                rows: k..k + 1,
            }),
        }
    }
    ReadPlan { order, reads }
}

/// Hands each row of `read` to `put(index, bytes)`; `bytes` is what the read returned from `read.start` on.
pub fn copy_out(
    plan: &ReadPlan,
    read: &BlockRead,
    offsets: &[u64],
    row_bytes: usize,
    bytes: &[u8],
    mut put: impl FnMut(usize, &[u8]),
) -> Result<()> {
    for &i in &plan.order[read.rows.clone()] {
        let at = (offsets[i] - read.start) as usize;
        let row = bytes.get(at..at + row_bytes).with_context(|| {
            format!(
                "Engram row at byte {} lies past the end of the file",
                offsets[i]
            )
        })?;
        put(i, row);
    }
    Ok(())
}

/// A zeroed block-aligned buffer, the memory side of a direct read.
struct AlignedBuf {
    ptr: NonNull<u8>,
    layout: Layout,
}

impl AlignedBuf {
    fn new(len: usize, mem_align: usize) -> Self {
        let alignment = mem_align.max(std::mem::align_of::<usize>());
        let layout = Layout::from_size_align(len, alignment).expect("direct I/O buffer layout");
        // Safety: every caller asks for at least one block.
        let ptr = unsafe { alloc::alloc_zeroed(layout) };
        Self {
            ptr: NonNull::new(ptr).unwrap_or_else(|| alloc::handle_alloc_error(layout)),
            layout,
        }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        // Safety: `layout.size()` initialized bytes owned by `self`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.layout.size()) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        // Safety: allocated in `new` with this layout.
        unsafe { alloc::dealloc(self.ptr.as_ptr(), self.layout) };
    }
}

/// One `read_rows` call: the workers claim its reads one by one and write the rows straight into the caller's `dst`.
struct Batch {
    plan: ReadPlan,
    offsets: Vec<u64>,
    destinations: Vec<usize>,
    row_bytes: usize,
    dst_stride: usize,
    dst: NonNull<u8>,
    rows: usize,
    next: AtomicUsize,
    state: Mutex<BatchState>,
    done: Condvar,
    counters: Arc<ReadCounters>,
}

struct BatchState {
    left: usize,
    error: Option<anyhow::Error>,
}

// Safety: a plan puts every row in exactly one read, so workers write disjoint rows of `dst`, and the caller keeps `dst`
// borrowed until every read has reported; a worker still holding the batch afterwards only finds no read left to claim.
unsafe impl Send for Batch {}
unsafe impl Sync for Batch {}

impl Batch {
    fn run(
        &self,
        index: usize,
        file: &File,
        buffer: &mut AlignedBuf,
        alignment: Option<DioAlignment>,
    ) -> Result<()> {
        let read = &self.plan.reads[index];
        let bytes = &mut buffer.as_mut_slice()[..read.len];
        let filled = read_full(file, read.start, bytes, alignment)?;
        self.counters.read_ops.fetch_add(1, Ordering::Relaxed);
        self.counters
            .read_bytes
            .fetch_add(filled as u64, Ordering::Relaxed);
        copy_out(
            &self.plan,
            read,
            &self.offsets,
            self.row_bytes,
            &bytes[..filled],
            |i, row| self.put(i, row),
        )
    }

    fn put(&self, index: usize, row: &[u8]) {
        let index = self.destinations[index];
        assert!(
            index < self.rows && row.len() == self.row_bytes,
            "Engram row {index} is outside the batch"
        );
        // Safety: in bounds of `dst` (checked above and in `read_rows_strided`), no other read writes row `index`, and `dst` outlives the batch's reads.
        unsafe {
            std::ptr::copy_nonoverlapping(
                row.as_ptr(),
                self.dst.as_ptr().add(index * self.dst_stride),
                self.row_bytes,
            );
        }
    }

    fn report(&self, result: Result<()>) {
        let mut state = self.state.lock().expect("Engram batch");
        if let Err(error) = result {
            state.error.get_or_insert(error);
        }
        state.left -= 1;
        if state.left == 0 {
            self.done.notify_all();
        }
    }
}

struct Queue {
    batches: VecDeque<Arc<Batch>>,
    closed: bool,
}

struct Shared {
    queue: Mutex<Queue>,
    ready: Condvar,
}

/// Claims reads of the oldest batch until it runs dry, then the next; an idle worker sleeps on the condvar, so a quiet pool
/// costs no CPU quota (a rayon pool spins a while after every batch).
fn work(shared: &Shared, file: &File, alignment: Option<DioAlignment>) {
    let mut buffer = AlignedBuf::new(
        MAX_READ_BYTES,
        alignment.unwrap_or(FALLBACK_DIO_ALIGNMENT).mem,
    );
    loop {
        let batch = {
            let mut queue = shared.queue.lock().expect("Engram read queue");
            loop {
                if queue.closed {
                    return;
                }
                match queue.batches.front() {
                    Some(batch) => break batch.clone(),
                    None => queue = shared.ready.wait(queue).expect("Engram read queue"),
                }
            }
        };
        let index = batch.next.fetch_add(1, Ordering::Relaxed);
        if index >= batch.plan.reads.len() {
            let mut queue = shared.queue.lock().expect("Engram read queue");
            if queue
                .batches
                .front()
                .is_some_and(|front| Arc::ptr_eq(front, &batch))
            {
                queue.batches.pop_front();
            }
            continue;
        }
        // A panic must still report, or the caller would wait forever.
        let result = catch_unwind(AssertUnwindSafe(|| {
            batch.run(index, file, &mut buffer, alignment)
        }))
        .unwrap_or_else(|_| Err(anyhow!("an Engram read worker panicked")));
        batch.report(result);
    }
}

#[cfg(unix)]
fn read_at(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<usize> {
    std::os::unix::fs::FileExt::read_at(file, buf, offset)
}

#[cfg(windows)]
fn read_at(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<usize> {
    std::os::windows::fs::FileExt::seek_read(file, buf, offset)
}

/// Fills `buf` from `offset`, short only at the end of the file; returns the bytes that arrived.
fn read_full(
    file: &File,
    offset: u64,
    buf: &mut [u8],
    alignment: Option<DioAlignment>,
) -> Result<usize> {
    read_full_with(
        offset,
        buf,
        alignment,
        |buf, offset| read_at(file, buf, offset),
        |at| Ok(at >= file.metadata()?.len()),
    )
}

fn read_full_with(
    offset: u64,
    buf: &mut [u8],
    alignment: Option<DioAlignment>,
    mut read: impl FnMut(&mut [u8], u64) -> std::io::Result<usize>,
    mut at_eof: impl FnMut(u64) -> Result<bool>,
) -> Result<usize> {
    if let Some(alignment) = alignment {
        ensure!(
            (buf.as_ptr() as usize).is_multiple_of(alignment.mem)
                && offset.is_multiple_of(alignment.offset as u64)
                && buf.len().is_multiple_of(alignment.offset),
            "unaligned O_DIRECT read"
        );
    }
    let mut filled = 0;
    while filled < buf.len() {
        match read(&mut buf[filled..], offset + filled as u64) {
            Ok(0) => break,
            Ok(n) => {
                filled += n;
                if filled < buf.len()
                    && alignment.is_some_and(|alignment| !alignment.can_resume(filled))
                {
                    ensure!(
                        at_eof(offset + filled as u64)?,
                        "short O_DIRECT read cannot resume at byte {} without violating alignment",
                        offset + filled as u64
                    );
                    break;
                }
            }
            Err(error) if error.kind() == ErrorKind::Interrupted => {}
            Err(error) => {
                return Err(error).with_context(|| {
                    format!("Engram read of {} bytes at byte {offset}", buf.len())
                })
            }
        }
    }
    Ok(filled)
}

#[cfg(target_os = "linux")]
fn open_direct(path: &Path, probe: u64) -> Result<(File, DioAlignment)> {
    use std::os::{fd::AsRawFd, unix::fs::OpenOptionsExt};

    let file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECT)
        .open(path)
        .context("open with O_DIRECT")?;
    let mut info = std::mem::MaybeUninit::<libc::statx>::zeroed();
    // Safety: the fd, empty path and initialized output storage remain valid for this call.
    let result = unsafe {
        libc::statx(
            file.as_raw_fd(),
            c"".as_ptr(),
            libc::AT_EMPTY_PATH,
            libc::STATX_DIOALIGN,
            info.as_mut_ptr(),
        )
    };
    let alignment = if result == 0 {
        // Safety: statx succeeded and the storage was zeroed before the call.
        let info = unsafe { info.assume_init() };
        DioAlignment::reported(
            info.stx_mask & libc::STATX_DIOALIGN != 0,
            info.stx_dio_mem_align as usize,
            info.stx_dio_offset_align as usize,
        )?
    } else {
        FALLBACK_DIO_ALIGNMENT
    };
    // Some file systems take the flag at open and refuse the reads.
    let block = alignment.offset as u64;
    read_full(
        &file,
        probe / block * block,
        AlignedBuf::new(alignment.offset, alignment.mem).as_mut_slice(),
        Some(alignment),
    )?;
    Ok((file, alignment))
}

#[cfg(not(target_os = "linux"))]
fn open_direct(_path: &Path, _probe: u64) -> Result<(File, DioAlignment)> {
    anyhow::bail!("this OS has no O_DIRECT")
}

fn open_buffered(path: &Path) -> Result<File> {
    let file = File::open(path)
        .with_context(|| format!("cannot open the Engram table {}", path.display()))?;
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        // Rows are scattered, so readahead would only pull in neighbours nobody asked for; a refusal changes speed only.
        unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM) };
    }
    Ok(file)
}

/// Requested file I/O path for [`BlockReader`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IoMode {
    #[default]
    Direct,
    PageCache,
}

/// Construction options for [`BlockReader::open_with_config`].
pub struct BlockReaderConfig {
    pub workers: usize,
    pub row_bytes: usize,
    pub budget_bytes: usize,
    pub io_mode: IoMode,
    pub shared_cache: Option<Arc<SharedRowCache>>,
    pub pair_handoff: Option<Arc<PairHandoff>>,
}

/// A file read in aligned blocks by a fixed pool, each worker blocking on one read at a time.
pub struct BlockReader {
    row_path: RowPath,
    alignment: DioAlignment,
    row_bytes: usize,
    cache: Option<Mutex<RowCache>>,
    shared_cache: Option<Arc<SharedRowCache>>,
    pair_handoff: Option<Arc<PairHandoff>>,
    counters: Arc<ReadCounters>,
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
}

impl BlockReader {
    /// Opens `path` with O_DIRECT where the OS and file system take it, else through the page cache; the direct handle must
    /// be able to read the block holding byte `probe`.
    pub fn open(path: &Path, probe: u64, workers: usize, row_bytes: usize) -> Result<Self> {
        Self::open_with_budget(path, probe, workers, row_bytes, ROW_CACHE_BUDGET_BYTES)
    }

    pub fn open_with_budget(
        path: &Path,
        probe: u64,
        workers: usize,
        row_bytes: usize,
        budget_bytes: usize,
    ) -> Result<Self> {
        Self::open_with_config(
            path,
            probe,
            BlockReaderConfig {
                workers,
                row_bytes,
                budget_bytes,
                io_mode: IoMode::Direct,
                shared_cache: None,
                pair_handoff: None,
            },
        )
    }

    pub fn open_with_config(path: &Path, probe: u64, config: BlockReaderConfig) -> Result<Self> {
        ensure!(
            config.row_bytes > 0 && config.row_bytes <= MAX_READ_BYTES,
            "rows of {} bytes do not fit one read",
            config.row_bytes
        );
        ensure!(
            config.workers > 0,
            "Engram BlockReader needs at least one worker"
        );
        if let Some(sc) = &config.shared_cache {
            ensure!(
                sc.row_bytes() == config.row_bytes,
                "Engram SharedRowCache row_bytes {} does not match reader row_bytes {}",
                sc.row_bytes(),
                config.row_bytes
            );
        }
        let cache = if config.shared_cache.is_some() {
            None
        } else {
            let cache_rows = RowCache::capacity_for_budget(config.row_bytes, config.budget_bytes)?;
            Some(Mutex::new(RowCache::new(config.row_bytes, cache_rows)))
        };
        Self::open_internal(path, probe, config, cache)
    }

    #[cfg(test)]
    fn with_cache_rows(
        path: &Path,
        probe: u64,
        workers: usize,
        row_bytes: usize,
        cache_rows: usize,
    ) -> Result<Self> {
        Self::open_internal(
            path,
            probe,
            BlockReaderConfig {
                workers,
                row_bytes,
                budget_bytes: 0,
                io_mode: IoMode::Direct,
                shared_cache: None,
                pair_handoff: None,
            },
            Some(Mutex::new(RowCache::new(row_bytes, cache_rows))),
        )
    }

    fn open_internal(
        path: &Path,
        probe: u64,
        config: BlockReaderConfig,
        cache: Option<Mutex<RowCache>>,
    ) -> Result<Self> {
        let (file, row_path, alignment) = match config.io_mode {
            IoMode::PageCache => (
                open_buffered(path)?,
                RowPath::PageCache,
                FALLBACK_DIO_ALIGNMENT,
            ),
            IoMode::Direct => match open_direct(path, probe) {
                Ok((file, alignment)) => (file, RowPath::Direct, alignment),
                Err(error) => {
                    tracing::warn!(
                        "Engram table {}: no O_DIRECT ({error:#}), rows go through the page cache",
                        path.display()
                    );
                    (
                        open_buffered(path)?,
                        RowPath::PageCache,
                        FALLBACK_DIO_ALIGNMENT,
                    )
                }
            },
        };
        ensure!(
            row_span(config.row_bytes, alignment.offset) <= MAX_READ_BYTES,
            "rows of {} bytes do not fit one read",
            config.row_bytes
        );
        let file = Arc::new(file);
        let shared = Arc::new(Shared {
            queue: Mutex::new(Queue {
                batches: VecDeque::new(),
                closed: false,
            }),
            ready: Condvar::new(),
        });
        let mut reader = Self {
            row_path,
            alignment,
            row_bytes: config.row_bytes,
            cache,
            shared_cache: config.shared_cache,
            pair_handoff: config.pair_handoff,
            counters: Arc::new(ReadCounters::default()),
            shared,
            workers: Vec::with_capacity(config.workers),
        };
        for i in 0..config.workers {
            let (shared, file) = (reader.shared.clone(), file.clone());
            let direct = (row_path == RowPath::Direct).then_some(alignment);
            reader.workers.push(
                std::thread::Builder::new()
                    .name(format!("dsv41-engram-io-{i}"))
                    .spawn(move || work(&shared, &file, direct))?,
            );
        }
        Ok(reader)
    }

    pub fn row_path(&self) -> RowPath {
        self.row_path
    }

    pub fn alignment(&self) -> DioAlignment {
        self.alignment
    }

    /// Cumulative row-cache lookups and successful block reads, excluding the open-time O_DIRECT probe.
    pub fn cache_stats(&self) -> RowCacheStats {
        let (rows, capacity, allocated_bytes) = if let Some(sc) = &self.shared_cache {
            (sc.approx_len(), sc.capacity(), sc.allocated_bytes())
        } else if let Some(local) = &self.cache {
            let cache = local.lock().expect("Engram row cache");
            (cache.len, cache.entries.len(), cache.allocated_bytes())
        } else {
            (0, 0, 0)
        };
        RowCacheStats {
            hits: self.counters.hits.load(Ordering::Relaxed),
            misses: self.counters.misses.load(Ordering::Relaxed),
            unique_misses: self.counters.unique_misses.load(Ordering::Relaxed),
            read_ops: self.counters.read_ops.load(Ordering::Relaxed),
            read_bytes: self.counters.read_bytes.load(Ordering::Relaxed),
            rows,
            capacity,
            allocated_bytes,
        }
    }

    /// Copies the fixed-width rows at file byte `offsets` into consecutive rows of `dst`.
    pub fn read_rows(&self, offsets: Vec<u64>, dst: &mut [u8]) -> Result<()> {
        ensure!(
            dst.len() == offsets.len() * self.row_bytes,
            "{} bytes for {} rows of {}",
            dst.len(),
            offsets.len(),
            self.row_bytes
        );
        self.read_rows_strided(&offsets, dst, self.row_bytes)
    }

    fn submit_disk_batch(
        &self,
        offsets: Vec<u64>,
        destinations: Vec<usize>,
        dst: NonNull<u8>,
        dst_rows: usize,
        dst_stride: usize,
    ) -> Result<()> {
        let plan = plan_reads(
            &offsets,
            self.row_bytes,
            self.alignment.offset,
            MAX_READ_BYTES,
        );
        let reads = plan.reads.len();
        let batch = Arc::new(Batch {
            plan,
            offsets,
            destinations,
            row_bytes: self.row_bytes,
            dst_stride,
            rows: dst_rows,
            dst,
            next: AtomicUsize::new(0),
            state: Mutex::new(BatchState {
                left: reads,
                error: None,
            }),
            done: Condvar::new(),
            counters: self.counters.clone(),
        });
        self.shared
            .queue
            .lock()
            .expect("Engram read queue")
            .batches
            .push_back(batch.clone());
        for _ in 0..reads.min(self.workers.len()) {
            self.shared.ready.notify_one();
        }
        let mut state = batch.state.lock().expect("Engram batch");
        while state.left > 0 {
            state = batch.done.wait(state).expect("Engram batch");
        }
        if let Some(error) = state.error.take() {
            return Err(error);
        }
        Ok(())
    }

    /// Copies fixed-width rows at file byte `rows` into `dst` placed at `i * dst_stride`.
    pub fn read_rows_strided(&self, rows: &[u64], dst: &mut [u8], dst_stride: usize) -> Result<()> {
        let row_bytes = self.row_bytes;
        ensure!(
            dst_stride >= row_bytes,
            "Engram strided dst_stride {dst_stride} is smaller than row_bytes {row_bytes}"
        );
        let needed_bytes = rows
            .len()
            .checked_mul(dst_stride)
            .context("Engram strided destination size overflow")?;
        ensure!(
            dst.len() >= needed_bytes,
            "{} bytes for {} rows at stride {dst_stride}",
            dst.len(),
            rows.len()
        );
        if rows.is_empty() {
            return Ok(());
        }
        if let Some(pair) = &self.pair_handoff {
            let mut order: Vec<usize> = (0..rows.len()).collect();
            order.sort_unstable_by_key(|&i| rows[i]);
            let mut unique_offsets = Vec::with_capacity(rows.len());
            let mut runs = Vec::with_capacity(rows.len() + 1);
            runs.push(0);
            for (pos, &orig_idx) in order.iter().enumerate() {
                let off = rows[orig_idx];
                if unique_offsets.last() != Some(&off) {
                    if !unique_offsets.is_empty() {
                        runs.push(pos);
                    }
                    unique_offsets.push(off);
                }
            }
            runs.push(order.len());
            if unique_offsets.len() >= pair.min_unique_rows()
                && unique_offsets.len() <= 2 * pair.max_half_rows()
            {
                return self.read_rows_strided_pair(
                    pair,
                    &order,
                    &unique_offsets,
                    &runs,
                    dst,
                    dst_stride,
                );
            }
        }
        self.read_rows_strided_solo(rows, dst, dst_stride)
    }

    fn read_rows_strided_pair(
        &self,
        pair: &PairHandoff,
        order: &[usize],
        unique_offsets: &[u64],
        runs: &[usize],
        dst: &mut [u8],
        dst_stride: usize,
    ) -> Result<()> {
        let row_bytes = self.row_bytes;
        let checksum = checksum_offsets(unique_offsets);
        let Some((mut slot, my_range, peer_range)) = pair.begin(unique_offsets.len(), checksum)?
        else {
            return Ok(());
        };
        let my_count = my_range.len();
        let fill_res = {
            let my_buf = slot.my_buf_mut();
            let mut miss_offsets = Vec::new();
            let mut miss_dests = Vec::new();
            if let Some(sc) = &self.shared_cache {
                for (local_j, u) in my_range.clone().enumerate() {
                    let off = unique_offsets[u];
                    let start = local_j * row_bytes;
                    if !sc.get(off, &mut my_buf[start..start + row_bytes]) {
                        miss_offsets.push(off);
                        miss_dests.push(local_j);
                    }
                }
            } else if let Some(local) = &self.cache {
                let mut cache = local.lock().expect("Engram row cache");
                for (local_j, u) in my_range.clone().enumerate() {
                    let off = unique_offsets[u];
                    let start = local_j * row_bytes;
                    if !cache.get(off, &mut my_buf[start..start + row_bytes]) {
                        miss_offsets.push(off);
                        miss_dests.push(local_j);
                    }
                }
            } else {
                for (local_j, u) in my_range.clone().enumerate() {
                    miss_offsets.push(unique_offsets[u]);
                    miss_dests.push(local_j);
                }
            }

            let my_misses = miss_offsets.len();
            self.counters
                .hits
                .fetch_add((my_count - my_misses) as u64, Ordering::Relaxed);
            self.counters
                .misses
                .fetch_add(my_misses as u64, Ordering::Relaxed);
            if my_misses > 0 {
                self.counters
                    .unique_misses
                    .fetch_add(my_misses as u64, Ordering::Relaxed);
                let disk_res = self.submit_disk_batch(
                    miss_offsets,
                    miss_dests.clone(),
                    NonNull::from(&mut *my_buf).cast(),
                    my_count,
                    row_bytes,
                );
                if let Err(err) = disk_res {
                    Err(err)
                } else {
                    if let Some(sc) = &self.shared_cache {
                        for &local_j in &miss_dests {
                            let off = unique_offsets[my_range.start + local_j];
                            let start = local_j * row_bytes;
                            sc.insert(off, &my_buf[start..start + row_bytes]);
                        }
                    } else if let Some(local) = &self.cache {
                        let mut cache = local.lock().expect("Engram row cache");
                        for &local_j in &miss_dests {
                            let off = unique_offsets[my_range.start + local_j];
                            let start = local_j * row_bytes;
                            cache.insert(off, &my_buf[start..start + row_bytes]);
                        }
                    }
                    Ok(())
                }
            } else {
                Ok(())
            }
        };

        if let Err(err) = fill_res {
            slot.publish_err_and_finish();
            return Err(err);
        }
        slot.publish_ok();

        // Scatter our half into caller dst while peer finishes any tail disk reads.
        let my_buf = slot.my_buf();
        for (local_j, u) in my_range.enumerate() {
            let src = &my_buf[local_j * row_bytes..(local_j + 1) * row_bytes];
            for &dst_idx in &order[runs[u]..runs[u + 1]] {
                let start = dst_idx * dst_stride;
                dst[start..start + row_bytes].copy_from_slice(src);
            }
        }

        let peer_buf = slot.wait_peer()?;
        for (local_j, u) in peer_range.enumerate() {
            let src = &peer_buf[local_j * row_bytes..(local_j + 1) * row_bytes];
            for &dst_idx in &order[runs[u]..runs[u + 1]] {
                let start = dst_idx * dst_stride;
                dst[start..start + row_bytes].copy_from_slice(src);
            }
        }
        slot.finish();
        Ok(())
    }

    fn read_rows_strided_solo(
        &self,
        rows: &[u64],
        dst: &mut [u8],
        dst_stride: usize,
    ) -> Result<()> {
        let row_bytes = self.row_bytes;
        let mut misses = Vec::new();
        if let Some(sc) = &self.shared_cache {
            for (index, &offset) in rows.iter().enumerate() {
                let start = index * dst_stride;
                if !sc.get(offset, &mut dst[start..start + row_bytes]) {
                    misses.push(index);
                }
            }
        } else if let Some(local) = &self.cache {
            let mut cache = local.lock().expect("Engram row cache");
            for (index, &offset) in rows.iter().enumerate() {
                let start = index * dst_stride;
                if !cache.get(offset, &mut dst[start..start + row_bytes]) {
                    misses.push(index);
                }
            }
        } else {
            misses.extend(0..rows.len());
        }
        self.counters
            .hits
            .fetch_add((rows.len() - misses.len()) as u64, Ordering::Relaxed);
        self.counters
            .misses
            .fetch_add(misses.len() as u64, Ordering::Relaxed);
        if misses.is_empty() {
            return Ok(());
        }
        let mut sorted = misses.clone();
        sorted.sort_unstable_by_key(|&index| rows[index]);
        let mut destinations = sorted.clone();
        destinations.dedup_by_key(|&mut index| rows[index]);
        let needed: Vec<u64> = destinations.iter().map(|&index| rows[index]).collect();
        self.counters
            .unique_misses
            .fetch_add(needed.len() as u64, Ordering::Relaxed);
        self.submit_disk_batch(
            needed,
            destinations.clone(),
            NonNull::from(&mut *dst).cast(),
            rows.len(),
            dst_stride,
        )?;
        let mut source = sorted[0];
        for &index in &sorted {
            if rows[source] != rows[index] {
                source = index;
            } else if source != index {
                let start = source * dst_stride;
                dst.copy_within(start..start + row_bytes, index * dst_stride);
            }
        }
        if let Some(sc) = &self.shared_cache {
            for index in destinations {
                let start = index * dst_stride;
                sc.insert(rows[index], &dst[start..start + row_bytes]);
            }
        } else if let Some(local) = &self.cache {
            let mut cache = local.lock().expect("Engram row cache");
            for index in misses {
                let start = index * dst_stride;
                cache.insert(rows[index], &dst[start..start + row_bytes]);
            }
        }
        Ok(())
    }
}

impl Drop for BlockReader {
    fn drop(&mut self) {
        self.shared.queue.lock().expect("Engram read queue").closed = true;
        self.shared.ready.notify_all();
        for worker in self.workers.drain(..) {
            // Workers turn panics into batch errors, so a join only fails if the thread itself died.
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use super::*;

    const ROW_BYTES: usize = 144;
    const DIRECT_BLOCK: usize = FALLBACK_DIO_ALIGNMENT.offset;

    fn lcg(seed: u64) -> impl FnMut() -> u64 {
        let mut state = seed;
        move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            state >> 33
        }
    }

    fn check_plan(plan: &ReadPlan, offsets: &[u64], offset_align: usize, max_read: usize) {
        let mut seen = vec![false; offsets.len()];
        let mut previous_end = 0;
        for read in &plan.reads {
            assert_eq!(read.start % offset_align as u64, 0);
            assert_eq!(read.len % offset_align, 0);
            assert!(read.len <= max_read);
            assert!(
                read.start + offset_align as u64 >= previous_end,
                "reads share more than a block"
            );
            previous_end = read.start + read.len as u64;
            for &i in &plan.order[read.rows.clone()] {
                assert!(!seen[i], "row {i} is in two reads");
                seen[i] = true;
                assert!(offsets[i] >= read.start);
                assert!(offsets[i] + ROW_BYTES as u64 <= read.start + read.len as u64);
            }
        }
        assert!(seen.iter().all(|&s| s), "a row has no read");
    }

    #[test]
    fn rows_sharing_a_block_share_one_read() {
        let offsets = [10, 300, 10, 4096 - 144];
        let plan = plan_reads(&offsets, ROW_BYTES, DIRECT_BLOCK, MAX_READ_BYTES);
        check_plan(&plan, &offsets, DIRECT_BLOCK, MAX_READ_BYTES);
        assert_eq!(
            plan.reads,
            [BlockRead {
                start: 0,
                len: DIRECT_BLOCK,
                rows: 0..4
            }]
        );
        assert_eq!(plan.order, [0, 2, 1, 3]);
    }

    #[test]
    fn a_row_across_a_block_boundary_reads_both_blocks() {
        let offsets = [3 * 4096 - 100];
        let plan = plan_reads(&offsets, ROW_BYTES, DIRECT_BLOCK, MAX_READ_BYTES);
        assert_eq!(
            plan.reads,
            [BlockRead {
                start: 2 * 4096,
                len: 2 * DIRECT_BLOCK,
                rows: 0..1
            }]
        );
    }

    #[test]
    fn touching_blocks_merge_and_gaps_split() {
        // Blocks 0 and 1 touch, block 3 stands alone after the unread block 2, block 4 touches it.
        let offsets = [5, 4096 + 7, 3 * 4096 + 9, 4 * 4096 + 11];
        let plan = plan_reads(&offsets, ROW_BYTES, DIRECT_BLOCK, MAX_READ_BYTES);
        check_plan(&plan, &offsets, DIRECT_BLOCK, MAX_READ_BYTES);
        let spans: Vec<(u64, usize)> = plan.reads.iter().map(|r| (r.start, r.len)).collect();
        assert_eq!(spans, [(0, 2 * 4096), (3 * 4096, 2 * 4096)]);
    }

    #[test]
    fn merging_stops_at_the_read_cap() {
        let offsets: Vec<u64> = (0..10).map(|b| b * 4096 + 1).collect();
        let cap = 3 * DIRECT_BLOCK;
        let plan = plan_reads(&offsets, ROW_BYTES, DIRECT_BLOCK, cap);
        check_plan(&plan, &offsets, DIRECT_BLOCK, cap);
        let lens: Vec<usize> = plan.reads.iter().map(|r| r.len / DIRECT_BLOCK).collect();
        assert_eq!(lens, [3, 3, 3, 1]);
    }

    #[test]
    fn random_plans_cover_every_row_once_inside_aligned_reads() {
        let mut next = lcg(17);
        for round in 0..50 {
            let file_rows = 1 + next() as usize % 5000;
            let base = next() % 9000;
            let offsets: Vec<u64> = (0..1 + next() as usize % 400)
                .map(|_| base + (next() % file_rows as u64) * ROW_BYTES as u64)
                .collect();
            let cap = [2, 4, 16][round % 3] * DIRECT_BLOCK;
            check_plan(
                &plan_reads(&offsets, ROW_BYTES, DIRECT_BLOCK, cap),
                &offsets,
                DIRECT_BLOCK,
                cap,
            );
        }
    }

    #[test]
    fn copy_out_cuts_each_row_from_its_read() {
        let bytes: Vec<u8> = (0..3 * DIRECT_BLOCK).map(|i| (i * 7 % 251) as u8).collect();
        let base = 8 * DIRECT_BLOCK as u64;
        let offsets = [base + 4000, base + 20, base + 8192 - 1, base + 4000];
        let plan = plan_reads(&offsets, ROW_BYTES, DIRECT_BLOCK, MAX_READ_BYTES);
        let mut got = vec![vec![]; offsets.len()];
        for read in &plan.reads {
            let at = (read.start - base) as usize;
            copy_out(
                &plan,
                read,
                &offsets,
                ROW_BYTES,
                &bytes[at..at + read.len],
                |i, row| got[i] = row.to_vec(),
            )
            .unwrap();
        }
        for (i, &offset) in offsets.iter().enumerate() {
            let at = (offset - base) as usize;
            assert_eq!(got[i], bytes[at..at + ROW_BYTES], "row {i}");
        }
    }

    #[test]
    fn copy_out_refuses_a_row_past_what_the_read_returned() {
        let offsets = [100];
        let plan = plan_reads(&offsets, ROW_BYTES, DIRECT_BLOCK, MAX_READ_BYTES);
        let short = vec![0u8; 200];
        assert!(copy_out(
            &plan,
            &plan.reads[0],
            &offsets,
            ROW_BYTES,
            &short,
            |_, _| {}
        )
        .is_err());
    }

    #[test]
    fn dio_alignment_distinguishes_unknown_unsupported_and_small_memory_alignment() -> Result<()> {
        assert_eq!(DioAlignment::reported(false, 0, 0)?, FALLBACK_DIO_ALIGNMENT);
        assert!(DioAlignment::reported(true, 0, 0).is_err());
        assert!(DioAlignment::reported(true, 0, 512).is_err());
        assert!(DioAlignment::reported(true, 4, 0).is_err());
        assert!(DioAlignment::reported(true, 3, 512).is_err());
        assert!(DioAlignment::reported(true, 4, MAX_READ_BYTES + 1).is_err());
        for (mem, offset) in [(4, 512), (4096, 512), (4096, 4096)] {
            let alignment = DioAlignment::reported(true, mem, offset)?;
            let mut buffer = AlignedBuf::new(offset, alignment.mem);
            assert_eq!(buffer.as_mut_slice().as_ptr() as usize % mem, 0);
            assert!(buffer.layout.align() >= std::mem::align_of::<usize>());
            assert_eq!(buffer.layout.size(), offset);
        }
        Ok(())
    }

    #[test]
    fn sector_plans_cover_boundaries_duplicates_and_read_caps() {
        for offset_align in [512, 4096] {
            let offsets = [
                0,
                1,
                offset_align as u64 - 1,
                offset_align as u64,
                MAX_READ_BYTES as u64 - 1,
                MAX_READ_BYTES as u64,
                1,
            ];
            let plan = plan_reads(&offsets, ROW_BYTES, offset_align, MAX_READ_BYTES);
            check_plan(&plan, &offsets, offset_align, MAX_READ_BYTES);
            let offsets: Vec<_> = (0..1024).map(|i| (i * offset_align + 1) as u64).collect();
            let plan = plan_reads(&offsets, ROW_BYTES, offset_align, MAX_READ_BYTES);
            check_plan(&plan, &offsets, offset_align, MAX_READ_BYTES);
            assert!(plan.reads.iter().any(|read| read.len == MAX_READ_BYTES));
            let largest_row = MAX_READ_BYTES - offset_align + 1;
            assert_eq!(row_span(largest_row, offset_align), MAX_READ_BYTES);
            assert!(row_span(largest_row + 1, offset_align) > MAX_READ_BYTES);
        }
    }

    #[test]
    fn random_sector_plans_extract_original_bytes() -> Result<()> {
        const FILE_BYTES: usize = 512 * 1024;
        let content: Vec<_> = (0..FILE_BYTES).map(|i| (i % 251) as u8).collect();
        let mut next = lcg(127);
        for offset_align in [512, 4096] {
            for _ in 0..50 {
                let offsets: Vec<_> = (0..300)
                    .map(|_| next() % (FILE_BYTES - ROW_BYTES) as u64)
                    .collect();
                let plan = plan_reads(&offsets, ROW_BYTES, offset_align, MAX_READ_BYTES);
                check_plan(&plan, &offsets, offset_align, MAX_READ_BYTES);
                for read in &plan.reads {
                    let start = read.start as usize;
                    copy_out(
                        &plan,
                        read,
                        &offsets,
                        ROW_BYTES,
                        &content[start..start + read.len],
                        |index, row| {
                            let offset = offsets[index] as usize;
                            assert_eq!(row, &content[offset..offset + ROW_BYTES]);
                        },
                    )?;
                }
            }
        }
        Ok(())
    }

    #[test]
    fn scattered_iq4nl_rows_submit_file_sectors_instead_of_pages() {
        const ROWS: usize = 256;
        let offsets: Vec<_> = (0..ROWS)
            .map(|i| (i * (MAX_READ_BYTES + ROW_BYTES)) as u64)
            .collect();
        for (alignment, expected) in [(512, 640), (4096, 4224)] {
            let plan = plan_reads(&offsets, ROW_BYTES, alignment, MAX_READ_BYTES);
            assert_eq!(plan.reads.len(), ROWS);
            assert_eq!(
                plan.reads.iter().map(|read| read.len).sum::<usize>(),
                ROWS * expected
            );
        }
    }

    #[test]
    fn short_reads_resume_when_both_alignment_requirements_hold() -> Result<()> {
        let alignment = DioAlignment::reported(true, 4, 512)?;
        let mut buffer = AlignedBuf::new(2048, alignment.mem);
        let mut calls = 0;
        let filled = read_full_with(
            512,
            buffer.as_mut_slice(),
            Some(alignment),
            |buf, offset| {
                assert_eq!(offset % 512, 0);
                assert_eq!(buf.len() % 512, 0);
                assert_eq!(buf.as_ptr() as usize % alignment.mem, 0);
                calls += 1;
                if calls == 2 {
                    return Err(std::io::Error::from(ErrorKind::Interrupted));
                }
                buf[..512].fill(17);
                Ok(512)
            },
            |_| panic!("aligned short reads can resume"),
        )?;
        assert_eq!(filled, 2048);
        assert_eq!(calls, 5);
        assert!(buffer.as_mut_slice().iter().all(|&value| value == 17));
        Ok(())
    }

    #[test]
    fn short_direct_reads_do_not_resume_with_a_misaligned_address_or_offset() -> Result<()> {
        for (mem, offset) in [(4096, 512), (512, 4096)] {
            let alignment = DioAlignment::reported(true, mem, offset)?;
            let mut buffer = AlignedBuf::new(8192, alignment.mem);
            let mut calls = 0;
            let result = read_full_with(
                0,
                buffer.as_mut_slice(),
                Some(alignment),
                |_, _| {
                    calls += 1;
                    Ok(512)
                },
                |_| Ok(false),
            );
            assert!(result.unwrap_err().to_string().contains("cannot resume"));
            assert_eq!(calls, 1);
        }
        Ok(())
    }

    #[test]
    fn unaligned_direct_tail_is_returned_only_at_eof() -> Result<()> {
        for (mem, offset) in [(4, 512), (4096, 512), (4096, 4096)] {
            let alignment = DioAlignment::reported(true, mem, offset)?;
            let mut buffer = AlignedBuf::new(8192, alignment.mem);
            let filled = read_full_with(
                0,
                buffer.as_mut_slice(),
                Some(alignment),
                |buf, _| {
                    buf[..333].fill(23);
                    Ok(333)
                },
                |position| Ok(position == 333),
            )?;
            assert_eq!(filled, 333);
            assert!(buffer.as_mut_slice()[..filled]
                .iter()
                .all(|&value| value == 23));
        }
        Ok(())
    }

    #[test]
    fn buffered_short_reads_have_no_direct_alignment_constraint() -> Result<()> {
        let mut buffer = [0; 21];
        let filled = read_full_with(
            3,
            &mut buffer,
            None,
            |buf, _| {
                buf[..7].fill(31);
                Ok(7)
            },
            |_| panic!("buffered reads do not check direct alignment"),
        )?;
        assert_eq!(filled, buffer.len());
        assert_eq!(buffer, [31; 21]);
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_direct_file_rows_and_unaligned_tail_match_buffered_bytes() -> Result<()> {
        use std::os::fd::AsRawFd;

        let content: Vec<_> = (0..2 * MAX_READ_BYTES + 333)
            .map(|i| (i % 251) as u8)
            .collect();
        let mut file = tempfile::NamedTempFile::new()?;
        file.write_all(&content)?;
        file.as_file().sync_all()?;
        let (direct, alignment) = open_direct(file.path(), 512)?;
        // Safety: fcntl only queries flags of this live fd.
        let flags = unsafe { libc::fcntl(direct.as_raw_fd(), libc::F_GETFL) };
        assert_ne!(flags & libc::O_DIRECT, 0);
        let reader = BlockReader::with_cache_rows(file.path(), 512, 4, ROW_BYTES, 16)?;
        assert_eq!(reader.row_path(), RowPath::Direct);
        assert_eq!(reader.alignment(), alignment);
        let offsets = vec![0, 511, 512, 4095, (content.len() - ROW_BYTES) as u64, 511];
        let mut dst = vec![0; offsets.len() * ROW_BYTES];
        reader.read_rows(offsets.clone(), &mut dst)?;
        for (index, &offset) in offsets.iter().enumerate() {
            assert_eq!(
                &dst[index * ROW_BYTES..(index + 1) * ROW_BYTES],
                &content[offset as usize..offset as usize + ROW_BYTES]
            );
        }
        let cold = reader.cache_stats();
        reader.read_rows(offsets, &mut dst)?;
        assert_eq!(reader.cache_stats().read_bytes, cold.read_bytes);
        assert!(reader
            .read_rows(vec![content.len() as u64 - 10], &mut [0; ROW_BYTES])
            .is_err());
        Ok(())
    }

    #[test]
    fn cache_capacity_includes_fixed_index_and_lru_storage() {
        for row_bytes in [18, ROW_BYTES, 576] {
            let capacity = RowCache::capacity_for(row_bytes);
            let cache = RowCache::new(row_bytes, capacity);
            assert!(capacity.is_power_of_two());
            assert!(cache.allocated_bytes() <= ROW_CACHE_BUDGET_BYTES);
            let next = capacity * 2 * (row_bytes + std::mem::size_of::<CacheEntry>() + 8);
            assert!(next > ROW_CACHE_BUDGET_BYTES);
        }
        let cache = RowCache::new(ROW_BYTES, RowCache::capacity_for(ROW_BYTES));
        assert_eq!(cache.entries.len(), 524_288);
        assert_eq!(cache.data.len(), 72 * 1024 * 1024);
    }

    #[test]
    fn open_with_budget_bounds_allocated_bytes_and_rejects_tiny_budgets() -> Result<()> {
        let content: Vec<u8> = (0..4 * DIRECT_BLOCK).map(|i| (i % 251) as u8).collect();
        let mut file = tempfile::NamedTempFile::new()?;
        file.write_all(&content)?;
        file.flush()?;
        let custom_budget = 64 * 1024;
        let reader = BlockReader::open_with_budget(file.path(), 0, 2, ROW_BYTES, custom_budget)?;
        let stats = reader.cache_stats();
        assert!(stats.capacity.is_power_of_two() && stats.capacity >= 1);
        assert!(stats.allocated_bytes <= custom_budget);
        assert!(BlockReader::open_with_budget(file.path(), 0, 2, ROW_BYTES, 32).is_err());
        assert!(
            BlockReader::open_with_budget(file.path(), 0, 0, ROW_BYTES, custom_budget).is_err()
        );
        Ok(())
    }

    #[test]
    fn fixed_lru_matches_a_reference_through_hits_and_evictions() {
        const CAPACITY: usize = 8;
        let mut cache = RowCache::new(ROW_BYTES, CAPACITY);
        let bytes = cache.allocated_bytes();
        let mut reference = VecDeque::new();
        let mut next = lcg(41);
        for _ in 0..2000 {
            let key = next() % 32;
            let row = [key as u8; ROW_BYTES];
            let found = reference.iter().position(|(offset, _)| *offset == key);
            if next().is_multiple_of(3) {
                let mut dst = [0; ROW_BYTES];
                assert_eq!(cache.get(key, &mut dst), found.is_some());
                if let Some(index) = found {
                    let entry = reference.remove(index).unwrap();
                    reference.push_front(entry);
                    assert_eq!(dst, row);
                }
            } else {
                cache.insert(key, &row);
                if let Some(index) = found {
                    reference.remove(index);
                } else if reference.len() == CAPACITY {
                    reference.pop_back();
                }
                reference.push_front((key, row));
            }
            assert_eq!(cache.len, reference.len());
            assert_eq!(cache.allocated_bytes(), bytes);
            let mut index = cache.head;
            for &(key, _) in &reference {
                assert_ne!(index, NO_ENTRY);
                assert_eq!(cache.entries[index as usize].offset, key);
                index = cache.entries[index as usize].next;
            }
            assert_eq!(index, NO_ENTRY);
        }
        let mut single = RowCache::new(ROW_BYTES, 1);
        single.insert(0, &[1; ROW_BYTES]);
        single.insert(1, &[2; ROW_BYTES]);
        assert!(!single.get(0, &mut [0; ROW_BYTES]));
        assert!(single.get(1, &mut [0; ROW_BYTES]));
    }

    #[test]
    fn duplicate_misses_are_read_once_and_later_batches_do_no_io() -> Result<()> {
        let content: Vec<u8> = (0..16 * DIRECT_BLOCK).map(|i| (i % 251) as u8).collect();
        let mut file = tempfile::NamedTempFile::new()?;
        file.write_all(&content)?;
        file.flush()?;
        let reader = BlockReader::with_cache_rows(file.path(), 0, 3, ROW_BYTES, 8)?;
        let offsets = vec![4090, 11 * 4096 + 22, 4090, 0, 11 * 4096 + 22, 0];
        let mut dst = vec![0; offsets.len() * ROW_BYTES];
        reader.read_rows(offsets.clone(), &mut dst)?;
        for (i, &offset) in offsets.iter().enumerate() {
            assert_eq!(
                &dst[i * ROW_BYTES..(i + 1) * ROW_BYTES],
                &content[offset as usize..offset as usize + ROW_BYTES]
            );
        }
        let cold = reader.cache_stats();
        assert_eq!((cold.hits, cold.misses, cold.unique_misses), (0, 6, 3));
        let plan = plan_reads(
            &[0, 4090, 11 * 4096 + 22],
            ROW_BYTES,
            reader.alignment().offset,
            MAX_READ_BYTES,
        );
        assert_eq!(cold.read_ops, plan.reads.len() as u64);
        assert_eq!(
            cold.read_bytes,
            plan.reads.iter().map(|read| read.len as u64).sum::<u64>()
        );
        assert_eq!(cold.rows, 3);
        reader.read_rows(offsets, &mut dst)?;
        let warm = reader.cache_stats();
        assert_eq!((warm.hits, warm.misses, warm.unique_misses), (6, 6, 3));
        assert_eq!(
            (warm.read_ops, warm.read_bytes),
            (cold.read_ops, cold.read_bytes)
        );
        Ok(())
    }

    #[test]
    fn mixed_hits_and_duplicate_misses_survive_a_full_cache() -> Result<()> {
        let content: Vec<u8> = (0..8 * DIRECT_BLOCK).map(|i| (i % 251) as u8).collect();
        let mut file = tempfile::NamedTempFile::new()?;
        file.write_all(&content)?;
        file.flush()?;
        let reader = BlockReader::with_cache_rows(file.path(), 0, 2, ROW_BYTES, 2)?;
        reader.read_rows(vec![0, 4096], &mut [0; 2 * ROW_BYTES])?;
        reader.read_rows(vec![0], &mut [0; ROW_BYTES])?;
        let mut dst = [0; 3 * ROW_BYTES];
        reader.read_rows(vec![8192, 0, 8192], &mut dst)?;
        assert_eq!(&dst[..ROW_BYTES], &content[8192..8192 + ROW_BYTES]);
        assert_eq!(&dst[ROW_BYTES..2 * ROW_BYTES], &content[..ROW_BYTES]);
        assert_eq!(&dst[2 * ROW_BYTES..], &content[8192..8192 + ROW_BYTES]);
        let before = reader.cache_stats();
        reader.read_rows(vec![8192, 0], &mut [0; 2 * ROW_BYTES])?;
        let after = reader.cache_stats();
        assert_eq!(before.read_bytes, after.read_bytes);
        assert_eq!(after.rows, 2);
        reader.read_rows(vec![4096], &mut [0; ROW_BYTES])?;
        assert!(reader.cache_stats().read_bytes > after.read_bytes);
        Ok(())
    }

    #[test]
    fn a_failed_batch_does_not_cache_partial_rows() -> Result<()> {
        let content = vec![9; DIRECT_BLOCK];
        let mut file = tempfile::NamedTempFile::new()?;
        file.write_all(&content)?;
        file.flush()?;
        let reader = BlockReader::with_cache_rows(file.path(), 0, 2, ROW_BYTES, 4)?;
        assert!(reader
            .read_rows(vec![0, DIRECT_BLOCK as u64], &mut [0; 2 * ROW_BYTES])
            .is_err());
        assert_eq!(reader.cache_stats().rows, 0);
        let before = reader.cache_stats().read_bytes;
        let mut dst = [0; ROW_BYTES];
        reader.read_rows(vec![0], &mut dst)?;
        assert_eq!(dst, [9; ROW_BYTES]);
        assert!(reader.cache_stats().read_bytes > before);
        Ok(())
    }

    #[test]
    fn the_pool_reads_scattered_rows_of_a_file_exactly() -> Result<()> {
        const WORKERS: usize = 4;
        let mut next = lcg(29);
        let content: Vec<u8> = (0..50 * DIRECT_BLOCK + 333).map(|_| next() as u8).collect();
        let mut file = tempfile::NamedTempFile::new()?;
        file.write_all(&content)?;
        file.flush()?;
        let reader = BlockReader::with_cache_rows(file.path(), 0, WORKERS, ROW_BYTES, 1024)?;
        #[cfg(target_os = "linux")]
        assert_eq!(reader.row_path(), RowPath::Direct);
        let last = (content.len() - ROW_BYTES) as u64;
        for batch in [1usize, 7, 48, 500] {
            let mut offsets: Vec<u64> = (0..batch).map(|_| next() % (last + 1)).collect();
            offsets[0] = last;
            if batch > 2 {
                offsets[1] = offsets[2];
            }
            let mut dst = vec![0u8; batch * ROW_BYTES];
            reader.read_rows(offsets.clone(), &mut dst)?;
            for (i, &offset) in offsets.iter().enumerate() {
                let at = offset as usize;
                assert_eq!(
                    dst[i * ROW_BYTES..(i + 1) * ROW_BYTES],
                    content[at..at + ROW_BYTES],
                    "batch {batch} row {i} at {offset} via {}",
                    reader.row_path()
                );
            }
        }
        let mut dst = vec![0u8; ROW_BYTES];
        assert!(reader
            .read_rows(vec![content.len() as u64 - 10], &mut dst)
            .is_err());
        assert!(reader.read_rows(vec![0, 1], &mut dst).is_err());
        Ok(())
    }

    #[test]
    fn concurrent_batches_share_the_pool() -> Result<()> {
        let content: Vec<u8> = (0..20 * DIRECT_BLOCK).map(|i| (i % 253) as u8).collect();
        let mut file = tempfile::NamedTempFile::new()?;
        file.write_all(&content)?;
        file.flush()?;
        let reader = BlockReader::with_cache_rows(file.path(), 0, 3, ROW_BYTES, 16)?;
        #[cfg(target_os = "linux")]
        assert_eq!(reader.row_path(), RowPath::Direct);
        std::thread::scope(|scope| {
            for t in 0..4u64 {
                let (reader, content) = (&reader, &content);
                scope.spawn(move || {
                    for round in 0..12 {
                        let offsets: Vec<u64> = (0..64)
                            .map(|i| (i * 977 + t * 131 + round * 59) % 80_000)
                            .collect();
                        let mut dst = vec![0u8; offsets.len() * ROW_BYTES];
                        reader.read_rows(offsets.clone(), &mut dst).unwrap();
                        for (i, &offset) in offsets.iter().enumerate() {
                            let at = offset as usize;
                            assert_eq!(
                                dst[i * ROW_BYTES..(i + 1) * ROW_BYTES],
                                content[at..at + ROW_BYTES]
                            );
                        }
                    }
                });
            }
        });
        assert_eq!(reader.cache_stats().rows, 16);
        Ok(())
    }

    #[test]
    fn many_batches_through_few_workers_and_a_clean_shutdown() -> Result<()> {
        const WORKERS: usize = 2;
        let content: Vec<u8> = (0..8 * DIRECT_BLOCK)
            .map(|i| (i * 13 % 241) as u8)
            .collect();
        let mut file = tempfile::NamedTempFile::new()?;
        file.write_all(&content)?;
        file.flush()?;
        let reader = BlockReader::with_cache_rows(file.path(), 0, WORKERS, ROW_BYTES, 1024)?;
        for round in 0..200u64 {
            let offsets: Vec<u64> = (0..1 + round % 5)
                .map(|i| (round * 389 + i * 4099) % (content.len() - ROW_BYTES) as u64)
                .collect();
            let mut dst = vec![0u8; offsets.len() * ROW_BYTES];
            reader.read_rows(offsets.clone(), &mut dst)?;
            for (i, &offset) in offsets.iter().enumerate() {
                let at = offset as usize;
                assert_eq!(
                    dst[i * ROW_BYTES..(i + 1) * ROW_BYTES],
                    content[at..at + ROW_BYTES]
                );
            }
        }
        reader.read_rows(Vec::new(), &mut [])?;
        drop(reader);
        Ok(())
    }

    #[test]
    fn read_rows_strided_interleaves_rows_and_preserves_cache_and_duplicates() -> Result<()> {
        const STRIDE: usize = ROW_BYTES + 23;
        const TAIL_PAD: usize = 17;
        const SENTINEL_COLD: u8 = 0xAA;
        const SENTINEL_WARM: u8 = 0x55;
        let content: Vec<u8> = (0..12 * DIRECT_BLOCK)
            .map(|i| ((i * 11) % 251) as u8)
            .collect();
        let mut file = tempfile::NamedTempFile::new()?;
        file.write_all(&content)?;
        file.flush()?;
        let reader = BlockReader::with_cache_rows(file.path(), 0, 3, ROW_BYTES, 8)?;

        assert!(reader
            .read_rows_strided(&[0], &mut [0u8; STRIDE], ROW_BYTES - 1)
            .is_err());
        assert!(reader
            .read_rows_strided(&[0, 4096], &mut [0u8; STRIDE + 10], STRIDE)
            .is_err());

        let cold_offsets = [4090u64, 9 * 4096 + 13, 4090, 0, 9 * 4096 + 13, 128];
        let mut dst = vec![SENTINEL_COLD; cold_offsets.len() * STRIDE + TAIL_PAD];
        reader.read_rows_strided(&cold_offsets, &mut dst, STRIDE)?;
        for (i, &offset) in cold_offsets.iter().enumerate() {
            let base = i * STRIDE;
            assert_eq!(
                &dst[base..base + ROW_BYTES],
                &content[offset as usize..offset as usize + ROW_BYTES]
            );
            assert!(dst[base + ROW_BYTES..base + STRIDE]
                .iter()
                .all(|&b| b == SENTINEL_COLD));
        }
        assert!(dst[cold_offsets.len() * STRIDE..]
            .iter()
            .all(|&b| b == SENTINEL_COLD));
        let after_cold = reader.cache_stats();
        assert_eq!(
            (after_cold.hits, after_cold.misses, after_cold.unique_misses),
            (0, 6, 4)
        );

        let mixed_offsets = [0u64, 5 * 4096 + 7, 4090, 5 * 4096 + 7, 128, 0];
        let mut warm_dst = vec![SENTINEL_WARM; mixed_offsets.len() * STRIDE];
        reader.read_rows_strided(&mixed_offsets, &mut warm_dst, STRIDE)?;
        for (i, &offset) in mixed_offsets.iter().enumerate() {
            let base = i * STRIDE;
            assert_eq!(
                &warm_dst[base..base + ROW_BYTES],
                &content[offset as usize..offset as usize + ROW_BYTES]
            );
            assert!(warm_dst[base + ROW_BYTES..base + STRIDE]
                .iter()
                .all(|&b| b == SENTINEL_WARM));
        }
        let after_mixed = reader.cache_stats();
        assert_eq!(
            (
                after_mixed.hits,
                after_mixed.misses,
                after_mixed.unique_misses
            ),
            (4, 8, 5)
        );
        reader.read_rows_strided(&[], &mut [], STRIDE)?;
        Ok(())
    }

    #[test]
    fn pair_split_reads_exact_half_disk_rows_and_survives_multi_gen_and_errors() -> Result<()> {
        const STRIDE: usize = ROW_BYTES + 19;
        const SENTINEL: u8 = 0xCC;
        const MAX_HALF: usize = 16;
        // Put each test row in its own 4 KiB block so read_ops == unique disk rows read.
        const TOTAL_BLOCKS: usize = 48;
        let mut next = lcg(911);
        let content: Vec<u8> = (0..TOTAL_BLOCKS * DIRECT_BLOCK)
            .map(|_| next() as u8)
            .collect();
        let mut file = tempfile::NamedTempFile::new()?;
        file.write_all(&content)?;
        file.flush()?;

        let shared_cache = SharedRowCache::new_in_process(ROW_BYTES, 128 * 1024)?;
        let (p0, p1) = PairHandoff::new_in_process_pair(ROW_BYTES, MAX_HALF)?;
        let r0 = BlockReader::open_with_config(
            file.path(),
            0,
            BlockReaderConfig {
                workers: 2,
                row_bytes: ROW_BYTES,
                budget_bytes: 0,
                io_mode: IoMode::Direct,
                shared_cache: Some(shared_cache.clone()),
                pair_handoff: Some(p0),
            },
        )?;
        let r1 = BlockReader::open_with_config(
            file.path(),
            0,
            BlockReaderConfig {
                workers: 2,
                row_bytes: ROW_BYTES,
                budget_bytes: 0,
                io_mode: IoMode::Direct,
                shared_cache: Some(shared_cache.clone()),
                pair_handoff: Some(p1),
            },
        )?;

        // Cold pass: 15 unique offsets with duplicates, strided destination with sentinel pad.
        let cold_offsets: Vec<u64> = vec![
            14 * 4096,
            0,
            7 * 4096,
            14 * 4096,
            2 * 4096,
            5 * 4096,
            9 * 4096,
            11 * 4096,
            1 * 4096,
            3 * 4096,
            4 * 4096,
            6 * 4096,
            8 * 4096,
            10 * 4096,
            12 * 4096,
            13 * 4096,
            7 * 4096,
            0,
        ];
        let (d0, d1) = std::thread::scope(|scope| {
            let h0 = scope.spawn(|| -> Result<Vec<u8>> {
                let mut dst = vec![SENTINEL; cold_offsets.len() * STRIDE];
                r0.read_rows_strided(&cold_offsets, &mut dst, STRIDE)?;
                Ok(dst)
            });
            let h1 = scope.spawn(|| -> Result<Vec<u8>> {
                let mut dst = vec![SENTINEL; cold_offsets.len() * STRIDE];
                r1.read_rows_strided(&cold_offsets, &mut dst, STRIDE)?;
                Ok(dst)
            });
            (h0.join().unwrap(), h1.join().unwrap())
        });
        let (d0, d1) = (d0?, d1?);
        assert_eq!(d0, d1);
        for (i, &off) in cold_offsets.iter().enumerate() {
            let base = i * STRIDE;
            assert_eq!(
                &d0[base..base + ROW_BYTES],
                &content[off as usize..off as usize + ROW_BYTES]
            );
            assert!(d0[base + ROW_BYTES..base + STRIDE]
                .iter()
                .all(|&b| b == SENTINEL));
        }
        let s0 = r0.cache_stats();
        let s1 = r1.cache_stats();
        // 15 unique offsets split 7 + 8 across the two ranks with zero duplicate disk reads.
        assert_eq!(s0.unique_misses, 7);
        assert_eq!(s1.unique_misses, 8);
        assert_eq!(s0.unique_misses + s1.unique_misses, 15);
        assert_eq!(s0.rows, 15);

        // Warm pass hits SharedRowCache on both sides with zero additional disk I/O.
        let (w0, w1) = std::thread::scope(|scope| {
            let h0 = scope.spawn(|| -> Result<Vec<u8>> {
                let mut dst = vec![0u8; cold_offsets.len() * ROW_BYTES];
                r0.read_rows(cold_offsets.clone(), &mut dst)?;
                Ok(dst)
            });
            let h1 = scope.spawn(|| -> Result<Vec<u8>> {
                let mut dst = vec![0u8; cold_offsets.len() * ROW_BYTES];
                r1.read_rows(cold_offsets.clone(), &mut dst)?;
                Ok(dst)
            });
            (h0.join().unwrap(), h1.join().unwrap())
        });
        assert_eq!(w0?, w1?);
        assert_eq!(r0.cache_stats().read_ops, s0.read_ops);
        assert_eq!(r1.cache_stats().read_ops, s1.read_ops);

        // 40 back-to-back generations exercising double-buffer ring wrap-around + solo fallbacks.
        for round in 0..40usize {
            let count = match round {
                5 => 1,                 // unique < 2 -> solo fallback
                12 => 2 * MAX_HALF + 3, // unique > 2 * MAX_HALF -> solo fallback
                _ => 2 + (round * 7) % (2 * MAX_HALF - 1),
            };
            let offsets: Vec<u64> = (0..count)
                .map(|i| (((i + round) % TOTAL_BLOCKS) * DIRECT_BLOCK) as u64)
                .collect();
            let (a, b) = std::thread::scope(|scope| {
                let h0 = scope.spawn(|| -> Result<Vec<u8>> {
                    let mut dst = vec![0u8; offsets.len() * ROW_BYTES];
                    r0.read_rows(offsets.clone(), &mut dst)?;
                    Ok(dst)
                });
                let h1 = scope.spawn(|| -> Result<Vec<u8>> {
                    let mut dst = vec![0u8; offsets.len() * ROW_BYTES];
                    r1.read_rows(offsets.clone(), &mut dst)?;
                    Ok(dst)
                });
                (h0.join().unwrap(), h1.join().unwrap())
            });
            let (a, b) = (a?, b?);
            assert_eq!(a, b, "round {round}");
            for (i, &off) in offsets.iter().enumerate() {
                assert_eq!(
                    &a[i * ROW_BYTES..(i + 1) * ROW_BYTES],
                    &content[off as usize..off as usize + ROW_BYTES]
                );
            }
        }

        // Error propagation: EOF offset lies in side 1's half; both ranks return Err without hanging.
        let bad_offsets = vec![0u64, 4096, (content.len() - 10) as u64, 8192];
        let (e0, e1) = std::thread::scope(|scope| {
            let h0 = scope.spawn(|| {
                let mut dst = vec![0u8; bad_offsets.len() * ROW_BYTES];
                r0.read_rows(bad_offsets.clone(), &mut dst)
            });
            let h1 = scope.spawn(|| {
                let mut dst = vec![0u8; bad_offsets.len() * ROW_BYTES];
                r1.read_rows(bad_offsets.clone(), &mut dst)
            });
            (h0.join().unwrap(), h1.join().unwrap())
        });
        assert!(e0.is_err());
        assert!(e1.is_err());

        // Subsequent valid generation recovers cleanly in exact lockstep.
        let recovery = vec![0u64, 4096, 8192, 12288];
        let (ok0, ok1) = std::thread::scope(|scope| {
            let h0 = scope.spawn(|| -> Result<Vec<u8>> {
                let mut dst = vec![0u8; recovery.len() * ROW_BYTES];
                r0.read_rows(recovery.clone(), &mut dst)?;
                Ok(dst)
            });
            let h1 = scope.spawn(|| -> Result<Vec<u8>> {
                let mut dst = vec![0u8; recovery.len() * ROW_BYTES];
                r1.read_rows(recovery.clone(), &mut dst)?;
                Ok(dst)
            });
            (h0.join().unwrap(), h1.join().unwrap())
        });
        assert_eq!(ok0?, ok1?);
        Ok(())
    }

    #[test]
    fn pagecache_io_mode_uses_buffered_path_with_shared_cache() -> Result<()> {
        let content: Vec<u8> = (0..8 * DIRECT_BLOCK)
            .map(|i| (i * 17 % 251) as u8)
            .collect();
        let mut file = tempfile::NamedTempFile::new()?;
        file.write_all(&content)?;
        file.flush()?;

        let sc = SharedRowCache::new_in_process(ROW_BYTES, 64 * 1024)?;
        let reader = BlockReader::open_with_config(
            file.path(),
            0,
            BlockReaderConfig {
                workers: 2,
                row_bytes: ROW_BYTES,
                budget_bytes: 0,
                io_mode: IoMode::PageCache,
                shared_cache: Some(sc),
                pair_handoff: None,
            },
        )?;
        assert_eq!(reader.row_path(), RowPath::PageCache);

        let offsets = vec![0u64, 4090, 4 * 4096 + 7, 4090];
        let mut dst = vec![0u8; offsets.len() * ROW_BYTES];
        reader.read_rows(offsets.clone(), &mut dst)?;
        for (i, &off) in offsets.iter().enumerate() {
            assert_eq!(
                &dst[i * ROW_BYTES..(i + 1) * ROW_BYTES],
                &content[off as usize..off as usize + ROW_BYTES]
            );
        }
        let cold = reader.cache_stats();
        assert_eq!((cold.hits, cold.misses, cold.unique_misses), (0, 4, 3));
        reader.read_rows(offsets, &mut dst)?;
        let warm = reader.cache_stats();
        assert_eq!(
            (warm.hits, warm.misses, warm.read_ops),
            (4, 4, cold.read_ops)
        );
        Ok(())
    }
}
