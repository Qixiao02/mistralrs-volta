use std::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::time::{Duration, Instant};

use anyhow::{bail, ensure};

#[cfg(not(unix))]
use std::{
    collections::HashMap,
    sync::{Arc, Mutex, OnceLock},
};
#[cfg(unix)]
use {
    anyhow::Context,
    memmap2::MmapMut,
    std::{
        fs::OpenOptions,
        path::{Path, PathBuf},
        sync::atomic::AtomicUsize,
    },
};

pub const STEP_RING_SLOTS: usize = 64;
pub const STEP_RING_MAX_CANCELLED: usize = 16;
pub const MAX_STEP_READERS: usize = 16;

const STEP_RING_MASK: u64 = (STEP_RING_SLOTS - 1) as u64;
const STEP_MAGIC: u64 = 0x4d52_535f_5354_4550;
const STEP_VERSION: u32 = 1;
const STEP_PAGE_BYTES: usize = 16384;
const MAX_SESSION_LEN: usize = 64;
const REUSE_TIMEOUT_SECS: u64 = 30;
const OPEN_POLL_INTERVAL: Duration = Duration::from_millis(5);
const SPIN_ITERS: u32 = 512;
const YIELD_ITERS: u32 = 64;
const IDLE_SLEEP: Duration = Duration::from_micros(50);
const LIVENESS_POLL_INTERVAL: u32 = 200;
#[cfg(unix)]
const SHM_DIR: &str = "/dev/shm";

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepKind {
    Empty = 0,
    FastStep = 1,
    UdsFence = 2,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepMemoryOp {
    Probe = 1,
    Wash = 2,
}

impl StepMemoryOp {
    fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::Probe),
            2 => Some(Self::Wash),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StepEvent {
    FastStep {
        seq: u64,
        lookahead: bool,
        cancelled: Vec<usize>,
        memory_op: Option<StepMemoryOp>,
    },
    UdsFence {
        seq: u64,
    },
}

#[repr(C, align(64))]
struct StepRingHeader {
    magic: AtomicU64,
    #[allow(dead_code)]
    write_seq: AtomicU64,
    version: AtomicU32,
    creator_pid: AtomicU32,
    expected_readers: AtomicU32,
    readers_attached: AtomicU32,
    closed: AtomicU32,
    _pad: [u8; 28],
}

#[repr(C, align(64))]
struct ReaderProgressSlot {
    seq: AtomicU64,
    pid: AtomicU32,
    _pad: [u8; 52],
}

#[repr(C, align(64))]
struct StepSlot {
    seq: AtomicU64,
    kind: AtomicU8,
    lookahead: AtomicU8,
    memory_op: AtomicU8,
    active_ram_kind: AtomicU8,
    cancelled_len: AtomicU8,
    _pad: [u8; 3],
    active_ram_seq: AtomicU64,
    cancelled: [AtomicU64; STEP_RING_MAX_CANCELLED],
    _tail_pad: [u8; 40],
}

#[repr(C, align(64))]
struct StepPage {
    header: StepRingHeader,
    readers: [ReaderProgressSlot; MAX_STEP_READERS],
    slots: [StepSlot; STEP_RING_SLOTS],
}

const _: () = assert!(std::mem::size_of::<StepRingHeader>() == 64);
const _: () = assert!(std::mem::size_of::<ReaderProgressSlot>() == 64);
const _: () = assert!(std::mem::size_of::<StepSlot>() == 192);
const _: () = assert!(std::mem::size_of::<StepPage>() <= STEP_PAGE_BYTES);

impl StepPage {
    #[cfg(not(unix))]
    fn new_initialized(expected_readers: usize, creator_pid: u32) -> Self {
        Self {
            header: StepRingHeader {
                magic: AtomicU64::new(STEP_MAGIC),
                write_seq: AtomicU64::new(0),
                version: AtomicU32::new(STEP_VERSION),
                creator_pid: AtomicU32::new(creator_pid),
                expected_readers: AtomicU32::new(expected_readers as u32),
                readers_attached: AtomicU32::new(0),
                closed: AtomicU32::new(0),
                _pad: [0; 28],
            },
            readers: std::array::from_fn(|_| ReaderProgressSlot {
                seq: AtomicU64::new(0),
                pid: AtomicU32::new(0),
                _pad: [0; 52],
            }),
            slots: std::array::from_fn(|_| StepSlot {
                seq: AtomicU64::new(0),
                kind: AtomicU8::new(StepKind::Empty as u8),
                lookahead: AtomicU8::new(0),
                memory_op: AtomicU8::new(0),
                active_ram_kind: AtomicU8::new(0),
                cancelled_len: AtomicU8::new(0),
                _pad: [0; 3],
                active_ram_seq: AtomicU64::new(0),
                cancelled: std::array::from_fn(|_| AtomicU64::new(0)),
                _tail_pad: [0; 40],
            }),
        }
    }
}

enum StepBacking {
    #[cfg(unix)]
    SharedUnix {
        map: MmapMut,
        cleanup_path: Option<PathBuf>,
    },
    #[cfg(not(unix))]
    SharedInProcess {
        page: Arc<StepPage>,
        session_key: Option<String>,
    },
}

impl StepBacking {
    fn page(&self) -> &StepPage {
        match self {
            #[cfg(unix)]
            Self::SharedUnix { map, .. } => {
                // Safety: map is at least STEP_PAGE_BYTES and page-aligned, accessed only via atomics.
                unsafe { &*(map.as_ptr().cast::<StepPage>()) }
            }
            #[cfg(not(unix))]
            Self::SharedInProcess { page, .. } => page.as_ref(),
        }
    }
}

pub struct StepRingWriter {
    backing: StepBacking,
    next_seq: u64,
    cached_min_read: u64,
}

impl StepRingWriter {
    pub fn create(session: &str, expected_readers: usize) -> anyhow::Result<Self> {
        ensure!(
            expected_readers <= MAX_STEP_READERS,
            "step ring expected_readers {expected_readers} exceeds {MAX_STEP_READERS}"
        );
        let sanitized = sanitize_session(session);
        let pid = std::process::id();
        #[cfg(unix)]
        let backing = create_unix(&sanitized, expected_readers, pid)?;
        #[cfg(not(unix))]
        let backing = create_in_process(&sanitized, expected_readers, pid);

        Ok(Self {
            backing,
            next_seq: 1,
            cached_min_read: 0,
        })
    }

    pub fn all_readers_attached(&self) -> bool {
        let page = self.backing.page();
        page.header.readers_attached.load(Ordering::Acquire)
            >= page.header.expected_readers.load(Ordering::Relaxed)
    }

    pub fn publish_fast_step(
        &mut self,
        seq: u64,
        lookahead: bool,
        cancelled: &[usize],
        memory_op: Option<StepMemoryOp>,
    ) -> anyhow::Result<()> {
        ensure!(
            seq > 0 && seq == self.next_seq,
            "step ring fast seq {seq} out of order (expected {})",
            self.next_seq
        );
        ensure!(
            cancelled.len() <= STEP_RING_MAX_CANCELLED,
            "step ring fast step cancelled len {} exceeds {STEP_RING_MAX_CANCELLED}",
            cancelled.len()
        );
        self.wait_for_slot_reuse(seq)?;

        let page = self.backing.page();
        let slot = &page.slots[((seq - 1) & STEP_RING_MASK) as usize];
        slot.kind.store(StepKind::FastStep as u8, Ordering::Relaxed);
        slot.lookahead.store(u8::from(lookahead), Ordering::Relaxed);
        slot.memory_op
            .store(memory_op.map_or(0, |op| op as u8), Ordering::Relaxed);
        slot.active_ram_kind.store(0, Ordering::Relaxed);
        slot.active_ram_seq.store(0, Ordering::Relaxed);
        slot.cancelled_len
            .store(cancelled.len() as u8, Ordering::Relaxed);
        for (idx, &id) in cancelled.iter().enumerate() {
            slot.cancelled[idx].store(id as u64, Ordering::Relaxed);
        }
        slot.seq.store(seq, Ordering::Release);
        page.header.write_seq.store(seq, Ordering::Release);
        self.next_seq = seq + 1;
        Ok(())
    }

    pub fn publish_uds_fence(&mut self, seq: u64) -> anyhow::Result<()> {
        ensure!(
            seq > 0 && seq == self.next_seq,
            "step ring fence seq {seq} out of order (expected {})",
            self.next_seq
        );
        self.wait_for_slot_reuse(seq)?;

        let page = self.backing.page();
        let slot = &page.slots[((seq - 1) & STEP_RING_MASK) as usize];
        slot.kind.store(StepKind::UdsFence as u8, Ordering::Relaxed);
        slot.lookahead.store(0, Ordering::Relaxed);
        slot.memory_op.store(0, Ordering::Relaxed);
        slot.active_ram_kind.store(0, Ordering::Relaxed);
        slot.active_ram_seq.store(0, Ordering::Relaxed);
        slot.cancelled_len.store(0, Ordering::Relaxed);
        slot.seq.store(seq, Ordering::Release);
        page.header.write_seq.store(seq, Ordering::Release);
        self.next_seq = seq + 1;
        Ok(())
    }

    fn wait_for_slot_reuse(&mut self, seq: u64) -> anyhow::Result<()> {
        if seq.saturating_sub(self.cached_min_read) <= STEP_RING_SLOTS as u64 {
            return Ok(());
        }
        let page = self.backing.page();
        let deadline = Instant::now() + Duration::from_secs(REUSE_TIMEOUT_SECS);
        let mut spins: u32 = 0;
        loop {
            let attached = (page.header.readers_attached.load(Ordering::Acquire) as usize)
                .min(MAX_STEP_READERS);
            let min_read = if attached == 0 {
                seq
            } else {
                let mut m = u64::MAX;
                for reader_idx in 0..attached {
                    #[cfg(unix)]
                    {
                        let r_pid = page.readers[reader_idx].pid.load(Ordering::Acquire);
                        if r_pid != 0 && !super::shm::pid_alive(r_pid) {
                            let r_seq = page.readers[reader_idx].seq.load(Ordering::Acquire);
                            if seq.saturating_sub(r_seq) > STEP_RING_SLOTS as u64 {
                                bail!(
                                    "step ring consumer {reader_idx} (pid {r_pid}) exited at seq {r_seq}"
                                );
                            }
                        }
                    }
                    m = m.min(page.readers[reader_idx].seq.load(Ordering::Acquire));
                }
                m
            };
            self.cached_min_read = min_read;
            if seq.saturating_sub(min_read) <= STEP_RING_SLOTS as u64 {
                return Ok(());
            }
            if Instant::now() >= deadline {
                bail!(
                    "step ring timed out waiting for consumers to drain before seq {seq} (min_read={min_read})"
                );
            }
            if spins < SPIN_ITERS {
                std::hint::spin_loop();
            } else if spins < SPIN_ITERS + YIELD_ITERS {
                std::thread::yield_now();
            } else {
                std::thread::sleep(IDLE_SLEEP);
            }
            spins = spins.saturating_add(1);
        }
    }
}

impl Drop for StepRingWriter {
    fn drop(&mut self) {
        self.backing
            .page()
            .header
            .closed
            .store(1, Ordering::Release);
        match &self.backing {
            #[cfg(unix)]
            StepBacking::SharedUnix { cleanup_path, .. } => {
                if let Some(path) = cleanup_path {
                    let _ = std::fs::remove_file(path);
                }
            }
            #[cfg(not(unix))]
            StepBacking::SharedInProcess { page, session_key } => {
                if let Some(key) = session_key {
                    if let Ok(mut guard) = in_process_registry().lock() {
                        if guard
                            .get(key)
                            .is_some_and(|existing| Arc::ptr_eq(existing, page))
                        {
                            guard.remove(key);
                        }
                    }
                }
            }
        }
    }
}

pub struct StepRingReader {
    backing: StepBacking,
    reader_idx: usize,
    next_seq: u64,
    creator_pid: u32,
}

impl StepRingReader {
    pub fn try_open(session: &str) -> anyhow::Result<Option<Self>> {
        let sanitized = sanitize_session(session);
        let pid = std::process::id();
        #[cfg(unix)]
        {
            let path = step_shm_path(&sanitized);
            try_attach_unix(&path, pid)
        }
        #[cfg(not(unix))]
        {
            try_attach_in_process(&sanitized, pid)
        }
    }

    pub fn open(session: &str) -> anyhow::Result<Self> {
        let start = Instant::now();
        loop {
            if let Some(reader) = Self::try_open(session)? {
                return Ok(reader);
            }
            if start.elapsed() > super::RENDEZVOUS_TIMEOUT {
                bail!("timed out waiting for step ring '{session}'");
            }
            std::thread::sleep(OPEN_POLL_INTERVAL);
        }
    }

    pub fn has_ready(&self) -> bool {
        let page = self.backing.page();
        let slot = &page.slots[((self.next_seq - 1) & STEP_RING_MASK) as usize];
        slot.seq.load(Ordering::Acquire) >= self.next_seq
    }

    pub fn creator_alive(&self) -> bool {
        #[cfg(unix)]
        {
            self.creator_pid != 0 && super::shm::pid_alive(self.creator_pid)
        }
        #[cfg(not(unix))]
        {
            let _ = self.creator_pid;
            self.backing.page().header.closed.load(Ordering::Acquire) == 0
        }
    }

    pub fn try_recv(&mut self) -> anyhow::Result<Option<StepEvent>> {
        let page = self.backing.page();
        let slot = &page.slots[((self.next_seq - 1) & STEP_RING_MASK) as usize];
        let seen = slot.seq.load(Ordering::Acquire);
        if seen < self.next_seq {
            return Ok(None);
        }
        if seen > self.next_seq {
            bail!(
                "step ring overrun: expected seq {}, saw {seen}",
                self.next_seq
            );
        }
        let raw_kind = slot.kind.load(Ordering::Relaxed);
        let event = match raw_kind {
            k if k == StepKind::FastStep as u8 => {
                let active_ram_kind = slot.active_ram_kind.load(Ordering::Relaxed);
                let _ = slot.active_ram_seq.load(Ordering::Relaxed);
                ensure!(
                    active_ram_kind == 0,
                    "unexpected active_ram_kind {active_ram_kind} in fast step at seq {seen}"
                );
                let lookahead = slot.lookahead.load(Ordering::Relaxed) != 0;
                let memory_op = StepMemoryOp::from_u8(slot.memory_op.load(Ordering::Relaxed));
                let len = slot.cancelled_len.load(Ordering::Relaxed) as usize;
                ensure!(
                    len <= STEP_RING_MAX_CANCELLED,
                    "corrupt step ring cancelled len {len}"
                );
                let mut cancelled = Vec::with_capacity(len);
                for idx in 0..len {
                    let raw = slot.cancelled[idx].load(Ordering::Relaxed);
                    cancelled.push(usize::try_from(raw)?);
                }
                StepEvent::FastStep {
                    seq: seen,
                    lookahead,
                    cancelled,
                    memory_op,
                }
            }
            k if k == StepKind::UdsFence as u8 => StepEvent::UdsFence { seq: seen },
            k if k == StepKind::Empty as u8 => {
                bail!("step ring slot unexpectedly empty at seq {seen}")
            }
            other => bail!("unknown step ring slot kind {other} at seq {seen}"),
        };
        page.readers[self.reader_idx]
            .seq
            .store(seen, Ordering::Release);
        self.next_seq = seen + 1;
        Ok(Some(event))
    }

    pub fn recv_with_abort(
        &mut self,
        mut abort_check: impl FnMut() -> Option<String>,
    ) -> anyhow::Result<StepEvent> {
        let mut spins: u32 = 0;
        let mut sleep_polls: u32 = 0;
        loop {
            if let Some(ev) = self.try_recv()? {
                return Ok(ev);
            }
            if let Some(reason) = abort_check() {
                bail!("{reason}");
            }
            if spins < SPIN_ITERS {
                std::hint::spin_loop();
                spins += 1;
            } else if spins < SPIN_ITERS + YIELD_ITERS {
                std::thread::yield_now();
                spins += 1;
            } else {
                std::thread::sleep(IDLE_SLEEP);
                sleep_polls = sleep_polls.wrapping_add(1);
                if sleep_polls % LIVENESS_POLL_INTERVAL == 0
                    && !self.creator_alive()
                    && !self.has_ready()
                {
                    bail!("step ring writer exited");
                }
            }
        }
    }
}

fn sanitize_session(session: &str) -> String {
    let mut out = String::with_capacity(session.len().min(MAX_SESSION_LEN));
    for b in session.bytes().take(MAX_SESSION_LEN) {
        if b.is_ascii_alphanumeric() || b == b'_' || b == b'-' {
            out.push(b as char);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        out.push_str("default");
    }
    out
}

fn claim_reader_slot(page: &StepPage, pid: u32) -> anyhow::Result<usize> {
    let mut cur = page.header.readers_attached.load(Ordering::Acquire);
    loop {
        if (cur as usize) >= MAX_STEP_READERS {
            bail!("step ring reader limit {MAX_STEP_READERS} reached");
        }
        match page.header.readers_attached.compare_exchange_weak(
            cur,
            cur + 1,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(idx) => {
                let slot = idx as usize;
                page.readers[slot].pid.store(pid, Ordering::Release);
                return Ok(slot);
            }
            Err(observed) => cur = observed,
        }
    }
}

#[cfg(unix)]
fn step_shm_path(sanitized_session: &str) -> PathBuf {
    let dir = Path::new(SHM_DIR);
    let root = if dir.is_dir() {
        dir.to_path_buf()
    } else {
        std::env::temp_dir()
    };
    root.join(format!("mistralrs_tp.{sanitized_session}.step"))
}

#[cfg(unix)]
fn create_unix(
    sanitized_session: &str,
    expected_readers: usize,
    pid: u32,
) -> anyhow::Result<StepBacking> {
    static TMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

    let path = step_shm_path(sanitized_session);
    let _ = std::fs::remove_file(&path);
    let nonce = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_path = path.with_extension(format!("step.tmp.{pid}.{nonce}"));
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&tmp_path)
        .with_context(|| format!("failed to create {}", tmp_path.display()))?;
    file.set_len(STEP_PAGE_BYTES as u64)
        .with_context(|| format!("failed to size {}", tmp_path.display()))?;
    // Safety: freshly created tmpfs file sized to STEP_PAGE_BYTES and accessed exclusively via atomics.
    let mut map = unsafe {
        MmapMut::map_mut(&file).with_context(|| format!("failed to mmap {}", tmp_path.display()))?
    };
    map.fill(0);
    {
        // Safety: map is zeroed, page-aligned, and at least size_of::<StepPage>().
        let page = unsafe { &*(map.as_ptr().cast::<StepPage>()) };
        page.header.version.store(STEP_VERSION, Ordering::Relaxed);
        page.header.creator_pid.store(pid, Ordering::Relaxed);
        page.header
            .expected_readers
            .store(expected_readers as u32, Ordering::Relaxed);
        page.header.closed.store(0, Ordering::Relaxed);
        page.header.magic.store(STEP_MAGIC, Ordering::Release);
    }
    if let Err(err) = std::fs::rename(&tmp_path, &path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err).with_context(|| {
            format!(
                "failed to publish step ring {} -> {}",
                tmp_path.display(),
                path.display()
            )
        });
    }
    Ok(StepBacking::SharedUnix {
        map,
        cleanup_path: Some(path),
    })
}

#[cfg(unix)]
fn try_attach_unix(path: &Path, pid: u32) -> anyhow::Result<Option<StepRingReader>> {
    let file = match OpenOptions::new().read(true).write(true).open(path) {
        Ok(file) => file,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(err.into()),
    };
    if file.metadata()?.len() < STEP_PAGE_BYTES as u64 {
        return Ok(None);
    }
    // Safety: shared step ring page accessed strictly via atomic primitives.
    let map = unsafe { MmapMut::map_mut(&file)? };
    if map.len() < STEP_PAGE_BYTES {
        return Ok(None);
    }
    let (reader_idx, creator_pid) = {
        // Safety: map length checked above and layout uses repr(C, align(64)).
        let page = unsafe { &*(map.as_ptr().cast::<StepPage>()) };
        if page.header.magic.load(Ordering::Acquire) != STEP_MAGIC
            || page.header.closed.load(Ordering::Acquire) != 0
            || page.header.version.load(Ordering::Relaxed) != STEP_VERSION
        {
            return Ok(None);
        }
        let creator_pid = page.header.creator_pid.load(Ordering::Relaxed);
        if creator_pid == 0 || !super::shm::pid_alive(creator_pid) {
            return Ok(None);
        }
        (claim_reader_slot(page, pid)?, creator_pid)
    };
    Ok(Some(StepRingReader {
        backing: StepBacking::SharedUnix {
            map,
            cleanup_path: None,
        },
        reader_idx,
        next_seq: 1,
        creator_pid,
    }))
}

#[cfg(not(unix))]
fn in_process_registry() -> &'static Mutex<HashMap<String, Arc<StepPage>>> {
    static REGISTRY: OnceLock<Mutex<HashMap<String, Arc<StepPage>>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

#[cfg(not(unix))]
fn create_in_process(sanitized_session: &str, expected_readers: usize, pid: u32) -> StepBacking {
    let page = Arc::new(StepPage::new_initialized(expected_readers, pid));
    in_process_registry()
        .lock()
        .expect("step ring registry poisoned")
        .insert(sanitized_session.to_string(), Arc::clone(&page));
    StepBacking::SharedInProcess {
        page,
        session_key: Some(sanitized_session.to_string()),
    }
}

#[cfg(not(unix))]
fn try_attach_in_process(
    sanitized_session: &str,
    pid: u32,
) -> anyhow::Result<Option<StepRingReader>> {
    let page = {
        let guard = in_process_registry()
            .lock()
            .expect("step ring registry poisoned");
        guard.get(sanitized_session).and_then(|page| {
            (page.header.closed.load(Ordering::Acquire) == 0
                && page.header.magic.load(Ordering::Acquire) == STEP_MAGIC
                && page.header.version.load(Ordering::Relaxed) == STEP_VERSION)
                .then(|| Arc::clone(page))
        })
    };
    let Some(page) = page else {
        return Ok(None);
    };
    let reader_idx = claim_reader_slot(&page, pid)?;
    let creator_pid = page.header.creator_pid.load(Ordering::Relaxed);
    Ok(Some(StepRingReader {
        backing: StepBacking::SharedInProcess {
            page,
            session_key: None,
        },
        reader_idx,
        next_seq: 1,
        creator_pid,
    }))
}

#[cfg(test)]
mod tests {
    use std::sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Barrier,
    };

    use super::*;

    const CONSUMERS: usize = 7;
    const FRAMES: u64 = 10_000;

    fn unique_session(tag: &str) -> String {
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);
        format!(
            "step_{tag}_{}_{}",
            std::process::id(),
            NEXT_ID.fetch_add(1, Ordering::Relaxed)
        )
    }

    fn expected_event(seq: u64) -> StepEvent {
        if seq == 1 || seq == FRAMES || seq % 17 == 0 {
            StepEvent::UdsFence { seq }
        } else {
            let cancel_len = (seq as usize) % (STEP_RING_MAX_CANCELLED + 1);
            let cancelled = (0..cancel_len).map(|i| (seq as usize) * 31 + i).collect();
            let memory_op = match seq % 11 {
                3 => Some(StepMemoryOp::Probe),
                7 => Some(StepMemoryOp::Wash),
                _ => None,
            };
            StepEvent::FastStep {
                seq,
                lookahead: seq % 2 == 0,
                cancelled,
                memory_op,
            }
        }
    }

    #[test]
    fn ten_thousand_mixed_frames_across_seven_consumers() {
        let session = unique_session("7x10k");
        let mut writer = StepRingWriter::create(&session, CONSUMERS).unwrap();
        assert!(!writer.all_readers_attached());

        let ready = Arc::new(Barrier::new(CONSUMERS + 1));
        let mut handles = Vec::with_capacity(CONSUMERS);
        for _ in 0..CONSUMERS {
            let session = session.clone();
            let ready = Arc::clone(&ready);
            handles.push(std::thread::spawn(move || {
                let mut reader = StepRingReader::open(&session).unwrap();
                ready.wait();
                for seq in 1..=FRAMES {
                    let ev = reader.recv_with_abort(|| None).unwrap();
                    assert_eq!(ev, expected_event(seq), "mismatch at seq {seq}");
                }
            }));
        }

        ready.wait();
        assert!(writer.all_readers_attached());
        for seq in 1..=FRAMES {
            match expected_event(seq) {
                StepEvent::FastStep {
                    seq,
                    lookahead,
                    cancelled,
                    memory_op,
                } => writer
                    .publish_fast_step(seq, lookahead, &cancelled, memory_op)
                    .unwrap(),
                StepEvent::UdsFence { seq } => writer.publish_uds_fence(seq).unwrap(),
            }
        }

        for handle in handles {
            handle.join().unwrap();
        }
    }

    #[test]
    fn rejects_oversized_cancelled_and_out_of_order_seq() {
        let session = unique_session("guards");
        let mut writer = StepRingWriter::create(&session, 1).unwrap();
        let mut reader = StepRingReader::open(&session).unwrap();
        let too_many: Vec<usize> = (0..=STEP_RING_MAX_CANCELLED).collect();
        assert!(writer.publish_fast_step(1, false, &too_many, None).is_err());
        assert!(writer.publish_fast_step(2, false, &[], None).is_err());
        writer.publish_fast_step(1, true, &[42], None).unwrap();
        assert_eq!(
            reader.try_recv().unwrap(),
            Some(StepEvent::FastStep {
                seq: 1,
                lookahead: true,
                cancelled: vec![42],
                memory_op: None,
            })
        );
    }

    #[test]
    fn try_open_returns_none_when_missing() {
        let session = unique_session("missing");
        assert!(StepRingReader::try_open(&session).unwrap().is_none());
    }
}
