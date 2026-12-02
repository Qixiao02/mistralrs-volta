use std::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use anyhow::{bail, ensure};

#[cfg(not(unix))]
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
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

pub const MAX_VOTE_RANKS: usize = 16;
pub const MAX_VOTE_WORDS: usize = 4;
pub const VOTE_TIMEOUT_ENV: &str = "MISTRALRS_VOTE_MIN_TIMEOUT_S";
pub const DEFAULT_VOTE_TIMEOUT_SECS: u64 = 30;
pub const MIN_VOTE_TIMEOUT_SECS: u64 = 5;

const VOTE_MAGIC: u64 = 0x4d52_535f_564f_5445;
const VOTE_VERSION: u32 = 2;
const VOTE_PAGE_BYTES: usize = 4096;
const DIAG_CAP: usize = 512;
const OPEN_POLL_INTERVAL: Duration = Duration::from_millis(10);
const LIVENESS_SPIN_MASK: u64 = 0xffff;
const MAX_SESSION_LEN: usize = 64;
const DIAG_UNLOCKED: u32 = 0;
const DIAG_LOCKED: u32 = 1;
const DIAG_LOCK_MAX_SPINS: u64 = 1_000_000;
#[cfg(unix)]
const SHM_DIR: &str = "/dev/shm";

pub fn resolve_vote_timeout_secs_from(raw: Option<&str>) -> u64 {
    raw.and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&secs| secs > 0)
        .map_or(DEFAULT_VOTE_TIMEOUT_SECS, |secs| {
            secs.max(MIN_VOTE_TIMEOUT_SECS)
        })
}

fn configured_vote_timeout() -> Duration {
    static TIMEOUT: OnceLock<Duration> = OnceLock::new();
    *TIMEOUT.get_or_init(|| {
        let secs = resolve_vote_timeout_secs_from(std::env::var(VOTE_TIMEOUT_ENV).ok().as_deref());
        Duration::from_secs(secs)
    })
}

#[repr(C, align(64))]
struct VoteHeader {
    magic: AtomicU64,
    diag_epoch: AtomicU64,
    version: AtomicU32,
    world_size: AtomicU32,
    creator_pid: AtomicU32,
    closed: AtomicU32,
    diag_lock: AtomicU32,
    diag_len: AtomicU32,
    _pad: [u8; 24],
}

#[repr(C, align(64))]
struct RankVoteSlot {
    epoch: [AtomicU64; 2],
    values: [[AtomicU64; MAX_VOTE_WORDS]; 2],
    pid: AtomicU32,
    _pad: [u8; 44],
}

#[repr(C, align(64))]
struct VotePage {
    header: VoteHeader,
    slots: [RankVoteSlot; MAX_VOTE_RANKS],
    diag_buf: [AtomicU8; DIAG_CAP],
}

const _: () = assert!(std::mem::size_of::<VoteHeader>() == 64);
const _: () = assert!(std::mem::size_of::<RankVoteSlot>() == 128);
const _: () = assert!(std::mem::size_of::<VotePage>() <= VOTE_PAGE_BYTES);

impl VotePage {
    fn new_initialized(world_size: usize, creator_pid: u32) -> Self {
        Self {
            header: VoteHeader {
                magic: AtomicU64::new(VOTE_MAGIC),
                diag_epoch: AtomicU64::new(0),
                version: AtomicU32::new(VOTE_VERSION),
                world_size: AtomicU32::new(world_size as u32),
                creator_pid: AtomicU32::new(creator_pid),
                closed: AtomicU32::new(0),
                diag_lock: AtomicU32::new(DIAG_UNLOCKED),
                diag_len: AtomicU32::new(0),
                _pad: [0; 24],
            },
            slots: std::array::from_fn(|_| RankVoteSlot {
                epoch: [AtomicU64::new(0), AtomicU64::new(0)],
                values: std::array::from_fn(|_| std::array::from_fn(|_| AtomicU64::new(0))),
                pid: AtomicU32::new(0),
                _pad: [0; 44],
            }),
            diag_buf: std::array::from_fn(|_| AtomicU8::new(0)),
        }
    }
}

enum VoteBacking {
    Single(Box<VotePage>),
    #[cfg(unix)]
    SharedUnix {
        map: MmapMut,
        cleanup_path: Option<PathBuf>,
    },
    #[cfg(not(unix))]
    SharedInProcess {
        page: Arc<VotePage>,
        session_key: Option<String>,
    },
}

impl VoteBacking {
    fn page(&self) -> &VotePage {
        match self {
            Self::Single(page) => page.as_ref(),
            #[cfg(unix)]
            Self::SharedUnix { map, .. } => {
                // Safety: map is at least VOTE_PAGE_BYTES and page-aligned, accessed only via atomics.
                unsafe { &*(map.as_ptr().cast::<VotePage>()) }
            }
            #[cfg(not(unix))]
            Self::SharedInProcess { page, .. } => page.as_ref(),
        }
    }
}

pub struct StageVoteRing {
    backing: VoteBacking,
    world_size: usize,
    global_rank: usize,
    local_epoch: AtomicU64,
}

impl StageVoteRing {
    pub fn open(session: &str, world_size: usize, global_rank: usize) -> anyhow::Result<Self> {
        ensure!(
            (1..=MAX_VOTE_RANKS).contains(&world_size),
            "vote ring world_size {world_size} must be in 1..={MAX_VOTE_RANKS}"
        );
        ensure!(
            global_rank < world_size,
            "vote ring global_rank {global_rank} out of bounds for world_size {world_size}"
        );

        let pid = std::process::id();
        if world_size == 1 {
            let page = Box::new(VotePage::new_initialized(1, pid));
            page.slots[0].pid.store(pid, Ordering::Release);
            return Ok(Self {
                backing: VoteBacking::Single(page),
                world_size,
                global_rank,
                local_epoch: AtomicU64::new(0),
            });
        }

        let sanitized = sanitize_session(session);
        #[cfg(unix)]
        let backing = open_unix(&sanitized, world_size, global_rank, pid)?;
        #[cfg(not(unix))]
        let backing = open_in_process(&sanitized, world_size, global_rank, pid)?;

        Ok(Self {
            backing,
            world_size,
            global_rank,
            local_epoch: AtomicU64::new(0),
        })
    }

    pub fn world_size(&self) -> usize {
        self.world_size
    }

    pub fn global_rank(&self) -> usize {
        self.global_rank
    }

    #[cfg(unix)]
    pub fn shm_path(&self) -> Option<&Path> {
        match &self.backing {
            VoteBacking::SharedUnix { cleanup_path, .. } => cleanup_path.as_deref(),
            VoteBacking::Single(_) => None,
        }
    }

    pub fn vote_min(&self, local: u64) -> anyhow::Result<u64> {
        self.vote_min_words([local]).map(|[val]| val)
    }

    pub fn vote_min_words<const N: usize>(&self, local: [u64; N]) -> anyhow::Result<[u64; N]> {
        ensure!(
            N <= MAX_VOTE_WORDS,
            "vote_min_words width {N} exceeds {MAX_VOTE_WORDS}"
        );
        let epoch = self.local_epoch.fetch_add(1, Ordering::Relaxed) + 1;
        if N == 0 || self.world_size <= 1 {
            return Ok(local);
        }

        let page = self.backing.page();
        // Alternating buckets keep round e+1 from overwriting round e before slow peers read it.
        let bucket = (epoch as usize) & 1;
        let my_slot = &page.slots[self.global_rank];
        for (i, &val) in local.iter().enumerate() {
            my_slot.values[bucket][i].store(val, Ordering::Relaxed);
        }
        my_slot.epoch[bucket].store(epoch, Ordering::Release);

        let timeout = configured_vote_timeout();
        let deadline = Instant::now() + timeout;
        for peer_rank in 0..self.world_size {
            if peer_rank == self.global_rank {
                continue;
            }
            let peer_slot = &page.slots[peer_rank];
            let mut spins: u64 = 0;
            while peer_slot.epoch[bucket].load(Ordering::Acquire) < epoch {
                std::hint::spin_loop();
                spins = spins.wrapping_add(1);
                if (spins & LIVENESS_SPIN_MASK) == 0 {
                    #[cfg(unix)]
                    {
                        let peer_pid = peer_slot.pid.load(Ordering::Acquire);
                        if peer_pid != 0 && !super::shm::pid_alive(peer_pid) {
                            if peer_slot.epoch[bucket].load(Ordering::Acquire) < epoch {
                                bail!(
                                    "vote_min peer rank {peer_rank} (pid {peer_pid}) exited before epoch {epoch}"
                                );
                            }
                            break;
                        }
                    }
                    if Instant::now() >= deadline {
                        let secs = timeout.as_secs();
                        bail!(
                            "vote_min timed out after {secs}s waiting for rank {peer_rank} at epoch {epoch}"
                        );
                    }
                    std::thread::yield_now();
                }
            }
        }

        let mut min_vals = local;
        for peer_rank in 0..self.world_size {
            if peer_rank == self.global_rank {
                continue;
            }
            let slot_vals = &page.slots[peer_rank].values[bucket];
            for (i, min_val) in min_vals.iter_mut().enumerate() {
                let val = slot_vals[i].load(Ordering::Relaxed);
                if val < *min_val {
                    *min_val = val;
                }
            }
        }
        Ok(min_vals)
    }

    pub fn publish_diag(&self, msg: &str) {
        if msg.is_empty() {
            return;
        }
        let page = self.backing.page();
        if !acquire_diag_lock(&page.header.diag_lock) {
            return;
        }
        let incident_epoch = self.local_epoch.load(Ordering::Relaxed).wrapping_add(1);
        let prev_epoch = page.header.diag_epoch.load(Ordering::Relaxed);
        let prev_len = page.header.diag_len.load(Ordering::Relaxed);
        if prev_len == 0 || incident_epoch > prev_epoch {
            let len = msg.len().min(DIAG_CAP);
            for (idx, raw) in msg.bytes().take(len).enumerate() {
                let ascii = if raw.is_ascii_graphic() || raw == b' ' || raw == b'\t' {
                    raw
                } else {
                    b'?'
                };
                page.diag_buf[idx].store(ascii, Ordering::Relaxed);
            }
            page.header
                .diag_epoch
                .store(incident_epoch, Ordering::Relaxed);
            page.header.diag_len.store(len as u32, Ordering::Release);
        }
        page.header
            .diag_lock
            .store(DIAG_UNLOCKED, Ordering::Release);
    }

    pub fn first_diag(&self) -> Option<String> {
        let page = self.backing.page();
        if page.header.diag_len.load(Ordering::Acquire) == 0 {
            return None;
        }
        let my_epoch = self.local_epoch.load(Ordering::Relaxed);
        if !acquire_diag_lock(&page.header.diag_lock) {
            return None;
        }
        let diag_epoch = page.header.diag_epoch.load(Ordering::Acquire);
        let len = (page.header.diag_len.load(Ordering::Acquire) as usize).min(DIAG_CAP);
        // Accept either the current completed round or the about-to-run round so stale diags cannot bleed across rounds.
        let epoch_matches = diag_epoch == my_epoch || diag_epoch == my_epoch.saturating_add(1);
        let out = if len == 0 || !epoch_matches {
            None
        } else {
            let mut bytes = Vec::with_capacity(len);
            for idx in 0..len {
                bytes.push(page.diag_buf[idx].load(Ordering::Relaxed));
            }
            Some(String::from_utf8_lossy(&bytes).into_owned())
        };
        page.header
            .diag_lock
            .store(DIAG_UNLOCKED, Ordering::Release);
        out
    }
}

impl Drop for StageVoteRing {
    fn drop(&mut self) {
        match &self.backing {
            VoteBacking::Single(_) => {}
            #[cfg(unix)]
            VoteBacking::SharedUnix { map, cleanup_path } => {
                if let Some(path) = cleanup_path {
                    // Safety: map is valid for the lifetime of Self.
                    let page = unsafe { &*(map.as_ptr().cast::<VotePage>()) };
                    page.header.closed.store(1, Ordering::Release);
                    let _ = std::fs::remove_file(path);
                }
            }
            #[cfg(not(unix))]
            VoteBacking::SharedInProcess { page, session_key } => {
                if let Some(key) = session_key {
                    page.header.closed.store(1, Ordering::Release);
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

fn acquire_diag_lock(lock: &AtomicU32) -> bool {
    let mut spins: u64 = 0;
    while lock
        .compare_exchange_weak(
            DIAG_UNLOCKED,
            DIAG_LOCKED,
            Ordering::Acquire,
            Ordering::Relaxed,
        )
        .is_err()
    {
        std::hint::spin_loop();
        spins += 1;
        if spins >= DIAG_LOCK_MAX_SPINS {
            return false;
        }
    }
    true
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

#[cfg(unix)]
fn vote_shm_path(sanitized_session: &str) -> PathBuf {
    let dir = Path::new(SHM_DIR);
    let root = if dir.is_dir() {
        dir.to_path_buf()
    } else {
        std::env::temp_dir()
    };
    root.join(format!("mistralrs_pp.{sanitized_session}.vote"))
}

#[cfg(unix)]
fn open_unix(
    sanitized_session: &str,
    world_size: usize,
    global_rank: usize,
    pid: u32,
) -> anyhow::Result<VoteBacking> {
    static TMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

    let path = vote_shm_path(sanitized_session);
    if global_rank == 0 {
        let _ = std::fs::remove_file(&path);
        let nonce = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp_path = path.with_extension(format!("vote.tmp.{pid}.{nonce}"));
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&tmp_path)
            .with_context(|| format!("failed to create {}", tmp_path.display()))?;
        file.set_len(VOTE_PAGE_BYTES as u64)
            .with_context(|| format!("failed to size {}", tmp_path.display()))?;
        // Safety: freshly created tmpfs file sized to VOTE_PAGE_BYTES and accessed exclusively via atomics.
        let mut map = unsafe {
            MmapMut::map_mut(&file)
                .with_context(|| format!("failed to mmap {}", tmp_path.display()))?
        };
        map.fill(0);
        {
            // Safety: map is zeroed, page-aligned, and at least size_of::<VotePage>().
            let page = unsafe { &*(map.as_ptr().cast::<VotePage>()) };
            page.header.version.store(VOTE_VERSION, Ordering::Relaxed);
            page.header
                .world_size
                .store(world_size as u32, Ordering::Relaxed);
            page.header.creator_pid.store(pid, Ordering::Relaxed);
            page.header.closed.store(0, Ordering::Relaxed);
            page.slots[0].pid.store(pid, Ordering::Release);
            page.header.magic.store(VOTE_MAGIC, Ordering::Release);
        }
        if let Err(err) = std::fs::rename(&tmp_path, &path) {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(err).with_context(|| {
                format!(
                    "failed to publish vote ring {} -> {}",
                    tmp_path.display(),
                    path.display()
                )
            });
        }
        return Ok(VoteBacking::SharedUnix {
            map,
            cleanup_path: Some(path),
        });
    }

    let start = Instant::now();
    loop {
        if let Some(map) = try_attach_unix(&path, world_size, global_rank, pid) {
            return Ok(VoteBacking::SharedUnix {
                map,
                cleanup_path: None,
            });
        }
        if start.elapsed() > super::RENDEZVOUS_TIMEOUT {
            bail!(
                "timed out waiting for vote ring at {} for rank {global_rank}/{world_size}",
                path.display()
            );
        }
        std::thread::sleep(OPEN_POLL_INTERVAL);
    }
}

#[cfg(unix)]
fn try_attach_unix(
    path: &Path,
    world_size: usize,
    global_rank: usize,
    pid: u32,
) -> Option<MmapMut> {
    let file = OpenOptions::new().read(true).write(true).open(path).ok()?;
    if file.metadata().ok()?.len() < VOTE_PAGE_BYTES as u64 {
        return None;
    }
    // Safety: shared vote page accessed strictly via atomic primitives.
    let map = unsafe { MmapMut::map_mut(&file).ok()? };
    if map.len() < VOTE_PAGE_BYTES {
        return None;
    }
    let page = unsafe { &*(map.as_ptr().cast::<VotePage>()) };
    if page.header.magic.load(Ordering::Acquire) != VOTE_MAGIC {
        return None;
    }
    if page.header.closed.load(Ordering::Acquire) != 0 {
        return None;
    }
    if page.header.version.load(Ordering::Relaxed) != VOTE_VERSION {
        return None;
    }
    if page.header.world_size.load(Ordering::Relaxed) != world_size as u32 {
        return None;
    }
    let creator_pid = page.header.creator_pid.load(Ordering::Relaxed);
    if creator_pid == 0 || !super::shm::pid_alive(creator_pid) {
        return None;
    }
    page.slots[global_rank].pid.store(pid, Ordering::Release);
    Some(map)
}

#[cfg(not(unix))]
fn in_process_registry() -> &'static Mutex<HashMap<String, Arc<VotePage>>> {
    static REGISTRY: OnceLock<Mutex<HashMap<String, Arc<VotePage>>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

#[cfg(not(unix))]
fn open_in_process(
    sanitized_session: &str,
    world_size: usize,
    global_rank: usize,
    pid: u32,
) -> anyhow::Result<VoteBacking> {
    if global_rank == 0 {
        let page = Arc::new(VotePage::new_initialized(world_size, pid));
        page.slots[0].pid.store(pid, Ordering::Release);
        in_process_registry()
            .lock()
            .expect("vote ring registry poisoned")
            .insert(sanitized_session.to_string(), Arc::clone(&page));
        return Ok(VoteBacking::SharedInProcess {
            page,
            session_key: Some(sanitized_session.to_string()),
        });
    }

    let start = Instant::now();
    loop {
        let found = {
            let guard = in_process_registry()
                .lock()
                .expect("vote ring registry poisoned");
            guard.get(sanitized_session).and_then(|page| {
                (page.header.closed.load(Ordering::Acquire) == 0
                    && page.header.world_size.load(Ordering::Relaxed) == world_size as u32)
                    .then(|| Arc::clone(page))
            })
        };
        if let Some(page) = found {
            page.slots[global_rank].pid.store(pid, Ordering::Release);
            return Ok(VoteBacking::SharedInProcess {
                page,
                session_key: None,
            });
        }
        if start.elapsed() > super::RENDEZVOUS_TIMEOUT {
            bail!(
                "timed out waiting for in-process vote ring '{sanitized_session}' for rank {global_rank}/{world_size}"
            );
        }
        std::thread::sleep(OPEN_POLL_INTERVAL);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Barrier};

    use super::*;

    const TEST_RANKS: usize = 8;
    const TEST_ROUNDS: u64 = 1000;

    fn unique_session(tag: &str) -> String {
        use std::sync::atomic::AtomicU64;
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);
        format!(
            "vote_{tag}_{}_{}",
            std::process::id(),
            NEXT_ID.fetch_add(1, Ordering::Relaxed)
        )
    }

    #[test]
    fn single_rank_fallback_votes_and_records_diag() {
        let ring = StageVoteRing::open("single/session:test", 1, 0).unwrap();
        assert_eq!(ring.first_diag(), None);
        assert_eq!(ring.vote_min(42).unwrap(), 42);
        assert_eq!(ring.vote_min(0).unwrap(), 0);
        ring.publish_diag("rank 0 oom");
        ring.publish_diag("ignored same-round diag");
        assert_eq!(ring.first_diag().as_deref(), Some("rank 0 oom"));
        assert_eq!(ring.vote_min(7).unwrap(), 7);
        ring.publish_diag("next-round oom");
        assert_eq!(ring.first_diag().as_deref(), Some("next-round oom"));
    }

    #[test]
    fn eight_threads_complete_thousand_lockstep_vote_min_rounds() {
        let session = unique_session("8x1000");
        let barrier = Arc::new(Barrier::new(TEST_RANKS));
        let mut handles = Vec::with_capacity(TEST_RANKS);

        for rank in 0..TEST_RANKS {
            let session = session.clone();
            let barrier = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                let ring = StageVoteRing::open(&session, TEST_RANKS, rank).unwrap();
                for round in 0..TEST_ROUNDS {
                    let min_rank = (round as usize) % TEST_RANKS;
                    let base = round * 100 + 10;
                    let local = if rank == min_rank {
                        base
                    } else {
                        base + 1 + (rank as u64)
                    };
                    if rank == 0 && (round & 7) == 0 {
                        std::thread::yield_now();
                    }
                    let agreed = ring.vote_min(local).unwrap();
                    assert_eq!(agreed, base, "mismatch at round {round} on rank {rank}");
                }
                barrier.wait();
                if rank == 5 {
                    ring.publish_diag("rank=5 [recoverable_oom] mla_ring req_mib=128.00");
                }
                let agreed = ring.vote_min(if rank == 5 { 0 } else { 1 }).unwrap();
                assert_eq!(agreed, 0);
                assert_eq!(
                    ring.first_diag().as_deref(),
                    Some("rank=5 [recoverable_oom] mla_ring req_mib=128.00")
                );
                barrier.wait();
            }));
        }

        for handle in handles {
            handle.join().unwrap();
        }
    }

    #[test]
    fn rejects_invalid_geometry() {
        assert!(StageVoteRing::open("bad", 0, 0).is_err());
        assert!(StageVoteRing::open("bad", MAX_VOTE_RANKS + 1, 0).is_err());
        assert!(StageVoteRing::open("bad", 4, 4).is_err());
    }

    #[test]
    fn diag_epoch_mismatch_hides_stale_diagnostic() {
        let session = unique_session("diag-epoch");
        let ring = StageVoteRing::open(&session, 1, 0).unwrap();
        assert_eq!(ring.vote_min(0).unwrap(), 0);
        ring.publish_diag("stale round 1");
        assert_eq!(ring.first_diag().as_deref(), Some("stale round 1"));

        assert_eq!(ring.vote_min(1).unwrap(), 1);
        assert_eq!(ring.vote_min(2).unwrap(), 2);
        assert_eq!(ring.first_diag(), None);
    }

    #[test]
    fn single_rank_vote_min_words_and_width_guard() {
        let ring = StageVoteRing::open("single/words:test", 1, 0).unwrap();
        assert_eq!(ring.world_size(), 1);
        assert_eq!(ring.global_rank(), 0);
        assert_eq!(
            ring.vote_min_words([10, 20, 30, 40]).unwrap(),
            [10, 20, 30, 40]
        );
        assert!(ring.vote_min_words([1, 2, 3, 4, 5]).is_err());
    }

    #[test]
    fn eight_threads_complete_thousand_lockstep_vote_min_words_rounds() {
        let session = unique_session("8x1000_words");
        let barrier = Arc::new(Barrier::new(TEST_RANKS));
        let mut handles = Vec::with_capacity(TEST_RANKS);

        for rank in 0..TEST_RANKS {
            let session = session.clone();
            let barrier = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                let ring = StageVoteRing::open(&session, TEST_RANKS, rank).unwrap();
                assert_eq!(ring.world_size(), TEST_RANKS);
                assert_eq!(ring.global_rank(), rank);
                for round in 0..TEST_ROUNDS {
                    let base = round * 100 + 10;
                    let local: [u64; 4] = std::array::from_fn(|lane| {
                        let min_rank = ((round as usize) + lane) % TEST_RANKS;
                        if rank == min_rank {
                            base + lane as u64
                        } else {
                            base + lane as u64 + 1 + rank as u64
                        }
                    });
                    let expected: [u64; 4] = std::array::from_fn(|lane| base + lane as u64);
                    let agreed = ring.vote_min_words(local).unwrap();
                    assert_eq!(
                        agreed, expected,
                        "word mismatch at round {round} on rank {rank}"
                    );
                }
                barrier.wait();
            }));
        }

        for handle in handles {
            handle.join().unwrap();
        }
    }

    #[test]
    fn resolve_vote_timeout_secs_defaults_clamps_and_parses() {
        assert_eq!(
            resolve_vote_timeout_secs_from(None),
            DEFAULT_VOTE_TIMEOUT_SECS
        );
        assert_eq!(
            resolve_vote_timeout_secs_from(Some("")),
            DEFAULT_VOTE_TIMEOUT_SECS
        );
        assert_eq!(
            resolve_vote_timeout_secs_from(Some("  ")),
            DEFAULT_VOTE_TIMEOUT_SECS
        );
        assert_eq!(
            resolve_vote_timeout_secs_from(Some("abc")),
            DEFAULT_VOTE_TIMEOUT_SECS
        );
        assert_eq!(
            resolve_vote_timeout_secs_from(Some("0")),
            DEFAULT_VOTE_TIMEOUT_SECS
        );
        assert_eq!(
            resolve_vote_timeout_secs_from(Some("1")),
            MIN_VOTE_TIMEOUT_SECS
        );
        assert_eq!(
            resolve_vote_timeout_secs_from(Some("4")),
            MIN_VOTE_TIMEOUT_SECS
        );
        assert_eq!(resolve_vote_timeout_secs_from(Some("5")), 5);
        assert_eq!(resolve_vote_timeout_secs_from(Some(" 120 ")), 120);
        assert_eq!(resolve_vote_timeout_secs_from(Some("300")), 300);
    }
}
