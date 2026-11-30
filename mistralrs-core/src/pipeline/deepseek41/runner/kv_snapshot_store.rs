use std::{
    collections::VecDeque,
    fs::{self, File, OpenOptions},
    io::{self, Read, Write},
    ops::Deref,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU64, Ordering},
        mpsc, Arc, Mutex,
    },
    thread::{self, JoinHandle},
    time::SystemTime,
};

use sha2::{Digest, Sha256};

#[cfg(any(feature = "v100", test))]
#[allow(dead_code)]
pub(super) mod active_draft;
#[cfg(any(feature = "v100", test))]
#[allow(dead_code)]
pub(super) mod active_rank;

type Key = [u8; 32];
type Payload = Arc<SnapshotPayload>;

const MAGIC: &[u8; 8] = b"DS41KV\0\x01";
const CHECKSUM_BYTES: usize = 32;
const HEADER_BYTES: usize = MAGIC.len() + CHECKSUM_BYTES;
const FILE_EXTENSION: &str = "kv";
const TEMP_PREFIX: &str = ".kv-write-";
const TEMP_SUFFIX_LEN: usize = 6;
const WRITE_QUEUE_DEPTH: usize = 1;
const DISK_COMPARE_CHUNK_BYTES: usize = 16 * 1024;

#[derive(Clone, Copy, Default)]
struct HostUsage {
    payload_bytes: usize,
    reserved_bytes: usize,
    queued_write_bytes: usize,
    inflight_write_bytes: usize,
    peak_bytes: usize,
}

struct HostMemory {
    budget: usize,
    usage: Mutex<HostUsage>,
}

impl HostMemory {
    fn reserve(self: &Arc<Self>, bytes: usize) -> Option<Reservation> {
        let mut usage = self.usage.lock().expect("snapshot memory accounting");
        let total = usage.payload_bytes.checked_add(usage.reserved_bytes)?;
        let next = total.checked_add(bytes)?;
        if next > self.budget {
            return None;
        }
        usage.reserved_bytes += bytes;
        usage.peak_bytes = usage.peak_bytes.max(next);
        Some(Reservation {
            memory: self.clone(),
            bytes,
        })
    }
}

pub(super) struct Reservation {
    memory: Arc<HostMemory>,
    bytes: usize,
}

impl Reservation {
    #[cfg(any(feature = "v100", test))]
    fn split_off(&mut self, bytes: usize) -> Self {
        self.bytes -= bytes;
        Self {
            memory: self.memory.clone(),
            bytes,
        }
    }

    pub(super) fn into_payload(mut self, bytes: Vec<u8>) -> io::Result<Payload> {
        let capacity = bytes.capacity();
        if capacity > self.bytes {
            return Err(io::Error::other(
                "snapshot allocation exceeds its host memory reservation",
            ));
        }
        {
            let mut usage = self
                .memory
                .usage
                .lock()
                .expect("snapshot memory accounting");
            usage.reserved_bytes -= self.bytes;
            usage.payload_bytes += capacity;
        }
        self.bytes = 0;
        Ok(Arc::new(SnapshotPayload {
            bytes,
            memory: self.memory.clone(),
        }))
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        self.memory
            .usage
            .lock()
            .expect("snapshot memory accounting")
            .reserved_bytes -= self.bytes;
    }
}

pub(super) struct SnapshotPayload {
    bytes: Vec<u8>,
    memory: Arc<HostMemory>,
}

impl Deref for SnapshotPayload {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        &self.bytes
    }
}

impl SnapshotPayload {
    fn capacity(&self) -> usize {
        self.bytes.capacity()
    }

    #[cfg(test)]
    fn as_slice(&self) -> &[u8] {
        &self.bytes
    }
}

impl Drop for SnapshotPayload {
    fn drop(&mut self) {
        let capacity = self.bytes.capacity();
        drop(std::mem::take(&mut self.bytes));
        self.memory
            .usage
            .lock()
            .expect("snapshot memory accounting")
            .payload_bytes -= capacity;
    }
}

pub(super) struct SnapshotStore {
    ram: VecDeque<(Key, Payload)>,
    ram_budget: usize,
    ram_used: usize,
    memory: Arc<HostMemory>,
    disk: Option<Disk>,
}

impl SnapshotStore {
    #[cfg(test)]
    pub(super) fn new(
        ram_budget: usize,
        disk: Option<(PathBuf, usize)>,
        rank: usize,
    ) -> io::Result<Self> {
        let host_budget = if ram_budget > 0 {
            ram_budget
        } else {
            disk.as_ref()
                .map_or(0, |(_, budget)| budget.saturating_sub(HEADER_BYTES))
        };
        Self::with_host_budget(ram_budget, disk, rank, host_budget)
    }

    pub(super) fn with_host_budget(
        ram_budget: usize,
        disk: Option<(PathBuf, usize)>,
        rank: usize,
        host_budget: usize,
    ) -> io::Result<Self> {
        let memory = Arc::new(HostMemory {
            budget: host_budget,
            usage: Mutex::new(HostUsage::default()),
        });
        let disk = disk
            .filter(|(_, budget)| *budget > HEADER_BYTES)
            .map(|(root, budget)| Disk::new(&root, budget, rank))
            .transpose()?;
        Ok(Self {
            ram: VecDeque::new(),
            ram_budget,
            ram_used: 0,
            memory,
            disk,
        })
    }

    pub(super) fn can_store(&self, bytes: usize) -> bool {
        bytes <= self.memory.budget
            && ((self.ram_budget != 0 && bytes <= self.ram_budget)
                || self
                    .disk
                    .as_ref()
                    .is_some_and(|disk| bytes <= disk.directory.payload_budget()))
    }

    #[cfg(all(feature = "v100", feature = "nccl"))]
    pub(super) fn has_ram_budget(&self) -> bool {
        self.ram_budget != 0
    }

    pub(super) fn reserve(&mut self, bytes: usize) -> Option<Reservation> {
        if bytes > self.memory.budget {
            self.log_usage("snapshot host admission rejected");
            return None;
        }
        loop {
            if let Some(reservation) = self.memory.reserve(bytes) {
                return Some(reservation);
            }
            let Some((_, old)) = self.ram.pop_front() else {
                self.log_usage("snapshot host admission rejected");
                return None;
            };
            self.ram_used -= old.capacity();
        }
    }

    #[cfg(any(feature = "v100", test))]
    fn reserve_active(&mut self, bytes: usize) -> Option<Reservation> {
        if bytes > self.memory.budget {
            return None;
        }
        if let Some(reservation) = self.memory.reserve(bytes) {
            return Some(reservation);
        }
        let usage = *self
            .memory
            .usage
            .lock()
            .expect("snapshot memory accounting");
        let mut deficit = usage
            .payload_bytes
            .checked_add(usage.reserved_bytes)?
            .checked_add(bytes)?
            .saturating_sub(self.memory.budget);
        let can_reclaim = |payload: &Payload| Arc::strong_count(payload) == 1;
        let reclaimable = self
            .ram
            .iter()
            .filter(|(_, payload)| can_reclaim(payload))
            .map(|(_, payload)| payload.capacity())
            .sum::<usize>();
        if reclaimable < deficit {
            return None;
        }
        // Readers and the SSD writer keep their payloads charged after eviction.
        self.ram.retain(|(_, payload)| {
            if deficit == 0 || !can_reclaim(payload) {
                return true;
            }
            let bytes = payload.capacity();
            deficit = deficit.saturating_sub(bytes);
            self.ram_used -= bytes;
            false
        });
        self.memory.reserve(bytes)
    }

    #[cfg(all(test, feature = "v100", feature = "nccl"))]
    pub(super) fn active_ram_test_charges(&self) -> (usize, usize) {
        let usage = self
            .memory
            .usage
            .lock()
            .expect("snapshot memory accounting");
        (usage.payload_bytes, usage.reserved_bytes)
    }

    pub(super) fn log_usage(&self, message: &'static str) {
        let usage = *self
            .memory
            .usage
            .lock()
            .expect("snapshot memory accounting");
        tracing::info!(
            target: "dsv41_kv",
            host_budget_bytes = self.memory.budget,
            retained_payload_bytes = self.ram_used,
            unique_live_payload_bytes = usage.payload_bytes,
            reserved_staging_bytes = usage.reserved_bytes,
            queued_write_reference_bytes = usage.queued_write_bytes,
            inflight_write_reference_bytes = usage.inflight_write_bytes,
            peak_managed_bytes = usage.peak_bytes,
            "{message}"
        );
    }

    pub(super) fn get(&mut self, key: &Key) -> Option<Payload> {
        if let Some(index) = self.ram.iter().position(|(id, _)| id == key) {
            let entry = self.ram.remove(index).expect("known cache entry");
            let payload = entry.1.clone();
            self.ram.push_back(entry);
            tracing::info!(target: "dsv41_kv", tier = "ram", "prompt KV snapshot found");
            return Some(payload);
        }
        let directory = self.disk.as_ref()?.directory.clone();
        let payload = match directory.read(key, |bytes| self.reserve(bytes)) {
            Ok(payload) => payload,
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::NotFound | io::ErrorKind::WouldBlock
                ) =>
            {
                return None;
            }
            Err(error) => {
                tracing::warn!(%error, "could not read DeepSeek-V4.1 KV snapshot");
                return None;
            }
        };
        self.retain_ram(*key, payload.clone());
        tracing::info!(target: "dsv41_kv", tier = "disk", "prompt KV snapshot found");
        Some(payload)
    }

    pub(super) fn put(&mut self, key: Key, payload: Payload) -> bool {
        let kept = self.retain_ram(key, payload.clone());
        let queued = self.disk.as_ref().is_some_and(|disk| {
            payload.len() <= disk.directory.payload_budget()
                && disk
                    .sender
                    .as_ref()
                    .is_some_and(|sender| sender.try_send(WriteJob::new(key, payload)).is_ok())
        });
        self.log_usage("snapshot host memory usage");
        kept || queued
    }

    fn retain_ram(&mut self, key: Key, payload: Payload) -> bool {
        let bytes = payload.capacity();
        if self.ram_budget == 0 || bytes > self.ram_budget {
            return false;
        }
        if let Some(index) = self.ram.iter().position(|(id, _)| *id == key) {
            let (_, old) = self.ram.remove(index).expect("known cache entry");
            self.ram_used -= old.capacity();
        }
        while self.ram_used > self.ram_budget - bytes {
            let (_, old) = self.ram.pop_front().expect("cache byte accounting");
            self.ram_used -= old.capacity();
        }
        self.ram_used += bytes;
        self.ram.push_back((key, payload));
        true
    }
}

struct Disk {
    directory: Arc<DiskDirectory>,
    sender: Option<mpsc::SyncSender<WriteJob>>,
    worker: Option<JoinHandle<()>>,
}

struct WriteJob {
    key: Key,
    payload: Payload,
    started: bool,
}

impl WriteJob {
    fn new(key: Key, payload: Payload) -> Self {
        payload
            .memory
            .usage
            .lock()
            .expect("snapshot memory accounting")
            .queued_write_bytes += payload.capacity();
        Self {
            key,
            payload,
            started: false,
        }
    }

    fn start(&mut self) {
        let mut usage = self
            .payload
            .memory
            .usage
            .lock()
            .expect("snapshot memory accounting");
        usage.queued_write_bytes -= self.payload.capacity();
        usage.inflight_write_bytes += self.payload.capacity();
        self.started = true;
    }
}

impl Drop for WriteJob {
    fn drop(&mut self) {
        let mut usage = self
            .payload
            .memory
            .usage
            .lock()
            .expect("snapshot memory accounting");
        if self.started {
            usage.inflight_write_bytes -= self.payload.capacity();
        } else {
            usage.queued_write_bytes -= self.payload.capacity();
        }
    }
}

impl Disk {
    fn new(root: &Path, budget: usize, rank: usize) -> io::Result<Self> {
        let path = root.join("dsv41-kv-v1").join(format!("rank-{rank}"));
        fs::create_dir_all(&path)?;
        let lock = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path.join("lock"))?;
        lock.try_lock().map_err(io::Error::from)?;
        let directory = Arc::new(DiskDirectory {
            path,
            budget,
            _lock: lock,
            completed_write_bytes: AtomicU64::new(0),
            completed_writes: AtomicU64::new(0),
            completed_read_bytes: AtomicU64::new(0),
            completed_reads: AtomicU64::new(0),
        });
        directory.prune(budget, true)?;
        let writer = directory.clone();
        let (sender, receiver) = mpsc::sync_channel::<WriteJob>(WRITE_QUEUE_DEPTH);
        let worker = thread::Builder::new()
            .name(format!("dsv41-kv-writer-{rank}"))
            .spawn(move || {
                while let Ok(mut job) = receiver.recv() {
                    job.start();
                    if let Err(error) = writer.write(&job.key, &job.payload) {
                        tracing::warn!(%error, "could not write DeepSeek-V4.1 KV snapshot");
                    }
                }
            })?;
        Ok(Self {
            directory,
            sender: Some(sender),
            worker: Some(worker),
        })
    }
}

impl Drop for Disk {
    fn drop(&mut self) {
        self.sender.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

struct DiskDirectory {
    path: PathBuf,
    budget: usize,
    _lock: File,
    completed_write_bytes: AtomicU64,
    completed_writes: AtomicU64,
    completed_read_bytes: AtomicU64,
    completed_reads: AtomicU64,
}

impl DiskDirectory {
    fn payload_budget(&self) -> usize {
        self.budget - HEADER_BYTES
    }

    fn path_for(&self, key: &Key) -> PathBuf {
        const HEX: &[u8] = b"0123456789abcdef";
        let mut name = String::with_capacity(key.len() * 2 + 1 + FILE_EXTENSION.len());
        for &byte in key {
            name.push(HEX[(byte >> 4) as usize] as char);
            name.push(HEX[(byte & 15) as usize] as char);
        }
        name.push('.');
        name.push_str(FILE_EXTENSION);
        self.path.join(name)
    }

    fn read(
        &self,
        key: &Key,
        reserve: impl FnOnce(usize) -> Option<Reservation>,
    ) -> io::Result<Payload> {
        let path = self.path_for(key);
        if !fs::symlink_metadata(&path)?.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "snapshot is not a regular file",
            ));
        }
        let mut file = File::open(path)?;
        let meta = file.metadata()?;
        let len = usize::try_from(meta.len())
            .ok()
            .filter(|len| meta.is_file() && (HEADER_BYTES..=self.budget).contains(len))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "invalid snapshot size"))?;
        let mut header = [0u8; HEADER_BYTES];
        file.read_exact(&mut header)?;
        if &header[..MAGIC.len()] != MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unknown snapshot version",
            ));
        }
        let reservation = reserve(len - HEADER_BYTES).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::WouldBlock,
                "snapshot host memory budget is busy",
            )
        })?;
        let mut payload = vec![0u8; len - HEADER_BYTES];
        file.read_exact(&mut payload)?;
        if header[MAGIC.len()..] != checksum(key, &payload) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "snapshot checksum mismatch",
            ));
        }
        let payload = reservation.into_payload(payload)?;
        let completed_snapshot_read_bytes = self
            .completed_read_bytes
            .fetch_add(len as u64, Ordering::Relaxed)
            + len as u64;
        let completed_snapshots_read = self.completed_reads.fetch_add(1, Ordering::Relaxed) + 1;
        tracing::info!(
            target: "dsv41_kv",
            tier = "disk",
            snapshot_file_bytes = len,
            completed_snapshot_read_bytes,
            completed_snapshots_read,
            "KV snapshot disk read completed"
        );
        Ok(payload)
    }

    fn write(&self, key: &Key, payload: &[u8]) -> io::Result<()> {
        let path = self.path_for(key);
        let digest = checksum(key, payload);
        let bytes = (HEADER_BYTES + payload.len()) as u64;
        if disk_snapshot_matches(&path, &digest, payload).unwrap_or(false) {
            tracing::info!(
                target: "dsv41_kv",
                duplicate_check_read_bytes = bytes,
                snapshot_write_bytes_avoided = bytes,
                "identical KV snapshot already on disk"
            );
            return Ok(());
        }
        self.prune(self.payload_budget() - payload.len(), false)?;
        let mut staged = tempfile::Builder::new()
            .prefix(TEMP_PREFIX)
            .rand_bytes(TEMP_SUFFIX_LEN)
            .tempfile_in(&self.path)?;
        staged.write_all(MAGIC)?;
        staged.write_all(&digest)?;
        staged.write_all(payload)?;
        staged.as_file().sync_all()?;
        staged.persist(path).map_err(|error| error.error)?;
        let completed_snapshot_write_bytes = self
            .completed_write_bytes
            .fetch_add(bytes, Ordering::Relaxed)
            + bytes;
        let completed_snapshots_written = self.completed_writes.fetch_add(1, Ordering::Relaxed) + 1;
        tracing::info!(
            target: "dsv41_kv",
            tier = "disk",
            directory = %self.path.display(),
            snapshot_file_bytes = bytes,
            completed_snapshot_write_bytes,
            completed_snapshots_written,
            byte_scope = "successful snapshot file bytes including headers since process startup; excludes failed writes, filesystem amplification and physical NAND writes",
            "KV snapshot disk write completed"
        );
        Ok(())
    }

    fn prune(&self, limit: usize, clean_temporary: bool) -> io::Result<()> {
        let mut entries = Vec::new();
        let mut used = 0u128;
        for entry in fs::read_dir(&self.path)? {
            let entry = entry?;
            if !entry.file_type()?.is_file() {
                continue;
            }
            let name = entry.file_name();
            let Some(name) = name.to_str() else {
                continue;
            };
            if clean_temporary
                && name.strip_prefix(TEMP_PREFIX).is_some_and(|tail| {
                    tail.len() == TEMP_SUFFIX_LEN
                        && tail.bytes().all(|byte| byte.is_ascii_alphanumeric())
                })
            {
                fs::remove_file(entry.path())?;
                continue;
            }
            let Some((digest, extension)) = name.rsplit_once('.') else {
                continue;
            };
            if extension != FILE_EXTENSION
                || digest.len() != 2 * CHECKSUM_BYTES
                || !digest.bytes().all(|byte| byte.is_ascii_hexdigit())
            {
                continue;
            }
            let meta = entry.metadata()?;
            used += u128::from(meta.len());
            entries.push((
                meta.modified().unwrap_or(SystemTime::UNIX_EPOCH),
                entry.path(),
                meta.len(),
            ));
        }
        if used > limit as u128 {
            entries.sort_unstable();
            for (_, path, bytes) in entries {
                fs::remove_file(path)?;
                used -= u128::from(bytes);
                if used <= limit as u128 {
                    break;
                }
            }
        }
        Ok(())
    }
}

fn disk_snapshot_matches(
    path: &Path,
    digest: &[u8; CHECKSUM_BYTES],
    payload: &[u8],
) -> io::Result<bool> {
    if !fs::symlink_metadata(path)?.is_file() {
        return Ok(false);
    }
    let mut file = File::open(path)?;
    if file.metadata()?.len() != (HEADER_BYTES + payload.len()) as u64 {
        return Ok(false);
    }
    let mut header = [0; HEADER_BYTES];
    file.read_exact(&mut header)?;
    if &header[..MAGIC.len()] != MAGIC || &header[MAGIC.len()..] != digest {
        return Ok(false);
    }
    let mut buffer = [0; DISK_COMPARE_CHUNK_BYTES];
    for expected in payload.chunks(buffer.len()) {
        let actual = &mut buffer[..expected.len()];
        file.read_exact(actual)?;
        if actual != expected {
            return Ok(false);
        }
    }
    Ok(true)
}

fn checksum(key: &Key, payload: &[u8]) -> [u8; CHECKSUM_BYTES] {
    let mut hash = Sha256::new();
    hash.update(key);
    hash.update(payload);
    hash.finalize().into()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn payload(store: &mut SnapshotStore, bytes: Vec<u8>) -> io::Result<Payload> {
        store
            .reserve(bytes.capacity())
            .expect("test payload fits")
            .into_payload(bytes)
    }

    fn put(store: &mut SnapshotStore, key: Key, bytes: Vec<u8>) -> io::Result<bool> {
        let payload = payload(store, bytes)?;
        Ok(store.put(key, payload))
    }

    fn usage(store: &SnapshotStore) -> HostUsage {
        *store.memory.usage.lock().unwrap()
    }

    #[test]
    fn ram_budget_reclaims_the_least_recently_used_snapshot() -> io::Result<()> {
        let mut store = SnapshotStore::new(6, None, 0)?;
        assert!(put(&mut store, [1; 32], vec![1, 1, 1])?);
        assert!(put(&mut store, [2; 32], vec![2, 2, 2])?);
        assert_eq!(store.get(&[1; 32]).unwrap().as_slice(), &[1, 1, 1]);
        assert!(put(&mut store, [3; 32], vec![3, 3, 3])?);
        assert!(store.get(&[2; 32]).is_none());
        assert_eq!(store.ram_used, 6);
        assert!(!store.can_store(7));
        Ok(())
    }

    #[test]
    fn disk_restores_after_restart_and_rejects_corruption() -> io::Result<()> {
        let root = tempfile::tempdir()?;
        let config = Some((root.path().to_owned(), HEADER_BYTES + 3));
        let mut store = SnapshotStore::new(0, config.clone(), 0)?;
        assert!(SnapshotStore::new(0, config.clone(), 0).is_err());
        assert!(put(&mut store, [1; 32], vec![1, 2, 3])?);
        drop(store);

        let mut store = SnapshotStore::new(0, config.clone(), 0)?;
        assert_eq!(store.get(&[1; 32]).unwrap().as_slice(), &[1, 2, 3]);
        assert!(put(&mut store, [2; 32], vec![4, 5, 6])?);
        drop(store);

        let mut store = SnapshotStore::new(0, config, 0)?;
        assert!(store.get(&[1; 32]).is_none());
        assert_eq!(store.get(&[2; 32]).unwrap().as_slice(), &[4, 5, 6]);
        let disk = &store.disk.as_ref().unwrap().directory;
        let path = disk.path_for(&[2; 32]);
        let mut data = fs::read(&path)?;
        data[HEADER_BYTES] ^= 1;
        fs::write(path, data)?;
        assert!(store.get(&[2; 32]).is_none());
        assert_eq!(usage(&store).payload_bytes, 0);
        assert_eq!(usage(&store).reserved_bytes, 0);
        Ok(())
    }

    #[test]
    fn cumulative_disk_writes_are_not_capped_by_retained_quota() -> io::Result<()> {
        const PAYLOAD_BYTES: usize = 3;
        const WRITES: u64 = 3;
        let root = tempfile::tempdir()?;
        let budget = HEADER_BYTES + PAYLOAD_BYTES;
        let store = SnapshotStore::new(0, Some((root.path().to_owned(), budget)), 0)?;
        let directory = &store.disk.as_ref().unwrap().directory;
        for revision in 1..=WRITES {
            directory.write(&[1; 32], &[revision as u8, 2, 3])?;
        }
        assert_eq!(directory.completed_writes.load(Ordering::Relaxed), WRITES);
        assert_eq!(
            directory.completed_write_bytes.load(Ordering::Relaxed),
            budget as u64 * WRITES
        );
        let before_read = directory.completed_write_bytes.load(Ordering::Relaxed);
        assert_eq!(
            directory
                .read(&[1; 32], |bytes| store.memory.reserve(bytes))?
                .as_slice(),
            &[WRITES as u8, 2, 3]
        );
        assert_eq!(
            directory.completed_write_bytes.load(Ordering::Relaxed),
            before_read
        );
        assert_eq!(
            fs::metadata(directory.path_for(&[1; 32]))?.len(),
            budget as u64
        );
        assert_eq!(directory.completed_reads.load(Ordering::Relaxed), 1);
        assert_eq!(
            directory.completed_read_bytes.load(Ordering::Relaxed),
            budget as u64
        );
        Ok(())
    }

    #[test]
    fn duplicate_disk_snapshot_skips_write_and_corruption_is_replaced() -> io::Result<()> {
        let root = tempfile::tempdir()?;
        let payload = vec![2; DISK_COMPARE_CHUNK_BYTES + 1];
        let file_bytes = HEADER_BYTES + payload.len();
        let store = SnapshotStore::new(0, Some((root.path().to_owned(), 2 * file_bytes)), 0)?;
        let directory = &store.disk.as_ref().unwrap().directory;
        let other = [1; CHECKSUM_BYTES];
        let key = [2; CHECKSUM_BYTES];
        directory.write(&other, &payload)?;
        directory.write(&key, &payload)?;

        directory.write(&key, &payload)?;
        assert_eq!(directory.completed_writes.load(Ordering::Relaxed), 2);
        assert!(directory.path_for(&other).is_file());

        let path = directory.path_for(&key);
        let mut corrupt = fs::read(&path)?;
        *corrupt.last_mut().unwrap() ^= 1;
        fs::write(&path, corrupt)?;
        directory.write(&key, &payload)?;
        assert_eq!(directory.completed_writes.load(Ordering::Relaxed), 3);
        assert_eq!(
            directory.completed_write_bytes.load(Ordering::Relaxed),
            3 * file_bytes as u64
        );
        assert_eq!(&fs::read(path)?[HEADER_BYTES..], payload.as_slice());
        Ok(())
    }

    #[test]
    fn evicted_payload_stays_charged_until_the_last_restore_reference_drops() -> io::Result<()> {
        let mut store = SnapshotStore::new(6, None, 0)?;
        assert!(put(&mut store, [1; 32], vec![1; 3])?);
        let first = store.get(&[1; 32]).unwrap();
        let second = store.get(&[1; 32]).unwrap();
        assert!(Arc::ptr_eq(&first, &second));
        assert_eq!(usage(&store).payload_bytes, 3);
        assert!(store.reserve(6).is_none());
        assert_eq!(store.ram_used, 0);
        assert_eq!(usage(&store).payload_bytes, 3);
        drop(first);
        assert!(store.reserve(6).is_none());
        drop(second);
        assert_eq!(usage(&store).payload_bytes, 0);
        let reservation = store.reserve(6).unwrap();
        assert_eq!(usage(&store).reserved_bytes, 6);
        drop(reservation);
        assert_eq!(usage(&store).reserved_bytes, 0);
        Ok(())
    }

    #[test]
    fn reservations_account_capacity_release_staging_and_keep_oversize_admission_nondestructive(
    ) -> io::Result<()> {
        let mut store = SnapshotStore::new(12, None, 0)?;
        let reservation = store.reserve(12).unwrap();
        let mut bytes = Vec::with_capacity(4);
        bytes.push(1);
        let payload = reservation.into_payload(bytes)?;
        assert_eq!(usage(&store).reserved_bytes, 0);
        assert_eq!(usage(&store).payload_bytes, 4);
        assert!(store.put([1; 32], payload));
        assert!(store.reserve(13).is_none());
        assert_eq!(store.ram_used, 4);
        let held = store.get(&[1; 32]).unwrap();
        let staging = store.reserve(8).unwrap();
        assert_eq!(usage(&store).reserved_bytes, 8);
        assert!(store.reserve(1).is_none());
        assert_eq!(usage(&store).payload_bytes, 4);
        drop(held);
        assert_eq!(usage(&store).payload_bytes, 0);
        drop(staging);
        assert_eq!(usage(&store).reserved_bytes, 0);
        assert!(store.reserve(2).unwrap().into_payload(vec![1; 3]).is_err());
        assert_eq!(usage(&store).reserved_bytes, 0);
        assert_eq!(usage(&store).peak_bytes, 12);
        Ok(())
    }

    #[test]
    fn concurrent_writer_and_full_queue_hold_unique_payload_bytes_until_release() -> io::Result<()>
    {
        let mut store = SnapshotStore::new(9, None, 0)?;
        let (sender, receiver) = mpsc::sync_channel::<WriteJob>(WRITE_QUEUE_DEPTH);
        let (started_tx, started_rx) = mpsc::channel();
        let (finish_tx, finish_rx) = mpsc::channel();
        let worker = thread::spawn(move || {
            let mut first = receiver.recv().unwrap();
            first.start();
            started_tx.send(()).unwrap();
            finish_rx.recv().unwrap();
            drop(first);
            let mut second = receiver.recv().unwrap();
            second.start();
        });
        assert!(sender
            .try_send(WriteJob::new([1; 32], payload(&mut store, vec![1; 3])?))
            .is_ok());
        started_rx.recv().unwrap();
        assert!(sender
            .try_send(WriteJob::new([2; 32], payload(&mut store, vec![2; 3])?))
            .is_ok());
        let rejected = sender.try_send(WriteJob::new([3; 32], payload(&mut store, vec![3; 3])?));
        assert!(matches!(&rejected, Err(mpsc::TrySendError::Full(_))));
        drop(rejected);
        let held = usage(&store);
        assert_eq!(held.payload_bytes, 6);
        assert_eq!(held.queued_write_bytes, 3);
        assert_eq!(held.inflight_write_bytes, 3);
        assert!(store.reserve(4).is_none());
        finish_tx.send(()).unwrap();
        worker.join().unwrap();
        let released = usage(&store);
        assert_eq!(released.payload_bytes, 0);
        assert_eq!(released.queued_write_bytes, 0);
        assert_eq!(released.inflight_write_bytes, 0);
        assert_eq!(released.peak_bytes, 9);
        let disconnected =
            sender.try_send(WriteJob::new([4; 32], payload(&mut store, vec![4; 3])?));
        assert!(matches!(
            &disconnected,
            Err(mpsc::TrySendError::Disconnected(_))
        ));
        drop(disconnected);
        assert_eq!(usage(&store).payload_bytes, 0);
        assert_eq!(usage(&store).queued_write_bytes, 0);
        assert!(store.reserve(9).is_some());
        Ok(())
    }

    #[test]
    fn disk_read_admits_before_allocating_and_failed_writes_release_their_lease() -> io::Result<()>
    {
        let root = tempfile::tempdir()?;
        let mut store = SnapshotStore::with_host_budget(
            0,
            Some((root.path().to_owned(), HEADER_BYTES + 3)),
            0,
            3,
        )?;
        let directory = store.disk.as_ref().unwrap().directory.clone();
        directory.write(&[1; 32], &[1, 2, 3])?;
        let held = store.reserve(3).unwrap();
        assert!(store.get(&[1; 32]).is_none());
        assert_eq!(directory.completed_reads.load(Ordering::Relaxed), 0);
        assert_eq!(usage(&store).reserved_bytes, 3);
        drop(held);
        assert_eq!(store.get(&[1; 32]).unwrap().as_slice(), &[1, 2, 3]);
        fs::create_dir(directory.path_for(&[2; 32]))?;
        assert!(put(&mut store, [2; 32], vec![4, 5, 6])?);
        drop(store.disk.take());
        assert_eq!(directory.completed_writes.load(Ordering::Relaxed), 1);
        assert_eq!(usage(&store).payload_bytes, 0);
        assert_eq!(usage(&store).queued_write_bytes, 0);
        assert_eq!(usage(&store).inflight_write_bytes, 0);
        Ok(())
    }
}
