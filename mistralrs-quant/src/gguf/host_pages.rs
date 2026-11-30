//! Pinned host planes use driver allocations or registered anonymous mappings.

use std::{fmt, str::FromStr};
#[cfg(any(test, feature = "v100"))]
use std::{fs::File, io::BufRead, path::Path, time::Duration};

use candle_core::{Error, Result};

pub const HUGE_PAGE_BYTES: usize = 2 << 20;
/// Smaller batches avoid requesting compaction across an entire expert plane at once.
#[cfg(any(test, feature = "v100"))]
pub(crate) const POPULATE_BATCH_BYTES: usize = 64 << 20;
#[cfg(any(test, feature = "v100"))]
// Checked between calls; it cannot interrupt an in-flight madvise.
const COLLAPSE_TIME_BUDGET: Duration = Duration::from_secs(30);
#[cfg(any(test, feature = "v100"))]
const COLLAPSE_FAILURE_LIMIT: usize = 2;
const SMAPS_ROLLUP_PATH: &str = "/proc/self/smaps_rollup";
#[cfg(feature = "v100")]
const SMAPS_PATH: &str = "/proc/self/smaps";
const ANON_HUGE_PAGES_KEY: &str = "AnonHugePages:";
const KIB: u64 = 1024;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HostPages {
    /// Driver allocations, or explicit registration of base-page anonymous mappings.
    #[default]
    Base,
    /// Anonymous memory with best-effort huge-page backing, registered with the driver.
    Huge,
}

impl HostPages {
    /// Bytes pinned for a plane of `bytes`.
    pub const fn pinned_bytes(self, bytes: usize) -> usize {
        match self {
            Self::Base => bytes,
            Self::Huge => bytes.next_multiple_of(HUGE_PAGE_BYTES),
        }
    }
}

impl FromStr for HostPages {
    type Err = Error;

    fn from_str(value: &str) -> Result<Self> {
        Ok(match value {
            "base" => Self::Base,
            "huge" => Self::Huge,
            other => candle_core::bail!("invalid host pages {other:?}, expected base or huge"),
        })
    }
}

impl fmt::Display for HostPages {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Base => "base",
            Self::Huge => "huge",
        })
    }
}

#[cfg(any(test, feature = "v100"))]
pub(crate) fn lock_host_pages_job(path: &Path) -> std::io::Result<File> {
    let file = File::options().read(true).write(true).open(path)?;
    if !file.metadata()?.is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "host pages job lock must be a precreated regular file",
        ));
    }
    file.lock()?;
    Ok(file)
}

#[cfg(any(test, feature = "v100"))]
pub(crate) fn registered_base_len(bytes: usize, page_bytes: usize) -> Option<usize> {
    if !page_bytes.is_power_of_two() {
        return None;
    }
    bytes
        .checked_add(page_bytes - 1)
        .map(|rounded| rounded & !(page_bytes - 1))
}

#[cfg(any(test, feature = "v100"))]
pub(crate) const fn guarded_offset(base: usize) -> usize {
    HUGE_PAGE_BYTES - base % HUGE_PAGE_BYTES
}

#[cfg(any(test, feature = "v100"))]
#[derive(Debug, Default)]
pub(crate) struct CollapseBudget {
    elapsed: Duration,
    failures: usize,
    stopped: Option<&'static str>,
}

#[cfg(any(test, feature = "v100"))]
impl CollapseBudget {
    pub(crate) fn enabled(&self) -> bool {
        self.stopped.is_none()
    }

    pub(crate) fn stopped(&self) -> Option<&'static str> {
        self.stopped
    }

    pub(crate) fn record(&mut self, elapsed: Duration, error: Option<std::io::ErrorKind>) {
        self.elapsed += elapsed;
        self.failures = if error.is_some() {
            self.failures + 1
        } else {
            0
        };
        self.stopped = self.stopped.or_else(|| {
            use std::io::ErrorKind;
            if matches!(
                error,
                Some(ErrorKind::InvalidInput | ErrorKind::Unsupported)
            ) {
                Some("unsupported or ineligible mapping")
            } else if matches!(
                error,
                Some(ErrorKind::OutOfMemory | ErrorKind::ResourceBusy)
            ) {
                Some("memory pressure")
            } else if self.failures >= COLLAPSE_FAILURE_LIMIT {
                Some("consecutive failures")
            } else if self.elapsed >= COLLAPSE_TIME_BUDGET {
                Some("time budget")
            } else {
                None
            }
        });
    }
}

#[cfg(any(test, feature = "v100"))]
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct MappingPages {
    pub(crate) rss_bytes: u64,
    /// This smaps counter does not establish physical folio size or DMA page size.
    pub(crate) smaps_anon_huge_bytes: u64,
}

#[cfg(feature = "v100")]
pub(crate) fn mapping_pages(start: usize, len: usize) -> Option<MappingPages> {
    let file = std::fs::File::open(SMAPS_PATH).ok()?;
    parse_mapping_pages(std::io::BufReader::new(file), start, len)
        .ok()
        .flatten()
}

#[cfg(any(test, feature = "v100"))]
fn parse_mapping_pages(
    source: impl BufRead,
    start: usize,
    len: usize,
) -> std::io::Result<Option<MappingPages>> {
    let end = start + len;
    let mut pages = MappingPages::default();
    let (mut covered, mut segments, mut rss_fields, mut huge_fields) = (0, 0, 0, 0);
    let mut active = false;
    for line in source.lines() {
        let line = line?;
        let first = line.split_whitespace().next().unwrap_or_default();
        let header = first.split_once('-').and_then(|(lo, hi)| {
            Some((
                usize::from_str_radix(lo, 16).ok()?,
                usize::from_str_radix(hi, 16).ok()?,
            ))
        });
        if let Some((lo, hi)) = header {
            if lo >= end {
                break;
            }
            active = hi > start;
            if active {
                if lo != start + covered || hi > end {
                    return Ok(None);
                }
                covered += hi - lo;
                segments += 1;
            }
        } else if active {
            let field = if line.starts_with("Rss:") {
                rss_fields += 1;
                Some(&mut pages.rss_bytes)
            } else if line.starts_with(ANON_HUGE_PAGES_KEY) {
                huge_fields += 1;
                Some(&mut pages.smaps_anon_huge_bytes)
            } else {
                None
            };
            if let Some(field) = field {
                let Some(value) = line
                    .split_whitespace()
                    .nth(1)
                    .and_then(|v| v.parse::<u64>().ok())
                else {
                    return Ok(None);
                };
                *field += value * KIB;
            }
        }
    }
    Ok(
        (covered == len && segments > 0 && rss_fields == segments && huge_fields == segments)
            .then_some(pages),
    )
}

/// The byte ranges of a `len`-byte mapping faulted in one call each.
#[cfg(any(test, feature = "v100"))]
pub(crate) fn populate_batches(
    len: usize,
    batch: usize,
) -> impl Iterator<Item = std::ops::Range<usize>> {
    (0..len)
        .step_by(batch)
        .map(move |start| start..(start + batch).min(len))
}

/// `AnonHugePages` of a `/proc/<pid>/smaps_rollup` text, in bytes.
fn parse_anon_huge_pages(smaps_rollup: &str) -> Option<u64> {
    smaps_rollup
        .lines()
        .find_map(|line| line.strip_prefix(ANON_HUGE_PAGES_KEY))
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|kib| kib.parse::<u64>().ok())
        .map(|kib| kib * KIB)
}

/// The process's smaps counter, which does not establish physical THP or DMA page size.
pub fn anon_huge_page_bytes() -> Option<u64> {
    std::fs::read_to_string(SMAPS_ROLLUP_PATH)
        .ok()
        .as_deref()
        .and_then(parse_anon_huge_pages)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{process::Command, sync::mpsc, time::Instant};

    const MIB: usize = 1 << 20;
    const LOCK_TEST_TIMEOUT: Duration = Duration::from_secs(5);
    const LOCK_TEST_POLL: Duration = Duration::from_millis(10);
    const LOCK_TEST_BLOCKED: Duration = Duration::from_millis(50);
    const LOCK_TEST_PATH_ENV: &str = "DSV41_TEST_HOST_PAGES_LOCK";
    const LOCK_TEST_READY_ENV: &str = "DSV41_TEST_HOST_PAGES_LOCK_READY";
    const LOCK_TEST_CHILD: &str = "gguf::host_pages::tests::job_lock_child";
    const SMAPS_ROLLUP: &str = "55d0c0a00000-7ffd1d1fe000 ---p 00000000 00:00 0                          [rollup]\nRss:            35651584 kB\nAnonymous:      35000000 kB\nAnonHugePages:  34603008 kB\nShmemPmdMapped:        0 kB\n";

    #[test]
    fn registered_base_lengths_cover_logical_bytes_without_huge_rounding() {
        for page_bytes in [4096, 65536] {
            for bytes in [
                0,
                1,
                144,
                page_bytes - 1,
                page_bytes,
                page_bytes + 1,
                (64 << 20) + 144,
            ] {
                let mapped = registered_base_len(bytes, page_bytes).unwrap();
                assert!(mapped >= bytes && mapped - bytes < page_bytes);
                assert_eq!(mapped % page_bytes, 0);
            }
        }
        assert_eq!(registered_base_len(144, 4096), Some(4096));
        assert_eq!(registered_base_len(4097, 4096), Some(8192));
        assert_eq!(registered_base_len(usize::MAX, 4096), None);
        assert_eq!(registered_base_len(1, 0), None);
        assert_eq!(registered_base_len(1, 3), None);
    }

    #[test]
    fn job_lock_requires_an_existing_regular_file() -> std::io::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("job.lock");
        assert!(lock_host_pages_job(&path).is_err());
        assert!(!path.exists());
        assert!(lock_host_pages_job(dir.path()).is_err());
        std::fs::write(&path, b"owned job")?;
        drop(lock_host_pages_job(&path)?);
        assert_eq!(std::fs::read(path)?, b"owned job");
        Ok(())
    }

    #[test]
    fn job_lock_blocks_independent_handles_until_owner_drops() -> std::io::Result<()> {
        let file = tempfile::NamedTempFile::new()?;
        let owner = lock_host_pages_job(file.path())?;
        let other = File::options().read(true).write(true).open(file.path())?;
        assert!(matches!(
            other.try_lock(),
            Err(std::fs::TryLockError::WouldBlock)
        ));
        let path = file.path().to_owned();
        let (send, receive) = mpsc::channel();
        let waiter = std::thread::spawn(move || {
            let guard = lock_host_pages_job(&path).unwrap();
            send.send(()).unwrap();
            drop(guard);
        });
        assert!(matches!(
            receive.recv_timeout(LOCK_TEST_BLOCKED),
            Err(mpsc::RecvTimeoutError::Timeout)
        ));
        drop(owner);
        receive.recv_timeout(LOCK_TEST_TIMEOUT).unwrap();
        waiter.join().unwrap();
        other.try_lock().unwrap();
        Ok(())
    }

    #[test]
    #[ignore]
    fn job_lock_child() -> std::io::Result<()> {
        let path = std::env::var_os(LOCK_TEST_PATH_ENV).expect("lock child path");
        let ready = std::env::var_os(LOCK_TEST_READY_ENV).expect("lock child ready path");
        let _guard = lock_host_pages_job(Path::new(&path))?;
        std::fs::write(ready, b"locked")?;
        std::thread::sleep(LOCK_TEST_TIMEOUT);
        Ok(())
    }

    #[test]
    fn job_lock_is_released_when_its_process_exits() -> std::io::Result<()> {
        struct Child(std::process::Child);
        impl Drop for Child {
            fn drop(&mut self) {
                let _ = self.0.kill();
                let _ = self.0.wait();
            }
        }
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("job.lock");
        let ready = dir.path().join("ready");
        std::fs::write(&path, b"owned job")?;
        let mut child = Child(
            Command::new(std::env::current_exe()?)
                .args(["--exact", LOCK_TEST_CHILD, "--ignored"])
                .env(LOCK_TEST_PATH_ENV, &path)
                .env(LOCK_TEST_READY_ENV, &ready)
                .stdout(std::process::Stdio::null())
                .spawn()?,
        );
        let deadline = Instant::now() + LOCK_TEST_TIMEOUT;
        while !ready.exists() {
            assert!(
                child.0.try_wait()?.is_none(),
                "lock child exited before taking ownership"
            );
            assert!(
                Instant::now() < deadline,
                "lock child did not acquire ownership"
            );
            std::thread::sleep(LOCK_TEST_POLL);
        }
        let other = File::options().read(true).write(true).open(&path)?;
        assert!(matches!(
            other.try_lock(),
            Err(std::fs::TryLockError::WouldBlock)
        ));
        child.0.kill()?;
        child.0.wait()?;
        other.try_lock().unwrap();
        drop(other);
        assert_eq!(std::fs::read(path)?, b"owned job");
        Ok(())
    }

    #[test]
    fn page_names_round_trip_and_base_is_the_default() -> Result<()> {
        for pages in [HostPages::Base, HostPages::Huge] {
            assert_eq!(pages.to_string().parse::<HostPages>()?, pages);
        }
        for name in ["", "Huge", "2m", "huge "] {
            assert!(name.parse::<HostPages>().is_err(), "{name:?}");
        }
        assert_eq!(HostPages::default(), HostPages::Base);
        Ok(())
    }

    #[test]
    fn huge_planes_pin_whole_huge_pages() {
        for bytes in [0, 1, HUGE_PAGE_BYTES - 1, HUGE_PAGE_BYTES, 290 * MIB + 3] {
            assert_eq!(HostPages::Base.pinned_bytes(bytes), bytes);
            let huge = HostPages::Huge.pinned_bytes(bytes);
            assert!(huge.is_multiple_of(HUGE_PAGE_BYTES) && huge >= bytes);
            assert!(huge - bytes < HUGE_PAGE_BYTES);
        }
        assert_eq!(HostPages::Huge.pinned_bytes(1), HUGE_PAGE_BYTES);
        assert_eq!(
            HostPages::Huge.pinned_bytes(HUGE_PAGE_BYTES + 1),
            2 * HUGE_PAGE_BYTES
        );
    }

    #[test]
    fn payload_has_guards_and_starts_on_a_huge_page() {
        let aligned = 0x7f00_0000_0000;
        assert_eq!(guarded_offset(aligned), HUGE_PAGE_BYTES);
        for base in [
            aligned,
            aligned + 4096,
            aligned + HUGE_PAGE_BYTES - 4096,
            aligned + 37 * 4096,
        ] {
            let len = 3 * HUGE_PAGE_BYTES;
            let head = guarded_offset(base);
            let tail = len + 2 * HUGE_PAGE_BYTES - head - len;
            assert!((base + head).is_multiple_of(HUGE_PAGE_BYTES));
            assert!(head > 0 && tail > 0);
            assert_eq!(head + len + tail, len + 2 * HUGE_PAGE_BYTES);
            assert!(head.is_multiple_of(4096) && tail.is_multiple_of(4096));
        }
    }

    #[test]
    fn collapse_stops_after_pressure_or_repeated_failure_without_retrying() {
        use std::io::ErrorKind;
        let mut budget = CollapseBudget::default();
        budget.record(Duration::ZERO, Some(ErrorKind::WouldBlock));
        assert!(budget.enabled());
        budget.record(Duration::ZERO, None);
        budget.record(Duration::ZERO, Some(ErrorKind::WouldBlock));
        assert!(budget.enabled());
        budget.record(Duration::ZERO, Some(ErrorKind::WouldBlock));
        assert_eq!(budget.stopped(), Some("consecutive failures"));
        budget.record(Duration::ZERO, None);
        assert!(!budget.enabled());
        for error in [
            ErrorKind::Unsupported,
            ErrorKind::InvalidInput,
            ErrorKind::OutOfMemory,
            ErrorKind::ResourceBusy,
        ] {
            let mut budget = CollapseBudget::default();
            budget.record(Duration::ZERO, Some(error));
            assert!(!budget.enabled());
        }
        let mut budget = CollapseBudget::default();
        budget.record(COLLAPSE_TIME_BUDGET, None);
        assert_eq!(budget.stopped(), Some("time budget"));
    }

    #[test]
    fn mapping_stats_exclude_neighbours_and_sum_split_vmas() {
        let smaps = "1000-2000 rw-p 00000000 00:00 0\nRss: 4 kB\nAnonHugePages: 0 kB\n2000-4000 rw-p 00000000 00:00 0\nRss: 8 kB\nAnonHugePages: 4 kB\n4000-6000 rw-p 00000000 00:00 0\nRss: 8 kB\nAnonHugePages: 8 kB\n6000-7000 rw-p 00000000 00:00 0\nRss: 4 kB\nAnonHugePages: 0 kB\n";
        assert_eq!(
            parse_mapping_pages(smaps.as_bytes(), 0x2000, 0x4000).unwrap(),
            Some(MappingPages {
                rss_bytes: 16 * KIB,
                smaps_anon_huge_bytes: 12 * KIB
            })
        );
        assert_eq!(
            parse_mapping_pages(smaps.as_bytes(), 0x3000, 0x3000).unwrap(),
            None
        );
        assert_eq!(
            parse_mapping_pages(smaps.as_bytes(), 0x2000, 0x6000).unwrap(),
            None
        );
        assert_eq!(
            parse_mapping_pages("2000-4000 rw-p\nRss: 8 kB\n".as_bytes(), 0x2000, 0x2000).unwrap(),
            None
        );
    }

    #[test]
    fn populate_batches_cover_the_mapping_in_order() {
        assert_eq!(populate_batches(0, POPULATE_BATCH_BYTES).count(), 0);
        let len = HostPages::Huge.pinned_bytes(290 * MIB + 3);
        let batches = populate_batches(len, POPULATE_BATCH_BYTES).collect::<Vec<_>>();
        assert_eq!(batches.len(), len.div_ceil(POPULATE_BATCH_BYTES));
        assert_eq!(batches.first().map(|b| b.start), Some(0));
        assert_eq!(batches.last().map(|b| b.end), Some(len));
        for pair in batches.windows(2) {
            assert_eq!(pair[0].end, pair[1].start);
        }
        for batch in &batches {
            assert!(batch.len() <= POPULATE_BATCH_BYTES);
            assert!(batch.start.is_multiple_of(HUGE_PAGE_BYTES));
            assert!(batch.end.is_multiple_of(HUGE_PAGE_BYTES));
        }
        assert_eq!(
            populate_batches(POPULATE_BATCH_BYTES, POPULATE_BATCH_BYTES).collect::<Vec<_>>(),
            vec![0..POPULATE_BATCH_BYTES]
        );
    }

    #[test]
    fn anon_huge_pages_are_read_in_bytes() {
        assert_eq!(parse_anon_huge_pages(SMAPS_ROLLUP), Some(34_603_008 * 1024));
        assert_eq!(parse_anon_huge_pages("Rss: 1 kB\n"), None);
        assert_eq!(parse_anon_huge_pages("AnonHugePages: many kB\n"), None);
    }
}
