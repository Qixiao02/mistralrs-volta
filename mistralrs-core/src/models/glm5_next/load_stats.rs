//! Where a rank's weight load spends its time: wall-clock per step summed over the loading threads, bytes moved per step,
//! and the process's I/O and page-fault counters, reported once per loaded stage.

use std::{
    collections::BTreeMap,
    fmt,
    sync::{
        atomic::{AtomicU64, Ordering},
        Mutex,
    },
    time::{Duration, Instant},
};

use candle_core::{DType, Device, Result, Tensor};

/// One accounted piece of the load. Steps nest: `DenseLinear` and `Experts` include the steps they are made of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadStep {
    /// File bytes into host memory (page faults of the mapping, or reads into a buffer).
    Read,
    /// Host-side dtype conversion, transposes and slicing copies.
    Convert,
    /// Host-side stacking of per-expert tensors.
    Stack,
    /// Host to device copies and the device-side casts that follow them.
    Upload,
    /// Building the NVFP4 layer from its parts, including the device repack.
    Repack,
    /// A dense linear, end to end.
    DenseLinear,
    /// A routed-expert projection stack, end to end.
    Experts,
    /// Every other tensor of a layer, end to end.
    Small,
}

const STEPS: [LoadStep; 8] = [
    LoadStep::Read,
    LoadStep::Convert,
    LoadStep::Stack,
    LoadStep::Upload,
    LoadStep::Repack,
    LoadStep::DenseLinear,
    LoadStep::Experts,
    LoadStep::Small,
];

impl LoadStep {
    fn name(self) -> &'static str {
        match self {
            Self::Read => "read",
            Self::Convert => "convert",
            Self::Stack => "stack",
            Self::Upload => "upload",
            Self::Repack => "repack",
            Self::DenseLinear => "dense-linear",
            Self::Experts => "experts",
            Self::Small => "small",
        }
    }

    fn index(self) -> usize {
        self as usize
    }
}

static STEP_NANOS: [AtomicU64; STEPS.len()] = [const { AtomicU64::new(0) }; STEPS.len()];
static STEP_BYTES: [AtomicU64; STEPS.len()] = [const { AtomicU64::new(0) }; STEPS.len()];
static STEP_CALLS: [AtomicU64; STEPS.len()] = [const { AtomicU64::new(0) }; STEPS.len()];

pub fn add(step: LoadStep, elapsed: Duration, bytes: u64) {
    let i = step.index();
    STEP_NANOS[i].fetch_add(elapsed.as_nanos() as u64, Ordering::Relaxed);
    STEP_BYTES[i].fetch_add(bytes, Ordering::Relaxed);
    STEP_CALLS[i].fetch_add(1, Ordering::Relaxed);
}

/// Runs `f` and charges its wall-clock to `step`.
pub fn timed<T>(step: LoadStep, f: impl FnOnce() -> T) -> T {
    timed_bytes(step, 0, f)
}

/// [`timed`] that also counts `bytes` moved.
pub fn timed_bytes<T>(step: LoadStep, bytes: u64, f: impl FnOnce() -> T) -> T {
    let begin = Instant::now();
    let out = f();
    add(step, begin.elapsed(), bytes);
    out
}

/// What the kernel counted for this process; zeros where `/proc` is missing.
#[derive(Debug, Clone, Copy, Default)]
struct ProcCounters {
    read_bytes: u64,
    minor_faults: u64,
    major_faults: u64,
    user_secs: f64,
    system_secs: f64,
    peak_rss_kib: u64,
    page_cache_kib: u64,
    free_kib: u64,
}

fn field(text: &str, key: &str) -> u64 {
    text.lines()
        .find_map(|line| line.strip_prefix(key))
        .and_then(|rest| rest.trim_start_matches(':').split_whitespace().next())
        .and_then(|value| value.parse().ok())
        .unwrap_or(0)
}

impl ProcCounters {
    fn read() -> Self {
        let read = |path: &str| std::fs::read_to_string(path).unwrap_or_default();
        let io = read("/proc/self/io");
        let status = read("/proc/self/status");
        let meminfo = read("/proc/meminfo");
        let stat = read("/proc/self/stat");
        // Fields after the parenthesised command name: state is index 0, minflt 7, majflt 9, utime 11, stime 12.
        let tail: Vec<&str> = stat
            .rsplit_once(')')
            .map(|(_, rest)| rest.split_whitespace().collect())
            .unwrap_or_default();
        let at = |i: usize| tail.get(i).and_then(|v| v.parse::<u64>().ok()).unwrap_or(0);
        #[cfg(unix)]
        let ticks = unsafe { libc::sysconf(libc::_SC_CLK_TCK) }.max(1) as f64;
        #[cfg(not(unix))]
        let ticks = 100.0;
        Self {
            read_bytes: field(&io, "read_bytes"),
            minor_faults: at(7),
            major_faults: at(9),
            user_secs: at(11) as f64 / ticks,
            system_secs: at(12) as f64 / ticks,
            peak_rss_kib: field(&status, "VmHWM"),
            page_cache_kib: field(&meminfo, "Cached"),
            free_kib: field(&meminfo, "MemFree"),
        }
    }
}

/// A point in the load to measure from; [`LoadMark::report`] gives what happened since.
pub struct LoadMark {
    begin: Instant,
    counters: ProcCounters,
    steps: [(u64, u64, u64); STEPS.len()],
}

fn step_totals() -> [(u64, u64, u64); STEPS.len()] {
    std::array::from_fn(|i| {
        (
            STEP_NANOS[i].load(Ordering::Relaxed),
            STEP_BYTES[i].load(Ordering::Relaxed),
            STEP_CALLS[i].load(Ordering::Relaxed),
        )
    })
}

impl LoadMark {
    pub fn now() -> Self {
        Self {
            begin: Instant::now(),
            counters: ProcCounters::read(),
            steps: step_totals(),
        }
    }

    pub fn report(&self) -> LoadReport {
        let now = step_totals();
        let counters = ProcCounters::read();
        LoadReport {
            wall: self.begin.elapsed(),
            steps: std::array::from_fn(|i| {
                (
                    STEPS[i],
                    Duration::from_nanos(now[i].0 - self.steps[i].0),
                    now[i].1 - self.steps[i].1,
                    now[i].2 - self.steps[i].2,
                )
            }),
            read_bytes: counters.read_bytes.saturating_sub(self.counters.read_bytes),
            minor_faults: counters
                .minor_faults
                .saturating_sub(self.counters.minor_faults),
            major_faults: counters
                .major_faults
                .saturating_sub(self.counters.major_faults),
            user_secs: counters.user_secs - self.counters.user_secs,
            system_secs: counters.system_secs - self.counters.system_secs,
            peak_rss_kib: counters.peak_rss_kib,
            page_cache_delta_kib: counters.page_cache_kib as i64
                - self.counters.page_cache_kib as i64,
            free_kib: counters.free_kib,
        }
    }
}

pub struct LoadReport {
    wall: Duration,
    steps: [(LoadStep, Duration, u64, u64); STEPS.len()],
    read_bytes: u64,
    minor_faults: u64,
    major_faults: u64,
    user_secs: f64,
    system_secs: f64,
    peak_rss_kib: u64,
    page_cache_delta_kib: i64,
    free_kib: u64,
}

const GIB: f64 = (1u64 << 30) as f64;
const KIB_PER_GIB: f64 = (1u64 << 20) as f64;

impl fmt::Display for LoadReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "wall {:.1} s; steps (thread-seconds, GiB, calls):",
            self.wall.as_secs_f64()
        )?;
        for (step, time, bytes, calls) in self.steps {
            if calls > 0 {
                write!(
                    f,
                    " {} {:.1}/{:.2}/{}",
                    step.name(),
                    time.as_secs_f64(),
                    bytes as f64 / GIB,
                    calls
                )?;
            }
        }
        write!(
            f,
            "; cpu user {:.1} s sys {:.1} s; disk read {:.2} GiB; faults minor {} major {}; peak RSS {:.2} GiB; \
             page cache {:+.2} GiB; free {:.1} GiB",
            self.user_secs,
            self.system_secs,
            self.read_bytes as f64 / GIB,
            self.minor_faults,
            self.major_faults,
            self.peak_rss_kib as f64 / KIB_PER_GIB,
            self.page_cache_delta_kib as f64 / KIB_PER_GIB,
            self.free_kib as f64 / KIB_PER_GIB,
        )
    }
}

static DIGESTS: Mutex<Option<BTreeMap<String, u64>>> = Mutex::new(None);

const HASH_LANES: usize = 4;
const HASH_MUL: u64 = 0x9E37_79B9_7F4A_7C15;
const HASH_ROT: u32 = 29;

/// A 64-bit hash of `bytes` for comparing two loads of the same weights: four multiply-xor lanes over 8-byte words, then
/// the length. Not cryptographic.
pub fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut lanes = [HASH_MUL; HASH_LANES];
    let mut blocks = bytes.chunks_exact(8 * HASH_LANES);
    for block in &mut blocks {
        for (lane, word) in lanes.iter_mut().zip(block.chunks_exact(8)) {
            let word = u64::from_le_bytes(word.try_into().expect("8 bytes"));
            *lane = (*lane ^ word).wrapping_mul(HASH_MUL).rotate_left(HASH_ROT);
        }
    }
    let mut h = lanes.iter().fold(0u64, |h, lane| {
        (h ^ lane).wrapping_mul(HASH_MUL).rotate_left(HASH_ROT)
    });
    for byte in blocks.remainder() {
        h = (h ^ u64::from(*byte)).wrapping_mul(HASH_MUL);
    }
    (h ^ bytes.len() as u64).wrapping_mul(HASH_MUL)
}

/// Starts recording the digests of the tensors a load hands to the modules.
pub fn digests_enable() {
    *DIGESTS.lock().expect("digest lock") = Some(BTreeMap::new());
}

pub fn digests_enabled() -> bool {
    DIGESTS.lock().expect("digest lock").is_some()
}

/// Records the hash of `tensor`'s bytes under `name` when digests are on; the tensor is read back to the host.
pub fn record_digest(name: String, tensor: &Tensor) -> Result<()> {
    if !digests_enabled() {
        return Ok(());
    }
    let host = tensor.flatten_all()?.to_device(&Device::Cpu)?;
    macro_rules! hash_as {
        ($ty:ty) => {{
            let values = host.to_vec1::<$ty>()?;
            // Safety: the element type is plain old data, viewed as its own bytes.
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    values.as_ptr().cast::<u8>(),
                    values.len() * std::mem::size_of::<$ty>(),
                )
            };
            hash_bytes(bytes)
        }};
    }
    let hash = match host.dtype() {
        DType::U8 => hash_as!(u8),
        DType::F8E4M3 => hash_as!(float8::F8E4M3),
        DType::F16 => hash_as!(half::f16),
        DType::BF16 => hash_as!(half::bf16),
        DType::F32 => hash_as!(f32),
        other => candle_core::bail!("no digest of {other:?}"),
    };
    let tag = format!("{name} {:?} {:?}", host.dtype(), tensor.dims());
    DIGESTS
        .lock()
        .expect("digest lock")
        .get_or_insert_with(BTreeMap::new)
        .insert(tag, hash);
    Ok(())
}

/// The recorded digests as `HASH NAME` lines, sorted by name; turns recording off.
pub fn take_digest_lines() -> Vec<String> {
    DIGESTS
        .lock()
        .expect("digest lock")
        .take()
        .unwrap_or_default()
        .into_iter()
        .map(|(name, hash)| format!("{hash:016x} {name}"))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steps_are_indexed_in_declaration_order() {
        for (i, step) in STEPS.iter().enumerate() {
            assert_eq!(step.index(), i, "{}", step.name());
        }
    }

    #[test]
    fn a_timed_step_shows_in_the_next_report() {
        let mark = LoadMark::now();
        timed(LoadStep::Convert, || {
            std::thread::sleep(Duration::from_millis(5))
        });
        add(LoadStep::Read, Duration::ZERO, 1 << 20);
        let report = mark.report();
        let text = report.to_string();
        assert!(text.contains("convert"), "{text}");
        assert!(text.contains("read 0.0/0.00/1"), "{text}");
    }

    #[test]
    fn the_hash_tells_bytes_and_lengths_apart() {
        let a: Vec<u8> = (0..1000u32).map(|v| (v % 251) as u8).collect();
        let mut b = a.clone();
        assert_eq!(hash_bytes(&a), hash_bytes(&b));
        b[517] ^= 1;
        assert_ne!(hash_bytes(&a), hash_bytes(&b));
        assert_ne!(hash_bytes(&a), hash_bytes(&a[..999]));
        assert_ne!(hash_bytes(&[0u8; 8]), hash_bytes(&[0u8; 16]));
    }

    #[test]
    fn digests_record_only_when_enabled_and_sort_by_name() -> candle_core::Result<()> {
        let t = Tensor::new(&[1u8, 2, 3], &Device::Cpu)?;
        record_digest("off".to_string(), &t)?;
        assert!(take_digest_lines().is_empty());
        digests_enable();
        record_digest("b".to_string(), &t)?;
        record_digest("a".to_string(), &t.to_dtype(DType::F32)?)?;
        let lines = take_digest_lines();
        assert_eq!(lines.len(), 2);
        assert!(
            lines[0].contains(" a F32 [3]") && lines[1].contains(" b U8 [3]"),
            "{lines:?}"
        );
        assert!(!digests_enabled());
        Ok(())
    }

    #[test]
    fn proc_fields_parse_the_kernel_layout() {
        let text = "Cached:  1234 kB\nVmHWM:\t 99 kB\nread_bytes: 77\n";
        assert_eq!(field(text, "Cached"), 1234);
        assert_eq!(field(text, "VmHWM"), 99);
        assert_eq!(field(text, "read_bytes"), 77);
        assert_eq!(field(text, "absent"), 0);
    }
}
