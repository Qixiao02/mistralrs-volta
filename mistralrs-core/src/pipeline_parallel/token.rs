use std::sync::atomic::{fence, AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::sampler::Logprobs;

pub const RING_MAGIC: u64 = 0x4d52_5050_5449_4b4e;
pub const RING_VERSION: u32 = 1;
pub const RING_HEADER_BYTES: usize = 128;
const SLOT_HEADER_BYTES: usize = 16;
const SLOT_ALIGN: usize = 64;
const WORD: usize = size_of::<u64>();
/// Rings hold this many sampling steps so a slow reader can fall behind by a full in-flight window plus slack.
pub const DEFAULT_RING_SLOTS: usize = 16;
/// Largest token record a slot carries; a decode batch of 64 rows with 20 top logprobs each stays well under it.
pub const DEFAULT_RING_SLOT_PAYLOAD: usize = 256 * 1024;
const SPIN_WINDOW: Duration = Duration::from_micros(200);
const YIELD_WINDOW: Duration = Duration::from_millis(5);
const SLEEP_STEP: Duration = Duration::from_micros(100);
const CHECKS_PER_CLOCK_READ: u32 = 64;
const LIVENESS_PERIOD: Duration = Duration::from_millis(50);
const MAX_ROW_FAILURE_BYTES: usize = 1024;

/// What the last stage decided for one row; earlier stages replay it instead of sampling.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum RowOutcome {
    Sampled(Logprobs),
    Failed(String),
}

fn truncate_row_failure(mut msg: String) -> String {
    const SUFFIX: &str = "...";
    if msg.len() <= MAX_ROW_FAILURE_BYTES {
        return msg;
    }
    let mut end = MAX_ROW_FAILURE_BYTES - SUFFIX.len();
    while !msg.is_char_boundary(end) {
        end -= 1;
    }
    msg.truncate(end);
    msg.push_str(SUFFIX);
    msg
}

impl RowOutcome {
    pub fn from_result(result: &candle_core::Result<Logprobs>) -> Self {
        match result {
            Ok(logprobs) => Self::Sampled(logprobs.clone()),
            Err(err) => Self::Failed(truncate_row_failure(err.to_string())),
        }
    }

    pub fn into_result(self) -> candle_core::Result<Logprobs> {
        match self {
            Self::Sampled(logprobs) => Ok(logprobs),
            Self::Failed(reason) => Err(candle_core::Error::Msg(reason)),
        }
    }
}

/// The outcomes of one sampling step, in the row order every stage's scheduler agrees on.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TokenRecord {
    pub sample: u64,
    pub rows: Vec<RowOutcome>,
}

impl TokenRecord {
    pub fn encode(&self) -> serde_json::Result<Vec<u8>> {
        serde_json::to_vec(self)
    }

    pub fn decode(bytes: &[u8]) -> serde_json::Result<Self> {
        serde_json::from_slice(bytes)
    }
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum RingError {
    #[error("token record of {len} bytes exceeds the slot payload of {capacity} bytes")]
    TooLarge { len: usize, capacity: usize },
    #[error("token ring has magic {0:#x}, not a pipeline token ring")]
    Magic(u64),
    #[error("token ring is version {0}, this build speaks version {RING_VERSION}")]
    Version(u32),
    #[error("token ring region of {len} bytes is too small for {needed} bytes of slots")]
    Region { len: usize, needed: usize },
    #[error(
        "token ring of {slots} slots with {slot_payload} byte payloads does not fit the header"
    )]
    Geometry { slots: usize, slot_payload: usize },
    #[error("token record {wanted} was overwritten by record {found} before it was read")]
    Lapped { wanted: u64, found: u64 },
    #[error("no token record {0} arrived within {1:?}")]
    Timeout(u64, Duration),
    #[error("the token ring writer is gone")]
    WriterGone,
}

/// Memory a ring lives in: a shared file mapping across processes, an aligned buffer in tests.
pub trait RingRegion: Send + Sync {
    fn base(&self) -> *mut u8;
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Zeroed, 8-byte aligned heap memory.
pub struct HeapRegion {
    words: Box<[AtomicU64]>,
}

impl HeapRegion {
    pub fn new(bytes: usize) -> Self {
        let words = (0..bytes.div_ceil(WORD))
            .map(|_| AtomicU64::new(0))
            .collect();
        Self { words }
    }
}

impl RingRegion for HeapRegion {
    fn base(&self) -> *mut u8 {
        self.words.as_ptr() as *mut u8
    }

    fn len(&self) -> usize {
        self.words.len() * WORD
    }
}

impl RingRegion for std::sync::Arc<HeapRegion> {
    fn base(&self) -> *mut u8 {
        self.as_ref().base()
    }

    fn len(&self) -> usize {
        self.as_ref().len()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RingGeometry {
    pub slots: usize,
    pub slot_payload: usize,
}

impl RingGeometry {
    pub fn standard() -> Self {
        Self {
            slots: DEFAULT_RING_SLOTS,
            slot_payload: DEFAULT_RING_SLOT_PAYLOAD,
        }
    }

    fn slot_stride(&self) -> usize {
        (SLOT_HEADER_BYTES + self.slot_payload.next_multiple_of(WORD)).next_multiple_of(SLOT_ALIGN)
    }

    pub fn total_bytes(&self) -> usize {
        RING_HEADER_BYTES + self.slots * self.slot_stride()
    }
}

#[repr(C)]
struct RingHeader {
    magic: AtomicU64,
    version: AtomicU32,
    slots: AtomicU32,
    slot_payload: AtomicU32,
    writer_pid: AtomicU32,
}

#[repr(C)]
struct SlotHeader {
    seq: AtomicU64,
    len: AtomicU32,
    pad: AtomicU32,
}

const _: () = assert!(size_of::<RingHeader>() <= RING_HEADER_BYTES);
const _: () = assert!(size_of::<SlotHeader>() == SLOT_HEADER_BYTES);

/// Single-writer, many-reader ring of token records, one slot per sampling step, readable without any syscall.
///
/// Slot `n % slots` holds record `n`; a seqlock word says `2n + 1` while the writer fills it and `2n + 2` once complete.
pub struct TokenRing {
    region: Box<dyn RingRegion>,
    geometry: RingGeometry,
}

fn done_seq(sample: u64) -> u64 {
    2 * sample + 2
}

fn writing_seq(sample: u64) -> u64 {
    2 * sample + 1
}

impl TokenRing {
    /// Initialises a fresh ring in `region`; the writer calls this before anyone opens it.
    pub fn create(
        region: Box<dyn RingRegion>,
        geometry: RingGeometry,
        writer_pid: u32,
    ) -> Result<Self, RingError> {
        let needed = geometry.total_bytes();
        if region.len() < needed {
            return Err(RingError::Region {
                len: region.len(),
                needed,
            });
        }
        let ring = Self { region, geometry };
        let (Ok(slots), Ok(slot_payload)) = (
            u32::try_from(geometry.slots),
            u32::try_from(geometry.slot_payload),
        ) else {
            return Err(RingError::Geometry {
                slots: geometry.slots,
                slot_payload: geometry.slot_payload,
            });
        };
        let header = ring.header();
        header.version.store(RING_VERSION, Ordering::Relaxed);
        header.slots.store(slots, Ordering::Relaxed);
        header.slot_payload.store(slot_payload, Ordering::Relaxed);
        header.writer_pid.store(writer_pid, Ordering::Relaxed);
        header.magic.store(RING_MAGIC, Ordering::Release);
        Ok(ring)
    }

    /// Attaches to a ring a writer has already created, taking its geometry from the header.
    pub fn open(region: Box<dyn RingRegion>) -> Result<Self, RingError> {
        if region.len() < RING_HEADER_BYTES {
            return Err(RingError::Region {
                len: region.len(),
                needed: RING_HEADER_BYTES,
            });
        }
        let probe = Self {
            region,
            geometry: RingGeometry {
                slots: 0,
                slot_payload: 0,
            },
        };
        let header = probe.header();
        let magic = header.magic.load(Ordering::Acquire);
        if magic != RING_MAGIC {
            return Err(RingError::Magic(magic));
        }
        let version = header.version.load(Ordering::Relaxed);
        if version != RING_VERSION {
            return Err(RingError::Version(version));
        }
        let geometry = RingGeometry {
            slots: header.slots.load(Ordering::Relaxed) as usize,
            slot_payload: header.slot_payload.load(Ordering::Relaxed) as usize,
        };
        let needed = geometry.total_bytes();
        if probe.region.len() < needed {
            return Err(RingError::Region {
                len: probe.region.len(),
                needed,
            });
        }
        Ok(Self {
            region: probe.region,
            geometry,
        })
    }

    pub fn geometry(&self) -> RingGeometry {
        self.geometry
    }

    pub fn writer_pid(&self) -> u32 {
        self.header().writer_pid.load(Ordering::Relaxed)
    }

    fn header(&self) -> &RingHeader {
        // Safety: the region holds at least a header, 8-byte aligned, and lives as long as `self`.
        unsafe { &*(self.region.base() as *const RingHeader) }
    }

    fn slot(&self, sample: u64) -> (&SlotHeader, &[AtomicU64]) {
        let index = usize::try_from(sample % self.geometry.slots as u64)
            .expect("a remainder below the slot count fits usize");
        let offset = RING_HEADER_BYTES + index * self.geometry.slot_stride();
        let words = self.geometry.slot_payload.div_ceil(WORD);
        // Safety: `create` and `open` checked that every slot fits in the region; all of it is 8-byte aligned.
        unsafe {
            let slot = self.region.base().add(offset);
            (
                &*(slot as *const SlotHeader),
                std::slice::from_raw_parts(slot.add(SLOT_HEADER_BYTES) as *const AtomicU64, words),
            )
        }
    }

    /// Writer side: makes record `sample` visible to every reader.
    pub fn publish(&self, sample: u64, payload: &[u8]) -> Result<(), RingError> {
        if payload.len() > self.geometry.slot_payload {
            return Err(RingError::TooLarge {
                len: payload.len(),
                capacity: self.geometry.slot_payload,
            });
        }
        let (slot, words) = self.slot(sample);
        slot.seq.store(writing_seq(sample), Ordering::Relaxed);
        fence(Ordering::Release);
        for (word, chunk) in words.iter().zip(payload.chunks(WORD)) {
            let mut bytes = [0u8; WORD];
            bytes[..chunk.len()].copy_from_slice(chunk);
            word.store(u64::from_le_bytes(bytes), Ordering::Relaxed);
        }
        let len = u32::try_from(payload.len()).expect("checked against the slot payload above");
        slot.len.store(len, Ordering::Relaxed);
        slot.seq.store(done_seq(sample), Ordering::Release);
        Ok(())
    }

    /// Reader side: record `sample` if it is complete, `None` if the writer has not published it yet.
    pub fn try_read(&self, sample: u64) -> Result<Option<Vec<u8>>, RingError> {
        let (slot, words) = self.slot(sample);
        let first = slot.seq.load(Ordering::Acquire);
        if first == done_seq(sample) {
            let len = slot.len.load(Ordering::Relaxed) as usize;
            if len > self.geometry.slot_payload {
                return Ok(None);
            }
            let mut out = Vec::with_capacity(len.next_multiple_of(WORD));
            for word in &words[..len.div_ceil(WORD)] {
                out.extend_from_slice(&word.load(Ordering::Relaxed).to_le_bytes());
            }
            out.truncate(len);
            fence(Ordering::Acquire);
            if slot.seq.load(Ordering::Relaxed) == first {
                return Ok(Some(out));
            }
            return Ok(None);
        }
        if first > done_seq(sample) {
            return Err(RingError::Lapped {
                wanted: sample,
                found: first.saturating_sub(1) / 2,
            });
        }
        Ok(None)
    }

    /// Polls until record `sample` arrives, checking `writer_alive` while it waits.
    pub fn wait(
        &self,
        sample: u64,
        timeout: Duration,
        mut writer_alive: impl FnMut() -> bool,
    ) -> Result<Vec<u8>, RingError> {
        let start = Instant::now();
        let mut backoff = Backoff::default();
        let mut next_liveness = LIVENESS_PERIOD;
        loop {
            if let Some(payload) = self.try_read(sample)? {
                return Ok(payload);
            }
            let waited = backoff.pause();
            if waited >= next_liveness {
                next_liveness = waited + LIVENESS_PERIOD;
                if !writer_alive() {
                    // the record may have landed just before the writer exited
                    return self.try_read(sample)?.ok_or(RingError::WriterGone);
                }
                if waited >= timeout {
                    return Err(RingError::Timeout(sample, start.elapsed()));
                }
            }
        }
    }
}

/// Spin, then yield, then sleep: decode steps answer within the spin window, long prefills fall through to the sleep.
#[derive(Default)]
pub struct Backoff {
    started: Option<Instant>,
    checks: u32,
    elapsed: Duration,
}

impl Backoff {
    /// One wait step; returns how long this backoff has been running, as of the last clock read.
    pub fn pause(&mut self) -> Duration {
        let started = *self.started.get_or_insert_with(Instant::now);
        self.checks = self.checks.wrapping_add(1);
        if self.checks.is_multiple_of(CHECKS_PER_CLOCK_READ) {
            self.elapsed = started.elapsed();
        }
        match Self::phase(self.elapsed) {
            Phase::Spin => std::hint::spin_loop(),
            Phase::Yield => std::thread::yield_now(),
            Phase::Sleep => std::thread::sleep(SLEEP_STEP),
        }
        self.elapsed
    }

    fn phase(elapsed: Duration) -> Phase {
        if elapsed < SPIN_WINDOW {
            Phase::Spin
        } else if elapsed < YIELD_WINDOW {
            Phase::Yield
        } else {
            Phase::Sleep
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Phase {
    Spin,
    Yield,
    Sleep,
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    fn shared_pair(geometry: RingGeometry, writer_pid: u32) -> (TokenRing, TokenRing) {
        let region = Arc::new(HeapRegion::new(geometry.total_bytes()));
        let writer = TokenRing::create(Box::new(region.clone()), geometry, writer_pid).unwrap();
        let reader = TokenRing::open(Box::new(region)).unwrap();
        (writer, reader)
    }

    fn geometry() -> RingGeometry {
        RingGeometry {
            slots: 4,
            slot_payload: 100,
        }
    }

    fn ring() -> TokenRing {
        let geometry = geometry();
        TokenRing::create(
            Box::new(HeapRegion::new(geometry.total_bytes())),
            geometry,
            1,
        )
        .unwrap()
    }

    #[test]
    fn records_round_trip_with_failures_and_logprobs() {
        let record = TokenRecord {
            sample: 7,
            rows: vec![
                RowOutcome::Sampled(Logprobs {
                    token: 42,
                    logprob: -1.25,
                    bytes: Some("hi".to_string()),
                    top_logprobs: Some(vec![crate::sampler::TopLogprob {
                        token: 9,
                        logprob: -2.0,
                        bytes: None,
                    }]),
                }),
                RowOutcome::Failed("grammar rejected every token".to_string()),
            ],
        };
        let decoded = TokenRecord::decode(&record.encode().unwrap()).unwrap();
        assert_eq!(decoded.sample, 7);
        let RowOutcome::Sampled(first) = &decoded.rows[0] else {
            panic!("first row lost its sample");
        };
        assert_eq!((first.token, first.logprob), (42, -1.25));
        assert_eq!(first.top_logprobs.as_ref().unwrap()[0].token, 9);
        let err = decoded.rows[1].clone().into_result().unwrap_err();
        assert!(err.to_string().contains("grammar rejected"));
    }

    #[test]
    fn a_published_record_is_read_back_exactly() {
        let ring = ring();
        assert_eq!(ring.try_read(0).unwrap(), None);
        let payload = (0..77u8).collect::<Vec<_>>();
        ring.publish(0, &payload).unwrap();
        assert_eq!(ring.try_read(0).unwrap().unwrap(), payload);
        assert_eq!(ring.try_read(0).unwrap().unwrap(), payload);
        assert_eq!(ring.try_read(1).unwrap(), None);
        ring.publish(1, b"").unwrap();
        assert_eq!(ring.try_read(1).unwrap().unwrap(), Vec::<u8>::new());
    }

    #[test]
    fn a_reader_that_fell_a_lap_behind_is_told() {
        let ring = ring();
        for sample in 0..6u64 {
            ring.publish(sample, &[u8::try_from(sample).unwrap()])
                .unwrap();
        }
        assert_eq!(
            ring.try_read(0),
            Err(RingError::Lapped {
                wanted: 0,
                found: 4
            })
        );
        assert_eq!(ring.try_read(5).unwrap().unwrap(), vec![5]);
        assert_eq!(ring.try_read(4).unwrap().unwrap(), vec![4]);
    }

    #[test]
    fn oversized_records_are_refused() {
        let ring = ring();
        assert_eq!(
            ring.publish(0, &[0; 101]),
            Err(RingError::TooLarge {
                len: 101,
                capacity: 100
            })
        );
        assert_eq!(ring.try_read(0).unwrap(), None);
    }

    #[test]
    fn open_rejects_foreign_memory_and_reads_the_geometry() {
        let blank = TokenRing::open(Box::new(HeapRegion::new(4096)));
        assert!(matches!(blank, Err(RingError::Magic(0))));

        let geometry = geometry();
        let (writer, reader) = shared_pair(geometry, 4242);
        assert_eq!(reader.geometry(), geometry);
        assert_eq!(reader.writer_pid(), 4242);
        writer.publish(3, b"abc").unwrap();
        assert_eq!(reader.try_read(3).unwrap().unwrap(), b"abc".to_vec());

        let small = TokenRing::create(Box::new(HeapRegion::new(64)), geometry, 1);
        assert!(matches!(small, Err(RingError::Region { .. })));
    }

    #[test]
    fn a_waiting_reader_sees_a_record_published_from_another_thread() {
        // roomy enough that a late-starting reader thread cannot be lapped
        let (writer, reader) = shared_pair(
            RingGeometry {
                slots: 64,
                slot_payload: 16,
            },
            1,
        );
        let handle = std::thread::spawn(move || {
            for sample in 0..50u64 {
                reader
                    .wait(sample, Duration::from_secs(5), || true)
                    .map(|payload| (sample, payload))
                    .unwrap();
            }
        });
        for sample in 0..50u64 {
            std::thread::sleep(Duration::from_micros(50));
            writer.publish(sample, &sample.to_le_bytes()).unwrap();
        }
        handle.join().unwrap();
    }

    #[test]
    fn waiting_reports_a_dead_writer_and_a_timeout() {
        let ring = ring();
        let gone = ring.wait(0, Duration::from_secs(5), || false);
        assert_eq!(gone, Err(RingError::WriterGone));
        let timed_out = ring.wait(0, Duration::from_millis(60), || true);
        assert!(matches!(timed_out, Err(RingError::Timeout(0, _))));
    }

    #[test]
    fn a_record_published_just_before_the_writer_died_is_still_delivered() {
        let ring = ring();
        ring.publish(0, b"last words").unwrap();
        let got = ring.wait(0, Duration::from_secs(1), || false).unwrap();
        assert_eq!(got, b"last words".to_vec());
    }

    #[test]
    fn backoff_phases_follow_elapsed_time() {
        assert_eq!(Backoff::phase(Duration::ZERO), Phase::Spin);
        assert_eq!(Backoff::phase(SPIN_WINDOW), Phase::Yield);
        assert_eq!(Backoff::phase(YIELD_WINDOW), Phase::Sleep);
    }

    #[test]
    fn row_outcome_truncates_oversized_multibyte_failure() {
        let big = "界".repeat(600);
        assert_eq!(big.len(), 1800);
        let outcome = RowOutcome::from_result(&Err(candle_core::Error::Msg(big)));
        let RowOutcome::Failed(reason) = outcome else {
            panic!("expected Failed variant");
        };
        assert!(reason.len() <= MAX_ROW_FAILURE_BYTES);
        assert!(reason.ends_with("..."));
        assert!(reason.len() > 3);
    }
}
