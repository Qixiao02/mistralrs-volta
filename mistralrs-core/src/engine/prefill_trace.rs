//! Opt-in accounting for the prompt path's untimed work: setup before `total_prompt_time` starts
//! and bookkeeping after it stops. Every hook is a no-op unless `MISTRALRS_W1_TTFT_TRACE` is set.

use std::sync::{
    atomic::{AtomicU64, Ordering},
    LazyLock, Mutex, OnceLock,
};
use std::time::{Duration, Instant};

const TRACE_ENV: &str = "MISTRALRS_W1_TTFT_TRACE";

// Sequential chain inside one engine prompt step, in the order the marks are taken.
const SEQUENTIAL: [&str; 9] = [
    "preflight",
    "install",
    "mm_prepare",
    "mm_inputs",
    "chunk_setup",
    "forward",
    "snapshot",
    "engine_post",
    "loop_overhead",
];
// Nested probes; they overlap the sequential buckets above and are reported separately.
const NESTED: [&str; 6] = [
    "mm_detok",
    "mm_encode",
    "mm_mrope",
    "mm_scan",
    "preflight_plan",
    "sync_wait",
];
const BUCKETS: usize = 15;

struct Active {
    seq_id: usize,
    prompt_len: usize,
    chunk_end: usize,
    chunk_index: u64,
    is_final: bool,
    carry: [Duration; BUCKETS],
    request_started: Instant,
    last: Instant,
    closed: Option<Instant>,
    engine_step: Option<Duration>,
    buckets: [Duration; BUCKETS],
}

static ENABLED: OnceLock<bool> = OnceLock::new();
static ACTIVE: LazyLock<Mutex<Option<Active>>> = LazyLock::new(|| Mutex::new(None));
static CHUNK_COUNTER: AtomicU64 = AtomicU64::new(0);

fn label_index(label: &str) -> usize {
    if let Some(index) = SEQUENTIAL.iter().position(|candidate| *candidate == label) {
        return index;
    }
    if let Some(index) = NESTED.iter().position(|candidate| *candidate == label) {
        return SEQUENTIAL.len() + index;
    }
    panic!("prefill trace label {label} is not declared")
}

fn label_name(index: usize) -> &'static str {
    if index < SEQUENTIAL.len() {
        SEQUENTIAL[index]
    } else {
        NESTED[index - SEQUENTIAL.len()]
    }
}

pub(crate) fn enabled() -> bool {
    *ENABLED.get_or_init(|| {
        std::env::var(TRACE_ENV).is_ok_and(|value| value != "0" && !value.is_empty())
    })
}

impl Active {
    fn lap(&mut self, now: Instant, label: &str) {
        let index = label_index(label);
        self.buckets[index] += now.saturating_duration_since(self.last);
        self.last = now;
    }

    fn add(&mut self, label: &str, duration: Duration) {
        self.buckets[label_index(label)] += duration;
    }

    fn request_totals(&self) -> [Duration; BUCKETS] {
        let mut totals = self.carry;
        for (slot, bucket) in totals.iter_mut().zip(self.buckets.iter()) {
            *slot += *bucket;
        }
        totals
    }
}

pub(crate) fn begin_prompt_step(seq_id: usize, prompt_len: usize, chunk_end: usize) {
    if !enabled() {
        return;
    }
    let chunk_index = CHUNK_COUNTER.fetch_add(1, Ordering::Relaxed);
    let now = Instant::now();
    let mut guard = ACTIVE.lock().expect("prefill trace lock poisoned");
    let previous = guard.take();
    let (carry, request_started) = match previous {
        Some(mut previous) => {
            previous.lap(now, "loop_overhead");
            let carry = previous.request_totals();
            let request_started = if previous.is_final {
                now
            } else {
                previous.request_started
            };
            let request_carry = if previous.is_final {
                [Duration::ZERO; BUCKETS]
            } else {
                carry
            };
            log_step(&previous);
            (request_carry, request_started)
        }
        None => ([Duration::ZERO; BUCKETS], now),
    };
    *guard = Some(Active {
        seq_id,
        prompt_len,
        chunk_end,
        chunk_index,
        is_final: chunk_end >= prompt_len,
        carry,
        request_started,
        last: now,
        closed: None,
        engine_step: None,
        buckets: [Duration::ZERO; BUCKETS],
    });
}

/// Kill switch for one W1 fix: unset keeps `default`, `0` disables it.
pub(crate) fn switch(name: &'static str, default: bool) -> bool {
    std::env::var(name).map_or(default, |value| value != "0" && !value.is_empty())
}

/// Records the time since the previous sequential mark under `label`.
pub(crate) fn lap(label: &'static str) {
    if !enabled() {
        return;
    }
    let now = Instant::now();
    let mut guard = ACTIVE.lock().expect("prefill trace lock poisoned");
    if let Some(active) = guard.as_mut() {
        if active.closed.is_none() {
            active.lap(now, label);
        }
    }
}

/// Times a nested region without moving the sequential chain.
pub(crate) fn timed<T>(label: &'static str, f: impl FnOnce() -> T) -> T {
    if !enabled() {
        return f();
    }
    let start = Instant::now();
    let out = f();
    let elapsed = start.elapsed();
    let mut guard = ACTIVE.lock().expect("prefill trace lock poisoned");
    if let Some(active) = guard.as_mut() {
        active.add(label, elapsed);
    }
    out
}

/// Closes the current chunk after the engine booked its forward time.
pub(crate) fn end_prompt_step(engine_step: Duration) {
    if !enabled() {
        return;
    }
    let now = Instant::now();
    let mut guard = ACTIVE.lock().expect("prefill trace lock poisoned");
    let Some(active) = guard.as_mut() else {
        return;
    };
    if active.closed.is_some() {
        return;
    }
    active.engine_step = Some(engine_step);
    active.closed = Some(now);
    if active.is_final {
        log_request(active);
    }
}

fn format_buckets(buckets: &[Duration; BUCKETS]) -> String {
    let mut fields = String::new();
    for (index, bucket) in buckets.iter().enumerate() {
        if bucket.is_zero() {
            continue;
        }
        fields.push_str(&format!(" {}={}", label_name(index), bucket.as_micros()));
    }
    fields
}

fn log_step(active: &Active) {
    let engine_step = active.engine_step.map_or(0, |step| step.as_micros());
    tracing::info!(
        "[w1] prompt_chunk seq={} chunk_index={} prompt_len={} chunk_end={} final={} engine_prompt_us={} wall_us={}",
        active.seq_id,
        active.chunk_index,
        active.prompt_len,
        active.chunk_end,
        active.is_final,
        engine_step,
        active.last.saturating_duration_since(active.request_started).as_micros()
    );
    let fields = format_buckets(&active.buckets);
    if !fields.is_empty() {
        tracing::info!("[w1] prompt_chunk_buckets seq={}{}", active.seq_id, fields);
    }
}

fn log_request(active: &Active) {
    let totals = active.request_totals();
    // `engine_prompt` is the engine's own bookkeeping: the forward windows plus the chunk tail it
    // books through `step_exec_time`. The untimed remainder is what the client sees on top of it.
    let forward = totals[label_index("forward")];
    let engine_booked =
        forward + totals[label_index("engine_post")] + totals[label_index("loop_overhead")];
    let untimed = totals
        .iter()
        .map(|bucket| *bucket)
        .sum::<Duration>()
        .saturating_sub(engine_booked);
    tracing::info!(
        "[w1] prompt_request seq={} prompt_len={} engine_prompt_us={} untimed_us={} wall_us={}{}",
        active.seq_id,
        active.prompt_len,
        forward.as_micros(),
        untimed.as_micros(),
        active
            .closed
            .unwrap_or(active.last)
            .saturating_duration_since(active.request_started)
            .as_micros(),
        format_buckets(&totals)
    );
    metrics::histogram!("mistralrs_prefill_preflight_seconds")
        .record(totals[label_index("preflight")].as_secs_f64());
    metrics::histogram!("mistralrs_prefill_snapshot_seconds")
        .record(totals[label_index("snapshot")].as_secs_f64());
    metrics::histogram!("mistralrs_prefill_untimed_seconds").record(untimed.as_secs_f64());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn declared_labels_round_trip() {
        for (index, label) in SEQUENTIAL.iter().enumerate() {
            assert_eq!(label_index(label), index);
            assert_eq!(label_name(index), *label);
        }
        for (offset, label) in NESTED.iter().enumerate() {
            assert_eq!(label_index(label), SEQUENTIAL.len() + offset);
            assert_eq!(label_name(SEQUENTIAL.len() + offset), *label);
        }
    }

    #[test]
    fn trace_is_off_unless_requested() {
        if std::env::var(TRACE_ENV).is_ok() {
            return;
        }
        assert!(!enabled());
    }
}
