//! Engine liveness: the loop stamps each phase it enters, and a monitor thread reports a loop that stops moving and can
//! stop the process so a supervisor restarts it.

use std::{
    fmt,
    num::ParseIntError,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Weak,
    },
    time::{Duration, Instant},
};

pub const STALL_REPORT_ENV: &str = "MISTRALRS_ENGINE_STALL_REPORT_S";
pub const STALL_STOP_ENV: &str = "MISTRALRS_ENGINE_STALL_STOP_S";
const MONITOR_TICK: Duration = Duration::from_secs(1);
const MONITOR_THREAD_NAME: &str = "engine-stall-monitor";
const PHASE_SHIFT: u32 = 56;
const STAMP_MASK: u64 = (1 << PHASE_SHIFT) - 1;
const PHASE_AGE_METRIC: &str = "mistralrs_engine_phase_age_seconds";
const STALLS_METRIC: &str = "mistralrs_engine_stalls_total";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum EnginePhase {
    Idle = 0,
    Admission = 1,
    MemoryPreflight = 2,
    Prompt = 3,
    Decode = 4,
}

impl EnginePhase {
    const ALL: [Self; 5] = [
        Self::Idle,
        Self::Admission,
        Self::MemoryPreflight,
        Self::Prompt,
        Self::Decode,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Admission => "admission",
            Self::MemoryPreflight => "memory preflight",
            Self::Prompt => "prompt",
            Self::Decode => "decode",
        }
    }

    fn from_bits(bits: u64) -> Self {
        Self::ALL
            .into_iter()
            .find(|phase| *phase as u64 == bits)
            .unwrap_or(Self::Idle)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RunningPhase {
    pub phase: EnginePhase,
    pub age: Duration,
}

/// The phase the engine loop is in and when it entered it, packed into one word so a reader never sees a torn pair.
pub struct EngineProgress {
    epoch: Instant,
    state: AtomicU64,
}

impl Default for EngineProgress {
    fn default() -> Self {
        Self {
            epoch: Instant::now(),
            state: AtomicU64::new(0),
        }
    }
}

impl EngineProgress {
    /// Restarts the phase clock, also when the phase repeats.
    pub fn enter(&self, phase: EnginePhase) {
        self.enter_at(phase, self.epoch.elapsed());
    }

    pub fn idle(&self) {
        self.enter(EnginePhase::Idle);
    }

    pub fn running(&self) -> Option<RunningPhase> {
        self.running_at(self.epoch.elapsed())
    }

    fn enter_at(&self, phase: EnginePhase, since_epoch: Duration) {
        let stamp = u64::try_from(since_epoch.as_millis())
            .unwrap_or(STAMP_MASK)
            .min(STAMP_MASK);
        self.state
            .store(((phase as u64) << PHASE_SHIFT) | stamp, Ordering::Release);
    }

    fn running_at(&self, since_epoch: Duration) -> Option<RunningPhase> {
        let state = self.state.load(Ordering::Acquire);
        let phase = EnginePhase::from_bits(state >> PHASE_SHIFT);
        (phase != EnginePhase::Idle).then(|| RunningPhase {
            phase,
            age: since_epoch.saturating_sub(Duration::from_millis(state & STAMP_MASK)),
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StallVerdict {
    Moving,
    Stalled,
    Stop,
}

/// How long one engine phase may run before it is reported, and before the process exits for a supervisor restart.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StallPolicy {
    report_after: Option<Duration>,
    stop_after: Option<Duration>,
}

impl StallPolicy {
    pub const DISABLED: Self = Self {
        report_after: None,
        stop_after: None,
    };

    pub fn new(report_after: Option<Duration>, stop_after: Option<Duration>) -> Self {
        Self {
            report_after,
            stop_after,
        }
    }

    pub fn from_env() -> Self {
        Self::new(env_limit(STALL_REPORT_ENV), env_limit(STALL_STOP_ENV))
    }

    pub fn is_enabled(self) -> bool {
        self != Self::DISABLED
    }

    pub fn verdict(self, running: Option<Duration>) -> StallVerdict {
        let past = |limit: Option<Duration>| limit.zip(running).is_some_and(|(l, age)| age >= l);
        if past(self.stop_after) {
            StallVerdict::Stop
        } else if past(self.report_after) {
            StallVerdict::Stalled
        } else {
            StallVerdict::Moving
        }
    }
}

/// Whole seconds; zero switches the limit off.
fn parse_limit(value: &str) -> Result<Option<Duration>, ParseIntError> {
    let seconds = value.trim().parse::<u64>()?;
    Ok((seconds > 0).then(|| Duration::from_secs(seconds)))
}

fn env_limit(name: &str) -> Option<Duration> {
    let value = std::env::var(name).ok()?;
    parse_limit(&value).unwrap_or_else(|err| {
        tracing::warn!("{name}={value:?} is not a number of seconds ({err}); the limit stays off");
        None
    })
}

/// An engine past its report limit, as a health check shows it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngineStall {
    pub model: String,
    pub phase: EnginePhase,
    pub age: Duration,
}

impl fmt::Display for EngineStall {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "engine {} has not moved for {} s (phase: {})",
            self.model,
            self.age.as_secs(),
            self.phase.label()
        )
    }
}

pub(crate) fn engine_stall(
    model: &str,
    progress: &EngineProgress,
    policy: StallPolicy,
) -> Option<EngineStall> {
    let running = progress.running()?;
    (policy.verdict(Some(running.age)) != StallVerdict::Moving).then(|| EngineStall {
        model: model.to_string(),
        phase: running.phase,
        age: running.age,
    })
}

/// The monitor ends with the engine: it only holds a weak handle.
pub(crate) fn spawn_stall_monitor(progress: &Arc<EngineProgress>, policy: StallPolicy) {
    if !policy.is_enabled() {
        return;
    }
    let progress = Arc::downgrade(progress);
    let spawned = std::thread::Builder::new()
        .name(MONITOR_THREAD_NAME.to_string())
        .spawn(move || monitor(progress, policy));
    if let Err(err) = spawned {
        tracing::warn!("engine stall monitor could not start: {err}");
    }
}

fn monitor(progress: Weak<EngineProgress>, policy: StallPolicy) {
    let mut reported = false;
    loop {
        std::thread::sleep(MONITOR_TICK);
        let Some(running) = progress.upgrade().map(|progress| progress.running()) else {
            return;
        };
        metrics::gauge!(PHASE_AGE_METRIC).set(running.map_or(0.0, |r| r.age.as_secs_f64()));
        match (policy.verdict(running.map(|r| r.age)), running) {
            (StallVerdict::Stop, Some(running)) => crate::distributed::group_fail_stop(&format!(
                "the engine has not moved for {} s in its {} phase",
                running.age.as_secs(),
                running.phase.label()
            )),
            (StallVerdict::Stalled, Some(running)) if !reported => {
                reported = true;
                metrics::counter!(STALLS_METRIC).increment(1);
                tracing::error!(
                    "engine has not moved for {} s in its {} phase",
                    running.age.as_secs(),
                    running.phase.label()
                );
            }
            (StallVerdict::Moving, _) => reported = false,
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SECOND: Duration = Duration::from_secs(1);

    #[test]
    fn idle_engine_is_not_running() {
        let progress = EngineProgress::default();
        assert_eq!(progress.running_at(100 * SECOND), None);
        progress.enter_at(EnginePhase::Decode, 5 * SECOND);
        progress.enter_at(EnginePhase::Idle, 6 * SECOND);
        assert_eq!(progress.running_at(100 * SECOND), None);
    }

    #[test]
    fn age_counts_from_the_last_phase_entry() {
        let progress = EngineProgress::default();
        progress.enter_at(EnginePhase::Admission, 2 * SECOND);
        progress.enter_at(EnginePhase::Prompt, 7 * SECOND);
        assert_eq!(
            progress.running_at(10 * SECOND),
            Some(RunningPhase {
                phase: EnginePhase::Prompt,
                age: 3 * SECOND
            })
        );
        progress.enter_at(EnginePhase::Prompt, 9 * SECOND);
        assert_eq!(progress.running_at(10 * SECOND).unwrap().age, SECOND);
    }

    #[test]
    fn every_phase_survives_the_packed_word() {
        let progress = EngineProgress::default();
        for phase in EnginePhase::ALL {
            progress.enter_at(phase, SECOND);
            let expected = (phase != EnginePhase::Idle).then_some(phase);
            assert_eq!(progress.running_at(SECOND).map(|r| r.phase), expected);
        }
    }

    #[test]
    fn verdict_follows_both_limits() {
        let policy = StallPolicy::new(Some(60 * SECOND), Some(300 * SECOND));
        assert_eq!(policy.verdict(None), StallVerdict::Moving);
        assert_eq!(policy.verdict(Some(59 * SECOND)), StallVerdict::Moving);
        assert_eq!(policy.verdict(Some(60 * SECOND)), StallVerdict::Stalled);
        assert_eq!(policy.verdict(Some(299 * SECOND)), StallVerdict::Stalled);
        assert_eq!(policy.verdict(Some(300 * SECOND)), StallVerdict::Stop);
    }

    #[test]
    fn disabled_policy_never_trips() {
        assert!(!StallPolicy::DISABLED.is_enabled());
        assert_eq!(
            StallPolicy::DISABLED.verdict(Some(Duration::MAX)),
            StallVerdict::Moving
        );
        let stop_only = StallPolicy::new(None, Some(10 * SECOND));
        assert!(stop_only.is_enabled());
        assert_eq!(stop_only.verdict(Some(9 * SECOND)), StallVerdict::Moving);
        assert_eq!(stop_only.verdict(Some(10 * SECOND)), StallVerdict::Stop);
    }

    #[test]
    fn limit_parsing() {
        assert_eq!(parse_limit("300"), Ok(Some(300 * SECOND)));
        assert_eq!(parse_limit(" 45 "), Ok(Some(45 * SECOND)));
        assert_eq!(parse_limit("0"), Ok(None));
        assert!(parse_limit("5m").is_err());
        assert!(parse_limit("-1").is_err());
        assert!(parse_limit("").is_err());
    }

    #[test]
    fn stall_is_reported_only_past_the_report_limit() {
        let progress = EngineProgress::default();
        let policy = StallPolicy::new(Some(Duration::ZERO), None);
        assert_eq!(engine_stall("m", &progress, policy), None);
        progress.enter(EnginePhase::Decode);
        let stall =
            engine_stall("m", &progress, policy).expect("a running phase past a zero limit");
        assert_eq!(
            (stall.model.as_str(), stall.phase),
            ("m", EnginePhase::Decode)
        );
        assert_eq!(engine_stall("m", &progress, StallPolicy::DISABLED), None);
    }
}
