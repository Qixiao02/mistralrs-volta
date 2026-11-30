use std::time::{Duration, Instant};

use either::Either;

use crate::{
    distributed::ClusterMemoryOp,
    pipeline::{ClusterVramHealth, VramAdmissionEstimate},
    request::{NormalRequest, Request, RequestMessage},
};

const BYTES_PER_MIB: usize = 1 << 20;
const CHAT_TEMPLATE_OVERHEAD_TOKENS: usize = 64;
const MULTIMODAL_IMAGE_ESTIMATE_TOKENS: usize = 1024;
const TOOL_DEF_ESTIMATE_TOKENS: usize = 128;

const DEFAULT_FRAG_TRIGGER_MIB: usize = 1280;
const DEFAULT_FRAG_AVAIL_MIB: usize = 2048;
const DEFAULT_HARD_AVAIL_MIB: usize = 1024;
const DEFAULT_WASH_TOKEN_INTERVAL: u64 = 50_000_000;
const DEFAULT_SAFETY_MARGIN_MIB: usize = 768;
const DEFAULT_PROBE_STEP_INTERVAL: u64 = 256;
const DEFAULT_MAX_DRAIN_WAIT_SECS: u64 = 30;
const DEFAULT_WASH_COOLDOWN_SECS: u64 = 60;
const ADMISSION_REPROBE_INTERVAL: Duration = Duration::from_millis(500);

const FRAG_TRIGGER_ENV: &str = "MISTRALRS_POOL_WASH_FRAG_MIB";
const FRAG_AVAIL_ENV: &str = "MISTRALRS_POOL_WASH_AVAIL_MIB";
const HARD_AVAIL_ENV: &str = "MISTRALRS_POOL_WASH_HARD_AVAIL_MIB";
const WASH_TOKENS_ENV: &str = "MISTRALRS_POOL_WASH_TOKENS";
const SAFETY_MARGIN_ENV: &str = "MISTRALRS_VRAM_ADMISSION_MARGIN_MIB";
const DRAIN_TIMEOUT_ENV: &str = "MISTRALRS_POOL_DRAIN_TIMEOUT_SECS";
const COOLDOWN_ENV: &str = "MISTRALRS_POOL_WASH_COOLDOWN_SECS";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ClusterVramConfig {
    pub frag_trigger_bytes: usize,
    pub frag_avail_bytes: usize,
    pub hard_avail_bytes: usize,
    pub wash_token_interval: u64,
    pub admission_safety_margin_bytes: usize,
    pub probe_step_interval: u64,
    pub max_drain_wait: Duration,
    pub wash_cooldown: Duration,
}

impl Default for ClusterVramConfig {
    fn default() -> Self {
        Self {
            frag_trigger_bytes: DEFAULT_FRAG_TRIGGER_MIB * BYTES_PER_MIB,
            frag_avail_bytes: DEFAULT_FRAG_AVAIL_MIB * BYTES_PER_MIB,
            hard_avail_bytes: DEFAULT_HARD_AVAIL_MIB * BYTES_PER_MIB,
            wash_token_interval: DEFAULT_WASH_TOKEN_INTERVAL,
            admission_safety_margin_bytes: DEFAULT_SAFETY_MARGIN_MIB * BYTES_PER_MIB,
            probe_step_interval: DEFAULT_PROBE_STEP_INTERVAL,
            max_drain_wait: Duration::from_secs(DEFAULT_MAX_DRAIN_WAIT_SECS),
            wash_cooldown: Duration::from_secs(DEFAULT_WASH_COOLDOWN_SECS),
        }
    }
}

impl ClusterVramConfig {
    pub(super) fn from_env() -> Self {
        Self::from_lookup(|name| std::env::var(name).ok())
    }

    fn from_lookup(lookup: impl Fn(&str) -> Option<String>) -> Self {
        let default = Self::default();
        let parse_mib = |name: &str, fallback: usize| {
            lookup(name)
                .and_then(|v| v.trim().parse::<usize>().ok())
                .and_then(|mib| mib.checked_mul(BYTES_PER_MIB))
                .unwrap_or(fallback)
        };
        let parse_u64 = |name: &str, fallback: u64| {
            lookup(name)
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(fallback)
        };
        Self {
            frag_trigger_bytes: parse_mib(FRAG_TRIGGER_ENV, default.frag_trigger_bytes),
            frag_avail_bytes: parse_mib(FRAG_AVAIL_ENV, default.frag_avail_bytes),
            hard_avail_bytes: parse_mib(HARD_AVAIL_ENV, default.hard_avail_bytes),
            wash_token_interval: parse_u64(WASH_TOKENS_ENV, default.wash_token_interval),
            admission_safety_margin_bytes: parse_mib(
                SAFETY_MARGIN_ENV,
                default.admission_safety_margin_bytes,
            ),
            probe_step_interval: default.probe_step_interval,
            max_drain_wait: Duration::from_secs(parse_u64(
                DRAIN_TIMEOUT_ENV,
                DEFAULT_MAX_DRAIN_WAIT_SECS,
            )),
            wash_cooldown: Duration::from_secs(parse_u64(COOLDOWN_ENV, DEFAULT_WASH_COOLDOWN_SECS)),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WashReason {
    Fragmentation,
    HardLowAvailable,
    TokenMilestone,
    AdmissionDemand,
}

impl WashReason {
    pub(super) fn label(self) -> &'static str {
        match self {
            Self::Fragmentation => "fragmentation",
            Self::HardLowAvailable => "hard_low_avail",
            Self::TokenMilestone => "token_milestone",
            Self::AdmissionDemand => "admission_demand",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DrainPhase {
    Normal,
    Draining {
        started: Instant,
        reason: WashReason,
    },
    Cooldown {
        until: Instant,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AdmissionDecision {
    Admit,
    HoldForDrain,
    RejectTooLarge {
        required_bytes: usize,
        available_bytes: usize,
    },
}

pub(super) struct ClusterVramController {
    config: ClusterVramConfig,
    phase: DrainPhase,
    last_health: Option<ClusterVramHealth>,
    last_probe_at: Option<Instant>,
    steps_since_probe: u64,
    tokens_since_wash: u64,
    sequences_finished_since_probe: bool,
    admission_held: bool,
    washed_while_idle: bool,
    in_flight_persistent_bytes: usize,
    in_flight_max_transient_bytes: usize,
    disabled: bool,
}

impl ClusterVramController {
    pub(super) fn new(config: ClusterVramConfig) -> Self {
        Self {
            config,
            phase: DrainPhase::Normal,
            last_health: None,
            last_probe_at: None,
            steps_since_probe: 0,
            tokens_since_wash: 0,
            sequences_finished_since_probe: false,
            admission_held: false,
            washed_while_idle: false,
            in_flight_persistent_bytes: 0,
            in_flight_max_transient_bytes: 0,
            disabled: false,
        }
    }

    pub(super) fn from_env() -> Self {
        Self::new(ClusterVramConfig::from_env())
    }

    #[cfg(test)]
    pub(super) fn is_draining(&self) -> bool {
        matches!(self.phase, DrainPhase::Draining { .. })
    }

    pub(super) fn drain_reason(&self) -> Option<WashReason> {
        match self.phase {
            DrainPhase::Draining { reason, .. } => Some(reason),
            _ => None,
        }
    }

    pub(super) fn last_health(&self) -> Option<ClusterVramHealth> {
        self.last_health
    }

    pub(super) fn tokens_since_wash(&self) -> u64 {
        self.tokens_since_wash
    }

    pub(super) fn note_tokens(&mut self, tokens: usize) {
        self.tokens_since_wash = self.tokens_since_wash.saturating_add(tokens as u64);
    }

    pub(super) fn note_sequences_finished(&mut self, count: usize) {
        if count > 0 {
            self.sequences_finished_since_probe = true;
        }
    }

    pub(super) fn note_workload_admitted(&mut self, estimate: VramAdmissionEstimate) {
        self.washed_while_idle = false;
        self.admission_held = false;
        self.in_flight_persistent_bytes = self
            .in_flight_persistent_bytes
            .saturating_add(estimate.persistent_kv_bytes);
        self.in_flight_max_transient_bytes = self
            .in_flight_max_transient_bytes
            .max(estimate.transient_prefill_bytes);
    }

    pub(super) fn record_probe(&mut self, health: Option<ClusterVramHealth>, now: Instant) {
        self.steps_since_probe = 0;
        self.last_probe_at = Some(now);
        self.sequences_finished_since_probe = false;
        self.in_flight_persistent_bytes = 0;
        self.in_flight_max_transient_bytes = 0;
        match health {
            Some(health) => {
                self.last_health = Some(health);
                if let DrainPhase::Draining { reason, .. } = self.phase {
                    let recovered = match reason {
                        WashReason::HardLowAvailable => {
                            health.min_available_bytes >= self.config.hard_avail_bytes
                        }
                        WashReason::Fragmentation => {
                            health.min_available_bytes >= self.config.frag_avail_bytes
                                || health.max_pool_cached_bytes < self.config.frag_trigger_bytes
                        }
                        WashReason::AdmissionDemand | WashReason::TokenMilestone => false,
                    };
                    if recovered && !self.admission_held {
                        self.phase = DrainPhase::Normal;
                    }
                }
                self.maybe_start_drain_from_health(health, now);
            }
            None => {
                self.disabled = true;
            }
        }
    }

    pub(super) fn finish_wash(&mut self, health_after: Option<ClusterVramHealth>, now: Instant) {
        self.tokens_since_wash = 0;
        self.steps_since_probe = 0;
        self.last_probe_at = Some(now);
        self.sequences_finished_since_probe = false;
        self.admission_held = false;
        self.washed_while_idle = true;
        self.in_flight_persistent_bytes = 0;
        self.in_flight_max_transient_bytes = 0;
        if let Some(health) = health_after {
            self.last_health = Some(health);
        }
        self.phase = DrainPhase::Cooldown {
            until: now + self.config.wash_cooldown,
        };
    }

    fn refresh_cooldown(&mut self, now: Instant) {
        if let DrainPhase::Cooldown { until } = self.phase {
            if now >= until {
                self.phase = DrainPhase::Normal;
            }
        }
    }

    fn maybe_start_drain_from_health(&mut self, health: ClusterVramHealth, now: Instant) {
        self.refresh_cooldown(now);
        if !matches!(self.phase, DrainPhase::Normal) {
            return;
        }
        let reason = if self.config.hard_avail_bytes > 0
            && health.min_available_bytes < self.config.hard_avail_bytes
        {
            Some(WashReason::HardLowAvailable)
        } else if self.config.frag_trigger_bytes > 0
            && health.max_pool_cached_bytes >= self.config.frag_trigger_bytes
            && health.min_available_bytes < self.config.frag_avail_bytes
        {
            Some(WashReason::Fragmentation)
        } else if self.config.wash_token_interval > 0
            && self.tokens_since_wash >= self.config.wash_token_interval
        {
            Some(WashReason::TokenMilestone)
        } else {
            None
        };
        if let Some(reason) = reason {
            self.phase = DrainPhase::Draining {
                started: now,
                reason,
            };
        }
    }

    pub(super) fn evaluate_admission(
        &mut self,
        estimate: VramAdmissionEstimate,
        active_sequences: usize,
        now: Instant,
    ) -> AdmissionDecision {
        if self.disabled {
            return AdmissionDecision::Admit;
        }
        self.refresh_cooldown(now);
        if matches!(self.phase, DrainPhase::Draining { .. }) {
            self.admission_held = true;
            return AdmissionDecision::HoldForDrain;
        }
        let Some(health) = self.last_health else {
            return AdmissionDecision::Admit;
        };
        let projected_persistent = self
            .in_flight_persistent_bytes
            .saturating_add(estimate.persistent_kv_bytes);
        let projected_transient = self
            .in_flight_max_transient_bytes
            .max(estimate.transient_prefill_bytes);
        let required = projected_persistent
            .saturating_add(projected_transient)
            .saturating_add(self.config.admission_safety_margin_bytes);
        if health.min_available_bytes >= required {
            self.admission_held = false;
            return AdmissionDecision::Admit;
        }
        if active_sequences == 0
            && self.washed_while_idle
            && self.in_flight_persistent_bytes == 0
            && self.in_flight_max_transient_bytes == 0
        {
            self.admission_held = false;
            return AdmissionDecision::RejectTooLarge {
                required_bytes: required,
                available_bytes: health.min_available_bytes,
            };
        }
        self.admission_held = true;
        if active_sequences == 0 || matches!(self.phase, DrainPhase::Normal) {
            self.phase = DrainPhase::Draining {
                started: now,
                reason: WashReason::AdmissionDemand,
            };
        }
        AdmissionDecision::HoldForDrain
    }

    pub(super) fn next_memory_op(
        &mut self,
        active_sequences: usize,
        has_pending_work: bool,
        now: Instant,
    ) -> Option<ClusterMemoryOp> {
        if self.disabled {
            return None;
        }
        self.refresh_cooldown(now);
        if active_sequences > 0 {
            self.washed_while_idle = false;
        }
        if matches!(self.phase, DrainPhase::Normal)
            && self.config.wash_token_interval > 0
            && self.tokens_since_wash >= self.config.wash_token_interval
        {
            self.phase = DrainPhase::Draining {
                started: now,
                reason: WashReason::TokenMilestone,
            };
        }

        if let DrainPhase::Draining { started, reason } = self.phase {
            if active_sequences == 0 {
                return Some(ClusterMemoryOp::Wash);
            }
            if now.saturating_duration_since(started) >= self.config.max_drain_wait {
                if reason == WashReason::TokenMilestone {
                    tracing::warn!(
                        reason = reason.label(),
                        active_sequences,
                        waited_secs = now.saturating_duration_since(started).as_secs_f64(),
                        "Soft token-milestone drain timed out while sequences remained active; deferring wash"
                    );
                    self.phase = DrainPhase::Cooldown {
                        until: now + self.config.wash_cooldown,
                    };
                    self.admission_held = false;
                    return Some(ClusterMemoryOp::Probe);
                }
                tracing::warn!(
                    reason = reason.label(),
                    active_sequences,
                    waited_secs = now.saturating_duration_since(started).as_secs_f64(),
                    "Pressure drain still waiting for active sequences; keeping admission held and reprobing"
                );
                self.phase = DrainPhase::Draining {
                    started: now,
                    reason,
                };
                return Some(ClusterMemoryOp::Probe);
            }
            return None;
        }

        self.steps_since_probe = self.steps_since_probe.saturating_add(1);
        let needs_initial_probe = self.last_health.is_none();
        let periodic_probe = self.steps_since_probe >= self.config.probe_step_interval;
        let held_reprobe = self.admission_held
            && has_pending_work
            && self.last_probe_at.is_none_or(|last| {
                now.saturating_duration_since(last) >= ADMISSION_REPROBE_INTERVAL
            });
        if needs_initial_probe
            || self.sequences_finished_since_probe
            || periodic_probe
            || held_reprobe
        {
            return Some(ClusterMemoryOp::Probe);
        }
        None
    }
}

fn estimate_str_tokens(text: &str) -> usize {
    let mut ascii = 0usize;
    let mut non_ascii = 0usize;
    for b in text.bytes() {
        if b < 0x80 {
            ascii += 1;
        } else {
            non_ascii += 1;
        }
    }
    ascii.div_ceil(4).saturating_add(non_ascii.div_ceil(2))
}

fn estimate_json_value_tokens(value: &serde_json::Value) -> usize {
    match value {
        serde_json::Value::String(s) => estimate_str_tokens(s),
        serde_json::Value::Array(items) => items.iter().map(estimate_json_value_tokens).sum(),
        serde_json::Value::Object(map) => map.values().map(estimate_json_value_tokens).sum(),
        _ => 0,
    }
}

pub(super) fn estimate_normal_request_tokens(request: &NormalRequest) -> usize {
    let message_tokens = match &request.messages {
        RequestMessage::CompletionTokens(toks) => toks.len(),
        RequestMessage::Completion { text, .. }
        | RequestMessage::ImageGeneration { prompt: text, .. }
        | RequestMessage::SpeechGeneration { prompt: text }
        | RequestMessage::Embedding { prompt: text } => estimate_str_tokens(text),
        RequestMessage::EmbeddingTokens { prompt } => prompt.len(),
        RequestMessage::Chat { messages, .. } => {
            let content: usize = messages
                .iter()
                .flat_map(|msg| msg.values())
                .map(|content| match content {
                    Either::Left(s) => estimate_str_tokens(s),
                    Either::Right(parts) => parts
                        .iter()
                        .flat_map(|part| part.values())
                        .map(estimate_json_value_tokens)
                        .sum(),
                })
                .sum();
            content.saturating_add(CHAT_TEMPLATE_OVERHEAD_TOKENS)
        }
        RequestMessage::MultimodalChat {
            images, messages, ..
        } => {
            let content: usize = messages
                .iter()
                .flat_map(|msg| msg.values())
                .map(|content| match content {
                    Either::Left(s) => estimate_str_tokens(s),
                    Either::Right(parts) => parts
                        .iter()
                        .flat_map(|part| part.values())
                        .map(estimate_json_value_tokens)
                        .sum(),
                })
                .sum();
            content
                .saturating_add(
                    images
                        .len()
                        .saturating_mul(MULTIMODAL_IMAGE_ESTIMATE_TOKENS),
                )
                .saturating_add(CHAT_TEMPLATE_OVERHEAD_TOKENS)
        }
    };
    let tool_tokens = request.tools.as_ref().map_or(0, |tools| {
        tools.len().saturating_mul(TOOL_DEF_ESTIMATE_TOKENS)
    });
    message_tokens.saturating_add(tool_tokens).max(1)
}

pub(super) fn normal_request_vram_shape(
    request: &Request,
    max_seq_len: usize,
) -> Option<(usize, usize, usize)> {
    let Request::Normal(normal) = request else {
        return None;
    };
    let prompt_est = estimate_normal_request_tokens(normal);
    let max_gen = normal.sampling_params.max_len.unwrap_or(max_seq_len);
    let n_choices = normal.sampling_params.n_choices.max(1);
    Some((prompt_est, max_gen, n_choices))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn health(avail_mib: usize, cached_mib: usize) -> ClusterVramHealth {
        ClusterVramHealth {
            min_available_bytes: avail_mib * BYTES_PER_MIB,
            max_pool_cached_bytes: cached_mib * BYTES_PER_MIB,
            max_pool_reserved_bytes: (cached_mib + 512) * BYTES_PER_MIB,
            max_live_states: 1,
        }
    }

    fn estimate(kv_mib: usize, scratch_mib: usize) -> VramAdmissionEstimate {
        VramAdmissionEstimate {
            persistent_kv_bytes: kv_mib * BYTES_PER_MIB,
            transient_prefill_bytes: scratch_mib * BYTES_PER_MIB,
        }
    }

    #[test]
    fn fragmentation_triggers_soft_drain_then_wash_on_zero_running() {
        let start = Instant::now();
        let mut ctrl = ClusterVramController::new(ClusterVramConfig::default());
        assert_eq!(
            ctrl.next_memory_op(1, false, start),
            Some(ClusterMemoryOp::Probe)
        );
        ctrl.record_probe(Some(health(1800, 1400)), start);
        assert!(ctrl.is_draining());
        assert_eq!(ctrl.drain_reason(), Some(WashReason::Fragmentation));

        assert_eq!(
            ctrl.evaluate_admission(estimate(256, 256), 1, start),
            AdmissionDecision::HoldForDrain
        );
        assert_eq!(
            ctrl.next_memory_op(1, true, start + Duration::from_secs(2)),
            None
        );
        assert_eq!(
            ctrl.next_memory_op(0, true, start + Duration::from_secs(3)),
            Some(ClusterMemoryOp::Wash)
        );

        let after_wash = start + Duration::from_secs(3);
        ctrl.finish_wash(Some(health(4050, 0)), after_wash);
        assert!(!ctrl.is_draining());
        assert_eq!(
            ctrl.evaluate_admission(estimate(512, 256), 0, after_wash),
            AdmissionDecision::Admit
        );
    }

    #[test]
    fn hard_low_avail_drain_keeps_holding_until_vram_recovers() {
        let start = Instant::now();
        let mut ctrl = ClusterVramController::new(ClusterVramConfig::default());
        ctrl.record_probe(Some(health(900, 200)), start);
        assert!(ctrl.is_draining());
        assert_eq!(ctrl.drain_reason(), Some(WashReason::HardLowAvailable));

        let timed_out = start + Duration::from_secs(DEFAULT_MAX_DRAIN_WAIT_SECS);
        assert_eq!(
            ctrl.next_memory_op(1, true, timed_out),
            Some(ClusterMemoryOp::Probe)
        );
        // Must remain draining while VRAM stays below hard_avail_bytes.
        assert!(ctrl.is_draining());
        ctrl.record_probe(Some(health(900, 200)), timed_out);
        assert!(ctrl.is_draining());
        assert_eq!(
            ctrl.evaluate_admission(estimate(200, 256), 1, timed_out),
            AdmissionDecision::HoldForDrain
        );

        // Once VRAM recovers above hard_avail_bytes with no held admission, draining clears.
        ctrl.admission_held = false;
        ctrl.record_probe(Some(health(1400, 200)), timed_out);
        assert!(!ctrl.is_draining());
        assert_eq!(
            ctrl.evaluate_admission(estimate(200, 256), 1, timed_out),
            AdmissionDecision::Admit
        );
    }

    #[test]
    fn burst_admission_subtracts_in_flight_bytes_within_tick() {
        let start = Instant::now();
        let mut ctrl = ClusterVramController::new(ClusterVramConfig::default());
        ctrl.record_probe(Some(health(3000, 0)), start);
        let req = estimate(1200, 200);
        assert_eq!(
            ctrl.evaluate_admission(req, 0, start),
            AdmissionDecision::Admit
        );
        ctrl.note_workload_admitted(req);
        assert_eq!(
            ctrl.evaluate_admission(req, 1, start),
            AdmissionDecision::HoldForDrain
        );
    }

    #[test]
    fn burst_admission_shares_transient_prefill_workspace() {
        let start = Instant::now();
        let mut ctrl = ClusterVramController::new(ClusterVramConfig::default());
        ctrl.record_probe(Some(health(2300, 0)), start);
        let req = estimate(90, 400);
        for active in 0..8 {
            assert_eq!(
                ctrl.evaluate_admission(req, active, start),
                AdmissionDecision::Admit,
                "slot {active} should share transient prefill workspace"
            );
            ctrl.note_workload_admitted(req);
        }
    }

    #[test]
    fn oversized_single_request_washes_first_then_rejects_cleanly() {
        let start = Instant::now();
        let mut ctrl = ClusterVramController::new(ClusterVramConfig::default());
        ctrl.record_probe(Some(health(3000, 600)), start);

        let huge = estimate(3800, 256);
        assert_eq!(
            ctrl.evaluate_admission(huge, 0, start),
            AdmissionDecision::HoldForDrain
        );
        assert_eq!(
            ctrl.next_memory_op(0, true, start),
            Some(ClusterMemoryOp::Wash)
        );

        ctrl.finish_wash(Some(health(4050, 0)), start);
        match ctrl.evaluate_admission(huge, 0, start) {
            AdmissionDecision::RejectTooLarge {
                required_bytes,
                available_bytes,
            } => {
                assert_eq!(
                    required_bytes,
                    (3800 + 256 + DEFAULT_SAFETY_MARGIN_MIB) * BYTES_PER_MIB
                );
                assert_eq!(available_bytes, 4050 * BYTES_PER_MIB);
            }
            other => panic!("expected RejectTooLarge, got {other:?}"),
        }
    }

    #[test]
    fn token_milestone_triggers_wash_and_resets_counter() {
        let start = Instant::now();
        let mut ctrl = ClusterVramController::new(ClusterVramConfig {
            wash_token_interval: 1000,
            ..ClusterVramConfig::default()
        });
        ctrl.record_probe(Some(health(4000, 100)), start);
        ctrl.note_tokens(999);
        assert_eq!(ctrl.next_memory_op(0, false, start), None);
        ctrl.note_tokens(1);
        assert_eq!(
            ctrl.next_memory_op(0, false, start),
            Some(ClusterMemoryOp::Wash)
        );
        ctrl.finish_wash(Some(health(4050, 0)), start);
        assert_eq!(ctrl.tokens_since_wash(), 0);
    }

    #[test]
    fn cpu_probe_none_disables_controller_without_blocking() {
        let start = Instant::now();
        let mut ctrl = ClusterVramController::new(ClusterVramConfig::default());
        ctrl.record_probe(None, start);
        assert_eq!(ctrl.next_memory_op(0, false, start), None);
        assert_eq!(
            ctrl.evaluate_admission(estimate(99_999, 256), 0, start),
            AdmissionDecision::Admit
        );
    }

    #[test]
    fn estimate_str_tokens_handles_ascii_and_cjk() {
        assert_eq!(estimate_str_tokens(&"a".repeat(4000)), 1000);
        assert_eq!(estimate_str_tokens(&"\u{4e2d}".repeat(1000)), 1500);
    }
}
