//! Deterministic `<think>` token budget, greedy loop breaker, and two-phase adaptive `spec_k` state.

pub const THINK_OPEN_TOKEN: &str = "<think>";
pub const THINK_CLOSE_TOKEN: &str = "</think>";
pub const THINK_SPEC_K: usize = 4;
pub const LOW_OUTPUT_SPEC_K: usize = 3;

const LOOP_SHORT_MIN_PERIOD: usize = 8;
const LOOP_LONG_MIN_PERIOD: usize = 16;
const LOOP_LONG_MAX_PERIOD: usize = 128;
const LOOP_SHORT_REPEATS: usize = 4;
const LOOP_LONG_REPEATS: usize = 3;
const THINK_HISTORY_KEEP: usize = LOOP_LONG_MAX_PERIOD * LOOP_LONG_REPEATS;
const THINK_HISTORY_COMPACT_AT: usize = THINK_HISTORY_KEEP * 2;

const EMA_ALPHA: f32 = 0.25;
const EMA_INIT: f32 = 0.35;
const EMA_PROMOTE_AT: f32 = 0.55;
const EMA_DEMOTE_BELOW: f32 = 0.50;
const OUTPUT_EMA_INIT: f32 = 0.60;
const OUTPUT_DEMOTE_BELOW: f32 = 0.36;
const OUTPUT_PROMOTE_AT: f32 = 0.72;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThinkIds {
    pub open: u32,
    pub close: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ThinkPolicy {
    pub ids: Option<ThinkIds>,
    pub max_tokens: Option<usize>,
    pub detect_loop: bool,
    pub adaptive_spec_k: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThinkEvent {
    None,
    EnteredThink,
    ExitedThink,
    TrippedClose,
}

pub fn prompt_ends_in_think(prompt_tokens: &[u32], ids: ThinkIds) -> bool {
    let last_open = prompt_tokens.iter().rposition(|&tok| tok == ids.open);
    let last_close = prompt_tokens.iter().rposition(|&tok| tok == ids.close);
    match (last_open, last_close) {
        (Some(open_idx), Some(close_idx)) => open_idx > close_idx,
        (Some(_), None) => true,
        (None, _) => false,
    }
}

pub fn detect_think_loop(buf: &[u32]) -> bool {
    let len = buf.len();
    for p in LOOP_SHORT_MIN_PERIOD..LOOP_LONG_MIN_PERIOD {
        if len >= LOOP_SHORT_REPEATS * p {
            let tail = &buf[len - p..len];
            if &buf[len - 2 * p..len - p] == tail
                && &buf[len - 3 * p..len - 2 * p] == tail
                && &buf[len - 4 * p..len - 3 * p] == tail
            {
                return true;
            }
        }
    }
    for p in LOOP_LONG_MIN_PERIOD..=LOOP_LONG_MAX_PERIOD {
        if len >= LOOP_LONG_REPEATS * p {
            let tail = &buf[len - p..len];
            if &buf[len - 2 * p..len - p] == tail && &buf[len - 3 * p..len - 2 * p] == tail {
                return true;
            }
        }
    }
    false
}

#[derive(Clone, Debug, Default)]
pub struct ThinkGuard {
    ids: Option<ThinkIds>,
    max_tokens: Option<usize>,
    detect_loop: bool,
    in_think: bool,
    think_tokens: usize,
    history: Vec<u32>,
    cursor: usize,
}

impl ThinkGuard {
    pub fn init_prompt(&mut self, policy: ThinkPolicy, prompt_tokens: &[u32]) {
        self.ids = policy.ids;
        self.max_tokens = policy.max_tokens;
        self.detect_loop = policy.detect_loop;
        self.think_tokens = 0;
        self.history.clear();
        self.cursor = prompt_tokens.len();
        self.in_think = policy
            .ids
            .is_some_and(|ids| prompt_ends_in_think(prompt_tokens, ids));
    }

    pub fn in_think(&self) -> bool {
        self.in_think
    }

    #[cfg(test)]
    pub fn think_tokens(&self) -> usize {
        self.think_tokens
    }

    fn reset_window(&mut self) {
        self.think_tokens = 0;
        self.history.clear();
    }

    fn push_history(&mut self, token: u32) {
        self.history.push(token);
        if self.history.len() >= THINK_HISTORY_COMPACT_AT {
            let drop_len = self.history.len() - THINK_HISTORY_KEEP;
            self.history.drain(..drop_len);
        }
    }

    fn advance_passive_one(&mut self, token: u32) -> ThinkEvent {
        self.cursor += 1;
        let Some(ids) = self.ids else {
            return ThinkEvent::None;
        };
        if token == ids.open {
            let entered = !self.in_think;
            self.in_think = true;
            self.reset_window();
            if entered {
                ThinkEvent::EnteredThink
            } else {
                ThinkEvent::None
            }
        } else if token == ids.close {
            let exited = self.in_think;
            self.in_think = false;
            self.reset_window();
            if exited {
                ThinkEvent::ExitedThink
            } else {
                ThinkEvent::None
            }
        } else if self.in_think {
            self.think_tokens += 1;
            self.push_history(token);
            ThinkEvent::None
        } else {
            ThinkEvent::None
        }
    }

    pub fn catch_up_committed_with(
        &mut self,
        committed_tokens: &[u32],
        mut on_event: impl FnMut(ThinkEvent),
    ) {
        if self.ids.is_none() || self.cursor >= committed_tokens.len() {
            return;
        }
        for &tok in &committed_tokens[self.cursor..] {
            let ev = self.advance_passive_one(tok);
            if ev != ThinkEvent::None {
                on_event(ev);
            }
        }
    }

    pub fn catch_up_with_current_with(
        &mut self,
        committed_tokens: &[u32],
        current_token: u32,
        mut on_event: impl FnMut(ThinkEvent),
    ) {
        if self.ids.is_none() {
            return;
        }
        self.catch_up_committed_with(committed_tokens, &mut on_event);
        if self.cursor == committed_tokens.len() {
            let ev = self.advance_passive_one(current_token);
            if ev != ThinkEvent::None {
                on_event(ev);
            }
        }
    }

    pub fn observe_emitted(&mut self, token: u32, greedy: bool) -> (u32, ThinkEvent) {
        self.cursor += 1;
        let Some(ids) = self.ids else {
            return (token, ThinkEvent::None);
        };
        if token == ids.open {
            let entered = !self.in_think;
            self.in_think = true;
            self.reset_window();
            let ev = if entered {
                ThinkEvent::EnteredThink
            } else {
                ThinkEvent::None
            };
            return (token, ev);
        }
        if token == ids.close {
            let exited = self.in_think;
            self.in_think = false;
            self.reset_window();
            let ev = if exited {
                ThinkEvent::ExitedThink
            } else {
                ThinkEvent::None
            };
            return (token, ev);
        }
        if !self.in_think {
            return (token, ThinkEvent::None);
        }
        self.think_tokens += 1;
        self.push_history(token);
        let over_cap = self.max_tokens.is_some_and(|cap| self.think_tokens >= cap);
        let in_loop = greedy && self.detect_loop && detect_think_loop(&self.history);
        if over_cap || in_loop {
            self.in_think = false;
            self.reset_window();
            return (ids.close, ThinkEvent::TrippedClose);
        }
        (token, ThinkEvent::None)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct AdaptiveSpecK {
    configured_k: usize,
    think_enabled: bool,
    output_enabled: bool,
    ema_accept: f32,
    promoted_in_think: bool,
    output_ema: f32,
    demoted_in_output: bool,
}

impl Default for AdaptiveSpecK {
    fn default() -> Self {
        Self::new(0, false)
    }
}

impl AdaptiveSpecK {
    pub fn new(configured_k: usize, enabled: bool) -> Self {
        Self {
            configured_k,
            think_enabled: enabled && configured_k > THINK_SPEC_K,
            output_enabled: enabled && configured_k > LOW_OUTPUT_SPEC_K,
            ema_accept: EMA_INIT,
            promoted_in_think: false,
            output_ema: OUTPUT_EMA_INIT,
            demoted_in_output: false,
        }
    }

    pub fn on_enter_think(&mut self) {
        self.ema_accept = EMA_INIT;
        self.promoted_in_think = false;
    }

    pub fn on_exit_think(&mut self) {
        self.output_ema = OUTPUT_EMA_INIT;
        self.demoted_in_output = false;
    }

    #[cfg(test)]
    pub fn record_round(&mut self, accepted: usize, proposed: usize) {
        self.record_round_phase(true, accepted, proposed);
    }

    pub fn record_round_phase(&mut self, in_think: bool, accepted: usize, proposed: usize) {
        if proposed == 0 {
            return;
        }
        let acc = f32::from(u8::try_from(accepted.min(u8::MAX as usize)).unwrap_or(u8::MAX));
        let prop = f32::from(u8::try_from(proposed.min(u8::MAX as usize)).unwrap_or(u8::MAX));
        let ratio = (acc / prop).clamp(0.0, 1.0);
        if in_think {
            if !self.think_enabled {
                return;
            }
            self.ema_accept = EMA_ALPHA.mul_add(ratio, (1.0 - EMA_ALPHA) * self.ema_accept);
            if self.ema_accept >= EMA_PROMOTE_AT {
                self.promoted_in_think = true;
            } else if self.ema_accept < EMA_DEMOTE_BELOW {
                self.promoted_in_think = false;
            }
        } else {
            if !self.output_enabled {
                return;
            }
            self.output_ema = EMA_ALPHA.mul_add(ratio, (1.0 - EMA_ALPHA) * self.output_ema);
            if self.output_ema < OUTPUT_DEMOTE_BELOW {
                self.demoted_in_output = true;
            } else if self.output_ema >= OUTPUT_PROMOTE_AT {
                self.demoted_in_output = false;
            }
        }
    }

    pub fn active_k(&self, in_think: bool) -> usize {
        if in_think {
            if !self.think_enabled || self.promoted_in_think {
                self.configured_k
            } else {
                THINK_SPEC_K
            }
        } else if !self.output_enabled || !self.demoted_in_output {
            self.configured_k
        } else {
            LOW_OUTPUT_SPEC_K
        }
    }

    #[cfg(test)]
    pub fn ema_accept(&self) -> f32 {
        self.ema_accept
    }

    #[cfg(test)]
    pub fn output_ema(&self) -> f32 {
        self.output_ema
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const IDS: ThinkIds = ThinkIds {
        open: 900,
        close: 901,
    };

    #[test]
    fn prompt_think_state_tracks_last_open_vs_close() {
        assert!(!prompt_ends_in_think(&[1, 2, 3], IDS));
        assert!(prompt_ends_in_think(&[1, 2, 900], IDS));
        assert!(!prompt_ends_in_think(&[1, 900, 5, 901, 2], IDS));
        assert!(prompt_ends_in_think(&[1, 900, 5, 901, 2, 900], IDS));
    }

    #[test]
    fn loop_detector_catches_short_x4_and_long_x3_without_false_positives() {
        let non_repeating: Vec<u32> = (0..256).collect();
        assert!(!detect_think_loop(&non_repeating));

        let indent = [10u32, 10, 10, 10, 11, 10, 10, 10, 10, 12];
        assert!(!detect_think_loop(&indent));

        let short_unit: Vec<u32> = (100..108).collect();
        let mut short_buf = Vec::new();
        for _ in 0..3 {
            short_buf.extend_from_slice(&short_unit);
        }
        assert!(!detect_think_loop(&short_buf));
        short_buf.extend_from_slice(&short_unit);
        assert!(detect_think_loop(&short_buf));

        let long_unit: Vec<u32> = (200..220).collect();
        let mut long_buf = vec![1, 2, 3];
        for _ in 0..2 {
            long_buf.extend_from_slice(&long_unit);
        }
        assert!(!detect_think_loop(&long_buf));
        long_buf.extend_from_slice(&long_unit);
        assert!(detect_think_loop(&long_buf));
    }

    #[test]
    fn guard_enforces_token_cap_and_resets_after_close() {
        let mut guard = ThinkGuard::default();
        guard.init_prompt(
            ThinkPolicy {
                ids: Some(IDS),
                max_tokens: Some(4),
                detect_loop: true,
                adaptive_spec_k: true,
            },
            &[10, 20, IDS.open],
        );
        assert!(guard.in_think());
        assert_eq!(guard.observe_emitted(1, true), (1, ThinkEvent::None));
        assert_eq!(guard.observe_emitted(2, true), (2, ThinkEvent::None));
        assert_eq!(guard.observe_emitted(3, true), (3, ThinkEvent::None));
        assert_eq!(guard.think_tokens(), 3);
        assert_eq!(
            guard.observe_emitted(4, true),
            (IDS.close, ThinkEvent::TrippedClose)
        );
        assert!(!guard.in_think());
        assert_eq!(guard.think_tokens(), 0);
        assert_eq!(guard.observe_emitted(5, true), (5, ThinkEvent::None));
    }

    #[test]
    fn guard_breaks_greedy_repetition_spiral_inside_think() {
        let mut guard = ThinkGuard::default();
        guard.init_prompt(
            ThinkPolicy {
                ids: Some(IDS),
                max_tokens: Some(2048),
                detect_loop: true,
                adaptive_spec_k: false,
            },
            &[IDS.open],
        );
        let phrase: Vec<u32> = (50..66).collect();
        let mut tripped_at = None;
        for step in 0..100 {
            let candidate = phrase[step % phrase.len()];
            let (out, ev) = guard.observe_emitted(candidate, true);
            if ev == ThinkEvent::TrippedClose {
                assert_eq!(out, IDS.close);
                tripped_at = Some(step + 1);
                break;
            }
        }
        assert_eq!(tripped_at, Some(48));
        assert!(!guard.in_think());
    }

    #[test]
    fn adaptive_spec_k_switches_between_think_and_output_phases_with_hysteresis() {
        let mut adaptive = AdaptiveSpecK::new(7, true);
        assert_eq!(adaptive.active_k(true), 4);
        assert_eq!(adaptive.active_k(false), 7);

        for _ in 0..4 {
            adaptive.record_round(4, 4);
        }
        assert!(adaptive.ema_accept() >= EMA_PROMOTE_AT);
        assert_eq!(adaptive.active_k(true), 7);

        adaptive.record_round(2, 7);
        assert!(adaptive.ema_accept() >= EMA_DEMOTE_BELOW);
        assert_eq!(adaptive.active_k(true), 7);

        for _ in 0..4 {
            adaptive.record_round(0, 7);
        }
        assert!(adaptive.ema_accept() < EMA_DEMOTE_BELOW);
        assert_eq!(adaptive.active_k(true), 4);
        assert_eq!(adaptive.active_k(false), 7);

        let disabled = AdaptiveSpecK::new(7, false);
        assert_eq!(disabled.active_k(true), 7);
        assert_eq!(disabled.active_k(false), 7);
    }

    #[test]
    fn adaptive_spec_k_demotes_low_acceptance_output_to_three_and_recovers_on_streaks() {
        let mut adaptive = AdaptiveSpecK::new(7, true);
        assert_eq!(adaptive.active_k(false), 7);

        for _ in 0..3 {
            adaptive.record_round_phase(false, 1, 7);
        }
        assert!(adaptive.output_ema() < OUTPUT_DEMOTE_BELOW);
        assert_eq!(adaptive.active_k(false), LOW_OUTPUT_SPEC_K);

        for _ in 0..6 {
            adaptive.record_round_phase(false, 1, LOW_OUTPUT_SPEC_K);
        }
        assert_eq!(adaptive.active_k(false), LOW_OUTPUT_SPEC_K);

        for _ in 0..4 {
            adaptive.record_round_phase(false, LOW_OUTPUT_SPEC_K, LOW_OUTPUT_SPEC_K);
        }
        assert!(adaptive.output_ema() >= OUTPUT_PROMOTE_AT);
        assert_eq!(adaptive.active_k(false), 7);
    }
}
