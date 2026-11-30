//! KV positions a sequence reserves when it is admitted and when its state grows.

use std::{collections::HashMap, sync::Mutex};

use super::{
    plan::{state_capacity, CAPACITY_QUANTUM},
    serve_tuning::{Glm5NextReserve, Glm5NextServeTuning},
};

/// States that pass from one sequence to the next are sized in these steps, so that prompts of similar lengths ask for
/// the same capacity and find each other's states.
pub const REUSE_CAPACITY_QUANTUM: usize = 4 * CAPACITY_QUANTUM;
/// A decode step asks for more room when fewer positions than this are left after it: the engine learns of a refusal
/// with the inputs of the next step, which must still fit.
pub const GROW_AHEAD: usize = 2;

fn round_up(positions: usize, quantum: usize) -> usize {
    positions.div_ceil(quantum).saturating_mul(quantum)
}

/// How the state of a sequence is sized: at admission, at most, and when it grows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReservePolicy {
    reserve: Glm5NextReserve,
    quantum: usize,
}

impl ReservePolicy {
    pub fn new(serve: &Glm5NextServeTuning) -> Self {
        Self {
            reserve: serve.reserve,
            quantum: if serve.state_reuse.is_on() {
                REUSE_CAPACITY_QUANTUM
            } else {
                CAPACITY_QUANTUM
            },
        }
    }

    pub fn quantum(&self) -> usize {
        self.quantum
    }

    /// Positions the sequence fills if only `max_generation` and the model length end it; never more than the model
    /// length rounded as [`state_capacity`] rounds it.
    pub fn ceiling(&self, prompt_len: usize, max_generation: usize, max_seq_len: usize) -> usize {
        let filled = prompt_len
            .saturating_add(max_generation)
            .min(max_seq_len)
            .max(prompt_len)
            .max(1);
        round_up(filled, self.quantum).min(state_capacity(prompt_len, usize::MAX, max_seq_len))
    }

    /// Positions a new sequence's state gets. A generation that only the model length bounds (no `max_tokens`, or one
    /// past the model length: `Sequence::max_generation_len` answers the model length for the former) starts with the
    /// configured reserve; every other sequence gets its ceiling at once and never grows.
    pub fn initial(&self, prompt_len: usize, max_generation: usize, max_seq_len: usize) -> usize {
        let ceiling = self.ceiling(prompt_len, max_generation, max_seq_len);
        match self.reserve {
            Glm5NextReserve::Tokens(tokens)
                if max_generation >= max_seq_len.saturating_sub(prompt_len) =>
            {
                // The first decode step must leave room for the step that learns of a refused growth.
                let room = tokens.get().max(GROW_AHEAD);
                round_up(prompt_len.saturating_add(room), self.quantum).min(ceiling)
            }
            _ => ceiling,
        }
    }

    // The first growth of a state; later ones double the room gained so far.
    fn step(&self) -> usize {
        match self.reserve {
            Glm5NextReserve::Tokens(tokens) => round_up(tokens.get(), self.quantum),
            Glm5NextReserve::Max => self.quantum,
        }
    }

    /// The capacity a state of `capacity` positions asks for when it runs out: what it gained since `base`, its capacity
    /// at admission, once more plus one step. The room past `base` doubles each time, so a state reaches a ceiling
    /// `n` steps away in `log2(n + 1)` growths.
    pub fn grown(&self, capacity: usize, base: usize, ceiling: usize) -> usize {
        let gain = capacity.saturating_sub(base).saturating_add(self.step());
        capacity.saturating_add(gain).min(ceiling)
    }
}

/// Tokens a sequence of `prompt_len` prompt tokens generates in a state of `capacity` positions: the last one is
/// sampled from the last position and never fed.
pub fn generation_cap(capacity: usize, prompt_len: usize) -> usize {
    (capacity + 1).saturating_sub(prompt_len).max(1)
}

/// The sequences whose states cannot take more positions, with the capacity each ends at. The runner, which keeps the
/// ledger, writes them; the input processor, which is handed the engine's sequences, ends each by length there.
#[derive(Debug, Default)]
pub struct LengthCaps {
    capped: Mutex<HashMap<usize, usize>>,
}

impl LengthCaps {
    fn capped(&self) -> std::sync::MutexGuard<'_, HashMap<usize, usize>> {
        self.capped.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn cap(&self, seq_id: usize, capacity: usize) {
        self.capped().insert(seq_id, capacity);
    }

    pub fn capacity(&self, seq_id: usize) -> Option<usize> {
        self.capped().get(&seq_id).copied()
    }

    pub fn forget(&self, seq_ids: &[usize]) {
        let mut capped = self.capped();
        for id in seq_ids {
            capped.remove(id);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use super::*;
    use crate::pipeline::glm5_next_hf::serve_tuning::Glm5NextSwitch;

    const MODEL_LEN: usize = 262_400;
    const MODEL_CEILING: usize = 263_168;
    const DEFAULT_POOL: usize = 964_146;

    fn policy(reserve: Glm5NextReserve, reuse: bool) -> ReservePolicy {
        ReservePolicy::new(&Glm5NextServeTuning {
            reserve,
            state_reuse: if reuse {
                Glm5NextSwitch::On
            } else {
                Glm5NextSwitch::Off
            },
            ..Glm5NextServeTuning::default()
        })
    }

    fn tokens(n: usize) -> Glm5NextReserve {
        Glm5NextReserve::Tokens(NonZeroUsize::new(n).unwrap())
    }

    #[test]
    fn the_baseline_policy_is_the_old_capacity_everywhere() {
        let baseline = ReservePolicy::new(&Glm5NextServeTuning::BASELINE);
        assert_eq!(baseline.quantum(), CAPACITY_QUANTUM);
        for prompt in [0, 1, 10, 1023, 1024, 1025, 5000, 131_072, 262_399, 262_400] {
            for generation in [0, 1, 20, 4096, 100_000, MODEL_LEN, usize::MAX] {
                for model_len in [4096, 8192, 32_768, MODEL_LEN] {
                    let old = state_capacity(prompt, generation, model_len);
                    assert_eq!(baseline.ceiling(prompt, generation, model_len), old);
                    assert_eq!(baseline.initial(prompt, generation, model_len), old);
                }
            }
        }
    }

    #[test]
    fn a_request_without_max_tokens_reserves_its_prompt_and_the_reserve() {
        let default = ReservePolicy::new(&Glm5NextServeTuning::default());
        assert_eq!(default.quantum(), REUSE_CAPACITY_QUANTUM);
        assert_eq!(default.initial(100, MODEL_LEN, MODEL_LEN), 8192);
        assert_eq!(default.initial(4096, MODEL_LEN, MODEL_LEN), 8192);
        assert_eq!(default.initial(4097, MODEL_LEN, MODEL_LEN), 12_288);
        assert_eq!(default.initial(131_072, MODEL_LEN, MODEL_LEN), 135_168);
        assert_eq!(default.ceiling(100, MODEL_LEN, MODEL_LEN), MODEL_CEILING);
        let exact = policy(tokens(4096), false);
        assert_eq!(exact.initial(100, MODEL_LEN, MODEL_LEN), 5120);
        assert_eq!(exact.initial(131_072, MODEL_LEN, MODEL_LEN), 135_168);
        let least = policy(tokens(1), false);
        assert_eq!(least.initial(1022, MODEL_LEN, MODEL_LEN), 1024);
        assert_eq!(least.initial(1023, MODEL_LEN, MODEL_LEN), 2048);
        assert_eq!(
            policy(Glm5NextReserve::Max, true).initial(100, MODEL_LEN, MODEL_LEN),
            MODEL_CEILING
        );
    }

    #[test]
    fn a_max_tokens_inside_the_model_length_is_reserved_whole() {
        let default = ReservePolicy::new(&Glm5NextServeTuning::default());
        assert_eq!(default.initial(100, 256, MODEL_LEN), 4096);
        assert_eq!(default.ceiling(100, 256, MODEL_LEN), 4096);
        assert_eq!(default.initial(100, 20_000, MODEL_LEN), 20_480);
        assert_eq!(default.ceiling(100, 20_000, MODEL_LEN), 20_480);
        assert_eq!(default.initial(5000, 3000, MODEL_LEN), 8192);
        let exact = policy(tokens(4096), false);
        assert_eq!(exact.initial(100, 20_000, MODEL_LEN), 20_480);
        assert_eq!(exact.initial(100, 256, MODEL_LEN), 1024);
    }

    #[test]
    fn a_max_tokens_the_model_length_cuts_short_counts_as_none() {
        let default = ReservePolicy::new(&Glm5NextServeTuning::default());
        assert_eq!(default.initial(100_000, 200_000, MODEL_LEN), 106_496);
        assert_eq!(default.ceiling(100_000, 200_000, MODEL_LEN), MODEL_CEILING);
        assert_eq!(default.initial(262_148, 256, MODEL_LEN), MODEL_CEILING);
        assert_eq!(default.initial(100_000, 162_399, MODEL_LEN), MODEL_CEILING);
        assert_eq!(default.initial(100_000, 162_400, MODEL_LEN), 106_496);
    }

    #[test]
    fn nothing_reserves_past_the_model_length_or_below_the_prompt() {
        for reuse in [false, true] {
            for reserve in [
                Glm5NextReserve::Max,
                tokens(1),
                tokens(4096),
                tokens(usize::MAX),
            ] {
                let policy = policy(reserve, reuse);
                for prompt in [1, 4095, 4096, 100_000, 262_000, MODEL_LEN] {
                    for generation in [1, 300, 5000, MODEL_LEN, usize::MAX] {
                        let ceiling = policy.ceiling(prompt, generation, MODEL_LEN);
                        let initial = policy.initial(prompt, generation, MODEL_LEN);
                        assert!(prompt <= initial && initial <= ceiling);
                        assert!(ceiling <= MODEL_CEILING);
                        assert!(ceiling >= (prompt + generation.min(MODEL_LEN)).min(MODEL_LEN));
                    }
                }
            }
        }
    }

    #[test]
    fn growth_doubles_the_room_and_stops_at_the_ceiling() {
        let default = ReservePolicy::new(&Glm5NextServeTuning::default());
        let base = default.initial(100, MODEL_LEN, MODEL_LEN);
        let mut capacity = base;
        let mut steps = Vec::new();
        while capacity < MODEL_CEILING {
            capacity = default.grown(capacity, base, MODEL_CEILING);
            steps.push(capacity);
        }
        assert_eq!(
            steps,
            vec![12_288, 20_480, 36_864, 69_632, 135_168, MODEL_CEILING]
        );
        assert_eq!(
            default.grown(MODEL_CEILING, base, MODEL_CEILING),
            MODEL_CEILING
        );
        let long = default.initial(131_072, MODEL_LEN, MODEL_LEN);
        assert_eq!(default.grown(long, long, MODEL_CEILING), 139_264);
        assert_eq!(default.grown(139_264, long, MODEL_CEILING), 147_456);
        let wide = policy(tokens(16_384), true);
        assert_eq!(wide.grown(20_480, 20_480, MODEL_CEILING), 36_864);
        assert_eq!(
            policy(Glm5NextReserve::Max, false).grown(1024, 1024, 4096),
            2048
        );
    }

    #[test]
    fn the_default_pool_holds_many_open_requests_where_it_held_three() {
        let baseline = ReservePolicy::new(&Glm5NextServeTuning::BASELINE);
        let default = ReservePolicy::new(&Glm5NextServeTuning::default());
        let short = 2000;
        assert_eq!(
            DEFAULT_POOL / baseline.initial(short, MODEL_LEN, MODEL_LEN),
            3
        );
        assert_eq!(
            DEFAULT_POOL / default.initial(short, MODEL_LEN, MODEL_LEN),
            117
        );
        assert_eq!(
            DEFAULT_POOL / default.initial(32_768, MODEL_LEN, MODEL_LEN),
            26
        );
        assert_eq!(
            DEFAULT_POOL / default.initial(131_072, MODEL_LEN, MODEL_LEN),
            7
        );
    }

    #[test]
    fn a_capped_sequence_ends_when_its_last_position_is_fed() {
        assert_eq!(generation_cap(8192, 100), 8093);
        assert_eq!(generation_cap(1024, 1024), 1);
        assert_eq!(generation_cap(1024, 2000), 1);
        let caps = LengthCaps::default();
        assert_eq!(caps.capacity(7), None);
        caps.cap(7, 8192);
        caps.cap(9, 4096);
        assert_eq!(caps.capacity(7), Some(8192));
        caps.forget(&[7, 3]);
        assert_eq!((caps.capacity(7), caps.capacity(9)), (None, Some(4096)));
    }
}
