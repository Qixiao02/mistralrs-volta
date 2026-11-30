//! Prompt chunks the first stage runs behind a decode step.
//!
//! While sequences decode, the engine alternates a decode step with one chunk of the prompt it picks, and a decode step
//! waits behind that chunk on both stages: the first stage idles from the step's last handoff until the last stage, still
//! busy with the chunk, has sampled. A chunk planned behind the step fills the gap: every stage plans the same chunk at the
//! start of the step, the first stage runs it within the step and each later stage when it is entered next, so all stages
//! keep one pass order. The engine's request for the chunk then finds it done.

use std::{collections::BTreeMap, num::NonZeroUsize, ops::Range, sync::Arc};

/// Mailbox slots a planned chunk needs to be handed on while the sampled pass before it still holds one.
pub const SEND_BEHIND_DEPTH: usize = 2;

/// A piece of a prompt planned ahead of the engine's request for it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Chunk {
    pub seq_id: usize,
    pub tokens: Arc<[u32]>,
    pub range: Range<usize>,
}

impl Chunk {
    pub fn rows(&self) -> &[u32] {
        &self.tokens[self.range.clone()]
    }
}

/// The prompt the engine takes a chunk of next and where that chunk starts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Candidate {
    pub seq_id: usize,
    pub start: usize,
    pub len: usize,
}

#[derive(Debug)]
struct Prompt {
    tokens: Arc<[u32]>,
    // Where the engine's next chunk starts.
    next: usize,
    // End of the chunk planned from `next` that the engine has not asked for yet.
    ahead: Option<usize>,
}

// A planned chunk this stage has not finished; `held` is the first stage's output of it, still to be handed on.
#[derive(Debug)]
struct Owed<H> {
    chunk: Chunk,
    held: Option<H>,
}

/// The prompts a runner is in the middle of and the chunks planned ahead of the engine. Every process of the deployment
/// feeds it the same calls, so every process plans the same chunks; only when a stage runs its part differs.
#[derive(Debug)]
pub struct Lookahead<H> {
    on: bool,
    behind: bool,
    prompts: BTreeMap<usize, Prompt>,
    owed: Option<Owed<H>>,
}

impl<H> Lookahead<H> {
    pub fn new(on: bool, depth: NonZeroUsize) -> Self {
        Self {
            on,
            behind: depth.get() >= SEND_BEHIND_DEPTH,
            prompts: BTreeMap::new(),
            owed: None,
        }
    }

    /// Whether the first stage hands a planned chunk on within its step; otherwise the handoff waits for the next entry.
    pub fn sends_behind(&self) -> bool {
        self.behind
    }

    /// Whether any prompt is still tracked across chunks or has a planned chunk not yet finished.
    pub fn has_prompts(&self) -> bool {
        !self.prompts.is_empty() || self.owed.is_some()
    }

    /// Notes that the engine's chunk of `seq_id` ended at `next` with more of `tokens` to come.
    pub fn track(&mut self, seq_id: usize, tokens: &[u32], next: usize) {
        if !self.on {
            return;
        }
        match self.prompts.get_mut(&seq_id) {
            Some(prompt) => prompt.next = next,
            None => {
                self.prompts.insert(
                    seq_id,
                    Prompt {
                        tokens: Arc::from(tokens),
                        next,
                        ahead: None,
                    },
                );
            }
        }
    }

    /// The prompt the engine asks for next by its own rule, fewest computed tokens and then lowest id, unless a chunk of
    /// it already waits for that request or a planned chunk is still unfinished on this stage.
    pub fn candidate(&self) -> Option<Candidate> {
        if self.owed.is_some() {
            return None;
        }
        let (&seq_id, prompt) = self
            .prompts
            .iter()
            .min_by_key(|(id, prompt)| (prompt.next, **id))?;
        prompt.ahead.is_none().then_some(Candidate {
            seq_id,
            start: prompt.next,
            len: prompt.tokens.len(),
        })
    }

    /// Plans the candidate's next `rows` rows. The chunk that ends a prompt is never planned: its step samples.
    pub fn plan(&mut self, candidate: Candidate, rows: usize) -> bool {
        let end = candidate.start + rows;
        if end >= candidate.len {
            return false;
        }
        let Some(prompt) = self.prompts.get_mut(&candidate.seq_id) else {
            return false;
        };
        prompt.ahead = Some(end);
        self.owed = Some(Owed {
            chunk: Chunk {
                seq_id: candidate.seq_id,
                tokens: prompt.tokens.clone(),
                range: candidate.start..end,
            },
            held: None,
        });
        true
    }

    /// The planned chunk whose layers the first stage has not run yet.
    pub fn unheld(&self) -> Option<&Chunk> {
        self.owed
            .as_ref()
            .filter(|owed| owed.held.is_none())
            .map(|owed| &owed.chunk)
    }

    /// Keeps the first stage's output of the planned chunk until it can be handed on.
    pub fn hold(&mut self, held: H) {
        if let Some(owed) = &mut self.owed {
            owed.held = Some(held);
        }
    }

    /// The chunk whose layers ran on the first stage, with the output to hand on.
    pub fn take_held(&mut self) -> Option<(Chunk, H)> {
        let owed = self.owed.take_if(|owed| owed.held.is_some())?;
        Some((owed.chunk, owed.held?))
    }

    /// The planned chunk a later stage still has to run.
    pub fn take_planned(&mut self) -> Option<Chunk> {
        self.owed.take().map(|owed| owed.chunk)
    }

    /// The end of the chunk planned ahead, when the engine now asks for the chunk of `seq_id` that starts at `start`.
    pub fn claim(&mut self, seq_id: usize, start: usize) -> Option<usize> {
        let prompt = self.prompts.get_mut(&seq_id)?;
        if prompt.next != start {
            return None;
        }
        let end = prompt.ahead.take()?;
        prompt.next = end;
        Some(end)
    }

    /// Drops the prompts of sequences that ended, were freed or start over.
    pub fn forget(&mut self, seq_ids: &[usize]) {
        for id in seq_ids {
            self.prompts.remove(id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type Book = Lookahead<&'static str>;

    fn book(depth: usize) -> Book {
        Lookahead::new(true, NonZeroUsize::new(depth).unwrap())
    }

    fn prompt(len: usize) -> Vec<u32> {
        (0..len as u32).collect()
    }

    fn planned(book: &mut Book, rows: usize) -> Option<Chunk> {
        let candidate = book.candidate()?;
        book.plan(candidate, rows).then(|| book.unheld().cloned())?
    }

    #[test]
    fn a_tracked_prompt_gets_its_next_chunk_planned_and_the_engine_claims_it() {
        let mut book = book(2);
        assert_eq!(book.candidate(), None);
        book.track(7, &prompt(20), 5);
        assert_eq!(
            book.candidate(),
            Some(Candidate {
                seq_id: 7,
                start: 5,
                len: 20
            })
        );
        let chunk = planned(&mut book, 5).unwrap();
        assert_eq!((chunk.seq_id, chunk.range.clone()), (7, 5..10));
        assert_eq!(chunk.rows(), &[5, 6, 7, 8, 9]);
        assert_eq!(book.take_planned(), Some(chunk));
        assert_eq!(
            book.candidate(),
            None,
            "the engine has not asked for it yet"
        );
        assert_eq!(book.claim(7, 4), None);
        assert_eq!(book.claim(8, 5), None);
        assert_eq!(book.claim(7, 5), Some(10));
        assert_eq!(book.claim(7, 10), None, "claimed once");
        assert_eq!(book.candidate().map(|c| c.start), Some(10));
    }

    #[test]
    fn the_chunk_that_ends_a_prompt_is_never_planned() {
        let mut book = book(2);
        book.track(1, &prompt(12), 10);
        let candidate = book.candidate().unwrap();
        assert!(!book.plan(candidate, 2));
        assert!(!book.plan(candidate, 5));
        assert_eq!(book.unheld(), None);
        assert_eq!(book.claim(1, 10), None);
        assert!(book.plan(candidate, 1));
        assert_eq!(book.claim(1, 10), Some(11));
    }

    #[test]
    fn the_candidate_is_the_engines_pick_fewest_computed_tokens_then_lowest_id() {
        let mut book = book(2);
        book.track(9, &prompt(100), 30);
        book.track(4, &prompt(100), 40);
        book.track(6, &prompt(100), 30);
        assert_eq!(book.candidate().map(|c| c.seq_id), Some(6));
        assert!(planned(&mut book, 10).is_some());
        book.take_planned();
        assert_eq!(
            book.candidate(),
            None,
            "the pick already has a chunk waiting for the engine"
        );
        assert_eq!(book.claim(6, 30), Some(40));
        assert_eq!(book.candidate().map(|c| c.seq_id), Some(9));
        book.track(9, &prompt(100), 50);
        assert_eq!(book.candidate().map(|c| (c.seq_id, c.start)), Some((4, 40)));
    }

    #[test]
    fn a_prompt_the_engine_passed_over_keeps_its_chunk_while_another_gets_one() {
        let mut book = book(2);
        book.track(1, &prompt(100), 60);
        assert!(planned(&mut book, 10).is_some());
        book.take_planned();
        book.track(2, &prompt(100), 10);
        let chunk = planned(&mut book, 10).unwrap();
        assert_eq!((chunk.seq_id, chunk.range.clone()), (2, 10..20));
        book.take_planned();
        assert_eq!(book.claim(2, 10), Some(20));
        assert_eq!(book.claim(1, 60), Some(70));
    }

    #[test]
    fn one_planned_chunk_at_a_time_is_unfinished() {
        let mut book = book(2);
        book.track(1, &prompt(100), 10);
        book.track(2, &prompt(100), 5);
        assert!(planned(&mut book, 10).is_some());
        assert_eq!(book.claim(2, 5), Some(15));
        assert_eq!(
            book.candidate(),
            None,
            "the chunk of 2 is still to be finished"
        );
        book.take_planned();
        assert_eq!(book.candidate().map(|c| c.seq_id), Some(1));
    }

    #[test]
    fn the_first_stage_holds_its_output_until_the_handoff() {
        let mut book = book(1);
        assert!(!book.sends_behind());
        assert!(Book::new(true, NonZeroUsize::new(2).unwrap()).sends_behind());
        book.track(3, &prompt(30), 8);
        let chunk = planned(&mut book, 8).unwrap();
        assert_eq!(book.take_held(), None, "its layers have not run");
        assert_eq!(book.unheld(), Some(&chunk));
        book.hold("streams");
        assert_eq!(book.unheld(), None);
        assert_eq!(book.candidate(), None);
        assert_eq!(book.take_held(), Some((chunk, "streams")));
        assert_eq!(book.take_held(), None);
        assert_eq!(book.take_planned(), None);
        book.hold("nothing is planned");
        assert_eq!(book.take_held(), None);
    }

    #[test]
    fn forgotten_prompts_are_neither_planned_nor_claimed() {
        let mut book = book(2);
        book.track(1, &prompt(40), 10);
        book.track(2, &prompt(40), 20);
        assert!(planned(&mut book, 10).is_some());
        book.take_planned();
        book.forget(&[1, 5]);
        assert_eq!(book.claim(1, 10), None);
        assert_eq!(book.candidate().map(|c| c.seq_id), Some(2));
        book.track(1, &prompt(8), 4);
        assert_eq!(
            book.candidate(),
            Some(Candidate {
                seq_id: 1,
                start: 4,
                len: 8
            }),
            "the id starts over with its new prompt"
        );
    }

    #[test]
    fn switched_off_it_tracks_and_plans_nothing() {
        let mut book: Book = Lookahead::new(false, NonZeroUsize::new(2).unwrap());
        book.track(1, &prompt(40), 10);
        assert_eq!(book.candidate(), None);
        assert_eq!(book.claim(1, 10), None);
        assert_eq!(book.take_planned(), None);
    }

    #[derive(Clone, Copy, Debug)]
    enum Call {
        // The engine asks for a sequence's next chunk, of up to this many rows.
        Chunk(usize, usize),
        // A decode step; a chunk planned behind it takes this many rows.
        Step(usize),
        Forget(usize),
        Entry,
    }

    // Two books fed the same calls plan the same chunks whichever stage they sit on; only the entry at which the chunk is
    // finished differs, and by the next call both are level again.
    #[test]
    fn replicas_on_different_stages_plan_the_same_chunks() {
        const SEQS: usize = 4;
        const LEN: usize = 64;
        const CALLS: usize = 4000;
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut draw = |bound: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % bound as u64) as usize
        };
        for depth in [1, 2, 3] {
            let mut first = book(depth);
            let mut last = book(depth);
            let mut at = [0usize; SEQS];
            let mut unfinished: Option<Chunk> = None;
            let (mut plans, mut claims) = (0, 0);
            for _ in 0..CALLS {
                let seq = draw(SEQS);
                let call = match draw(4) {
                    0 => Call::Chunk(seq, 1 + draw(6)),
                    1 => Call::Step(1 + draw(8)),
                    2 => Call::Forget(seq),
                    _ => Call::Entry,
                };
                // Every entry of a runner begins by finishing the chunk its stage owes.
                let owed = unfinished.take();
                assert_eq!(last.take_planned(), owed);
                let handed = first.take_held().map(|(chunk, _)| chunk);
                assert_eq!(handed, owed.filter(|_| !first.sends_behind()));
                match call {
                    Call::Chunk(seq, rows) => {
                        let ahead = first.claim(seq, at[seq]);
                        assert_eq!(ahead, last.claim(seq, at[seq]));
                        at[seq] = match ahead {
                            Some(end) => {
                                claims += 1;
                                end
                            }
                            None => {
                                let end = (at[seq] + rows).min(LEN - 1);
                                first.track(seq, &prompt(LEN), end);
                                last.track(seq, &prompt(LEN), end);
                                end
                            }
                        };
                    }
                    Call::Step(rows) => {
                        let candidate = first.candidate();
                        assert_eq!(candidate, last.candidate());
                        let Some(candidate) = candidate else { continue };
                        let made = first.plan(candidate, rows);
                        assert_eq!(made, last.plan(candidate, rows));
                        if !made {
                            continue;
                        }
                        plans += 1;
                        assert_eq!(first.unheld(), last.unheld());
                        unfinished = first.unheld().cloned();
                        first.hold("streams");
                        if first.sends_behind() {
                            assert_eq!(first.take_held().map(|(chunk, _)| chunk), unfinished);
                        }
                    }
                    Call::Forget(seq) => {
                        first.forget(&[seq]);
                        last.forget(&[seq]);
                        at[seq] = 0;
                    }
                    Call::Entry => {}
                }
            }
            assert!(
                plans > 50 && claims > 20,
                "depth {depth}: {plans} plans, {claims} claims"
            );
        }
    }
}
