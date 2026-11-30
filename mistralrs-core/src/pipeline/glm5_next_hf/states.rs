//! Per-sequence model state, created at a sequence's first prompt chunk, kept while it runs and dropped when the engine frees
//! it.

use std::{borrow::Cow, collections::HashMap, ops::Range};

use anyhow::{bail, Result};
use candle_core::Tensor;

use super::{
    inputs::RowSampleSpec,
    think_guard::{AdaptiveSpecK, ThinkEvent, ThinkGuard},
    tool_json_draft::ToolJsonState,
};

const IMAGE_SALT_TAG: u32 = 0x8000_0000;
const IMAGE_SALT_MASK: u32 = 0x7FFF_FFFF;
const GOLDEN_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const MIX_C1: u64 = 0xBF58_476D_1CE4_E5B9;
const MIX_C2: u64 = 0x94D0_49BB_1331_11EB;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageSpan {
    pub range: Range<usize>,
    pub hash: u64,
}

#[derive(Clone, Debug, Default)]
pub struct VisualPromptEmbeds {
    pub spans: Vec<(Range<usize>, Tensor)>,
}

impl VisualPromptEmbeds {
    pub fn overlaps(&self, query: Range<usize>) -> bool {
        self.spans
            .iter()
            .any(|(span, _)| span.start < query.end && span.end > query.start)
    }
}

#[inline]
fn salted_image_token(hash: u64, offset_in_image: usize) -> u32 {
    let mut z = hash ^ (offset_in_image as u64).wrapping_mul(GOLDEN_GAMMA);
    z = (z ^ (z >> 30)).wrapping_mul(MIX_C1);
    z = (z ^ (z >> 27)).wrapping_mul(MIX_C2);
    z ^= z >> 31;
    IMAGE_SALT_TAG | ((z as u32) & IMAGE_SALT_MASK)
}

/// Replaces image placeholder positions with image-hash-salted pseudo-IDs so `Glm5PrefixCache`
/// distinguishes different images of the same resolution while hitting 100% on multi-turn reuse.
pub fn salted_prefix_tokens<'a>(tokens: &'a [u32], spans: &[ImageSpan]) -> Cow<'a, [u32]> {
    if spans.is_empty() {
        return Cow::Borrowed(tokens);
    }
    let mut out = tokens.to_vec();
    for span in spans {
        let start = span.range.start.min(out.len());
        let end = span.range.end.min(out.len());
        for (pos, slot) in out[start..end].iter_mut().enumerate() {
            *slot = salted_image_token(span.hash, pos);
        }
    }
    Cow::Owned(out)
}

/// A state, the number of positions it was sized for, and the token transcript that produced it.
pub struct Slot<S, P = ()> {
    pub capacity: usize,
    pub verified_chunk_rows: usize,
    pub verified_alloc_gen: u64,
    pub state: S,
    pub spec: P,
    pub tokens: Vec<u32>,
    pub cached_token: Option<u32>,
    pub prompt_sample: Option<RowSampleSpec>,
    pub speculate_prefill: bool,
    pub image_spans: Vec<ImageSpan>,
    pub visuals: Option<VisualPromptEmbeds>,
    pub think: ThinkGuard,
    pub adaptive_spec: AdaptiveSpecK,
    pub tool_json: ToolJsonState,
    pub dirty: bool,
    pub non_recyclable: bool,
}

impl<S, P> Slot<S, P> {
    fn sync_adaptive_event(adaptive: &mut AdaptiveSpecK, ev: ThinkEvent) {
        match ev {
            ThinkEvent::EnteredThink => adaptive.on_enter_think(),
            ThinkEvent::ExitedThink | ThinkEvent::TrippedClose => adaptive.on_exit_think(),
            ThinkEvent::None => {}
        }
    }

    pub fn catch_up_committed_with(&mut self, mut on_event: impl FnMut(ThinkEvent)) {
        let adaptive = &mut self.adaptive_spec;
        self.think.catch_up_committed_with(&self.tokens, |ev| {
            Self::sync_adaptive_event(adaptive, ev);
            on_event(ev);
        });
        self.tool_json.catch_up_committed(&self.tokens);
    }

    pub fn catch_up_with_current_with(
        &mut self,
        current_token: u32,
        mut on_event: impl FnMut(ThinkEvent),
    ) {
        let adaptive = &mut self.adaptive_spec;
        self.think
            .catch_up_with_current_with(&self.tokens, current_token, |ev| {
                Self::sync_adaptive_event(adaptive, ev);
                on_event(ev);
            });
        self.tool_json
            .catch_up_with_current(&self.tokens, current_token);
    }

    pub fn push_prompt_tokens(&mut self, start_pos: usize, raw_tokens: &[u32]) {
        if self.image_spans.is_empty() {
            self.tokens.extend_from_slice(raw_tokens);
            return;
        }
        self.tokens.reserve(raw_tokens.len());
        for (idx, &tok) in raw_tokens.iter().enumerate() {
            let pos = start_pos + idx;
            let salted = self
                .image_spans
                .iter()
                .find(|span| span.range.contains(&pos))
                .map_or(tok, |span| {
                    salted_image_token(span.hash, pos - span.range.start)
                });
            self.tokens.push(salted);
        }
    }
}

pub struct StateBook<S, P = ()> {
    live: HashMap<usize, Slot<S, P>>,
}

impl<S, P> Default for StateBook<S, P> {
    fn default() -> Self {
        Self {
            live: HashMap::new(),
        }
    }
}

impl<S, P> StateBook<S, P> {
    #[cfg(test)]
    pub fn contains(&self, id: usize) -> bool {
        self.live.contains_key(&id)
    }

    pub fn live(&self) -> usize {
        self.live.len()
    }

    pub fn get(&self, id: usize) -> Option<&Slot<S, P>> {
        self.live.get(&id)
    }

    pub fn get_mut(&mut self, id: usize) -> Option<&mut Slot<S, P>> {
        self.live.get_mut(&id)
    }

    pub fn for_each_live_mut(&mut self, mut f: impl FnMut(&mut Slot<S, P>)) {
        for slot in self.live.values_mut() {
            f(slot);
        }
    }

    /// The state for a sequence about to prefill; a state the id still holds is dropped first.
    pub fn begin_with(
        &mut self,
        id: usize,
        capacity: usize,
        create: impl FnOnce(usize) -> Result<(S, P)>,
    ) -> Result<Slot<S, P>> {
        self.live.remove(&id);
        let (state, spec) = create(capacity)?;
        Ok(Slot {
            capacity,
            verified_chunk_rows: 0,
            verified_alloc_gen: 0,
            state,
            spec,
            tokens: Vec::with_capacity(capacity),
            cached_token: None,
            prompt_sample: None,
            speculate_prefill: false,
            image_spans: Vec::new(),
            visuals: None,
            think: ThinkGuard::default(),
            adaptive_spec: AdaptiveSpecK::default(),
            tool_json: ToolJsonState::default(),
            dirty: false,
            non_recyclable: false,
        })
    }

    /// Takes a running sequence's state out for one forward; put it back with [`Self::put_back`].
    pub fn checkout(&mut self, id: usize) -> Result<Slot<S, P>> {
        match self.live.remove(&id) {
            Some(slot) => Ok(slot),
            None => bail!("sequence {id} has no model state: it was freed or never prefilled"),
        }
    }

    pub fn put_back(&mut self, id: usize, slot: Slot<S, P>) {
        self.live.insert(id, slot);
    }

    /// Drops the states of finished sequences.
    #[cfg(test)]
    pub fn release(&mut self, ids: &[usize]) {
        self.release_with(ids, |_| {});
    }

    pub fn release_with(&mut self, ids: &[usize], mut on_drop: impl FnMut(Slot<S, P>)) {
        for id in ids {
            if let Some(slot) = self.live.remove(id) {
                on_drop(slot);
            }
        }
    }
}

impl<S, P: Default> StateBook<S, P> {
    #[cfg(test)]
    pub fn begin(
        &mut self,
        id: usize,
        capacity: usize,
        create: impl FnOnce(usize) -> Result<S>,
    ) -> Result<Slot<S, P>> {
        self.begin_with(id, capacity, |cap| Ok((create(cap)?, P::default())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type Book = StateBook<Vec<u32>>;

    fn begin(book: &mut Book, id: usize, capacity: usize) -> Slot<Vec<u32>> {
        book.begin(id, capacity, |capacity| Ok(vec![0; capacity]))
            .unwrap()
    }

    #[test]
    fn a_prompt_gets_a_new_state_and_a_decode_finds_it_again() {
        let mut book = Book::default();
        let mut slot = begin(&mut book, 7, 4);
        assert_eq!((slot.capacity, slot.state.len()), (4, 4));
        slot.state.push(9);
        book.put_back(7, slot);
        assert!(book.contains(7));
        assert_eq!(book.get(7).unwrap().capacity, 4);
        let slot = book.checkout(7).unwrap();
        assert_eq!(slot.state.last(), Some(&9));
        assert!(!book.contains(7));
        book.put_back(7, slot);
        assert_eq!(book.live(), 1);
    }

    #[test]
    fn decoding_a_sequence_that_was_never_prefilled_or_was_freed_is_an_error() {
        let mut book = Book::default();
        assert!(book.checkout(1).is_err());
        let slot = begin(&mut book, 1, 4);
        book.put_back(1, slot);
        book.release(&[1]);
        assert!(book.checkout(1).is_err());
        assert_eq!(book.live(), 0);
    }

    #[test]
    fn prefilling_an_id_again_starts_from_a_fresh_state() {
        let mut book = Book::default();
        let mut slot = begin(&mut book, 1, 4);
        slot.state.push(5);
        book.put_back(1, slot);
        let again = begin(&mut book, 1, 8);
        assert_eq!(again.state.len(), 8);
    }

    #[test]
    fn salted_image_spans_distinguish_images_and_match_chunked_push() {
        let raw = vec![10, 11, 154854, 154854, 154854, 12, 13];
        let span_a = [ImageSpan {
            range: 2..5,
            hash: 0xDEAD_BEEF_1234_5678,
        }];
        let span_b = [ImageSpan {
            range: 2..5,
            hash: 0xCAFE_BABE_8765_4321,
        }];
        let salted_a = salted_prefix_tokens(&raw, &span_a);
        let salted_b = salted_prefix_tokens(&raw, &span_b);
        assert_eq!(&salted_a[..2], &[10, 11]);
        assert_eq!(&salted_a[5..], &[12, 13]);
        assert!(salted_a[2..5].iter().all(|&t| (t & IMAGE_SALT_TAG) != 0));
        assert_ne!(&salted_a[2..5], &salted_b[2..5]);

        let mut book = Book::default();
        let mut slot = begin(&mut book, 9, raw.len());
        slot.image_spans = span_a.to_vec();
        slot.push_prompt_tokens(0, &raw[..3]);
        slot.push_prompt_tokens(3, &raw[3..]);
        assert_eq!(slot.tokens, salted_a.as_ref());
    }
}
