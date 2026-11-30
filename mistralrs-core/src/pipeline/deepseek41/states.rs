//! Per-sequence model state, created at a sequence's prompt, kept while it runs and recycled when the engine frees it.

use std::collections::HashMap;

use anyhow::{bail, Result};

const MAX_FREE_STATES: usize = 4;

/// A state and the number of positions it was sized for.
pub struct Slot<S> {
    pub capacity: usize,
    pub state: S,
}

impl<S> Slot<S> {
    #[allow(dead_code)]
    pub fn update_capacity(&mut self, new_capacity: usize) {
        self.capacity = self.capacity.max(new_capacity);
    }
}

pub struct StateBook<S> {
    live: HashMap<usize, Slot<S>>,
    free: Vec<Slot<S>>,
    idle_budget: Option<IdleBudget<S>>,
}

struct IdleBudget<S> {
    bytes: usize,
    size: fn(&S) -> usize,
}

impl<S> Default for StateBook<S> {
    fn default() -> Self {
        Self {
            live: HashMap::new(),
            free: Vec::new(),
            idle_budget: None,
        }
    }
}

impl<S> StateBook<S> {
    pub(super) fn with_idle_budget(bytes: usize, size: fn(&S) -> usize) -> Self {
        Self {
            idle_budget: Some(IdleBudget { bytes, size }),
            ..Self::default()
        }
    }

    pub(super) fn slots(&self) -> impl Iterator<Item = (Option<usize>, &Slot<S>)> {
        self.live
            .iter()
            .map(|(&id, slot)| (Some(id), slot))
            .chain(self.free.iter().map(|slot| (None, slot)))
    }

    pub fn live_count(&self) -> usize {
        self.live.len()
    }

    #[cfg(test)]
    pub fn live(&self) -> usize {
        self.live_count()
    }

    #[cfg(test)]
    pub fn free(&self) -> usize {
        self.free_count()
    }

    #[allow(dead_code)]
    pub fn free_count(&self) -> usize {
        self.free.len()
    }

    pub fn clear_free(&mut self) -> usize {
        let dropped = self.free.len();
        self.free.clear();
        dropped
    }

    pub fn clear_all_graphs(&mut self, mut clear_fn: impl FnMut(&mut S)) {
        for slot in self.live.values_mut() {
            clear_fn(&mut slot.state);
        }
        for slot in &mut self.free {
            clear_fn(&mut slot.state);
        }
    }

    pub fn drain_all_live(&mut self) -> Vec<usize> {
        let mut ids: Vec<usize> = self.live.drain().map(|(id, _)| id).collect();
        ids.sort_unstable();
        ids
    }

    pub fn contains(&self, id: usize) -> bool {
        self.live.contains_key(&id)
    }

    #[cfg(any(feature = "v100", test))]
    pub(super) fn resident(&self, id: usize) -> Option<&Slot<S>> {
        self.live.get(&id)
    }

    #[cfg(any(all(feature = "v100", feature = "nccl"), test))]
    pub(super) fn has_vacancy(&self, id: usize) -> bool {
        !self.contains(id) && self.live.len() < self.live.capacity()
    }

    fn recycle(&mut self, slot: Slot<S>) {
        let Some(budget) = &self.idle_budget else {
            if self.free.len() < MAX_FREE_STATES {
                self.free.push(slot);
            }
            return;
        };
        if (budget.size)(&slot.state) <= budget.bytes {
            self.free.push(slot);
        }
        let mut bytes = self
            .free
            .iter()
            .map(|slot| (budget.size)(&slot.state))
            .sum::<usize>();
        while self.free.len() > MAX_FREE_STATES || bytes > budget.bytes {
            let (index, size) = self
                .free
                .iter()
                .map(|slot| (budget.size)(&slot.state))
                .enumerate()
                .max_by_key(|&(_, size)| size)
                .unwrap();
            self.free.swap_remove(index);
            bytes -= size;
        }
    }

    /// The state for a sequence about to prefill: a recycled one that is big enough, else a new one.
    pub fn begin(
        &mut self,
        id: usize,
        capacity: usize,
        reset: impl FnOnce(&mut S),
        create: impl FnOnce(usize) -> Result<S>,
    ) -> Result<Slot<S>> {
        if let Some(old) = self.live.remove(&id) {
            self.recycle(old);
        }
        let best = self
            .free
            .iter()
            .enumerate()
            .filter(|(_, slot)| slot.capacity >= capacity)
            .min_by_key(|(_, slot)| slot.capacity)
            .map(|(index, _)| index);
        match best {
            Some(index) => {
                let mut slot = self.free.swap_remove(index);
                reset(&mut slot.state);
                Ok(slot)
            }
            None => {
                // Drop undersized idle buffers before allocating a larger state.
                self.free.clear();
                Ok(Slot {
                    capacity,
                    state: create(capacity)?,
                })
            }
        }
    }

    /// Takes a running sequence's state out for one forward; put it back with [`Self::put_back`].
    pub fn checkout(&mut self, id: usize) -> Result<Slot<S>> {
        match self.live.remove(&id) {
            Some(slot) => Ok(slot),
            None => bail!("sequence {id} has no model state: it was freed or never prefilled"),
        }
    }

    pub fn put_back(&mut self, id: usize, slot: Slot<S>) {
        self.live.insert(id, slot);
    }

    pub(super) fn discard(&mut self, id: usize) {
        self.live.remove(&id);
    }

    /// Recycles the states of finished sequences.
    pub fn release(&mut self, ids: &[usize]) {
        for id in ids {
            if let Some(slot) = self.live.remove(id) {
                self.recycle(slot);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type Book = StateBook<Vec<u32>>;

    fn begin(book: &mut Book, id: usize, capacity: usize) -> Slot<Vec<u32>> {
        book.begin(
            id,
            capacity,
            |state| state.clear(),
            |capacity| Ok(vec![0; capacity]),
        )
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
    }

    #[test]
    fn freed_states_are_reset_and_reused_when_big_enough() {
        let mut book = Book::default();
        let (a, b) = (begin(&mut book, 1, 8), begin(&mut book, 2, 4));
        book.put_back(1, a);
        book.put_back(2, b);
        book.release(&[1, 2]);
        assert_eq!((book.live(), book.free()), (0, 2));
        let small = begin(&mut book, 3, 3);
        assert_eq!(small.capacity, 4);
        assert!(small.state.is_empty(), "the recycled state was cleared");
        let big = begin(&mut book, 4, 6);
        assert_eq!(big.capacity, 8);
        assert_eq!(book.free(), 0);
        let fresh = begin(&mut book, 5, 16);
        assert_eq!((fresh.capacity, fresh.state.len()), (16, 16));
    }

    #[test]
    fn prefilling_an_id_again_recycles_its_old_state() {
        let mut book = Book::default();
        let slot = begin(&mut book, 1, 4);
        book.put_back(1, slot);
        let again = begin(&mut book, 1, 4);
        assert!(again.state.is_empty());
        assert_eq!(book.live(), 0);
    }

    #[test]
    fn only_a_few_freed_states_are_kept() {
        let mut book = Book::default();
        for id in 0..10 {
            let slot = begin(&mut book, id, 4);
            book.put_back(id, slot);
        }
        let ids: Vec<usize> = (0..10).collect();
        book.release(&ids);
        assert_eq!(book.free(), MAX_FREE_STATES);
        book.release(&ids);
        assert_eq!(book.free(), MAX_FREE_STATES);
    }

    #[test]
    fn idle_budget_reclaims_large_allocations_without_touching_live_state() {
        let mut book = Book::with_idle_budget(40, |state| state.capacity() * size_of::<u32>());
        for (id, capacity) in [(1, 8), (2, 6), (3, 4), (4, 16)] {
            let slot = begin(&mut book, id, capacity);
            book.put_back(id, slot);
        }
        book.release(&[1, 3, 4]);
        assert_eq!((book.live(), book.free()), (1, 1));
        assert_eq!(book.checkout(2).unwrap().state, vec![0; 6]);
        let reused = begin(&mut book, 5, 3);
        assert_eq!(reused.capacity, 4);
        assert!(reused.state.is_empty());
        let fresh = begin(&mut book, 6, 8);
        assert_eq!(fresh.state.len(), 8);
    }

    #[test]
    fn zero_idle_budget_discards_finished_states() {
        let mut book = Book::with_idle_budget(0, |state| state.capacity() * size_of::<u32>());
        let slot = begin(&mut book, 1, 4);
        book.put_back(1, slot);
        book.release(&[1]);
        assert_eq!((book.live(), book.free()), (0, 0));
    }

    #[test]
    fn a_failed_creation_leaves_the_book_untouched() {
        let mut book = Book::default();
        let failed = book.begin(1, 4, |_| {}, |_| anyhow::bail!("no memory"));
        assert!(failed.is_err());
        assert_eq!((book.live(), book.free()), (0, 0));
    }

    #[test]
    fn undersized_idle_slots_are_dropped_before_creating_a_larger_state() {
        use std::sync::{
            atomic::{AtomicUsize, Ordering},
            Arc,
        };

        struct Tracked(Arc<AtomicUsize>);
        impl Drop for Tracked {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        let dropped = Arc::new(AtomicUsize::new(0));
        let mut book = StateBook::<Tracked>::default();
        let make = |d: &Arc<AtomicUsize>| Tracked(Arc::clone(d));

        let live = book.begin(1, 4, |_| {}, |_| Ok(make(&dropped))).unwrap();
        let idle_a = book.begin(2, 4, |_| {}, |_| Ok(make(&dropped))).unwrap();
        let idle_b = book.begin(3, 8, |_| {}, |_| Ok(make(&dropped))).unwrap();
        book.put_back(1, live);
        book.put_back(2, idle_a);
        book.put_back(3, idle_b);
        book.release(&[2, 3]);
        assert_eq!((book.live(), book.free_count()), (1, 2));
        assert_eq!(dropped.load(Ordering::SeqCst), 0);

        let dropped_in_create = Arc::clone(&dropped);
        let bigger = book
            .begin(
                4,
                16,
                |_| {},
                |_| {
                    assert_eq!(dropped_in_create.load(Ordering::SeqCst), 2);
                    Ok(make(&dropped_in_create))
                },
            )
            .unwrap();
        assert_eq!(bigger.capacity, 16);
        assert_eq!((book.live(), book.free_count()), (1, 0));
        assert!(book.contains(1));
    }

    #[test]
    fn clear_free_drops_all_idle_slots_without_touching_live_slots() {
        let mut book = Book::default();
        for (id, cap) in [(1, 4), (2, 8), (3, 16)] {
            let slot = begin(&mut book, id, cap);
            book.put_back(id, slot);
        }
        book.release(&[1, 2]);
        assert_eq!((book.live(), book.free_count()), (1, 2));
        assert_eq!(book.clear_free(), 2);
        assert_eq!((book.live(), book.free_count()), (1, 0));
        assert_eq!(book.clear_free(), 0);
        let slot = book.checkout(3).unwrap();
        assert_eq!(slot.capacity, 16);
        book.put_back(3, slot);
        assert_eq!(book.drain_all_live(), vec![3]);
        assert_eq!(book.live_count(), 0);
    }

    #[test]
    fn slot_update_capacity_grows_monotonically_and_tracks_free_count() {
        let mut book = Book::default();
        let mut slot = begin(&mut book, 1, 8);
        slot.update_capacity(4);
        assert_eq!(slot.capacity, 8);
        slot.update_capacity(16);
        assert_eq!(slot.capacity, 16);
        book.put_back(1, slot);
        book.release(&[1]);
        assert_eq!(book.free_count(), 1);
    }
}
