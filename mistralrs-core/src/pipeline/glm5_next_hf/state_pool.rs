//! States of finished sequences kept for the next sequence that fits them.

use std::{
    collections::{HashMap, VecDeque},
    num::NonZeroUsize,
};

use anyhow::Result;

use crate::models::glm5_next::{Glm5NextCache, Glm5NextModel};

/// Idle states hold at most one part in this many of the KV pool, which the prefix cache's device tier loses to them.
pub const IDLE_POOL_SHARE: usize = 16;
/// Larger states are dropped when their sequence ends: the graph capture a kept state saves is small next to the
/// prefill of a prompt that needs one, and an exact capacity match is rare.
pub const IDLE_MAX_CAPACITY: usize = 16_384;
/// An idle state keeps its decode graph while a full prefill pass may run. The pass budget keeps 1 GiB back for what
/// a server holds beyond its KV state, 0.45 GB without graphs and about 0.21 GB a graph (M2 report): two fit.
pub const IDLE_MAX_STATES: usize = 2;

/// What a model can do to a sequence's state besides building and dropping it.
pub trait StateOps<C> {
    /// Empties the state for another sequence without moving a buffer, so that what points into them stays valid.
    fn recycle(&self, state: &mut C) -> Result<()>;
    /// Moves the state to `capacity` positions, more than it has.
    fn grow(&self, state: &mut C, capacity: usize) -> Result<()>;
    /// A state grows one part in this many at a time: that share of its old positions exists twice meanwhile.
    fn grow_share(&self) -> NonZeroUsize;
}

impl StateOps<Glm5NextCache> for Glm5NextModel {
    fn recycle(&self, state: &mut Glm5NextCache) -> Result<()> {
        Ok(state.recycle()?)
    }

    fn grow(&self, state: &mut Glm5NextCache, capacity: usize) -> Result<()> {
        Ok(state.grow(capacity)?)
    }

    fn grow_share(&self) -> NonZeroUsize {
        self.fewest_stage_mla_layers()
    }
}

/// Names an idle state; later parkings get larger ids.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct IdleId(u64);

/// Which states may wait for another sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IdlePolicy {
    /// Positions of the largest state worth keeping.
    pub max_capacity: usize,
    /// Positions all idle states may hold together.
    pub max_positions: usize,
    pub max_states: usize,
}

impl IdlePolicy {
    /// Every finished state is dropped.
    pub const OFF: Self = Self {
        max_capacity: 0,
        max_positions: 0,
        max_states: 0,
    };

    pub fn for_pool(budget: usize) -> Self {
        Self {
            max_capacity: IDLE_MAX_CAPACITY,
            max_positions: budget / IDLE_POOL_SHARE,
            max_states: IDLE_MAX_STATES,
        }
    }
}

/// The idle states of a runner as its ledger counts them: their capacities, oldest first. Every answer is a function
/// of the calls made so far, so all processes of a deployment keep and hand out the same states.
#[derive(Debug)]
pub struct IdleBook {
    policy: IdlePolicy,
    parked: VecDeque<(IdleId, usize)>,
    positions: usize,
    next: u64,
}

impl IdleBook {
    pub fn new(policy: IdlePolicy) -> Self {
        Self {
            policy,
            parked: VecDeque::new(),
            positions: 0,
            next: 0,
        }
    }

    pub fn policy(&self) -> IdlePolicy {
        self.policy
    }

    pub fn positions(&self) -> usize {
        self.positions
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.parked.len()
    }

    /// Takes the newest idle state of exactly `capacity` positions: both stages chunk a prompt by its state's capacity,
    /// so a state of another size would not behave like a new one.
    pub fn claim(&mut self, capacity: usize) -> Option<IdleId> {
        let at = self
            .parked
            .iter()
            .rposition(|&(_, held)| held == capacity)?;
        let (id, _) = self.parked.remove(at)?;
        self.positions -= capacity;
        Some(id)
    }

    /// Keeps a finished state of `capacity` positions if the policy has room for it once older ones made way; their
    /// ids go to `evicted`.
    pub fn park(&mut self, capacity: usize, evicted: &mut Vec<IdleId>) -> Option<IdleId> {
        let IdlePolicy {
            max_capacity,
            max_positions,
            max_states,
        } = self.policy;
        if capacity > max_capacity || capacity > max_positions || max_states == 0 {
            return None;
        }
        self.shrink_to(max_positions - capacity, max_states - 1, evicted);
        Some(self.push(capacity))
    }

    /// Puts back a state that was claimed and never fetched; it keeps its id.
    pub fn unclaim(&mut self, id: IdleId, capacity: usize) {
        let at = self.parked.partition_point(|&(parked, _)| parked < id);
        self.parked.insert(at, (id, capacity));
        self.positions += capacity;
    }

    /// Evicts the oldest states until at most `positions` positions in at most `states` states are left, and never more
    /// of either than the policy allows.
    pub fn shrink_to(&mut self, positions: usize, states: usize, evicted: &mut Vec<IdleId>) {
        let positions = positions.min(self.policy.max_positions);
        let states = states.min(self.policy.max_states);
        while self.positions > positions || self.parked.len() > states {
            let Some((id, capacity)) = self.parked.pop_front() else {
                break;
            };
            self.positions -= capacity;
            evicted.push(id);
        }
    }

    fn push(&mut self, capacity: usize) -> IdleId {
        let id = IdleId(self.next);
        self.next += 1;
        self.parked.push_back((id, capacity));
        self.positions += capacity;
        id
    }
}

/// The idle states themselves, under the ids the ledger's [`IdleBook`] gave them.
#[derive(Debug)]
pub struct StatePool<S> {
    idle: HashMap<IdleId, S>,
}

impl<S> Default for StatePool<S> {
    fn default() -> Self {
        Self {
            idle: HashMap::new(),
        }
    }
}

impl<S> StatePool<S> {
    pub fn len(&self) -> usize {
        self.idle.len()
    }

    #[allow(dead_code)]
    pub fn is_empty(&self) -> bool {
        self.idle.is_empty()
    }

    pub fn put(&mut self, id: IdleId, state: S) {
        self.idle.insert(id, state);
    }

    pub fn take(&mut self, id: IdleId) -> Option<S> {
        self.idle.remove(&id)
    }

    /// Drops the states the ledger evicted.
    pub fn discard(&mut self, ids: impl IntoIterator<Item = IdleId>) {
        for id in ids {
            self.idle.remove(&id);
        }
    }

    /// Drops every cached idle state and returns how many were evicted.
    pub fn clear_idle(&mut self) -> usize {
        let dropped = self.idle.len();
        self.idle.clear();
        dropped
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const POLICY: IdlePolicy = IdlePolicy {
        max_capacity: 16,
        max_positions: 40,
        max_states: 8,
    };

    fn book() -> (IdleBook, Vec<IdleId>) {
        (IdleBook::new(POLICY), Vec::new())
    }

    #[test]
    fn the_default_policy_keeps_two_small_states_in_a_sixteenth_of_the_pool() {
        let policy = IdlePolicy::for_pool(964_146);
        assert_eq!(policy.max_capacity, IDLE_MAX_CAPACITY);
        assert_eq!(policy.max_positions, 60_259);
        assert_eq!(policy.max_states, 2);
        assert_eq!(IdlePolicy::for_pool(20_000).max_positions, 1250);
        let (mut off, mut evicted) = (IdleBook::new(IdlePolicy::OFF), Vec::new());
        assert_eq!(off.park(1, &mut evicted), None);
        assert_eq!((off.len(), off.positions()), (0, 0));
    }

    #[test]
    fn the_newest_states_stay_when_more_are_parked_than_the_policy_keeps() {
        let mut book = IdleBook::new(IdlePolicy {
            max_states: 2,
            ..POLICY
        });
        let mut evicted = Vec::new();
        let a = book.park(4, &mut evicted).unwrap();
        let b = book.park(8, &mut evicted).unwrap();
        assert!(evicted.is_empty());
        let c = book.park(4, &mut evicted).unwrap();
        assert_eq!(evicted, vec![a]);
        assert_eq!((book.len(), book.positions()), (2, 12));
        assert_eq!(book.claim(4), Some(c));
        book.unclaim(c, 4);
        book.unclaim(a, 4);
        book.shrink_to(usize::MAX, usize::MAX, &mut evicted);
        assert_eq!(evicted, vec![a, a]);
        assert_eq!(book.claim(8), Some(b));
    }

    #[test]
    fn only_a_state_of_the_same_capacity_is_claimed_and_the_newest_first() {
        let (mut book, mut evicted) = book();
        let a = book.park(8, &mut evicted).unwrap();
        let b = book.park(12, &mut evicted).unwrap();
        let c = book.park(8, &mut evicted).unwrap();
        assert!(a < b && b < c);
        assert_eq!((book.len(), book.positions()), (3, 28));
        assert_eq!(book.claim(4), None);
        assert_eq!(book.claim(16), None);
        assert_eq!(book.claim(8), Some(c));
        assert_eq!(book.claim(8), Some(a));
        assert_eq!(book.claim(8), None);
        assert_eq!(book.claim(12), Some(b));
        assert_eq!((book.len(), book.positions()), (0, 0));
        assert!(evicted.is_empty());
    }

    #[test]
    fn parking_past_the_bound_evicts_the_oldest_and_a_big_state_is_not_kept() {
        let (mut book, mut evicted) = book();
        assert_eq!(book.park(17, &mut evicted), None);
        let a = book.park(16, &mut evicted).unwrap();
        let b = book.park(16, &mut evicted).unwrap();
        assert!(evicted.is_empty());
        let c = book.park(12, &mut evicted).unwrap();
        assert_eq!(evicted, vec![a]);
        assert_eq!((book.len(), book.positions()), (2, 28));
        let d = book.park(16, &mut evicted).unwrap();
        assert_eq!(evicted, vec![a, b]);
        assert_eq!(book.claim(12), Some(c));
        assert_eq!(book.claim(16), Some(d));
        let mut tight = IdleBook::new(IdlePolicy {
            max_positions: 10,
            ..POLICY
        });
        assert_eq!(tight.park(12, &mut evicted), None);
        assert!(tight.park(10, &mut evicted).is_some());
    }

    #[test]
    fn shrinking_takes_the_oldest_first_by_positions_and_by_count() {
        let (mut book, mut evicted) = book();
        let ids: Vec<IdleId> = [8, 8, 8, 8]
            .into_iter()
            .map(|capacity| book.park(capacity, &mut evicted).unwrap())
            .collect();
        book.shrink_to(usize::MAX, 3, &mut evicted);
        assert_eq!(evicted, vec![ids[0]]);
        book.shrink_to(20, usize::MAX, &mut evicted);
        assert_eq!(evicted, vec![ids[0], ids[1]]);
        book.shrink_to(16, 2, &mut evicted);
        assert_eq!(evicted.len(), 2);
        book.shrink_to(0, 0, &mut evicted);
        assert_eq!(evicted, ids);
        assert_eq!((book.len(), book.positions()), (0, 0));
    }

    #[test]
    fn a_claim_that_is_given_back_keeps_its_place_in_the_eviction_order() {
        let (mut book, mut evicted) = book();
        let a = book.park(8, &mut evicted).unwrap();
        let b = book.park(8, &mut evicted).unwrap();
        let c = book.park(12, &mut evicted).unwrap();
        assert_eq!(book.claim(8), Some(b));
        book.unclaim(b, 8);
        assert_eq!((book.len(), book.positions()), (3, 28));
        book.shrink_to(usize::MAX, 1, &mut evicted);
        assert_eq!(evicted, vec![a, b]);
        assert_eq!(book.claim(12), Some(c));
    }

    #[test]
    fn a_claim_given_back_into_a_full_book_makes_the_oldest_leave() {
        let (mut book, mut evicted) = book();
        let a = book.park(16, &mut evicted).unwrap();
        assert_eq!(book.claim(16), Some(a));
        let b = book.park(16, &mut evicted).unwrap();
        book.park(16, &mut evicted).unwrap();
        book.unclaim(a, 16);
        assert_eq!(book.positions(), 48);
        book.shrink_to(usize::MAX, usize::MAX, &mut evicted);
        assert_eq!(evicted, vec![a]);
        assert_eq!((book.len(), book.positions()), (2, 32));
        assert_eq!(book.claim(16).map(|id| id > b), Some(true));
    }

    #[test]
    fn the_pool_hands_out_what_was_put_under_an_id_once() {
        let (mut book, mut evicted) = book();
        let mut pool = StatePool::default();
        let a = book.park(8, &mut evicted).unwrap();
        let b = book.park(8, &mut evicted).unwrap();
        pool.put(a, "a");
        pool.put(b, "b");
        assert_eq!(pool.len(), 2);
        assert_eq!(pool.take(b), Some("b"));
        assert_eq!(pool.take(b), None);
        pool.discard([a, b]);
        assert_eq!(pool.len(), 0);
    }
}
