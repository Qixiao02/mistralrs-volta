use std::num::NonZeroUsize;

#[derive(Clone, Copy, Default)]
struct Slot {
    expert: Option<u32>,
    used: u64,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Fill {
    pub(crate) expert: u32,
    pub(crate) slot: u32,
}

pub(crate) struct Assignment {
    pub(crate) indices: Vec<u32>,
    pub(crate) fills: Vec<Fill>,
}

pub(crate) struct ExpertCache {
    slots: Vec<Slot>,
    clock: u64,
}

impl ExpertCache {
    pub(crate) fn new(slots: NonZeroUsize) -> Self {
        Self {
            slots: vec![Slot::default(); slots.get()],
            clock: 0,
        }
    }

    pub(crate) fn assign(&mut self, experts: &[u32]) -> Option<Assignment> {
        if experts.len() > self.slots.len() {
            let unique = experts
                .iter()
                .enumerate()
                .filter(|(i, expert)| !experts[..*i].contains(expert))
                .count();
            if unique > self.slots.len() {
                return None;
            }
        }
        self.clock += 1;
        let mut assignment = Assignment {
            indices: Vec::with_capacity(experts.len()),
            fills: Vec::new(),
        };
        for &expert in experts {
            let slot = match self.slots.iter().position(|s| s.expert == Some(expert)) {
                Some(slot) => slot,
                None => {
                    let slot = self
                        .slots
                        .iter()
                        .position(|s| s.expert.is_none())
                        .unwrap_or_else(|| {
                            self.slots
                                .iter()
                                .enumerate()
                                .filter(|(_, s)| {
                                    !experts.contains(&s.expert.expect("occupied slot"))
                                })
                                .min_by_key(|(_, s)| s.used)
                                .expect("the batch fits the cache")
                                .0
                        });
                    self.slots[slot].expert = Some(expert);
                    assignment.fills.push(Fill {
                        expert,
                        slot: slot as u32,
                    });
                    slot
                }
            };
            self.slots[slot].used = self.clock;
            assignment.indices.push(slot as u32);
        }
        Some(assignment)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cache(slots: usize) -> ExpertCache {
        ExpertCache::new(NonZeroUsize::new(slots).unwrap())
    }

    #[test]
    fn a_later_requested_expert_is_protected_before_eviction() {
        let mut cache = cache(2);
        cache.assign(&[1]).unwrap();
        cache.assign(&[2]).unwrap();
        let next = cache.assign(&[3, 1]).unwrap();
        assert_eq!(next.indices, [1, 0]);
        assert_eq!(next.fills, [Fill { expert: 3, slot: 1 }]);
    }

    #[test]
    fn duplicates_share_one_copy_and_need_only_one_slot() {
        let mut cache = cache(1);
        let next = cache.assign(&[7, 7, 7]).unwrap();
        assert_eq!(next.indices, [0, 0, 0]);
        assert_eq!(next.fills, [Fill { expert: 7, slot: 0 }]);
    }

    #[test]
    fn a_batch_that_does_not_fit_leaves_the_cache_unchanged() {
        let mut cache = cache(2);
        cache.assign(&[1, 2]).unwrap();
        assert!(cache.assign(&[3, 4, 5]).is_none());
        assert!(cache.assign(&[1, 2]).unwrap().fills.is_empty());
    }

    #[test]
    fn hits_refresh_the_eviction_order() {
        let mut cache = cache(2);
        cache.assign(&[1]).unwrap();
        cache.assign(&[2]).unwrap();
        cache.assign(&[1]).unwrap();
        let next = cache.assign(&[3]).unwrap();
        assert_eq!(next.fills, [Fill { expert: 3, slot: 1 }]);
        assert!(cache.assign(&[1, 3]).unwrap().fills.is_empty());
    }
}
