#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Progress {
    pub owner: usize,
    pub next_pos: usize,
}

pub(super) struct Eligibility {
    pub mtp: bool,
    pub supported_layers: bool,
}

impl Eligibility {
    pub fn enabled(&self) -> bool {
        !self.mtp && self.supported_layers
    }
}

/// A sequence may start at zero, continue where its last append ended, or re-enter at a whole compressed block (a prefix
/// hit or a recompute), where the unfinished tail is empty and nothing has to be restored.
pub(super) fn append_progress(
    prior: Option<Progress>,
    owner: usize,
    start: usize,
    len: usize,
    ratio: usize,
) -> Result<Progress, &'static str> {
    let continues = prior.is_some_and(|prior| prior.owner == owner && prior.next_pos == start);
    let gap = prior.is_some_and(|prior| prior.owner == owner && prior.next_pos < start);
    if start != 0 && !continues && (gap || !start.is_multiple_of(ratio)) {
        return Err(
            "QSA raw-tail needs an append-only sequence that starts at zero or at a whole compressed block",
        );
    }
    Ok(Progress {
        owner,
        next_pos: start.checked_add(len).ok_or("QSA position overflow")?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATIO: usize = 4;

    #[test]
    fn unsupported_layers_and_mtp_keep_full_history() {
        let mut config = Eligibility {
            mtp: false,
            supported_layers: true,
        };
        assert!(config.enabled());
        config.mtp = true;
        assert!(!config.enabled());
        config.mtp = false;
        config.supported_layers = false;
        assert!(!config.enabled());
    }

    #[test]
    fn partial_groups_append_and_slot_reuse_restart() {
        let mut state = None;
        for (start, len) in [(0, 3), (3, 5), (8, 2), (10, 1)] {
            state = Some(append_progress(state, 41, start, len, RATIO).unwrap());
        }
        assert_eq!(state.unwrap().next_pos, 11);
        assert!(append_progress(state, 42, 11, 1, RATIO).is_err());
        assert_eq!(append_progress(state, 42, 0, 1, RATIO).unwrap().owner, 42);
    }

    #[test]
    fn rollback_and_gaps_fail_before_mutation() {
        let state = Some(Progress {
            owner: 7,
            next_pos: 11,
        });
        assert!(append_progress(state, 7, 5, 2, RATIO).is_err());
        assert!(append_progress(state, 7, 12, 1, RATIO).is_err());
        assert!(append_progress(state, 7, 16, 1, RATIO).is_err());
        assert!(append_progress(None, 7, 5, 1, RATIO).is_err());
        assert_eq!(
            append_progress(state, 7, 11, 1, RATIO).unwrap().next_pos,
            12
        );
        assert_eq!(append_progress(state, 7, 0, 4, RATIO).unwrap().next_pos, 4);
    }

    #[test]
    fn prefix_hits_and_recomputes_enter_at_whole_blocks() {
        let stale = Some(Progress {
            owner: 3,
            next_pos: 70,
        });
        assert_eq!(
            append_progress(None, 9, 32, 64, RATIO).unwrap(),
            Progress {
                owner: 9,
                next_pos: 96
            }
        );
        assert_eq!(append_progress(stale, 9, 32, 1, RATIO).unwrap().owner, 9);
        assert_eq!(
            append_progress(stale, 3, 64, 1, RATIO).unwrap().next_pos,
            65
        );
        assert!(append_progress(stale, 9, 34, 1, RATIO).is_err());
        assert!(append_progress(None, 9, 30, 1, RATIO).is_err());
    }
}
