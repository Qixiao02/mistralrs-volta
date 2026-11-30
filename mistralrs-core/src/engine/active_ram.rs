use crate::distributed::{ActiveRamCommand, ActiveRamTransition, ActiveRamTransition::*};

pub(super) const LOGICAL_SLOTS: usize = 2;
pub(super) const RESTORE_RETRY: std::time::Duration = std::time::Duration::from_millis(100);

#[derive(Default)]
pub(super) struct ActiveRamSchedule {
    operation: u64,
    parked: Option<ActiveRamCommand>,
    last_park_attempt: Option<usize>,
}

impl ActiveRamSchedule {
    pub(super) fn next(
        &mut self,
        parked_id: Option<usize>,
        resume_candidate: Option<usize>,
        park_candidate: Option<(usize, usize)>,
    ) -> Option<ActiveRamTransition> {
        if let Some(parked_id) = parked_id {
            let parked = self
                .parked
                .expect("active RAM scheduler has no command for its lease");
            assert_eq!(parked.seq_id, parked_id);
            return (resume_candidate == Some(parked_id)).then(|| {
                Resume(ActiveRamCommand {
                    operation: self.next_operation(),
                    ..parked
                })
            });
        }
        self.parked = None;
        let (seq_id, position) = park_candidate?;
        if self.last_park_attempt == Some(seq_id) {
            return None;
        }
        let operation = self.next_operation();
        Some(Park(ActiveRamCommand {
            operation,
            seq_id,
            generation: operation,
            position,
        }))
    }

    pub(super) fn finish(&mut self, transition: ActiveRamTransition, accepted: bool) {
        match transition {
            Park(command) => {
                self.last_park_attempt = Some(command.seq_id);
                if accepted {
                    self.parked = Some(command);
                }
            }
            Resume(_) if accepted => self.parked = None,
            Resume(_) => (),
        }
    }

    fn next_operation(&mut self) -> u64 {
        self.operation = self
            .operation
            .checked_add(1)
            .expect("active RAM operation overflow");
        self.operation
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejected_restore_retries_with_a_new_operation_and_the_same_generation() {
        let mut schedule = ActiveRamSchedule::default();
        let Some(Park(park)) = schedule.next(None, None, Some((2, 4096))) else {
            panic!("expected an initial park");
        };
        assert_eq!(park.operation, park.generation);
        schedule.finish(Park(park), true);
        assert_eq!(schedule.next(Some(2), None, Some((3, 5))), None);
        let expected = |operation| Resume(ActiveRamCommand { operation, ..park });
        assert_eq!(
            schedule.next(Some(2), Some(2), Some((3, 5))),
            Some(expected(2))
        );
        schedule.finish(expected(2), false);
        assert_eq!(schedule.next(Some(2), Some(2), None), Some(expected(3)));
        schedule.finish(expected(3), true);
        assert_eq!(schedule.next(None, None, Some((2, 4097))), None);
    }

    #[test]
    fn a_new_request_can_park_after_rejection_or_cancellation() {
        let mut schedule = ActiveRamSchedule::default();
        let rejected = schedule.next(None, None, Some((2, 4096))).unwrap();
        schedule.finish(rejected, false);
        assert_eq!(schedule.next(None, None, Some((2, 4097))), None);
        let accepted = schedule.next(None, None, Some((3, 5))).unwrap();
        schedule.finish(accepted, true);
        let Some(Park(next)) = schedule.next(None, None, Some((4, 7))) else {
            panic!("expected a new park after cancellation");
        };
        assert_eq!((next.operation, next.generation, next.seq_id), (3, 3, 4));
    }
}
