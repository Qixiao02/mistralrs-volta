use anyhow::{ensure, Result};

const TP_RANKS: usize = 4;
const COMMAND_FIELDS: usize = 5;
const READY_INDEX: usize = COMMAND_FIELDS * 2;
const PACKET_WORDS: usize = READY_INDEX + 1;
type VotePacket = [u64; PACKET_WORDS];

pub(in crate::pipeline::deepseek41) use crate::distributed::ActiveRamCommand as ActiveCommand;

#[derive(Clone, Copy)]
enum Action {
    Warm = 0,
    Park = 1,
    Resume = 2,
}

impl ActiveCommand {
    fn packet(self, action: Action, ready: bool) -> VotePacket {
        let fields = [
            action as u64,
            self.operation,
            self.seq_id as u64,
            self.generation,
            self.position as u64,
        ];
        let mut packet = [0; PACKET_WORDS];
        packet[..COMMAND_FIELDS].copy_from_slice(&fields);
        for (inverted, field) in packet[COMMAND_FIELDS..READY_INDEX].iter_mut().zip(fields) {
            *inverted = !field;
        }
        packet[READY_INDEX] = u64::from(ready);
        packet
    }

    fn matches(self, other: Self) -> bool {
        self.seq_id == other.seq_id
            && self.generation == other.generation
            && self.position == other.position
    }
}

struct Parked<L> {
    stamp: ActiveCommand,
    capacity: usize,
    lease: L,
}

struct ParkBook<L> {
    last_operation: u64,
    parked: Option<Parked<L>>,
}

impl<L> Default for ParkBook<L> {
    fn default() -> Self {
        Self {
            last_operation: 0,
            parked: None,
        }
    }
}

impl<L> ParkBook<L> {
    fn can_park(&self, command: ActiveCommand) -> bool {
        self.parked.is_none()
            && command.operation > self.last_operation
            && command.generation == command.operation
            && command.position != 0
    }

    fn resume_candidate(
        parked: &Option<Parked<L>>,
        last_operation: u64,
        command: ActiveCommand,
    ) -> Option<&Parked<L>> {
        parked
            .as_ref()
            .filter(|parked| command.operation > last_operation && command.matches(parked.stamp))
    }

    fn publish_park(
        &mut self,
        ready: bool,
        candidate: Option<Parked<L>>,
        discard_resident: impl FnOnce(),
    ) -> bool {
        if !ready {
            return false;
        }
        self.parked = Some(candidate.expect("unanimous active KV park"));
        discard_resident();
        true
    }

    fn is_parked(&self, id: usize) -> bool {
        self.parked
            .as_ref()
            .is_some_and(|parked| parked.stamp.seq_id == id)
    }

    fn release(&mut self, ids: &[usize]) {
        if ids.iter().any(|&id| self.is_parked(id)) {
            self.parked = None;
        }
    }
}

fn complete_vote(
    last_operation: &mut u64,
    command: ActiveCommand,
    reduced: VotePacket,
) -> Result<bool> {
    let fields = &reduced[..COMMAND_FIELDS];
    let inverse = &reduced[COMMAND_FIELDS..READY_INDEX];
    // The minimum of complements encodes the maximum without a second collective.
    ensure!(
        fields.iter().zip(inverse).all(|(a, b)| *a == !*b),
        "active KV command differs across tensor parallel ranks"
    );
    *last_operation = (*last_operation).max(command.operation);
    Ok(reduced[READY_INDEX] == 1)
}

pub(super) struct StagePinnedPark {
    store: crate::models::deepseek41::prefix_cache::PinnedStatePark,
}

impl StagePinnedPark {
    pub(super) fn new(budget_bytes: usize) -> Self {
        Self {
            store: crate::models::deepseek41::prefix_cache::PinnedStatePark::new(budget_bytes),
        }
    }

    pub(super) fn is_parked(&self, id: usize) -> bool {
        self.store.is_parked(id)
    }

    pub(super) fn parked_capacity(&self, id: usize) -> Option<usize> {
        self.store.parked_capacity(id)
    }

    pub(super) fn used_bytes(&self) -> usize {
        self.store.used_bytes()
    }

    pub(super) fn release(&mut self, ids: &[usize]) {
        self.store.release(ids);
    }

    pub(super) fn park(
        &mut self,
        seq_id: usize,
        capacity: usize,
        state: &crate::models::deepseek41::state::SeqState,
        device: &candle_core::Device,
    ) -> Result<bool> {
        self.store.park(seq_id, capacity, state, device)
    }

    pub(super) fn resume(
        &mut self,
        seq_id: usize,
        state: &mut crate::models::deepseek41::state::SeqState,
        device: &candle_core::Device,
    ) -> Result<bool> {
        self.store.resume(seq_id, state, device)
    }
}

#[cfg(all(feature = "v100", feature = "nccl"))]
pub(super) use native::ActiveRam;

#[cfg(all(test, feature = "v100", feature = "nccl"))]
#[path = "active_kv_native_test.rs"]
mod native_test;
#[cfg(all(test, feature = "v100", feature = "nccl"))]
pub(crate) use native_test::run_active_ram_diagnostic;

#[cfg(all(feature = "v100", feature = "nccl"))]
mod native {
    use std::sync::Arc;

    use anyhow::Context;
    use candle_core::{
        cuda_backend::cudarc::{
            driver::{CudaSlice, CudaStream, PinnedHostSlice},
            nccl::{result::NcclStatus, ReduceOp},
        },
        Device, Error,
    };
    use mistralrs_quant::distributed::Comm;

    use super::{
        complete_vote, Action, ActiveCommand, ParkBook, Parked, VotePacket, PACKET_WORDS, TP_RANKS,
    };
    use crate::{
        distributed::{group_fail_stop, group_stopping_device_error},
        pipeline::deepseek41::{
            runner::{
                kv_snapshot_store::active_rank::{ActiveRankLease, ActiveRankSource},
                Deepseek41Runner,
            },
            states::Slot,
        },
        sequence::Sequence,
    };
    use anyhow::{ensure, Result};

    pub(in super::super) struct ActiveRam {
        book: ParkBook<ActiveRankLease>,
        vote: ReadyVote,
        warmed: bool,
    }

    impl ActiveRam {
        pub(in super::super) fn is_parked(&self, id: usize) -> bool {
            self.book.is_parked(id)
        }

        pub(in super::super) fn release(&mut self, ids: &[usize]) {
            self.book.release(ids);
        }
    }

    struct ReadyVote {
        comm: Arc<Comm>,
        stream: Arc<CudaStream>,
        buffer: CudaSlice<u64>,
        host: PinnedHostSlice<u64>,
    }

    impl ReadyVote {
        fn new(comm: Arc<Comm>, device: &Device) -> Result<Self> {
            let Comm::Nccl(nccl) = comm.as_ref() else {
                anyhow::bail!("active KV requires the NCCL communicator");
            };
            let stream = nccl.inner().stream();
            ensure!(
                Arc::ptr_eq(&stream, &device.as_cuda_device()?.cuda_stream()),
                "active KV NCCL stream must match the model stream"
            );
            let buffer = stream
                .alloc_zeros::<u64>(PACKET_WORDS)
                .map_err(Error::debug)?;
            let mut host = unsafe {
                stream
                    .context()
                    .alloc_pinned_with_flags::<u64>(PACKET_WORDS, 0)
            }
            .map_err(Error::debug)?;
            unsafe {
                host.as_mut_ptr()
                    .map_err(Error::debug)?
                    .write_bytes(0, PACKET_WORDS)
            };
            Ok(Self {
                comm,
                stream,
                buffer,
                host,
            })
        }

        fn reduce(&mut self, send: VotePacket) -> Result<VotePacket> {
            let Comm::Nccl(nccl) = self.comm.as_ref() else {
                unreachable!()
            };
            let transfer = (|| -> Result<()> {
                self.host
                    .as_mut_slice()
                    .map_err(Error::debug)?
                    .copy_from_slice(&send);
                self.stream
                    .memcpy_htod(&self.host, &mut self.buffer)
                    .map_err(Error::debug)?;
                let status = nccl
                    .inner()
                    .all_reduce_in_place(&mut self.buffer, &ReduceOp::Min)
                    .map_err(Error::debug)?;
                ensure!(
                    status == NcclStatus::Success,
                    "active KV NCCL vote is incomplete"
                );
                self.stream
                    .memcpy_dtoh(&self.buffer, &mut self.host)
                    .map_err(Error::debug)?;
                Ok(())
            })();
            let sync = self.stream.synchronize().map_err(Error::debug);
            transfer?;
            sync?;
            let mut received = [0; PACKET_WORDS];
            received.copy_from_slice(self.host.as_slice().map_err(Error::debug)?);
            Ok(received)
        }
    }

    impl Deepseek41Runner {
        pub(in crate::pipeline::deepseek41) fn active_ram_ready(&self) -> bool {
            self.active_ram.as_ref().is_some_and(|active| active.warmed)
        }

        pub(in crate::pipeline::deepseek41) fn setup_active_ram_experiment(
            &mut self,
            comm: Arc<Comm>,
        ) -> Result<()> {
            ensure!(
                self.active_ram.is_none()
                    && self.stage.is_none()
                    && self.model.tp.world == TP_RANKS
                    && self.model.tp.rank == comm.rank()
                    && comm.world_size() == TP_RANKS
                    && self
                        .snapshots
                        .as_ref()
                        .is_some_and(|snapshots| { snapshots.active_ram_store().has_ram_budget() })
                    && self.dspark.is_some(),
                "active KV experiment requires full DSpark TP4 and a configured snapshot store"
            );
            self.active_ram = Some(ActiveRam {
                book: ParkBook::default(),
                vote: ReadyVote::new(comm, &self.model.device)?,
                warmed: false,
            });
            Ok(())
        }

        /// Call on every rank after setup succeeds everywhere, before applying memory pressure.
        pub(in crate::pipeline::deepseek41) fn warm_active_ram_experiment(&mut self) -> Result<()> {
            let active = self
                .active_ram
                .as_mut()
                .context("active KV experiment is not configured")?;
            let command = ActiveCommand {
                operation: 0,
                seq_id: 0,
                generation: 0,
                position: 0,
            };
            ensure!(
                vote(active, command, Action::Warm, true),
                "active KV warm vote was rejected"
            );
            active.warmed = true;
            Ok(())
        }

        /// Run in replica command order, after a successful sampled step and before another forward.
        pub(in crate::pipeline::deepseek41) fn park_active_ram_after_step(
            &mut self,
            sequence: Option<&Sequence>,
            command: ActiveCommand,
        ) -> Result<bool> {
            let active = self
                .active_ram
                .as_mut()
                .filter(|active| active.warmed)
                .context("active KV experiment is not warmed")?;
            let local = (|| -> Result<_> {
                if !active.book.can_park(command)
                    || !sequence.is_some_and(|sequence| matches_sequence(sequence, command))
                {
                    return Ok(None);
                }
                let Some(slot) = self
                    .states
                    .resident(command.seq_id)
                    .filter(|slot| slot.state.position == command.position)
                else {
                    return Ok(None);
                };
                let Some(runtime) = &self.dspark else {
                    return Ok(None);
                };
                let Some((draft, draft_layout)) =
                    runtime.active_committed(command.seq_id, command.position)?
                else {
                    return Ok(None);
                };
                let store = self.snapshots.as_mut().unwrap().active_ram_store_mut();
                Ok(store
                    .capture_active_rank(ActiveRankSource {
                        target: &slot.state,
                        draft,
                        draft_layout,
                        device: &self.model.device,
                        hidden_size: self.model.config.hidden_size,
                        capacity_positions: slot.capacity,
                    })?
                    .map(|lease| Parked {
                        stamp: command,
                        capacity: slot.capacity,
                        lease,
                    }))
            })();
            let local = recoverable(local, "park");
            let ready = vote(active, command, Action::Park, local.is_some());
            let published = active
                .book
                .publish_park(ready, local, || self.states.discard(command.seq_id));
            if published {
                self.reset_dspark(command.seq_id);
            }
            Ok(published)
        }

        /// Run on the same committed Sequence before the scheduler may dispatch it again.
        pub(in crate::pipeline::deepseek41) fn resume_active_ram(
            &mut self,
            sequence: Option<&Sequence>,
            command: ActiveCommand,
        ) -> Result<bool> {
            let active = self
                .active_ram
                .as_mut()
                .filter(|active| active.warmed)
                .context("active KV experiment is not warmed")?;
            let candidate = ParkBook::resume_candidate(
                &active.book.parked,
                active.book.last_operation,
                command,
            )
            .filter(|_| {
                sequence.is_some_and(|sequence| matches_sequence(sequence, command))
                    && self.states.has_vacancy(command.seq_id)
                    && self
                        .dspark
                        .as_ref()
                        .is_some_and(|dspark| dspark.active_has_vacancy(command.seq_id))
            });
            let local = candidate
                .map(|parked| {
                    parked
                        .lease
                        .prepare_restore(&self.model)
                        .map(|prepared| prepared.map(|prepared| (parked.capacity, prepared)))
                })
                .transpose()
                .map(Option::flatten);
            let local = recoverable(local, "resume");
            let reduced = reduce(&mut active.vote, command, Action::Resume, local.is_some());
            if !finish_vote(&mut active.book.last_operation, command, reduced) {
                return Ok(false);
            }
            let (capacity, prepared) = local.expect("unanimous active KV restore");
            prepared.publish(|state, draft| {
                self.states
                    .put_back(command.seq_id, Slot { capacity, state });
                self.dspark
                    .as_mut()
                    .unwrap()
                    .publish_active_draft(command.seq_id, draft);
            });
            active.book.parked = None;
            Ok(true)
        }
    }

    fn matches_sequence(sequence: &Sequence, command: ActiveCommand) -> bool {
        *sequence.id() == command.seq_id
            && sequence.is_completion()
            && sequence.mm_features().is_empty()
            && sequence.generated_len() != 0
            && sequence.get_toks().len().checked_sub(1) == Some(command.position)
    }

    fn recoverable<T>(local: Result<Option<T>>, operation: &'static str) -> Option<T> {
        match local {
            Ok(value) => value,
            Err(error) => {
                if let Some(error) = group_stopping_device_error(&error) {
                    group_fail_stop(&format!(
                        "active RAM KV {operation} hit a device fault: {error}"
                    ));
                }
                tracing::warn!(target: "dsv41_kv", operation, %error, "active KV local preparation rejected");
                None
            }
        }
    }

    fn reduce(
        voter: &mut ReadyVote,
        command: ActiveCommand,
        action: Action,
        ready: bool,
    ) -> VotePacket {
        voter
            .reduce(command.packet(action, ready))
            .unwrap_or_else(|error| group_fail_stop(&format!("active KV vote failed: {error:#}")))
    }

    fn vote(active: &mut ActiveRam, command: ActiveCommand, action: Action, ready: bool) -> bool {
        let reduced = reduce(&mut active.vote, command, action, ready);
        finish_vote(&mut active.book.last_operation, command, reduced)
    }

    fn finish_vote(last_operation: &mut u64, command: ActiveCommand, reduced: VotePacket) -> bool {
        complete_vote(last_operation, command, reduced)
            .unwrap_or_else(|error| group_fail_stop(&format!("{error:#}")))
    }
}

#[cfg(test)]
mod tests {
    use std::{cell::Cell, rc::Rc};

    use super::*;
    use crate::pipeline::deepseek41::states::{Slot, StateBook};

    const ID: usize = 17;
    const POSITION: usize = 8_193;
    const FIRST_OP: u64 = (1 << 55) + 31;

    fn park() -> ActiveCommand {
        ActiveCommand {
            operation: FIRST_OP,
            seq_id: ID,
            generation: FIRST_OP,
            position: POSITION,
        }
    }

    fn unanimous(command: ActiveCommand, action: Action, ready: bool) -> VotePacket {
        minimum([command.packet(action, ready); TP_RANKS])
    }

    fn minimum(packets: [VotePacket; TP_RANKS]) -> VotePacket {
        packets.into_iter().fold([u64::MAX; PACKET_WORDS], |a, b| {
            std::array::from_fn(|i| a[i].min(b[i]))
        })
    }

    #[test]
    fn exact_command_and_readiness_are_independent() {
        let command = ActiveCommand {
            seq_id: usize::MAX - ID,
            ..park()
        };
        let mut clock = 0;
        let warm = ActiveCommand {
            operation: 0,
            seq_id: 0,
            generation: 0,
            position: 0,
        };
        assert!(complete_vote(&mut clock, warm, unanimous(warm, Action::Warm, true)).unwrap());
        assert_eq!(clock, 0);
        let same = command.packet(Action::Park, true);
        let mut ranks = [same; TP_RANKS];
        for different in [
            command.packet(Action::Resume, true),
            ActiveCommand {
                operation: command.operation + 1,
                ..command
            }
            .packet(Action::Park, true),
            ActiveCommand {
                seq_id: command.seq_id + 1,
                ..command
            }
            .packet(Action::Park, true),
            ActiveCommand {
                generation: command.generation + 1,
                ..command
            }
            .packet(Action::Park, true),
            ActiveCommand {
                position: command.position + 1,
                ..command
            }
            .packet(Action::Park, true),
        ] {
            ranks[2] = different;
            assert!(complete_vote(&mut clock, command, minimum(ranks)).is_err());
            assert_eq!(clock, 0);
        }
        ranks[2] = command.packet(Action::Park, false);
        assert!(!complete_vote(&mut clock, command, minimum(ranks)).unwrap());
        assert_eq!(clock, FIRST_OP);
        let retry = ActiveCommand {
            operation: FIRST_OP + 1,
            generation: FIRST_OP + 1,
            ..command
        };
        assert!(complete_vote(&mut clock, retry, unanimous(retry, Action::Park, true)).unwrap());
    }

    struct DropCounter(Rc<Cell<usize>>);

    impl Drop for DropCounter {
        fn drop(&mut self) {
            self.0.set(self.0.get() + 1);
        }
    }

    #[test]
    fn park_preserves_resident_on_peer_rejection_and_never_recycles_it() {
        let resident_drops = Rc::new(Cell::new(0));
        let lease_drops = Rc::new(Cell::new(0));
        let mut states = StateBook::default();
        states.put_back(
            ID,
            Slot {
                capacity: POSITION + 1,
                state: DropCounter(resident_drops.clone()),
            },
        );
        let mut book = ParkBook::default();
        let first = park();
        assert!(book.can_park(first));
        let candidate = |stamp| {
            Some(Parked {
                stamp,
                capacity: POSITION + 1,
                lease: DropCounter(lease_drops.clone()),
            })
        };
        let mut ranks = [first.packet(Action::Park, true); TP_RANKS];
        ranks[1] = first.packet(Action::Park, false);
        let ready = complete_vote(&mut book.last_operation, first, minimum(ranks)).unwrap();
        assert!(!book.publish_park(ready, candidate(first), || states.discard(ID)));
        assert_eq!(states.resident(ID).unwrap().capacity, POSITION + 1);
        assert_eq!(resident_drops.get(), 0);
        assert_eq!(lease_drops.get(), 1);
        assert!(!book.can_park(first));

        let retry = ActiveCommand {
            operation: FIRST_OP + 1,
            generation: FIRST_OP + 1,
            ..first
        };
        assert!(book.can_park(retry));
        let ready = complete_vote(
            &mut book.last_operation,
            retry,
            unanimous(retry, Action::Park, true),
        )
        .unwrap();
        assert!(book.publish_park(ready, candidate(retry), || states.discard(ID)));
        assert!(book.is_parked(ID));
        assert!(!states.contains(ID));
        assert!(states.has_vacancy(ID));
        assert_eq!(
            (states.free(), resident_drops.get(), lease_drops.get()),
            (0, 1, 1)
        );
        book.release(&[ID + 1]);
        assert!(book.is_parked(ID));
        book.release(&[ID]);
        assert!(!book.is_parked(ID));
        assert_eq!(lease_drops.get(), 2);
    }

    #[test]
    fn resume_rejection_keeps_lease_and_requires_new_exact_operation() {
        let lease_drops = Rc::new(Cell::new(0));
        let mut book = ParkBook::default();
        let command = park();
        let ready = complete_vote(
            &mut book.last_operation,
            command,
            unanimous(command, Action::Park, true),
        )
        .unwrap();
        assert!(book.publish_park(
            ready,
            Some(Parked {
                stamp: command,
                capacity: POSITION + 1,
                lease: DropCounter(lease_drops.clone()),
            }),
            || {}
        ));
        let resume = ActiveCommand {
            operation: FIRST_OP + 1,
            ..command
        };
        for stale in [
            command,
            ActiveCommand {
                seq_id: ID + 1,
                ..resume
            },
            ActiveCommand {
                generation: command.generation + 1,
                ..resume
            },
            ActiveCommand {
                position: POSITION + 1,
                ..resume
            },
        ] {
            assert!(ParkBook::resume_candidate(&book.parked, book.last_operation, stale).is_none());
        }
        let lease = &ParkBook::resume_candidate(&book.parked, book.last_operation, resume)
            .unwrap()
            .lease;
        let mut ranks = [resume.packet(Action::Resume, true); TP_RANKS];
        ranks[3] = resume.packet(Action::Resume, false);
        assert!(!complete_vote(&mut book.last_operation, resume, minimum(ranks)).unwrap());
        assert_eq!(lease.0.get(), 0);
        assert!(book.is_parked(ID));
        assert!(ParkBook::resume_candidate(&book.parked, book.last_operation, resume).is_none());

        let retry = ActiveCommand {
            operation: FIRST_OP + 2,
            ..resume
        };
        let parked = ParkBook::resume_candidate(&book.parked, book.last_operation, retry).unwrap();
        assert_eq!(parked.capacity, POSITION + 1);
        assert!(Rc::ptr_eq(&parked.lease.0, &lease_drops));
        assert!(complete_vote(
            &mut book.last_operation,
            retry,
            unanimous(retry, Action::Resume, true)
        )
        .unwrap());
        book.release(&[ID]);
        assert_eq!(lease_drops.get(), 1);
        assert!(ParkBook::resume_candidate(&book.parked, book.last_operation, retry).is_none());
    }
}
