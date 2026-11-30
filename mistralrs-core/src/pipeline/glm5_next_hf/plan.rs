//! Pure planning of a GLM-5.3 serving step: state capacity, prefill passes, handoff slicing, the acknowledgement window.

#[cfg(test)]
use std::ops::Range;
use std::{
    collections::{HashMap, VecDeque},
    num::NonZeroUsize,
};

use anyhow::{ensure, Context, Result};
use candle_core::DType;

use super::{
    options::Glm5NextHandoff,
    state_pool::{IdleBook, IdleId, IdlePolicy},
};
use crate::{
    models::glm5_next::stage::{stage_layers, Glm5NextStageSpec},
    pipeline_parallel::{HandoffField, HandoffSpec, LayerSplit, PipelineStage, StageTicket},
};

/// Direct variable-width stage handoff for links whose slots can carry fewer elements per row than the full tapped maximum.
pub trait DynamicStageLink: Send + Sync {
    fn send_hidden_elems(
        &self,
        ticket: StageTicket,
        rows: usize,
        field: &candle_core::Tensor,
    ) -> candle_core::Result<()>;

    fn recv_hidden_elems(
        &self,
        ticket: StageTicket,
        rows: usize,
        row_elems: usize,
        device: &candle_core::Device,
    ) -> candle_core::Result<candle_core::Tensor>;

    #[cfg_attr(not(all(feature = "v100", unix)), allow(dead_code))]
    fn recv_hidden_elems_opt(
        &self,
        ticket: StageTicket,
        rows: usize,
        row_elems: usize,
        device: &candle_core::Device,
    ) -> candle_core::Result<Option<candle_core::Tensor>> {
        self.recv_hidden_elems(ticket, rows, row_elems, device)
            .map(Some)
    }
}

pub const DEFAULT_MAX_SEQ_LEN: usize = 32_768;
pub const CAPACITY_QUANTUM: usize = 1024;
pub const TAIL_MIN_ROWS: usize = 1024;
pub const RAMP_SMALL_ROWS: usize = 512;
pub const RAMP_LARGE_ROWS: usize = 1024;
const SMALL_SPLIT_MAX_ROWS: usize = 2048;
const SMALL_TAIL_FLOOR_ROWS: usize = 256;
pub const STREAMS_FIELD: &str = "streams";
/// Both stages of the pipeline, and the ranks of each, are fixed by the model's layout on the box.
pub const STAGES: usize = 2;
/// Passes with fewer rows than this are always handed over whole.
pub const SLICE_MIN_ROWS: usize = 4;

/// Positions a sequence's state must hold: its prompt plus what it may still generate, up to the model length.
pub fn state_capacity(prompt_len: usize, max_generation: usize, max_seq_len: usize) -> usize {
    prompt_len
        .saturating_add(max_generation)
        .min(max_seq_len)
        .max(prompt_len)
        .max(1)
        .div_ceil(CAPACITY_QUANTUM)
        * CAPACITY_QUANTUM
}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// FNV-1a over the little-endian bytes of the tokens; names a prompt in the logs without printing it.
pub fn token_hash(tokens: &[u32]) -> u64 {
    tokens
        .iter()
        .flat_map(|token| token.to_le_bytes())
        .fold(FNV_OFFSET, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(FNV_PRIME)
        })
}

/// Next prefill chunk size for a 2-stage pipeline: emits a fast ramp-up head chunk at `pos == 0` so Stage 1 starts
/// early, keeps full `rows` body chunks in steady state, and drains the tail cleanly without tiny slivers.
pub fn next_pipelined_chunk(pos: usize, rem: usize, rows: usize) -> usize {
    let limit = rows.max(1);
    if rem == 0 {
        return 0;
    }
    let total = pos + rem;
    if limit <= RAMP_SMALL_ROWS || total <= RAMP_SMALL_ROWS {
        return rem.min(limit);
    }
    if total <= SMALL_SPLIT_MAX_ROWS {
        if pos == 0 {
            if rem < RAMP_SMALL_ROWS + SMALL_TAIL_FLOOR_ROWS {
                return rem.min(limit);
            }
            return RAMP_SMALL_ROWS.min(limit);
        }
        if rem <= TAIL_MIN_ROWS {
            return rem.min(limit);
        }
        return (rem - RAMP_SMALL_ROWS).min(TAIL_MIN_ROWS).min(limit);
    }
    if limit <= TAIL_MIN_ROWS {
        return rem.min(limit);
    }
    if pos == 0 {
        return RAMP_LARGE_ROWS;
    }
    if rem <= SMALL_SPLIT_MAX_ROWS {
        return rem.min(limit);
    }
    if rem <= limit {
        return (rem - TAIL_MIN_ROWS).min(limit);
    }
    if rem < limit + TAIL_MIN_ROWS {
        return rem - TAIL_MIN_ROWS;
    }
    limit
}

#[cfg(test)]
pub fn prefill_ranges(len: usize, rows: usize) -> Vec<Range<usize>> {
    let step = rows.max(1);
    (0..len)
        .step_by(step)
        .map(|start| start..(start + step).min(len))
        .collect()
}

#[cfg(test)]
pub fn prefill_ranges_pipelined(len: usize, rows: usize) -> Vec<Range<usize>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < len {
        let step = next_pipelined_chunk(pos, len - pos, rows);
        out.push(pos..pos + step);
        pos += step;
    }
    out
}

/// Rows each rank hands over for a pass of `rows` rows, when it hands over a share.
pub fn slice_rows(handoff: Glm5NextHandoff, rows: usize, tp_size: usize) -> Option<usize> {
    (handoff == Glm5NextHandoff::Sliced && tp_size > 1 && rows >= SLICE_MIN_ROWS)
        .then(|| rows.div_ceil(tp_size))
}

/// Rows a mailbox slot must hold for passes of up to `pass_rows` rows.
pub fn mailbox_rows(handoff: Glm5NextHandoff, pass_rows: usize, tp_size: usize) -> usize {
    match handoff {
        Glm5NextHandoff::Whole => pass_rows,
        Glm5NextHandoff::Sliced => pass_rows.div_ceil(tp_size.max(1)).max(SLICE_MIN_ROWS),
    }
}

/// The residual streams of every row: `row_elems` values, replicated on all ranks of the stage.
pub fn handoff_spec(row_elems: usize, dtype: DType) -> Result<HandoffSpec> {
    HandoffSpec::new(vec![HandoffField {
        name: STREAMS_FIELD,
        dtype,
        row_elems,
    }])
    .context("the stage handoff of GLM-5.3 is not aligned")
}

/// The layers this process runs and what else it owns: the embedding on the first stage, the head on the last.
pub fn segment_for(stage: &PipelineStage, num_layers: usize) -> Result<Glm5NextStageSpec> {
    ensure!(
        stage.count() == STAGES,
        "GLM-5.3 runs in {STAGES} pipeline stages, not {}",
        stage.count()
    );
    let layers = match stage.split() {
        LayerSplit::Boundaries(_) => stage.layers(num_layers)?,
        LayerSplit::Even => stage_layers(num_layers, STAGES, stage.index()),
    };
    Ok(Glm5NextStageSpec {
        layers,
        embed: stage.is_first(),
        head: stage.is_last(),
    })
}

/// KV positions a stage's free device memory holds, after the headroom.
pub fn kv_positions(free_bytes: u64, headroom_bytes: u64, bytes_per_position: usize) -> usize {
    let room = free_bytes.saturating_sub(headroom_bytes);
    usize::try_from(room / (bytes_per_position.max(1) as u64)).unwrap_or(usize::MAX)
}

/// Whether a sequence may start now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Admission {
    Granted,
    /// The pool is held by other sequences; ask again after one finishes.
    Wait,
}

/// What a state that ran out of positions gets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Growth {
    /// The state moves to `capacity` positions; [`KvLedger::settle`] follows the move.
    Grown { capacity: usize },
    /// The pool has no room: the sequence ends where its state does.
    Full,
}

/// A request for more positions: up to `target`, or as many whole `quantum`s as the pool has left.
#[derive(Clone, Copy, Debug)]
pub struct GrowRequest {
    pub target: usize,
    pub quantum: usize,
    /// One part in this many of the old positions exists twice while the state moves.
    pub share: NonZeroUsize,
}

#[derive(Clone, Copy, Debug)]
struct Held {
    capacity: usize,
    // Capacity at admission.
    base: usize,
    // Old positions still allocated while the state moves to more.
    moving: usize,
    // The idle state this reservation took over, until the runner fetches it.
    claimed: Option<IdleId>,
    // The state came from the idle states, with the decode graphs it had there.
    reused: bool,
}

impl Held {
    fn positions(&self) -> usize {
        self.capacity + self.moving
    }
}

/// The KV positions of a fixed pool: what the live sequences reserved and what the idle states of finished ones still
/// hold. Every process of the deployment keeps the same ledger, so every process admits, delays, grows and reuses the
/// same sequences and states. Idle states never delay an admission or a growth: the oldest make way.
#[derive(Debug)]
pub struct KvLedger {
    budget: usize,
    held: HashMap<usize, Held>,
    total: usize,
    idle: IdleBook,
    evicted: Vec<IdleId>,
    // Most sequences that ever held positions at once; live and idle states together never outnumber it.
    peak: usize,
}

impl KvLedger {
    pub fn new(budget: usize) -> Self {
        Self {
            budget,
            held: HashMap::new(),
            total: 0,
            idle: IdleBook::new(IdlePolicy::OFF),
            evicted: Vec::new(),
            peak: 0,
        }
    }

    /// Keeps the states of finished sequences as `policy` allows instead of dropping every one.
    pub fn with_idle(mut self, policy: IdlePolicy) -> Self {
        self.idle = IdleBook::new(policy);
        self
    }

    pub fn budget(&self) -> usize {
        self.budget
    }

    pub fn can_admit(&self, capacity: usize) -> bool {
        self.total + capacity <= self.budget
    }

    /// Positions that hold device memory: live reservations, states in the middle of a move and idle states.
    pub fn used(&self) -> usize {
        self.total + self.idle.positions()
    }

    #[cfg(test)]
    pub fn idle_positions(&self) -> usize {
        self.idle.positions()
    }

    #[cfg(test)]
    pub fn idle_states(&self) -> usize {
        self.idle.len()
    }

    /// The capacity `id` holds and the one it was admitted with.
    pub fn reservation(&self, id: usize) -> Option<(usize, usize)> {
        self.held.get(&id).map(|held| (held.capacity, held.base))
    }

    // Idle states the live sequences leave room for. None next to a state too large to be kept itself, whose full
    // prefill passes need the memory their graphs hold. A reused state brought its graphs along and may be in its
    // prefill, so it counts against the policy's states like an idle one.
    fn idle_slots(&self) -> usize {
        let policy = self.idle.policy();
        if self
            .held
            .values()
            .any(|held| held.capacity > policy.max_capacity)
        {
            return 0;
        }
        let reused = self.held.values().filter(|held| held.reused).count();
        let under_peak = self.peak.saturating_sub(self.held.len());
        under_peak.min(policy.max_states.saturating_sub(reused))
    }

    // Idle states leave the positions the live sequences took and the slots they do not leave.
    fn trim_idle(&mut self) {
        self.idle.shrink_to(
            self.budget - self.total,
            self.idle_slots(),
            &mut self.evicted,
        );
    }

    fn forget(&mut self, id: usize) {
        if let Some(held) = self.held.remove(&id) {
            self.total -= held.positions();
            if let Some(idle) = held.claimed {
                self.idle.unclaim(idle, held.capacity);
            }
        }
    }

    /// Reserves `capacity` positions for `id`; a reservation `id` already holds is replaced. An idle state of that
    /// capacity becomes the sequence's, see [`Self::take_claim`].
    pub fn admit(&mut self, id: usize, capacity: usize) -> Admission {
        let current = self.held.get(&id).map_or(0, Held::positions);
        if self.total - current + capacity > self.budget {
            return Admission::Wait;
        }
        self.forget(id);
        let claimed = self.idle.claim(capacity);
        self.total += capacity;
        self.held.insert(
            id,
            Held {
                capacity,
                base: capacity,
                moving: 0,
                claimed,
                reused: claimed.is_some(),
            },
        );
        self.peak = self.peak.max(self.held.len());
        self.trim_idle();
        Admission::Granted
    }

    /// The idle state `id` was admitted into, once: the runner hands it over instead of building a new one.
    pub fn take_claim(&mut self, id: usize) -> Option<IdleId> {
        self.held.get_mut(&id)?.claimed.take()
    }

    /// Turns the reservation of a finished sequence into an idle state, if the idle policy keeps it.
    pub fn park(&mut self, id: usize) -> Option<IdleId> {
        let held = *self.held.get(&id)?;
        if held.claimed.is_some() || held.moving > 0 {
            return None;
        }
        self.held.remove(&id);
        self.total -= held.capacity;
        if self.idle_slots() == 0 {
            return None;
        }
        let parked = self.idle.park(held.capacity, &mut self.evicted);
        self.trim_idle();
        parked
    }

    pub fn release(&mut self, ids: &[usize]) {
        for &id in ids {
            self.forget(id);
        }
        self.trim_idle();
    }

    /// Gives `id` more positions if the pool has them once idle states made way, counting the share of the old state
    /// that is allocated twice until [`Self::settle`].
    pub fn grow(&mut self, id: usize, request: GrowRequest) -> Growth {
        let Some(held) = self.held.get(&id).copied() else {
            return Growth::Full;
        };
        let moving = held.capacity.div_ceil(request.share.get());
        let room = (self.budget - self.total).saturating_sub(moving);
        let wanted = request.target.saturating_sub(held.capacity);
        let gain = if wanted <= room {
            wanted
        } else {
            room / request.quantum * request.quantum
        };
        if gain == 0 {
            return Growth::Full;
        }
        let capacity = held.capacity + gain;
        self.total += gain + moving;
        self.held.insert(
            id,
            Held {
                capacity,
                moving,
                ..held
            },
        );
        self.trim_idle();
        Growth::Grown { capacity }
    }

    /// The state of `id` finished its move: its old buffers are gone.
    pub fn settle(&mut self, id: usize) {
        if let Some(held) = self.held.get_mut(&id) {
            self.total -= std::mem::take(&mut held.moving);
        }
    }

    pub fn revert_grow(&mut self, id: usize, old_capacity: usize) {
        if let Some(held) = self.held.get_mut(&id) {
            let gain = held.capacity.saturating_sub(old_capacity);
            let moving = std::mem::take(&mut held.moving);
            held.capacity = old_capacity;
            self.total = self.total.saturating_sub(gain + moving);
        }
    }

    /// Evicts every parked idle state; the runner drops their device buffers through [`Self::take_evicted`].
    pub fn clear_idle(&mut self) {
        self.idle.shrink_to(0, 0, &mut self.evicted);
    }

    /// The idle states that made way since the last call; the runner drops them before it allocates anything.
    pub fn take_evicted(&mut self) -> Vec<IdleId> {
        std::mem::take(&mut self.evicted)
    }
}

/// Handoffs a stage has sent whose consumption the next stage has not yet reported; bounded by the mailbox depth.
#[derive(Debug)]
pub struct AckWindow {
    depth: usize,
    pending: VecDeque<usize>,
}

impl AckWindow {
    pub fn new(depth: NonZeroUsize) -> Self {
        Self {
            depth: depth.get(),
            pending: VecDeque::new(),
        }
    }

    /// Whether every mailbox slot still holds a handoff nobody confirmed.
    pub fn must_wait(&self) -> bool {
        self.pending.len() >= self.depth
    }

    /// Records a send whose answer carries `record_rows` rows.
    pub fn sent(&mut self, record_rows: usize) {
        self.pending.push_back(record_rows);
    }

    /// The row count of the oldest unconfirmed handoff's answer, now taken as confirmed.
    pub fn acked(&mut self) -> Option<usize> {
        self.pending.pop_front()
    }

    pub fn len(&self) -> usize {
        self.pending.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;
    use crate::pipeline::glm5_next_hf::state_pool::StatePool;

    const GLM53_LAYERS: usize = 45;

    fn stage(spec: &str) -> PipelineStage {
        spec.parse().unwrap()
    }

    #[test]
    fn capacity_rounds_up_and_stays_inside_the_model_length() {
        assert_eq!(state_capacity(10, 20, 32768), 1024);
        assert_eq!(state_capacity(1024, 0, 32768), 1024);
        assert_eq!(state_capacity(1024, 1, 32768), 2048);
        assert_eq!(state_capacity(5000, 100_000, 8192), 8192);
        assert_eq!(state_capacity(9000, 100, 8192), 9216);
        assert_eq!(state_capacity(0, 0, 8192), 1024);
        assert_eq!(state_capacity(100, usize::MAX, 4096), 4096);
    }

    #[test]
    fn pipelined_prefill_ranges_step_down_tail_without_tiny_slivers() {
        assert_eq!(prefill_ranges(9, 4), vec![0..4, 4..8, 8..9]);
        let lens = |n: usize| -> Vec<usize> {
            prefill_ranges_pipelined(n, 4096)
                .into_iter()
                .map(|r| r.len())
                .collect()
        };
        assert_eq!(lens(512), vec![512]);
        assert_eq!(lens(1024), vec![512, 512]);
        assert_eq!(lens(2048), vec![512, 1024, 512]);
        assert_eq!(lens(4096), vec![1024, 2048, 1024]);
        assert_eq!(lens(8192), vec![1024, 4096, 2048, 1024]);
        assert_eq!(lens(16_384), vec![1024, 4096, 4096, 4096, 2048, 1024]);
        let r32k = lens(32_768);
        assert_eq!(
            r32k,
            vec![1024, 4096, 4096, 4096, 4096, 4096, 4096, 4096, 2048, 1024]
        );
        for n in [
            513, 800, 1025, 1280, 1500, 2049, 4097, 5500, 8193, 10_500, 12_300,
        ] {
            let parts = lens(n);
            assert_eq!(parts.iter().sum::<usize>(), n);
            assert!(parts
                .iter()
                .all(|&p| p >= SMALL_TAIL_FLOOR_ROWS && p <= 4096));
        }
    }

    #[test]
    fn the_token_hash_is_fnv_1a_over_little_endian_bytes() {
        assert_eq!(token_hash(&[]), FNV_OFFSET);
        let one = (FNV_OFFSET ^ 0x61).wrapping_mul(FNV_PRIME);
        let expected = [0u8, 0, 0].iter().fold(one, |hash, &byte| {
            (hash ^ u64::from(byte)).wrapping_mul(FNV_PRIME)
        });
        assert_eq!(token_hash(&[0x61]), expected);
        assert_ne!(token_hash(&[1, 2]), token_hash(&[2, 1]));
    }

    #[test]
    fn slicing_follows_the_pass_length_and_the_mode() {
        use Glm5NextHandoff::{Sliced, Whole};
        assert_eq!(slice_rows(Sliced, 4096, 4), Some(1024));
        assert_eq!(slice_rows(Sliced, 3, 4), None);
        assert_eq!(slice_rows(Sliced, 4, 4), Some(1));
        assert_eq!(slice_rows(Sliced, 8, 4), Some(2));
        assert_eq!(slice_rows(Sliced, 257, 4), Some(65));
        assert_eq!(slice_rows(Whole, 4096, 4), None);
        assert_eq!(slice_rows(Sliced, 4096, 1), None);
        assert_eq!(mailbox_rows(Whole, 4096, 4), 4096);
        assert_eq!(mailbox_rows(Sliced, 4096, 4), 1024);
        assert_eq!(mailbox_rows(Sliced, 512, 4), 128);
        assert_eq!(mailbox_rows(Sliced, 4096, 0), 4096);
    }

    #[test]
    fn the_handoff_is_one_aligned_field_of_streams() {
        let spec = handoff_spec(4 * 4096, DType::F32).unwrap();
        assert_eq!(spec.fields().len(), 1);
        assert_eq!(spec.fields()[0].name, STREAMS_FIELD);
        assert!(handoff_spec(3, DType::F32).is_err());
    }

    #[test]
    fn stages_tile_the_model_and_the_even_split_balances_the_routed_layers() {
        let first = segment_for(&stage("0/2:24@t"), GLM53_LAYERS).unwrap();
        let last = segment_for(&stage("1/2:24@t"), GLM53_LAYERS).unwrap();
        assert_eq!(
            (first.layers.clone(), first.embed, first.head),
            (0..24, true, false)
        );
        assert_eq!(
            (last.layers.clone(), last.embed, last.head),
            (24..45, false, true)
        );
        let even_first = segment_for(&stage("0/2@t"), GLM53_LAYERS).unwrap();
        let even_last = segment_for(&stage("1/2@t"), GLM53_LAYERS).unwrap();
        assert_eq!(even_first.layers, 0..23);
        assert_eq!(even_last.layers, 23..45);
        let early = segment_for(&stage("0/2:20@t"), GLM53_LAYERS).unwrap();
        assert_eq!(early.layers, 0..20);
    }

    #[test]
    fn only_two_stages_are_supported() {
        assert!(segment_for(&stage("0/3@t"), GLM53_LAYERS).is_err());
        assert!(segment_for(&stage("0/2:45@t"), GLM53_LAYERS).is_err());
    }

    #[test]
    fn the_pool_is_what_the_devices_have_left_after_the_headroom() {
        let gib = 1u64 << 30;
        assert_eq!(
            kv_positions(6 * gib, 2 * gib, 3552),
            (4 * gib / 3552) as usize
        );
        assert_eq!(kv_positions(gib, 2 * gib, 3552), 0);
        assert_eq!(kv_positions(gib, 0, 0), gib as usize);
    }

    #[test]
    fn the_ledger_admits_until_the_pool_is_full_and_frees_on_release() {
        let mut ledger = KvLedger::new(100);
        assert_eq!(ledger.admit(1, 60), Admission::Granted);
        assert_eq!(ledger.admit(2, 40), Admission::Granted);
        assert_eq!(ledger.admit(3, 1), Admission::Wait);
        assert_eq!(ledger.used(), 100);
        ledger.release(&[1, 9]);
        assert_eq!(ledger.used(), 40);
        assert_eq!(ledger.admit(3, 60), Admission::Granted);
        assert_eq!(ledger.admit(3, 61), Admission::Wait);
        assert_eq!(ledger.admit(2, 40), Admission::Granted);
        ledger.release(&[2, 3]);
        assert_eq!((ledger.used(), ledger.budget()), (0, 100));
    }

    const SMALL_STATES: IdlePolicy = IdlePolicy {
        max_capacity: 16,
        max_positions: 32,
        max_states: 8,
    };

    fn request(target: usize) -> GrowRequest {
        GrowRequest {
            target,
            quantum: 4,
            share: NonZeroUsize::new(4).unwrap(),
        }
    }

    #[test]
    fn a_finished_state_is_handed_to_the_next_sequence_of_its_capacity() {
        let mut ledger = KvLedger::new(100).with_idle(SMALL_STATES);
        assert_eq!(ledger.admit(1, 16), Admission::Granted);
        assert_eq!(ledger.take_claim(1), None);
        let idle = ledger.park(1).unwrap();
        ledger.release(&[1]);
        assert_eq!(
            (ledger.used(), ledger.idle_positions(), ledger.idle_states()),
            (16, 16, 1)
        );
        assert_eq!(ledger.admit(2, 16), Admission::Granted);
        assert_eq!(ledger.used(), 16);
        assert_eq!(ledger.take_claim(2), Some(idle));
        assert_eq!(ledger.take_claim(2), None);
        assert!(ledger.take_evicted().is_empty());
        assert!(ledger.park(2).unwrap() > idle);
        assert_eq!(ledger.idle_states(), 1);
    }

    #[test]
    fn states_are_dropped_without_an_idle_policy_or_when_they_are_large() {
        let mut plain = KvLedger::new(100);
        plain.admit(1, 16);
        assert_eq!(plain.park(1), None);
        assert_eq!(plain.used(), 0);
        let mut ledger = KvLedger::new(100).with_idle(SMALL_STATES);
        ledger.admit(1, 20);
        assert_eq!(ledger.park(1), None);
        assert_eq!((ledger.used(), ledger.idle_states()), (0, 0));
        assert_eq!(ledger.park(7), None);
    }

    #[test]
    fn live_and_idle_states_never_outnumber_the_most_that_were_live_at_once() {
        let mut ledger = KvLedger::new(100).with_idle(SMALL_STATES);
        ledger.admit(1, 16);
        ledger.admit(2, 16);
        let first = ledger.park(1).unwrap();
        let second = ledger.park(2).unwrap();
        assert_eq!((ledger.idle_states(), ledger.used()), (2, 32));
        ledger.admit(3, 8);
        assert_eq!(ledger.take_evicted(), vec![first]);
        assert_eq!((ledger.idle_states(), ledger.used()), (1, 24));
        ledger.admit(4, 8);
        assert_eq!(ledger.take_evicted(), vec![second]);
        assert_eq!((ledger.idle_states(), ledger.used()), (0, 16));
        ledger.admit(5, 8);
        ledger.release(&[3, 4, 5]);
        ledger.admit(6, 12);
        ledger.admit(7, 12);
        assert!(ledger.park(6).is_some() && ledger.park(7).is_some());
        ledger.admit(8, 4);
        assert_eq!((ledger.idle_states(), ledger.take_evicted().len()), (2, 0));
    }

    #[test]
    fn idle_states_make_way_for_an_admission_and_never_delay_one() {
        let mut ledger = KvLedger::new(40).with_idle(SMALL_STATES);
        for (id, capacity) in [(7, 4), (8, 4), (1, 12), (2, 12)] {
            assert_eq!(ledger.admit(id, capacity), Admission::Granted);
        }
        ledger.release(&[7, 8]);
        let first = ledger.park(1).unwrap();
        let second = ledger.park(2).unwrap();
        assert_eq!((ledger.used(), ledger.idle_states()), (24, 2));
        assert_eq!(ledger.admit(3, 16), Admission::Granted);
        assert!(ledger.take_evicted().is_empty());
        assert_eq!(ledger.admit(4, 8), Admission::Granted);
        assert_eq!(ledger.take_evicted(), vec![first]);
        assert_eq!((ledger.used(), ledger.idle_positions()), (36, 12));
        assert_eq!(ledger.admit(5, 16), Admission::Granted);
        assert_eq!(ledger.take_evicted(), vec![second]);
        assert_eq!((ledger.used(), ledger.idle_positions()), (40, 0));
        assert_eq!(ledger.admit(6, 4), Admission::Wait);
        assert_eq!(ledger.used(), 40);
    }

    #[test]
    fn no_idle_state_stays_beside_a_live_one_too_large_to_be_kept() {
        let mut ledger = KvLedger::new(100).with_idle(SMALL_STATES);
        ledger.admit(1, 16);
        let kept = ledger.park(1).unwrap();
        assert_eq!(ledger.admit(2, 20), Admission::Granted);
        assert_eq!(ledger.take_evicted(), vec![kept]);
        ledger.admit(3, 16);
        assert_eq!(ledger.park(3), None);
        assert_eq!((ledger.used(), ledger.idle_states()), (20, 0));
        ledger.release(&[2, 3]);
        ledger.admit(4, 16);
        ledger.admit(5, 12);
        let kept = ledger.park(4).unwrap();
        assert_eq!(ledger.grow(5, request(16)), Growth::Grown { capacity: 16 });
        assert!(ledger.take_evicted().is_empty());
        ledger.settle(5);
        assert_eq!(ledger.grow(5, request(20)), Growth::Grown { capacity: 20 });
        assert_eq!(ledger.take_evicted(), vec![kept]);
    }

    #[test]
    fn a_reused_state_counts_against_the_kept_states_while_its_sequence_runs() {
        let mut ledger = KvLedger::new(100).with_idle(IdlePolicy {
            max_states: 2,
            ..SMALL_STATES
        });
        for id in 1..=4 {
            ledger.admit(id, 8);
        }
        let first = ledger.park(1).unwrap();
        let second = ledger.park(2).unwrap();
        let third = ledger.park(3).unwrap();
        assert_eq!(ledger.take_evicted(), vec![first]);
        ledger.admit(5, 8);
        ledger.admit(6, 8);
        assert_eq!(ledger.take_claim(5), Some(third));
        assert_eq!(ledger.take_claim(6), Some(second));
        assert_eq!(ledger.park(4), None);
        assert_eq!((ledger.used(), ledger.idle_states()), (16, 0));
        assert!(ledger.park(5).is_some());
        assert!(ledger.park(6).is_some());
        assert_eq!((ledger.used(), ledger.idle_states()), (16, 2));
        assert!(ledger.take_evicted().is_empty());
    }

    #[test]
    fn a_claim_nobody_fetched_goes_back_when_its_sequence_is_released_or_admitted_again() {
        let mut ledger = KvLedger::new(100).with_idle(SMALL_STATES);
        ledger.admit(1, 16);
        let idle = ledger.park(1).unwrap();
        ledger.admit(2, 16);
        assert_eq!(ledger.park(2), None);
        assert_eq!(ledger.idle_states(), 0);
        ledger.release(&[2]);
        assert_eq!((ledger.used(), ledger.idle_states()), (16, 1));
        ledger.admit(3, 16);
        assert_eq!(ledger.admit(3, 8), Admission::Granted);
        assert_eq!(ledger.take_claim(3), None);
        assert_eq!(ledger.take_evicted(), vec![idle]);
        assert_eq!(ledger.used(), 8);
    }

    #[test]
    fn a_state_grows_into_free_positions_and_counts_its_move() {
        let mut ledger = KvLedger::new(100);
        ledger.admit(1, 20);
        assert_eq!(ledger.grow(1, request(40)), Growth::Grown { capacity: 40 });
        assert_eq!(ledger.used(), 45);
        ledger.settle(1);
        assert_eq!((ledger.used(), ledger.reservation(1)), (40, Some((40, 20))));
        ledger.admit(2, 50);
        assert_eq!(ledger.grow(1, request(80)), Growth::Full);
        assert_eq!(ledger.used(), 90);
        ledger.release(&[2]);
        ledger.admit(2, 30);
        assert_eq!(ledger.grow(1, request(80)), Growth::Grown { capacity: 60 });
        assert_eq!(ledger.used(), 100);
        ledger.settle(1);
        assert_eq!(ledger.used(), 90);
        assert_eq!(ledger.grow(1, request(80)), Growth::Full);
        assert_eq!(ledger.grow(9, request(80)), Growth::Full);
        assert_eq!(ledger.reservation(2), Some((30, 30)));
    }

    #[test]
    fn growth_takes_the_positions_of_idle_states_before_it_gives_up() {
        let mut ledger = KvLedger::new(64).with_idle(IdlePolicy {
            max_capacity: 64,
            ..SMALL_STATES
        });
        ledger.admit(1, 16);
        ledger.admit(2, 16);
        ledger.admit(3, 20);
        let first = ledger.park(1).unwrap();
        let second = ledger.park(2).unwrap();
        assert_eq!(ledger.used(), 52);
        assert_eq!(ledger.grow(3, request(40)), Growth::Grown { capacity: 40 });
        assert_eq!(ledger.take_evicted(), vec![first]);
        assert_eq!(ledger.used(), 40 + 5 + 16);
        ledger.settle(3);
        assert_eq!(ledger.grow(3, request(60)), Growth::Grown { capacity: 52 });
        assert_eq!(ledger.take_evicted(), vec![second]);
        assert_eq!(ledger.used(), 52 + 10);
    }

    // One process's states as its runner keeps them next to the ledger.
    #[derive(Default)]
    struct Replica {
        live: HashMap<usize, usize>,
        reused: HashSet<usize>,
        idle: StatePool<usize>,
        idle_positions: usize,
        allocated: usize,
        most_held: usize,
    }

    impl Replica {
        fn discard(&mut self, ledger: &mut KvLedger) -> usize {
            let evicted = ledger.take_evicted();
            for &id in &evicted {
                let capacity = self.idle.take(id).expect("an evicted state is in the pool");
                self.idle_positions -= capacity;
                self.allocated -= capacity;
            }
            evicted.len()
        }

        // Whether the sequence got the state of an earlier one.
        fn open(&mut self, ledger: &mut KvLedger, id: usize, capacity: usize) -> bool {
            self.discard(ledger);
            let reused = match ledger.take_claim(id) {
                Some(idle) => {
                    let state = self
                        .idle
                        .take(idle)
                        .expect("a claimed state is in the pool");
                    assert_eq!(state, capacity);
                    self.idle_positions -= capacity;
                    self.reused.insert(id);
                    true
                }
                None => {
                    self.allocated += capacity;
                    false
                }
            };
            assert!(
                self.allocated <= ledger.budget(),
                "a new state overran the pool"
            );
            self.live.insert(id, capacity);
            reused
        }

        fn release(&mut self, ledger: &mut KvLedger, id: usize) {
            self.discard(ledger);
            self.reused.remove(&id);
            if let Some(capacity) = self.live.remove(&id) {
                match ledger.park(id) {
                    Some(idle) => {
                        self.idle.put(idle, capacity);
                        self.idle_positions += capacity;
                    }
                    None => self.allocated -= capacity,
                }
            }
            ledger.release(&[id]);
            self.discard(ledger);
        }

        fn grow(&mut self, ledger: &mut KvLedger, id: usize, target: usize) -> Growth {
            let growth = ledger.grow(id, request(target));
            if let Growth::Grown { capacity } = growth {
                self.discard(ledger);
                let old = self
                    .live
                    .insert(id, capacity)
                    .expect("a growing state is live");
                let moving = old.div_ceil(request(target).share.get());
                self.allocated += capacity - old + moving;
                assert!(self.allocated <= ledger.budget(), "a move overran the pool");
                assert_eq!(self.allocated, ledger.used());
                self.allocated -= moving;
                ledger.settle(id);
            }
            growth
        }

        fn check(&self, ledger: &KvLedger, policy: IdlePolicy) {
            assert_eq!(
                self.allocated,
                ledger.used(),
                "the ledger counts what is allocated"
            );
            assert!(ledger.used() <= ledger.budget());
            assert_eq!(self.idle.len(), ledger.idle_states());
            assert_eq!(self.idle_positions, ledger.idle_positions());
            assert!(ledger.idle_positions() <= policy.max_positions);
            assert!(self.idle.len() + self.reused.len() <= policy.max_states);
            assert!(self.live.len() + self.idle.len() <= self.most_held);
            let large = self.live.values().any(|&held| held > policy.max_capacity);
            assert!(
                !large || self.idle.is_empty(),
                "an idle state beside a large one"
            );
        }
    }

    #[derive(Default)]
    struct Played {
        log: Vec<String>,
        reused: usize,
        grown: usize,
        refused: usize,
        waited: usize,
    }

    fn next(seed: &mut u64) -> usize {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed >> 16) as usize
    }

    // A script of arrivals, growths and releases against one ledger and the states a runner would keep for it.
    fn play(seed: u64, budget: usize, policy: IdlePolicy) -> Played {
        const CAPACITIES: [usize; 9] = [4, 8, 8, 8, 12, 16, 16, 16, 40];
        let mut seed = seed;
        let mut ledger = KvLedger::new(budget).with_idle(policy);
        let mut replica = Replica::default();
        let mut played = Played::default();
        let mut next_id = 0usize;
        for _ in 0..400 {
            let mut live: Vec<usize> = replica.live.keys().copied().collect();
            live.sort_unstable();
            match next(&mut seed) % 10 {
                0..=3 => {
                    next_id += 1;
                    let capacity = CAPACITIES[next(&mut seed) % CAPACITIES.len()];
                    let admission = ledger.admit(next_id, capacity);
                    let mut reused = false;
                    if admission == Admission::Granted {
                        replica.most_held = replica.most_held.max(replica.live.len() + 1);
                        reused = replica.open(&mut ledger, next_id, capacity);
                    }
                    played.reused += usize::from(reused);
                    played.waited += usize::from(admission == Admission::Wait);
                    played.log.push(format!(
                        "admit {next_id} {capacity} {admission:?} reused {reused}"
                    ));
                }
                4..=6 if !live.is_empty() => {
                    let id = live[next(&mut seed) % live.len()];
                    replica.release(&mut ledger, id);
                    played
                        .log
                        .push(format!("release {id} idle {}", ledger.idle_states()));
                }
                7..=8 if !live.is_empty() => {
                    let id = live[next(&mut seed) % live.len()];
                    let target = replica.live[&id] + 4 * (1 + next(&mut seed) % 6);
                    let growth = replica.grow(&mut ledger, id, target);
                    played.grown += usize::from(growth != Growth::Full);
                    played.refused += usize::from(growth == Growth::Full);
                    played.log.push(format!("grow {id} {target} {growth:?}"));
                }
                _ => {
                    next_id += 1;
                    let capacity = CAPACITIES[next(&mut seed) % CAPACITIES.len()];
                    if ledger.admit(next_id, capacity) == Admission::Granted {
                        replica.most_held = replica.most_held.max(replica.live.len() + 1);
                        ledger.release(&[next_id]);
                    }
                    let dropped = replica.discard(&mut ledger);
                    played
                        .log
                        .push(format!("abandon {next_id} {capacity} dropped {dropped}"));
                }
            }
            replica.check(&ledger, policy);
            played.log.push(format!("used {}", ledger.used()));
        }
        played
    }

    #[test]
    fn random_scripts_keep_the_states_inside_the_pool_and_two_replicas_alike() {
        let mut total = Played::default();
        for seed in 1..=300u64 {
            let budget = 40 + (seed as usize * 37) % 200;
            let policy = if seed % 5 == 0 {
                IdlePolicy::OFF
            } else {
                IdlePolicy {
                    max_capacity: 16,
                    max_positions: budget / 3,
                    max_states: 1 + seed as usize % 4,
                }
            };
            let first = play(seed, budget, policy);
            let second = play(seed, budget, policy);
            assert_eq!(first.log, second.log, "seed {seed}");
            total.reused += first.reused;
            total.grown += first.grown;
            total.refused += first.refused;
            total.waited += first.waited;
        }
        println!(
            "reused {}, grown {}, growth refused {}, admissions delayed {}",
            total.reused, total.grown, total.refused, total.waited
        );
        assert!(total.reused > 300 && total.grown > 300);
        assert!(total.refused > 300 && total.waited > 300);
    }

    #[test]
    fn the_ack_window_holds_back_the_send_that_would_reuse_a_slot() {
        let mut window = AckWindow::new(NonZeroUsize::new(2).unwrap());
        assert!(window.is_empty() && !window.must_wait());
        window.sent(0);
        assert!(!window.must_wait());
        window.sent(3);
        assert!(window.must_wait());
        assert_eq!(window.acked(), Some(0));
        assert!(!window.must_wait());
        assert_eq!(window.len(), 1);
        assert_eq!(window.acked(), Some(3));
        assert_eq!(window.acked(), None);
        assert!(window.is_empty());
    }
}
