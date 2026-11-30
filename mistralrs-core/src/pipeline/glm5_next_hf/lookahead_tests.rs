//! Two-stage tests of the prefill lookahead: the real runner over a fake stage model, the stages joined by a mailbox with
//! real slots and a token ring of the production slot count, so that a handoff over an unread one, a record read out of
//! order and a lapped ring all fail.

use std::{
    collections::BTreeMap,
    ops::RangeInclusive,
    sync::{mpsc, Condvar, Mutex},
    time::{Duration, Instant},
};

use super::super::serve_tuning::Glm5NextSwitch;
use super::*;
use crate::pipeline_parallel::{
    token::{HeapRegion, RingGeometry, DEFAULT_RING_SLOTS},
    HandoffSpec, PipelineSchedule, RowOutcome, StageLink, StageTicket, TokenRecord, TokenRing,
};

const VOCAB: usize = 64;
const STREAMS: usize = 4;
const HIDDEN: usize = 1;
const LAYERS: usize = 4;
const CHUNK: usize = 5;
const SHARED_CHUNK: usize = 3;
const PASS_ROWS: usize = 4096;
const CAPACITY: usize = 1024;
/// A prompt that starts with this token is an exact prefix hit.
const EXACT: u32 = 63;
/// A prompt that starts with this token is a prefix hit of its first `PARTIAL_ROWS` tokens.
const PARTIAL: u32 = 62;
const PARTIAL_ROWS: usize = 3;
const PLAIN_TOKENS: usize = 60;
const RING_PAYLOAD: usize = 4096;
const WAIT: Duration = Duration::from_secs(20);

struct Mailbox {
    slots: Mutex<Vec<Option<(u64, Vec<Tensor>)>>>,
    filled: Condvar,
}

/// The host mailbox without the GPU: slot `ticket % depth` holds one handoff until the next stage takes it.
struct SlotLink {
    mailbox: Arc<Mailbox>,
    ring: TokenRing,
    writer: bool,
}

impl SlotLink {
    fn pair(depth: usize) -> (Arc<dyn StageLink>, Arc<dyn StageLink>) {
        let mailbox = Arc::new(Mailbox {
            slots: Mutex::new((0..depth).map(|_| None).collect()),
            filled: Condvar::new(),
        });
        let geometry = RingGeometry {
            slots: DEFAULT_RING_SLOTS,
            slot_payload: RING_PAYLOAD,
        };
        let region = Arc::new(HeapRegion::new(geometry.total_bytes()));
        let tail = TokenRing::create(Box::new(region.clone()), geometry, 0).unwrap();
        let head = TokenRing::open(Box::new(region)).unwrap();
        (
            Arc::new(Self {
                mailbox: mailbox.clone(),
                ring: head,
                writer: false,
            }),
            Arc::new(Self {
                mailbox,
                ring: tail,
                writer: true,
            }),
        )
    }
}

impl StageLink for SlotLink {
    fn send_hidden(
        &self,
        ticket: StageTicket,
        _rows: usize,
        fields: &[&Tensor],
    ) -> candle_core::Result<()> {
        let mut slots = self.mailbox.slots.lock().unwrap();
        let index = ticket.forward as usize % slots.len();
        if let Some((unread, _)) = &slots[index] {
            eprintln!(
                "handoff {} overwrote handoff {unread} before it was received",
                ticket.forward
            );
            candle_core::bail!(
                "handoff {} overwrote handoff {unread} before it was received",
                ticket.forward
            );
        }
        slots[index] = Some((
            ticket.forward,
            fields.iter().map(|field| (*field).clone()).collect(),
        ));
        self.mailbox.filled.notify_all();
        Ok(())
    }

    fn recv_hidden(
        &self,
        ticket: StageTicket,
        _rows: usize,
        _device: &Device,
    ) -> candle_core::Result<Vec<Tensor>> {
        let mut slots = self.mailbox.slots.lock().unwrap();
        let index = ticket.forward as usize % slots.len();
        let start = Instant::now();
        loop {
            match slots[index].take() {
                Some((sent, tensors)) if sent == ticket.forward => return Ok(tensors),
                Some((sent, _)) => {
                    eprintln!(
                        "handoff {sent} sits where forward {} is due",
                        ticket.forward
                    );
                    candle_core::bail!(
                        "handoff {sent} sits where forward {} is due",
                        ticket.forward
                    )
                }
                None => {}
            }
            let Some(left) = WAIT.checked_sub(start.elapsed()) else {
                eprintln!("no handoff for forward {} within {WAIT:?}", ticket.forward);
                candle_core::bail!("no handoff for forward {} within {WAIT:?}", ticket.forward)
            };
            slots = self.mailbox.filled.wait_timeout(slots, left).unwrap().0;
        }
    }

    fn check_hidden(&self, _ticket: StageTicket, _device: &Device) -> candle_core::Result<()> {
        Ok(())
    }

    fn publish_tokens(&self, record: &TokenRecord) -> candle_core::Result<()> {
        assert!(self.writer, "only the last stage publishes tokens");
        let payload = record.encode().map_err(candle_core::Error::wrap)?;
        self.ring
            .publish(record.sample, &payload)
            .map_err(candle_core::Error::wrap)
    }

    fn receive_tokens(&self, sample: u64, rows: usize) -> candle_core::Result<TokenRecord> {
        let payload = self.ring.wait(sample, WAIT, || true).map_err(|error| {
            eprintln!("token record {sample}: {error}");
            candle_core::Error::wrap(error)
        })?;
        let record = TokenRecord::decode(&payload).map_err(candle_core::Error::wrap)?;
        if record.rows.len() != rows {
            eprintln!(
                "token record {sample} has {} rows where this stage scheduled {rows}",
                record.rows.len()
            );
            candle_core::bail!(
                "token record {sample} has {} rows where this stage scheduled {rows}",
                record.rows.len()
            );
        }
        Ok(record)
    }
}

/// What a stage did, in the order it did it.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Op {
    /// One pass through the stage's layers, named by its tokens.
    Forward(Vec<u32>),
    Lookup(usize),
    Save(usize),
    Sync(usize, usize),
    /// The sampler exchanged a step's record of this many rows.
    Sample(usize),
}

type OpLog = Arc<Mutex<Vec<Op>>>;

struct FakeCache {
    seqlen: usize,
    seen: Vec<u32>,
    chunk: usize,
}

struct FakeModel {
    spec: Glm5NextStageSpec,
    device: Device,
    chunk: usize,
    log: OpLog,
}

impl FakeModel {
    fn note(&self, op: Op) {
        self.log.lock().unwrap().push(op);
    }
}

fn next_token(last: u32) -> u32 {
    (last + 1) % VOCAB as u32
}

fn one_hot(token: u32) -> Result<Tensor> {
    let mut logits = vec![0f32; VOCAB];
    logits[token as usize] = 1.0;
    Ok(Tensor::from_vec(logits, (1, 1, VOCAB), &Device::Cpu)?)
}

// The embedding spreads each token over the streams; the head predicts the last token plus one.
impl PassModel for FakeModel {
    type Cache = FakeCache;
    type PrefixCache = ();
    type SpecState = ();

    fn spec(&self) -> &Glm5NextStageSpec {
        &self.spec
    }

    fn device(&self) -> &Device {
        &self.device
    }

    fn vocab_size(&self) -> usize {
        VOCAB
    }

    fn stream_shape(&self) -> (usize, usize) {
        (STREAMS, HIDDEN)
    }

    fn new_cache(&self, _capacity: usize, _kv: Glm5NextKvFormat) -> Result<FakeCache> {
        Ok(FakeCache {
            seqlen: 0,
            seen: Vec::new(),
            chunk: self.chunk,
        })
    }

    fn new_spec_state(&self) -> Result<()> {
        Ok(())
    }

    fn new_prefix_cache(&self, _cfg: &RunnerConfig, _init: PrefixInit) {}

    fn has_prefix_match(&self, _prefix_cache: &(), tokens: &[u32]) -> bool {
        matches!(tokens.first(), Some(&EXACT) | Some(&PARTIAL))
    }

    fn lookup_prefix(
        &self,
        _prefix_cache: &mut (),
        tokens: &[u32],
        _capacity: usize,
        cache: &mut FakeCache,
    ) -> Result<PrefixMatch> {
        self.note(Op::Lookup(tokens.len()));
        let hit = match tokens.first() {
            Some(&EXACT) => tokens.len(),
            Some(&PARTIAL) if tokens.len() > PARTIAL_ROWS => PARTIAL_ROWS,
            _ => return Ok(PrefixMatch::Miss),
        };
        cache.seqlen = hit;
        cache.seen = tokens[..hit].to_vec();
        if hit < tokens.len() {
            return Ok(PrefixMatch::Partial { len: hit });
        }
        Ok(PrefixMatch::Exact {
            logits: Some(one_hot(next_token(tokens[hit - 1]))?),
        })
    }

    fn save_checkpoint(
        &self,
        _prefix_cache: &mut (),
        cache: &FakeCache,
        view: CheckpointView<'_>,
    ) -> Result<()> {
        assert_eq!(
            cache.seen, view.tokens,
            "a checkpoint of a state that saw other tokens than its transcript"
        );
        self.note(Op::Save(view.tokens.len()));
        Ok(())
    }

    fn sync_active_slots(
        &self,
        _prefix_cache: &mut (),
        held_tokens: usize,
        slot_count: usize,
    ) -> Result<()> {
        self.note(Op::Sync(held_tokens, slot_count));
        Ok(())
    }

    fn seqlen(cache: &FakeCache) -> usize {
        cache.seqlen
    }

    fn chunk_rows(cache: &FakeCache) -> usize {
        cache.chunk
    }

    fn forward(
        &self,
        cache: &mut FakeCache,
        input: Glm5NextStageIn<'_>,
        _head: Glm5NextHeadMode,
        _graph: bool,
    ) -> Result<Glm5NextStageOut> {
        let streams = match input {
            Glm5NextStageIn::Ids(ids) => {
                let values = ids
                    .flatten_all()?
                    .to_vec1::<u32>()?
                    .into_iter()
                    .flat_map(|token| [token as f32; STREAMS * HIDDEN])
                    .collect::<Vec<_>>();
                let rows = values.len() / (STREAMS * HIDDEN);
                Tensor::from_vec(values, (1, rows, STREAMS, HIDDEN), &self.device)?
            }
            Glm5NextStageIn::Streams(streams) => streams.clone(),
            Glm5NextStageIn::Embeds(_) => unreachable!("fake model takes Ids or Streams"),
        };
        let tokens = streams
            .flatten_all()?
            .to_vec1::<f32>()?
            .chunks(STREAMS * HIDDEN)
            .map(|row| row[0] as u32)
            .collect::<Vec<_>>();
        let last = *tokens.last().context("a pass without rows")?;
        cache.seqlen += tokens.len();
        cache.seen.extend(&tokens);
        self.note(Op::Forward(tokens));
        if !self.spec.head {
            return Ok(Glm5NextStageOut::Streams(streams));
        }
        Ok(Glm5NextStageOut::Logits(one_hot(next_token(last))?))
    }
}

#[derive(Clone, Copy)]
struct Setup {
    depth: usize,
    lookahead: Glm5NextSwitch,
    kv_tokens: usize,
    chunk: usize,
    /// Rows of a prompt chunk while another sequence decodes.
    shared: usize,
}

impl Setup {
    fn new(depth: usize) -> Self {
        Self {
            depth,
            lookahead: Glm5NextSwitch::On,
            kv_tokens: usize::MAX,
            chunk: CHUNK,
            shared: PASS_ROWS,
        }
    }

    fn off(self) -> Self {
        Self {
            lookahead: Glm5NextSwitch::Off,
            ..self
        }
    }

    fn shared(self, rows: usize) -> Self {
        Self {
            shared: rows,
            ..self
        }
    }

    fn pool(self, sequences: usize) -> Self {
        Self {
            kv_tokens: sequences * CAPACITY + CAPACITY / 2,
            ..self
        }
    }

    fn config(self) -> RunnerConfig {
        RunnerConfig {
            kv: Glm5NextKvFormat::default(),
            handoff: Glm5NextHandoff::Whole,
            pass_rows: PASS_ROWS.max(self.chunk),
            shared_rows: self.shared,
            depth: NonZeroUsize::new(self.depth).unwrap(),
            head: Glm5NextHead::Logits,
            decode: Glm5NextDecode::Eager,
            microbatches: Glm5NextMicrobatches::Auto,
            kv_tokens: self.kv_tokens,
            gpu_cache_mib: None,
            ram_cache_mib: 0,
            serve: Glm5NextServeTuning {
                lookahead: self.lookahead,
                ..Glm5NextServeTuning::BASELINE
            },
            spec_k: 0,
        }
    }
}

fn sampled(token: u32) -> RowOutcome {
    RowOutcome::Sampled(crate::sampler::Logprobs {
        token,
        logprob: 0.0,
        bytes: None,
        top_logprobs: None,
    })
}

fn argmax_rows(logits: &Tensor) -> Vec<u32> {
    let rows = logits.dim(0).unwrap();
    logits
        .reshape((rows, ()))
        .unwrap()
        .argmax(D::Minus1)
        .unwrap()
        .to_vec1::<u32>()
        .unwrap()
}

// The sampler: the last stage publishes what its head picked, the first stage reads it.
fn sample<M: PassModel>(
    runner: &Glm5NextRunner<M>,
    out: StepOutput,
    rows: usize,
    tail: bool,
) -> Vec<u32> {
    let runtime = runner.stage().unwrap();
    let outcomes = if tail {
        let StepOutput::Logits(logits) = out else {
            panic!("the last stage has the head");
        };
        let tokens = argmax_rows(&logits);
        runtime
            .exchange_outcomes(rows, || {
                tokens.iter().map(|&token| sampled(token)).collect()
            })
            .unwrap()
    } else {
        assert!(matches!(out, StepOutput::Placeholder));
        runtime
            .exchange_outcomes(rows, || panic!("a mirror never samples"))
            .unwrap()
    };
    outcomes
        .iter()
        .map(|outcome| match outcome {
            RowOutcome::Sampled(logprobs) => logprobs.token,
            RowOutcome::Failed(reason) => panic!("{reason}"),
        })
        .collect()
}

fn forwards(ops: &[Op]) -> Vec<Vec<u32>> {
    ops.iter()
        .filter_map(|op| match op {
            Op::Forward(tokens) => Some(tokens.clone()),
            _ => None,
        })
        .collect()
}

fn cache_ops(ops: &[Op]) -> Vec<Op> {
    ops.iter()
        .filter(|op| matches!(op, Op::Lookup(_) | Op::Save(_) | Op::Sync(..)))
        .cloned()
        .collect()
}

/// One stage's runner with the record of what its model did.
struct Stage {
    runner: Glm5NextRunner<FakeModel>,
    log: OpLog,
    tail: bool,
}

impl Stage {
    fn new(index: usize, link: Arc<dyn StageLink>, setup: Setup) -> Self {
        let log = OpLog::default();
        let model = FakeModel {
            spec: Glm5NextStageSpec {
                layers: if index == 0 { 0..2 } else { 2..LAYERS },
                embed: index == 0,
                head: index == 1,
            },
            device: Device::Cpu,
            chunk: setup.chunk,
            log: log.clone(),
        };
        let mut runner = Glm5NextRunner::new(model, setup.config(), 0, 1, None);
        let runtime = StageRuntime::new(
            format!("{index}/2:2@test").parse().unwrap(),
            LAYERS,
            HandoffSpec::hidden(DType::F32, STREAMS * HIDDEN).unwrap(),
            PipelineSchedule::Lockstep,
            link,
            Device::Cpu,
            0,
        )
        .unwrap();
        runner.attach_stage(runtime).unwrap();
        Self {
            runner,
            log,
            tail: index == 1,
        }
    }

    fn ops(&self) -> Vec<Op> {
        self.log.lock().unwrap().clone()
    }

    fn forward_count(&self) -> usize {
        let log = self.log.lock().unwrap();
        log.iter().filter(|op| matches!(op, Op::Forward(_))).count()
    }

    fn settle(&self, out: StepOutput, rows: usize) -> Vec<u32> {
        self.log.lock().unwrap().push(Op::Sample(rows));
        sample(&self.runner, out, rows, self.tail)
    }

    fn act(&mut self, action: &Action) -> Event {
        match action {
            Action::Release(ids) => {
                self.runner.release(ids);
                Event::Released
            }
            Action::Step(rows) => match self.runner.run(rows, false) {
                Ok(out) => Event::Tokens(self.settle(out, rows.len())),
                Err(error) => Event::Failed(format!("{error:#}")),
            },
            Action::Chunk {
                seq_id,
                start,
                tokens,
            } => {
                let request = ChunkRequest {
                    seq_id: *seq_id,
                    start: *start,
                    tokens,
                    capacity: (tokens.len() + 1).next_multiple_of(CAPACITY),
                    max_new_remaining: CAPACITY,
                    stop_tokens: &[],
                    speculate: true,
                };
                match self.runner.run_chunk(request, false) {
                    Ok(ChunkOutcome::Waiting) => Event::Waiting,
                    Ok(ChunkOutcome::Pending { processed }) => Event::Pending(processed),
                    Ok(ChunkOutcome::Done { output, .. }) => Event::Tokens(self.settle(output, 1)),
                    Err(error) => Event::Failed(format!("{error:#}")),
                }
            }
        }
    }

    // The transcript of every listed sequence that holds a state, which must be what its state saw.
    fn transcripts(&self, ids: &[usize]) -> BTreeMap<usize, Vec<u32>> {
        ids.iter()
            .filter_map(|&id| {
                let slot = self.runner.states.get(id)?;
                assert_eq!(slot.state.seen, slot.tokens, "sequence {id}");
                assert_eq!(slot.state.seqlen, slot.tokens.len(), "sequence {id}");
                Some((id, slot.tokens.clone()))
            })
            .collect()
    }
}

#[derive(Clone, Debug)]
enum Action {
    Step(Vec<StepRow>),
    Chunk {
        seq_id: usize,
        start: usize,
        tokens: Vec<u32>,
    },
    Release(Vec<usize>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Event {
    Tokens(Vec<u32>),
    Pending(usize),
    Waiting,
    Released,
    Failed(String),
}

fn row(seq_id: usize, prompt: bool, start: usize, tokens: &[u32]) -> StepRow {
    StepRow {
        seq_id,
        prompt,
        start,
        tokens: tokens.to_vec(),
        capacity: CAPACITY,
        max_new_remaining: CAPACITY,
        stop_tokens: Vec::new(),
        can_lookahead: true,
        speculate: true,
        microbatch_sample: None,
    }
}

fn prompt(seq_id: usize, tokens: &[u32]) -> StepRow {
    row(seq_id, true, 0, tokens)
}

fn decode(seq_id: usize, start: usize, token: u32) -> StepRow {
    row(seq_id, false, start, &[token])
}

fn chunk(seq_id: usize, start: usize, tokens: &[u32]) -> Action {
    Action::Chunk {
        seq_id,
        start,
        tokens: tokens.to_vec(),
    }
}

fn span(tokens: RangeInclusive<u32>) -> Vec<u32> {
    tokens.collect()
}

fn fwd(tokens: RangeInclusive<u32>) -> Op {
    Op::Forward(tokens.collect())
}

fn one(token: u32) -> Op {
    Op::Forward(vec![token])
}

struct Played {
    events: Vec<Event>,
    /// What the first and the last stage did.
    ops: [Vec<Op>; 2],
}

// Both stages run the same entries, the first as a mirror and the last as the sampler, and one more entry at the end that
// lets each finish a chunk it still owes. They must see the same events, hold the same transcripts and touch the prefix
// cache in the same order.
fn play(setup: Setup, actions: &[Action]) -> Played {
    let ids: Vec<usize> = actions
        .iter()
        .flat_map(|action| match action {
            Action::Step(rows) => rows.iter().map(|row| row.seq_id).collect(),
            Action::Chunk { seq_id, .. } => vec![*seq_id],
            Action::Release(ids) => ids.clone(),
        })
        .collect();
    let (head_link, tail_link) = SlotLink::pair(setup.depth);
    let (tail_actions, tail_ids) = (actions.to_vec(), ids.clone());
    let tail = std::thread::spawn(move || {
        let mut stage = Stage::new(1, tail_link, setup);
        let events: Vec<Event> = tail_actions
            .iter()
            .map(|action| stage.act(action))
            .collect();
        stage.runner.release(&[]);
        (events, stage.ops(), stage.transcripts(&tail_ids))
    });
    let mut head = Stage::new(0, head_link, setup);
    let events: Vec<Event> = actions.iter().map(|action| head.act(action)).collect();
    head.runner.release(&[]);
    let (tail_events, tail_ops, tail_transcripts) = tail.join().unwrap();
    assert_eq!(events, tail_events, "both stages saw the same events");
    assert_eq!(
        head.transcripts(&ids),
        tail_transcripts,
        "both stages hold the same states"
    );
    let head_ops = head.ops();
    assert_eq!(
        cache_ops(&head_ops),
        cache_ops(&tail_ops),
        "both stages touched the prefix cache in the same order"
    );
    Played {
        events,
        ops: [head_ops, tail_ops],
    }
}

// Sequence 2 decodes while the engine feeds the 17 tokens of prompt 1 in chunks of five between its steps.
fn one_stream_one_prompt() -> Vec<Action> {
    let long = span(1..=17);
    vec![
        Action::Step(vec![prompt(2, &[3, 4, 5])]),
        chunk(1, 0, &long),
        Action::Step(vec![decode(2, 3, 6)]),
        chunk(1, 5, &long),
        Action::Step(vec![decode(2, 4, 7)]),
        chunk(1, 10, &long),
        Action::Step(vec![decode(2, 5, 8)]),
        chunk(1, 15, &long),
        Action::Step(vec![decode(1, 17, 18), decode(2, 6, 9)]),
    ]
}

fn one_stream_one_prompt_events() -> Vec<Event> {
    vec![
        Event::Tokens(vec![6]),
        Event::Pending(5),
        Event::Tokens(vec![7]),
        Event::Pending(5),
        Event::Tokens(vec![8]),
        Event::Pending(5),
        Event::Tokens(vec![9]),
        Event::Tokens(vec![18]),
        Event::Tokens(vec![19, 10]),
    ]
}

// What a stage does for `one_stream_one_prompt` when every entry runs its own passes: the order before the lookahead.
fn one_stream_one_prompt_in_engine_order() -> Vec<Op> {
    vec![
        Op::Sync(CAPACITY, 1),
        Op::Lookup(3),
        fwd(3..=5),
        Op::Save(3),
        Op::Sample(1),
        Op::Sync(2 * CAPACITY, 2),
        Op::Lookup(17),
        fwd(1..=5),
        one(6),
        Op::Sample(1),
        fwd(6..=10),
        one(7),
        Op::Sample(1),
        fwd(11..=15),
        one(8),
        Op::Sample(1),
        fwd(16..=17),
        Op::Save(17),
        Op::Sample(1),
        one(18),
        one(9),
        Op::Sample(2),
        Op::Sync(2 * CAPACITY, 2),
    ]
}

#[test]
fn a_chunk_runs_behind_the_decode_step_on_the_first_stage_and_at_the_next_entry_on_the_last() {
    for depth in [1, 2, 3] {
        let played = play(Setup::new(depth), &one_stream_one_prompt());
        assert_eq!(
            played.events,
            one_stream_one_prompt_events(),
            "depth {depth}"
        );
        let ahead = vec![
            Op::Sync(CAPACITY, 1),
            Op::Lookup(3),
            fwd(3..=5),
            Op::Save(3),
            Op::Sample(1),
            Op::Sync(2 * CAPACITY, 2),
            Op::Lookup(17),
            fwd(1..=5),
            one(6),
            fwd(6..=10),
            Op::Sample(1),
            one(7),
            fwd(11..=15),
            Op::Sample(1),
            one(8),
            Op::Sample(1),
            fwd(16..=17),
            Op::Save(17),
            Op::Sample(1),
            one(18),
            one(9),
            Op::Sample(2),
            Op::Sync(2 * CAPACITY, 2),
        ];
        assert_eq!(played.ops[0], ahead, "depth {depth}: the first stage");
        assert_eq!(
            played.ops[1],
            one_stream_one_prompt_in_engine_order(),
            "depth {depth}: the last stage samples before it runs the chunk"
        );
    }
}

#[test]
fn switched_off_both_stages_run_every_entry_as_before() {
    for depth in [1, 2, 3] {
        let played = play(Setup::new(depth).off(), &one_stream_one_prompt());
        assert_eq!(
            played.events,
            one_stream_one_prompt_events(),
            "depth {depth}"
        );
        for (stage, ops) in played.ops.iter().enumerate() {
            assert_eq!(
                ops,
                &one_stream_one_prompt_in_engine_order(),
                "depth {depth}, stage {stage}"
            );
        }
    }
}

#[test]
fn a_prompt_the_engine_passes_over_keeps_its_chunk_and_the_newcomer_gets_its_own() {
    let first = span(1..=30);
    let second = span(31..=55);
    let actions = vec![
        Action::Step(vec![prompt(9, &[3, 4, 5])]),
        chunk(1, 0, &first),
        Action::Step(vec![decode(9, 3, 6)]),
        chunk(1, 5, &first),
        Action::Step(vec![decode(9, 4, 7)]),
        // The engine takes the newcomer, which has nothing computed, before the chunk planned for prompt 1.
        chunk(2, 0, &second),
        Action::Step(vec![decode(9, 5, 8)]),
        chunk(2, 5, &second),
        Action::Step(vec![decode(9, 6, 9)]),
        chunk(1, 10, &first),
        Action::Step(vec![decode(9, 7, 10)]),
        chunk(2, 10, &second),
    ];
    for depth in [1, 2, 3] {
        let played = play(Setup::new(depth), &actions);
        assert_eq!(
            played.events,
            vec![
                Event::Tokens(vec![6]),
                Event::Pending(5),
                Event::Tokens(vec![7]),
                Event::Pending(5),
                Event::Tokens(vec![8]),
                Event::Pending(5),
                Event::Tokens(vec![9]),
                Event::Pending(5),
                Event::Tokens(vec![10]),
                Event::Pending(5),
                Event::Tokens(vec![11]),
                Event::Pending(5),
            ],
            "depth {depth}"
        );
        // One decoding sequence: the stages run the same passes in the same order, the last stage one entry later.
        let passes = vec![
            span(3..=5),
            span(1..=5),
            vec![6],
            span(6..=10),
            vec![7],
            span(11..=15),
            span(31..=35),
            vec![8],
            span(36..=40),
            vec![9],
            vec![10],
            span(41..=45),
        ];
        assert_eq!(forwards(&played.ops[0]), passes, "depth {depth}");
        assert_eq!(forwards(&played.ops[1]), passes, "depth {depth}");
    }
}

#[test]
fn a_sequence_freed_with_its_chunk_unclaimed_leaves_the_stages_level() {
    let long = span(1..=17);
    let actions = vec![
        Action::Step(vec![prompt(9, &[3, 4, 5])]),
        chunk(1, 0, &long),
        Action::Step(vec![decode(9, 3, 6)]),
        Action::Release(vec![1]),
        Action::Step(vec![decode(9, 4, 7)]),
        chunk(2, 0, &long),
        Action::Step(vec![decode(9, 5, 8)]),
        // Another sequence leaves while the chunk of prompt 2 waits for the engine.
        Action::Release(vec![9]),
        chunk(2, 5, &long),
        chunk(2, 10, &long),
        chunk(2, 15, &long),
    ];
    for depth in [1, 2, 3] {
        let played = play(Setup::new(depth), &actions);
        assert_eq!(
            played.events,
            vec![
                Event::Tokens(vec![6]),
                Event::Pending(5),
                Event::Tokens(vec![7]),
                Event::Released,
                Event::Tokens(vec![8]),
                Event::Pending(5),
                Event::Tokens(vec![9]),
                Event::Released,
                Event::Pending(5),
                Event::Pending(5),
                Event::Tokens(vec![18]),
            ],
            "depth {depth}"
        );
        for (stage, ops) in played.ops.iter().enumerate() {
            // Prompt 1 is freed with ten tokens on both stages: the five the engine asked for and the five run ahead.
            let freed = ops.iter().position(|op| *op == Op::Save(10));
            let freed = freed.unwrap_or_else(|| panic!("depth {depth}, stage {stage}: {ops:?}"));
            assert!(
                ops[..freed].contains(&fwd(6..=10)),
                "depth {depth}, stage {stage}: the chunk ran before the state was freed"
            );
            assert_eq!(
                forwards(ops),
                vec![
                    span(3..=5),
                    span(1..=5),
                    vec![6],
                    span(6..=10),
                    vec![7],
                    span(1..=5),
                    vec![8],
                    span(6..=10),
                    span(11..=15),
                    span(16..=17),
                ],
                "depth {depth}, stage {stage}"
            );
        }
    }
}

#[test]
fn a_full_pool_answers_like_before_whether_a_chunk_is_unclaimed_or_not() {
    let long = span(1..=17);
    let other = span(31..=45);
    let actions = vec![
        Action::Step(vec![prompt(9, &[3, 4, 5])]),
        chunk(1, 0, &long),
        Action::Step(vec![decode(9, 3, 6)]),
        // The pool is held by a decoding sequence and a prompt that is still prefilling, with a chunk run ahead.
        chunk(3, 0, &other),
        chunk(1, 5, &long),
        Action::Step(vec![decode(9, 4, 7)]),
        chunk(1, 10, &long),
        Action::Step(vec![decode(9, 5, 8)]),
        chunk(1, 15, &long),
        // Now both holders decode, so the newcomer waits.
        chunk(3, 0, &other),
        Action::Step(vec![decode(1, 17, 18), decode(9, 6, 9)]),
        Action::Release(vec![9]),
        chunk(3, 0, &other),
        Action::Step(vec![decode(1, 18, 19)]),
        chunk(3, 5, &other),
    ];
    let refused = format!(
        "the KV pool is held by prompts that are still being prefilled: {CAPACITY} positions for sequence 3 do not fit, retry the request"
    );
    for depth in [1, 2, 3] {
        for setup in [Setup::new(depth).pool(2), Setup::new(depth).pool(2).off()] {
            let played = play(setup, &actions);
            assert_eq!(
                played.events,
                vec![
                    Event::Tokens(vec![6]),
                    Event::Pending(5),
                    Event::Tokens(vec![7]),
                    Event::Failed(refused.clone()),
                    Event::Pending(5),
                    Event::Tokens(vec![8]),
                    Event::Pending(5),
                    Event::Tokens(vec![9]),
                    Event::Tokens(vec![18]),
                    Event::Waiting,
                    Event::Tokens(vec![19, 10]),
                    Event::Released,
                    Event::Pending(5),
                    Event::Tokens(vec![20]),
                    Event::Pending(5),
                ],
                "depth {depth}"
            );
        }
    }
}

#[test]
fn an_exact_prefix_hit_drains_the_window_with_a_chunk_in_it() {
    let long = span(1..=30);
    let hit = [EXACT, 8, 9];
    let partial = [PARTIAL, 20, 21, 22, 23, 24, 25, 26, 27, 28];
    let actions = vec![
        Action::Step(vec![prompt(9, &[3, 4, 5])]),
        chunk(1, 0, &long),
        Action::Step(vec![decode(9, 3, 6)]),
        // A step without a pass: the first stage collects every answer still out, the chunk's among them.
        chunk(4, 0, &hit),
        chunk(1, 5, &long),
        Action::Step(vec![decode(4, 3, 10), decode(9, 4, 7)]),
        chunk(5, 0, &partial),
        Action::Step(vec![decode(4, 4, 11), decode(9, 5, 8)]),
        chunk(5, 8, &partial),
        chunk(1, 10, &long),
    ];
    for depth in [1, 2, 3] {
        let played = play(Setup::new(depth), &actions);
        assert_eq!(
            played.events,
            vec![
                Event::Tokens(vec![6]),
                Event::Pending(5),
                Event::Tokens(vec![7]),
                Event::Tokens(vec![10]),
                Event::Pending(5),
                Event::Tokens(vec![11, 8]),
                Event::Pending(8),
                Event::Tokens(vec![12, 9]),
                Event::Tokens(vec![29]),
                Event::Pending(5),
            ],
            "depth {depth}"
        );
        assert!(played.ops[0].contains(&fwd(11..=15)), "depth {depth}");
        assert!(played.ops[1].contains(&fwd(11..=15)), "depth {depth}");
    }
}

#[test]
fn a_decode_send_that_waits_for_the_window_runs_the_chunk_first() {
    let long = span(1..=17);
    let actions = vec![
        Action::Step(vec![
            prompt(7, &[10, 11]),
            prompt(8, &[20, 21]),
            prompt(9, &[30, 31]),
        ]),
        chunk(1, 0, &long),
        Action::Step(vec![decode(7, 2, 12), decode(8, 2, 22), decode(9, 2, 32)]),
        chunk(1, 5, &long),
    ];
    let before = vec![vec![10, 11], vec![20, 21], vec![30, 31], span(1..=5)];
    let expected: Vec<Vec<u32>> = before
        .iter()
        .cloned()
        .chain([vec![12], vec![22], vec![32], span(6..=10)])
        .collect();
    for depth in [1, 2, 3] {
        let played = play(Setup::new(depth), &actions);
        assert_eq!(
            played.events,
            vec![
                Event::Tokens(vec![12, 22, 32]),
                Event::Pending(5),
                Event::Tokens(vec![13, 23, 33]),
                Event::Pending(5),
            ],
            "depth {depth}"
        );
        // Ragged decode batches all three rows into one pass and one handoff, then warms the chunk before blocking.
        assert_eq!(forwards(&played.ops[0]), expected, "depth {depth}");
        assert_eq!(forwards(&played.ops[1]), expected, "depth {depth}");
        let chunk_at = played.ops[0]
            .iter()
            .position(|op| *op == fwd(6..=10))
            .unwrap();
        let sample_at = played.ops[0]
            .iter()
            .rposition(|op| *op == Op::Sample(3))
            .unwrap();
        assert!(chunk_at < sample_at, "depth {depth}");
    }
}

#[test]
fn a_chunk_run_ahead_leaves_its_prefix_checkpoint_at_the_same_place_on_both_stages() {
    const ROWS: usize = crate::models::glm5_next::prefix_cache::PREFILL_CHECKPOINT_SHORT_STEP / 2;
    let long: Vec<u32> = (0..5 * ROWS)
        .map(|i| (i % PLAIN_TOKENS) as u32 + 1)
        .collect();
    let mut actions = vec![
        Action::Step(vec![prompt(9, &[3, 4, 5])]),
        chunk(1, 0, &long),
    ];
    for k in 1..5 {
        actions.push(Action::Step(vec![decode(9, 2 + k, 5 + k as u32)]));
        actions.push(chunk(1, k * ROWS, &long));
    }
    for depth in [1, 2, 3] {
        let setup = Setup {
            chunk: ROWS,
            shared: ROWS,
            ..Setup::new(depth)
        };
        let played = play(setup, &actions);
        assert_eq!(played.events.len(), 10);
        assert_eq!(played.events[7], Event::Pending(ROWS), "depth {depth}");
        assert_eq!(
            played.events[9],
            Event::Tokens(vec![next_token(*long.last().unwrap())]),
            "depth {depth}"
        );
        let second = Op::Forward(long[ROWS..2 * ROWS].to_vec());
        for (stage, ops) in played.ops.iter().enumerate() {
            let saved = ops.iter().position(|op| *op == Op::Save(2 * ROWS)).unwrap();
            let ran = ops.iter().position(|op| *op == second).unwrap();
            let sampled = ops[ran..]
                .iter()
                .position(|op| matches!(op, Op::Sample(_)))
                .map(|at| ran + at);
            assert!(ran < saved, "depth {depth}, stage {stage}");
            // The first stage runs the chunk before the step is sampled; with one mailbox slot it hands the chunk on,
            // and takes the checkpoint, only at its next entry. The last stage does all of it at its next entry.
            if stage == 0 {
                assert!(ran < sampled.unwrap(), "depth {depth}");
                assert_eq!(saved < sampled.unwrap(), depth > 1, "depth {depth}");
            } else {
                assert_eq!(ops[ran - 1], Op::Sample(1), "depth {depth}");
                assert_eq!(saved, ran + 1, "depth {depth}");
            }
            assert!(
                ops.contains(&Op::Save(4 * ROWS)),
                "depth {depth}, stage {stage}"
            );
            assert!(
                ops.contains(&Op::Save(5 * ROWS)),
                "depth {depth}, stage {stage}"
            );
        }
    }
}

#[test]
fn a_request_that_does_not_match_the_chunk_run_ahead_is_refused_and_an_id_that_starts_over_forgets_it(
) {
    let long = span(1..=17);
    let again = span(40..=48);
    let actions = vec![
        Action::Step(vec![prompt(9, &[3, 4, 5])]),
        chunk(1, 0, &long),
        Action::Step(vec![decode(9, 3, 6)]),
        chunk(1, 7, &long),
        chunk(1, 5, &long),
        chunk(1, 5, &long),
        Action::Step(vec![decode(9, 4, 7)]),
        // The id starts over with another prompt while the chunk planned for its old one is unclaimed.
        chunk(1, 0, &again),
        Action::Step(vec![decode(9, 5, 8)]),
        chunk(1, 5, &again),
    ];
    for depth in [1, 2, 3] {
        let played = play(Setup::new(depth), &actions);
        assert_eq!(
            played.events,
            vec![
                Event::Tokens(vec![6]),
                Event::Pending(5),
                Event::Tokens(vec![7]),
                Event::Failed(
                    "sequence 1 state is at position 10 but the chunk starts at 7".to_string()
                ),
                Event::Pending(5),
                Event::Failed(
                    "sequence 1 state is at position 10 but the chunk starts at 5".to_string()
                ),
                Event::Tokens(vec![8]),
                Event::Pending(5),
                Event::Tokens(vec![9]),
                Event::Tokens(vec![49]),
            ],
            "depth {depth}"
        );
        let passes = vec![
            span(3..=5),
            span(1..=5),
            vec![6],
            span(6..=10),
            vec![7],
            span(11..=15),
            span(40..=44),
            vec![8],
            span(45..=48),
        ];
        assert_eq!(forwards(&played.ops[0]), passes, "depth {depth}");
        assert_eq!(forwards(&played.ops[1]), passes, "depth {depth}");
    }
}

#[test]
fn a_step_with_a_prompt_row_plans_nothing() {
    let long = span(1..=17);
    let actions = vec![
        Action::Step(vec![prompt(9, &[3, 4, 5])]),
        chunk(1, 0, &long),
        Action::Step(vec![prompt(8, &[20, 21]), decode(9, 3, 6)]),
        chunk(1, 5, &long),
    ];
    for depth in [1, 2, 3] {
        let played = play(Setup::new(depth), &actions);
        assert_eq!(
            played.events,
            vec![
                Event::Tokens(vec![6]),
                Event::Pending(5),
                Event::Tokens(vec![22, 7]),
                Event::Pending(5),
            ],
            "depth {depth}"
        );
        let passes = vec![
            span(3..=5),
            span(1..=5),
            vec![20, 21],
            vec![6],
            span(6..=10),
        ];
        assert_eq!(forwards(&played.ops[0]), passes, "depth {depth}");
        assert_eq!(played.ops[0], played.ops[1], "depth {depth}");
    }
}

#[test]
fn a_planned_chunk_keeps_its_cut_when_the_decoding_sequence_leaves_before_the_engine_asks() {
    let long = span(1..=17);
    let actions = vec![
        Action::Step(vec![prompt(9, &[3, 4, 5])]),
        chunk(1, 0, &long),
        Action::Step(vec![decode(9, 3, 6)]),
        // With nobody decoding the engine's request would be cut at five rows; the chunk was planned at three.
        Action::Release(vec![9]),
        chunk(1, SHARED_CHUNK, &long),
        chunk(1, 2 * SHARED_CHUNK, &long),
        chunk(1, 2 * SHARED_CHUNK + CHUNK, &long),
        chunk(1, 2 * SHARED_CHUNK + 2 * CHUNK, &long),
    ];
    for depth in [1, 2, 3] {
        let played = play(Setup::new(depth).shared(SHARED_CHUNK), &actions);
        assert_eq!(
            played.events,
            vec![
                Event::Tokens(vec![6]),
                Event::Pending(SHARED_CHUNK),
                Event::Tokens(vec![7]),
                Event::Released,
                Event::Pending(SHARED_CHUNK),
                Event::Pending(CHUNK),
                Event::Pending(CHUNK),
                Event::Tokens(vec![18]),
            ],
            "depth {depth}"
        );
        let passes = vec![
            span(3..=5),
            span(1..=3),
            vec![6],
            span(4..=6),
            span(7..=11),
            span(12..=16),
            vec![17],
        ];
        assert_eq!(forwards(&played.ops[0]), passes, "depth {depth}");
        assert_eq!(forwards(&played.ops[1]), passes, "depth {depth}");
    }
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(1).wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    fn draw(&mut self, bound: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % bound as u64) as usize
    }

    fn chance(&mut self, percent: usize) -> bool {
        self.draw(100) < percent
    }
}

#[derive(Clone, Debug)]
struct Arrival {
    id: usize,
    prompt: Vec<u32>,
    max_new: usize,
}

/// What the master engine ships with a step: the requests it admitted and the sequences it cancelled.
#[derive(Clone, Debug, Default)]
struct Frame {
    cancelled: Vec<usize>,
    arrivals: Vec<Arrival>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Prefill,
    Decode,
    Finished,
}

struct Seq {
    arrival: Arrival,
    computed: usize,
    generated: Vec<u32>,
    phase: Phase,
    released: bool,
    cancelled: bool,
}

/// One replica of the engine's step loop (`engine/mod.rs`): free what finished, run a decode step of every decoding
/// sequence, then one chunk of the prompt with the fewest computed tokens.
struct Engine {
    stage: Stage,
    seqs: BTreeMap<usize, Seq>,
    events: Vec<String>,
    /// Chunk requests answered without a pass: the chunk had run ahead.
    claimed: usize,
    /// With the lookahead off, every entry must run exactly its own passes.
    as_before: bool,
}

impl Engine {
    fn new(stage: Stage, setup: Setup) -> Self {
        Self {
            stage,
            seqs: BTreeMap::new(),
            events: Vec::new(),
            claimed: 0,
            as_before: !setup.lookahead.is_on(),
        }
    }

    fn idle(&self) -> bool {
        self.seqs.values().all(|seq| seq.released)
    }

    fn iterate(&mut self, frame: &Frame) {
        for id in &frame.cancelled {
            if let Some(seq) = self.seqs.get_mut(id) {
                if seq.phase != Phase::Finished {
                    seq.phase = Phase::Finished;
                    seq.cancelled = true;
                }
            }
        }
        for arrival in &frame.arrivals {
            self.seqs.insert(
                arrival.id,
                Seq {
                    arrival: arrival.clone(),
                    computed: 0,
                    generated: Vec::new(),
                    phase: Phase::Prefill,
                    released: false,
                    cancelled: false,
                },
            );
        }
        let finished: Vec<usize> = self
            .seqs
            .iter_mut()
            .filter(|(_, seq)| seq.phase == Phase::Finished && !seq.released)
            .map(|(id, seq)| {
                seq.released = true;
                *id
            })
            .collect();
        if !finished.is_empty() {
            let before = self.stage.forward_count();
            self.stage.runner.release(&finished);
            if self.as_before {
                assert_eq!(self.stage.forward_count(), before, "a release ran a pass");
            }
            self.events.push(format!("release {finished:?}"));
        }
        self.decode_step();
        self.prompt_quantum();
    }

    fn decode_step(&mut self) {
        let rows: Vec<StepRow> = self
            .seqs
            .iter()
            .filter(|(_, seq)| seq.phase == Phase::Decode)
            .map(|(&id, seq)| {
                decode(
                    id,
                    seq.arrival.prompt.len() + seq.generated.len() - 1,
                    *seq.generated.last().unwrap(),
                )
            })
            .collect();
        if rows.is_empty() {
            return;
        }
        let before = self.stage.forward_count();
        let out = self.stage.runner.run(&rows, false).unwrap();
        if self.as_before {
            assert_eq!(
                self.stage.forward_count() - before,
                rows.len(),
                "a decode step ran other passes than its rows"
            );
        }
        let tokens = self.stage.settle(out, rows.len());
        for (row, &token) in rows.iter().zip(&tokens) {
            let seq = self.seqs.get_mut(&row.seq_id).unwrap();
            seq.generated.push(token);
            if seq.generated.len() >= seq.arrival.max_new {
                seq.phase = Phase::Finished;
            }
        }
        let ids: Vec<usize> = rows.iter().map(|row| row.seq_id).collect();
        for id in &ids {
            self.check_transcript(*id);
        }
        self.events.push(format!("decode {ids:?} -> {tokens:?}"));
    }

    fn prompt_quantum(&mut self) {
        let picked = self
            .seqs
            .iter()
            .filter(|(_, seq)| seq.phase == Phase::Prefill)
            .min_by_key(|(id, seq)| (seq.computed, **id))
            .map(|(id, _)| *id);
        let Some(id) = picked else {
            return;
        };
        let seq = &self.seqs[&id];
        let request = ChunkRequest {
            seq_id: id,
            start: seq.computed,
            tokens: &seq.arrival.prompt,
            capacity: CAPACITY,
            max_new_remaining: seq.arrival.max_new,
            stop_tokens: &[],
            speculate: true,
        };
        let before = self.stage.forward_count();
        let outcome = self.stage.runner.run_chunk(request, false);
        let ran = self.stage.forward_count() - before;
        let event = match outcome {
            Ok(ChunkOutcome::Waiting) => {
                assert!(!self.as_before || ran == 0, "a waiting prompt ran a pass");
                format!("wait {id}")
            }
            Ok(ChunkOutcome::Pending { processed }) => {
                assert!(!self.as_before || ran == 1, "a chunk ran {ran} passes");
                if !self.stage.tail && ran == 0 {
                    self.claimed += 1;
                }
                self.seqs.get_mut(&id).unwrap().computed += processed;
                format!("chunk {id} +{processed}")
            }
            Ok(ChunkOutcome::Done { processed, output }) => {
                assert!(!self.as_before || ran <= 1, "a last chunk ran {ran} passes");
                let token = self.stage.settle(output, 1)[0];
                let seq = self.seqs.get_mut(&id).unwrap();
                seq.computed += processed;
                seq.generated.push(token);
                seq.phase = if seq.arrival.max_new > 1 {
                    Phase::Decode
                } else {
                    Phase::Finished
                };
                self.check_transcript(id);
                format!("chunk {id} +{processed} -> {token}")
            }
            Err(error) => {
                assert!(!self.as_before || ran == 0, "a refused prompt ran a pass");
                let seq = self.seqs.get_mut(&id).unwrap();
                seq.phase = Phase::Finished;
                seq.cancelled = true;
                format!("fail {id}: {error:#}")
            }
        };
        self.events.push(event);
    }

    // A sequence past its prompt holds, on this stage, the prompt and every token fed back so far, and each token it
    // generated follows from the one before: the stage ran the sequence's passes on the right streams.
    fn check_transcript(&self, id: usize) {
        let seq = &self.seqs[&id];
        let fed = seq.generated.len() - 1;
        let expected: Vec<u32> = seq
            .arrival
            .prompt
            .iter()
            .chain(&seq.generated[..fed])
            .copied()
            .collect();
        let slot = self.stage.runner.states.get(id).unwrap();
        assert_eq!(slot.tokens, expected, "sequence {id}");
        assert_eq!(slot.state.seen, expected, "sequence {id}");
        let mut last = *seq.arrival.prompt.last().unwrap();
        for &token in &seq.generated {
            assert_eq!(token, next_token(last), "sequence {id}");
            last = token;
        }
    }

    fn generated(&self) -> BTreeMap<usize, (Vec<u32>, bool)> {
        self.seqs
            .iter()
            .map(|(id, seq)| (*id, (seq.generated.clone(), seq.cancelled)))
            .collect()
    }
}

const ARRIVAL_ITERATIONS: usize = 48;
const MAX_ITERATIONS: usize = 4000;
const MAX_PROMPT: usize = 36;
const MAX_NEW: usize = 10;
const CANCEL_PERCENT: usize = 12;
const ARRIVAL_PERCENT: usize = 40;
const HIT_ONE_IN: usize = 10;

// Arrivals and cancellations drawn from the seed alone, so the same script can run under different settings.
fn random_frames(seed: u64) -> Vec<Frame> {
    let mut rng = Rng::new(seed);
    let mut next_id = 1;
    (0..ARRIVAL_ITERATIONS)
        .map(|_| {
            let mut frame = Frame::default();
            if next_id > 1 && rng.chance(CANCEL_PERCENT) {
                frame.cancelled.push(1 + rng.draw(next_id - 1));
            }
            if rng.chance(ARRIVAL_PERCENT) {
                let len = 1 + rng.draw(MAX_PROMPT);
                let mut prompt: Vec<u32> = (0..len)
                    .map(|_| 1 + rng.draw(PLAIN_TOKENS) as u32)
                    .collect();
                match rng.draw(HIT_ONE_IN) {
                    0 => prompt[0] = EXACT,
                    1 => prompt[0] = PARTIAL,
                    _ => {}
                }
                frame.arrivals.push(Arrival {
                    id: next_id,
                    prompt,
                    max_new: 1 + rng.draw(MAX_NEW),
                });
                next_id += 1;
            }
            frame
        })
        .collect()
}

struct Replicated {
    events: Vec<String>,
    iterations: usize,
    claimed: usize,
    generated: BTreeMap<usize, (Vec<u32>, bool)>,
}

// A master engine on the first stage and a follower on the last, as in a deployment: the follower runs one iteration per
// frame the master ships. Both must end idle with the same events and the same prefix cache traffic.
fn replicate(setup: Setup, frames: &[Frame]) -> Replicated {
    let (head_link, tail_link) = SlotLink::pair(setup.depth);
    let (ship, shipped) = mpsc::channel::<Frame>();
    let follower = std::thread::spawn(move || {
        let mut engine = Engine::new(Stage::new(1, tail_link, setup), setup);
        for frame in shipped {
            engine.iterate(&frame);
        }
        assert!(engine.idle(), "the follower ended with sequences running");
        (engine.events, engine.stage.ops())
    });
    let mut master = Engine::new(Stage::new(0, head_link, setup), setup);
    let mut iterations = 0;
    let mut frames = frames.iter().cloned();
    loop {
        let frame = match frames.next() {
            Some(frame) => frame,
            None if master.idle() => break,
            None => Frame::default(),
        };
        ship.send(frame.clone()).unwrap();
        master.iterate(&frame);
        iterations += 1;
        assert!(
            iterations < MAX_ITERATIONS,
            "the engines did not finish: {:?}",
            master.events.iter().rev().take(8).collect::<Vec<_>>()
        );
    }
    drop(ship);
    let (follower_events, follower_ops) = follower.join().unwrap();
    assert_eq!(
        master.events, follower_events,
        "both engines saw the same events"
    );
    assert_eq!(
        cache_ops(&master.stage.ops()),
        cache_ops(&follower_ops),
        "both stages touched the prefix cache in the same order"
    );
    Replicated {
        generated: master.generated(),
        events: master.events,
        iterations,
        claimed: master.claimed,
    }
}

#[test]
fn every_middle_chunk_of_a_long_prompt_runs_ahead_while_another_sequence_decodes() {
    const CHUNKS: usize = 12;
    let stream = Arrival {
        id: 1,
        prompt: vec![3, 4, 5],
        max_new: 4 * CHUNKS,
    };
    let long = Arrival {
        id: 2,
        prompt: (0..CHUNKS * CHUNK)
            .map(|i| (i % PLAIN_TOKENS) as u32 + 1)
            .collect(),
        max_new: 2,
    };
    let frames = vec![
        Frame {
            cancelled: Vec::new(),
            arrivals: vec![stream],
        },
        Frame::default(),
        Frame {
            cancelled: Vec::new(),
            arrivals: vec![long],
        },
    ];
    for depth in [1, 2, 3] {
        let on = replicate(Setup::new(depth), &frames);
        assert_eq!(
            on.claimed,
            CHUNKS - 2,
            "depth {depth}: all but the first and the last"
        );
        let off = replicate(Setup::new(depth).off(), &frames);
        assert_eq!(off.claimed, 0, "depth {depth}");
        assert_eq!(on.events, off.events, "depth {depth}");
    }
}

#[test]
fn replicated_engines_with_random_arrivals_cancels_hits_and_a_small_pool_stay_level() {
    const SEEDS: u64 = 120;
    let (mut runs, mut iterations, mut claimed, mut waits, mut fails) = (0, 0, 0, 0, 0);
    for seed in 0..SEEDS {
        let frames = random_frames(seed);
        for depth in [1, 2, 3] {
            // A third of the scripts with a pool of three sequences, a third with smaller chunks while others decode.
            let setup = match seed % 3 {
                0 => Setup::new(depth).pool(3),
                1 => Setup::new(depth).shared(SHARED_CHUNK),
                _ => Setup::new(depth),
            };
            let run = replicate(setup, &frames);
            runs += 1;
            iterations += run.iterations;
            claimed += run.claimed;
            waits += run.events.iter().filter(|e| e.starts_with("wait")).count();
            fails += run.events.iter().filter(|e| e.starts_with("fail")).count();
        }
    }
    println!(
        "{runs} replicated runs, {iterations} iterations, {claimed} chunks run ahead, {waits} pool waits, {fails} refusals"
    );
    assert!(claimed > 1000, "{claimed} chunks ran ahead");
    assert!(waits > 0 && fails > 0, "{waits} waits, {fails} refusals");
}

#[test]
fn switched_off_replicated_engines_run_exactly_the_passes_of_every_entry() {
    const SEEDS: u64 = 45;
    for seed in 0..SEEDS {
        let frames = random_frames(seed);
        let depth = 1 + (seed % 3) as usize;
        let setup = match seed % 3 {
            0 => Setup::new(depth).off().pool(3),
            1 => Setup::new(depth).off().shared(SHARED_CHUNK),
            _ => Setup::new(depth).off(),
        };
        assert_eq!(replicate(setup, &frames).claimed, 0, "seed {seed}");
    }
}

#[test]
fn the_lookahead_changes_when_chunks_run_never_what_a_sequence_generates() {
    const SEEDS: u64 = 45;
    for seed in 0..SEEDS {
        let frames = random_frames(seed);
        let depth = 1 + (seed % 3) as usize;
        let setup = match seed % 2 {
            0 => Setup::new(depth).shared(SHARED_CHUNK),
            _ => Setup::new(depth),
        };
        let on = replicate(setup, &frames).generated;
        let off = replicate(setup.off(), &frames).generated;
        assert_eq!(on.len(), off.len(), "seed {seed}");
        for (id, (tokens, cancelled)) in &on {
            let (before, cancelled_before) = &off[id];
            if *cancelled || *cancelled_before {
                let shared = tokens.len().min(before.len());
                assert_eq!(
                    tokens[..shared],
                    before[..shared],
                    "seed {seed}, sequence {id}"
                );
            } else {
                assert_eq!(tokens, before, "seed {seed}, sequence {id}");
            }
        }
    }
}

// One entry of a stage of the real model; the last stage keeps the logits of every chunk that ended a prompt.
fn act_real(
    runner: &mut Glm5NextRunner<Glm5NextModel>,
    action: &Action,
    tail: bool,
    ended: &mut Vec<Tensor>,
) -> Event {
    match action {
        Action::Release(ids) => {
            runner.release(ids);
            Event::Released
        }
        Action::Step(rows) => {
            let out = runner.run(rows, false).unwrap();
            Event::Tokens(sample(runner, out, rows.len(), tail))
        }
        Action::Chunk {
            seq_id,
            start,
            tokens,
        } => {
            let request = ChunkRequest {
                seq_id: *seq_id,
                start: *start,
                tokens,
                capacity: (tokens.len() + 1).next_multiple_of(CAPACITY),
                max_new_remaining: CAPACITY,
                stop_tokens: &[],
                speculate: true,
            };
            match runner.run_chunk(request, false).unwrap() {
                ChunkOutcome::Waiting => Event::Waiting,
                ChunkOutcome::Pending { processed } => Event::Pending(processed),
                ChunkOutcome::Done { output, .. } => {
                    if let StepOutput::Logits(logits) = &output {
                        ended.push(logits.copy().unwrap());
                    }
                    Event::Tokens(sample(runner, output, 1, tail))
                }
            }
        }
    }
}

#[test]
fn the_real_model_and_its_prefix_cache_stay_level_when_chunks_run_ahead() {
    use crate::models::glm5_next::{
        config::Glm5NextLayerType,
        layer::Glm5NextRoutedExperts,
        model::tests::{stage_tensors, tiny_comm, tiny_config, tiny_tensors, TinyWeights},
    };
    const ROWS: usize = 8;
    const MODEL_LAYERS: usize = 4;
    const TOLERANCE: f32 = 1e-5;

    let dev = Device::Cpu;
    let cfg = tiny_config(vec![
        Glm5NextLayerType::LinearAttention,
        Glm5NextLayerType::MlaAttention,
        Glm5NextLayerType::LinearAttention,
        Glm5NextLayerType::MlaAttention,
    ]);
    let tensors = tiny_tensors(&cfg, &dev, TinyWeights::Random).unwrap();
    let comm = tiny_comm(&dev).unwrap();
    let whole = Glm5NextModel::new(
        &cfg,
        mistralrs_quant::ShardedSafeTensors::wrap(tensors.clone(), DType::F32, dev.clone()),
        &comm,
        DType::F32,
    )
    .unwrap();
    let reference = |tokens: &[u32]| {
        let mut cache = whole.new_cache().unwrap();
        let ids = Tensor::from_vec(tokens.to_vec(), (1, tokens.len()), &dev).unwrap();
        whole
            .forward(&ids, &mut cache)
            .unwrap()
            .reshape((1, cfg.vocab_size))
            .unwrap()
    };
    let max_diff = |a: &Tensor, b: &Tensor| -> f32 {
        (a - b)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap()
    };
    let short: Vec<u32> = (0..5).map(|i| ((i * 3 + 7) % 31 + 1) as u32).collect();
    let long: Vec<u32> = (0..30).map(|i| ((i * 5 + 3) % 31 + 1) as u32).collect();
    let other: Vec<u32> = (0..30).map(|i| ((i * 7 + 2) % 31 + 1) as u32).collect();
    let (ref_long, ref_other) = (reference(&long), reference(&other));
    let actions = vec![
        chunk(9, 0, &short),
        chunk(1, 0, &long),
        Action::Step(vec![decode(9, 5, 11)]),
        chunk(1, ROWS, &long),
        Action::Step(vec![decode(9, 6, 19)]),
        chunk(1, 2 * ROWS, &long),
        Action::Step(vec![decode(9, 7, 4)]),
        chunk(1, 3 * ROWS, &long),
        chunk(2, 0, &other),
        Action::Step(vec![decode(1, 30, 13), decode(9, 8, 21)]),
        chunk(2, ROWS, &other),
        Action::Step(vec![decode(1, 31, 9), decode(9, 9, 25)]),
        // Freed with its third chunk run ahead and unclaimed: both stages must checkpoint all three chunks, or the
        // same prompt below resumes at different positions on the two stages.
        Action::Release(vec![2]),
        chunk(3, 0, &other),
    ];
    for (depth, gpu_cache_mib) in [(1, Some(16)), (2, Some(16)), (3, Some(16)), (2, Some(0))] {
        let runner_cfg = RunnerConfig {
            kv: Glm5NextKvFormat::F16,
            handoff: Glm5NextHandoff::Whole,
            pass_rows: ROWS,
            shared_rows: ROWS,
            depth: NonZeroUsize::new(depth).unwrap(),
            head: Glm5NextHead::Logits,
            decode: Glm5NextDecode::Eager,
            microbatches: Glm5NextMicrobatches::Auto,
            kv_tokens: 8 * CAPACITY,
            gpu_cache_mib,
            ram_cache_mib: 16,
            serve: Glm5NextServeTuning {
                lookahead: Glm5NextSwitch::On,
                ..Glm5NextServeTuning::BASELINE
            },
            spec_k: 0,
        };
        let stage_model = |index: usize| {
            let spec = Glm5NextStageSpec {
                layers: if index == 0 { 0..2 } else { 2..MODEL_LAYERS },
                embed: index == 0,
                head: index == 1,
            };
            let vb = mistralrs_quant::ShardedSafeTensors::wrap(
                stage_tensors(&tensors, &spec),
                DType::F32,
                dev.clone(),
            );
            Glm5NextModel::new_stage(
                &cfg,
                vb,
                &comm,
                DType::F32,
                &Glm5NextRoutedExperts::Stacked,
                &spec,
            )
            .unwrap()
        };
        let handoff_elems = cfg.mhc_expansion_rate * cfg.hidden_size;
        let staged = move |index: usize, model: Glm5NextModel, link: Arc<dyn StageLink>| {
            let mut runner = Glm5NextRunner::new(model, runner_cfg, 0, 1, None);
            let runtime = StageRuntime::new(
                format!("{index}/2:2@test").parse().unwrap(),
                MODEL_LAYERS,
                HandoffSpec::hidden(DType::F32, handoff_elems).unwrap(),
                PipelineSchedule::Lockstep,
                link,
                Device::Cpu,
                0,
            )
            .unwrap();
            runner.attach_stage(runtime).unwrap();
            runner
        };
        let (head_link, tail_link) = SlotLink::pair(depth);
        let (head_model, tail_model) = (stage_model(0), stage_model(1));
        let tail_actions = actions.clone();
        let tail = std::thread::spawn(move || {
            let mut runner = staged(1, tail_model, tail_link);
            let mut ended = Vec::new();
            let events: Vec<Event> = tail_actions
                .iter()
                .map(|action| act_real(&mut runner, action, true, &mut ended))
                .collect();
            (events, ended, runner.prefix_cache().stats())
        });
        let mut head = staged(0, head_model, head_link);
        let mut events = Vec::new();
        for (index, action) in actions.iter().enumerate() {
            events.push(act_real(&mut head, action, false, &mut Vec::new()));
            if index == 2 {
                let slot = head.states.get(1).unwrap();
                assert_eq!(
                    <Glm5NextModel as PassModel>::seqlen(&slot.state),
                    2 * ROWS,
                    "depth {depth}: the first stage ran the second chunk behind the decode step"
                );
            }
        }
        let (tail_events, ended, tail_stats) = tail.join().unwrap();
        assert_eq!(events, tail_events, "depth {depth}");
        for index in [1, 3, 5, 8, 10] {
            assert_eq!(
                events[index],
                Event::Pending(ROWS),
                "depth {depth}, entry {index}"
            );
        }
        assert_eq!(events[12], Event::Released, "depth {depth}");
        assert_eq!(ended.len(), 3, "depth {depth}: three prompts ended");
        assert!(max_diff(&ended[1], &ref_long) < TOLERANCE, "depth {depth}");
        assert!(max_diff(&ended[2], &ref_other) < TOLERANCE, "depth {depth}");
        let stats = head.prefix_cache().stats();
        assert_eq!(stats, tail_stats, "depth {depth}");
        assert_eq!(stats.saved_tokens, 3 * ROWS as u64, "depth {depth}");
        assert_eq!(stats.gpu_hits + stats.host_hits, 1, "depth {depth}");
        assert_eq!(stats.exact_hits, 0, "depth {depth}");
    }
}

#[test]
fn cross_prompt_warm_next_claims_held_streams_without_extra_stage0_forward() {
    const TEST_CHUNK: usize = 512;
    let mut setup = Setup::new(2).off();
    setup.chunk = TEST_CHUNK;
    let (head_link, tail_link) = SlotLink::pair(setup.depth);
    let tokens1: Vec<u32> = (0..TEST_CHUNK).map(|i| (1 + (i % 50)) as u32).collect();
    let total2 = crate::models::glm5_next::drafter::WINDOW + 2 * TEST_CHUNK;
    let tokens2: Vec<u32> = (0..total2).map(|i| (2 + (i % 50)) as u32).collect();
    let cap2 = (tokens2.len() + 1).next_multiple_of(CAPACITY);

    let mut tail_actions = vec![Action::Chunk {
        seq_id: 1,
        start: 0,
        tokens: tokens1.clone(),
    }];
    for start in (0..tokens2.len()).step_by(TEST_CHUNK) {
        tail_actions.push(Action::Chunk {
            seq_id: 2,
            start,
            tokens: tokens2.clone(),
        });
    }
    tail_actions.push(Action::Release(vec![1, 2]));

    let tail = std::thread::spawn(move || {
        let mut stage = Stage::new(1, tail_link, setup);
        let events: Vec<Event> = tail_actions.iter().map(|a| stage.act(a)).collect();
        (events, stage.ops())
    });

    let mut head = Stage::new(0, head_link, setup);
    head.runner.set_next_prefill_hint(Some(NextPrefillHint {
        seq_id: 2,
        tokens: tokens2.clone(),
        capacity: cap2,
    }));

    let mut head_events = Vec::new();
    head_events.push(head.act(&Action::Chunk {
        seq_id: 1,
        start: 0,
        tokens: tokens1,
    }));
    assert!(head.runner.warm_next.is_some());
    let forwards_after_p1 = head.forward_count();
    assert_eq!(forwards_after_p1, 2);

    head_events.push(head.act(&Action::Chunk {
        seq_id: 2,
        start: 0,
        tokens: tokens2.clone(),
    }));
    assert_eq!(head.forward_count(), forwards_after_p1);
    assert!(head.runner.warm_next.is_none());

    for start in (TEST_CHUNK..tokens2.len()).step_by(TEST_CHUNK) {
        head_events.push(head.act(&Action::Chunk {
            seq_id: 2,
            start,
            tokens: tokens2.clone(),
        }));
    }
    head.transcripts(&[1, 2]);
    head_events.push(head.act(&Action::Release(vec![1, 2])));

    let (tail_events, _) = tail.join().unwrap();
    assert_eq!(head_events, tail_events);
    let first_p2_pos = head
        .ops()
        .into_iter()
        .filter(|op| matches!(op, Op::Forward(t) if t == &tokens2[..TEST_CHUNK]))
        .count();
    assert_eq!(first_p2_pos, 1);
}

#[test]
fn cross_prompt_warm_next_discards_on_seq_mismatch_or_prefix_hit() {
    const TEST_CHUNK: usize = 512;
    let mut setup = Setup::new(2).off();
    setup.chunk = TEST_CHUNK;
    let (head_link, tail_link) = SlotLink::pair(setup.depth);
    let tokens1: Vec<u32> = (0..TEST_CHUNK).map(|i| (1 + (i % 50)) as u32).collect();
    let tokens4: Vec<u32> = (0..TEST_CHUNK).map(|i| (4 + (i % 50)) as u32).collect();
    let total_long = crate::models::glm5_next::drafter::WINDOW + 2 * TEST_CHUNK;
    let mut prefix_tokens: Vec<u32> = vec![EXACT];
    prefix_tokens.extend((1..total_long).map(|i| (1 + (i % 50)) as u32));
    let tokens3: Vec<u32> = (0..total_long).map(|i| (3 + (i % 50)) as u32).collect();
    let cap_long = (total_long + 1).next_multiple_of(CAPACITY);

    let mut tail_actions = vec![
        Action::Chunk {
            seq_id: 1,
            start: 0,
            tokens: tokens1.clone(),
        },
        Action::Chunk {
            seq_id: 2,
            start: 0,
            tokens: prefix_tokens.clone(),
        },
        Action::Chunk {
            seq_id: 4,
            start: 0,
            tokens: tokens4.clone(),
        },
    ];
    for start in (0..tokens3.len()).step_by(TEST_CHUNK) {
        tail_actions.push(Action::Chunk {
            seq_id: 3,
            start,
            tokens: tokens3.clone(),
        });
    }
    tail_actions.push(Action::Release(vec![1, 2, 4, 3]));

    let tail = std::thread::spawn(move || {
        let mut stage = Stage::new(1, tail_link, setup);
        tail_actions
            .iter()
            .map(|a| stage.act(a))
            .collect::<Vec<_>>()
    });

    let mut head = Stage::new(0, head_link, setup);
    // Hinted prompt with a prefix hit must not be warmed.
    head.runner.set_next_prefill_hint(Some(NextPrefillHint {
        seq_id: 2,
        tokens: prefix_tokens.clone(),
        capacity: cap_long,
    }));
    let mut head_events = Vec::new();
    head_events.push(head.act(&Action::Chunk {
        seq_id: 1,
        start: 0,
        tokens: tokens1,
    }));
    assert!(head.runner.warm_next.is_none());

    head_events.push(head.act(&Action::Chunk {
        seq_id: 2,
        start: 0,
        tokens: prefix_tokens,
    }));
    assert!(head.runner.warm_next.is_none());

    // Hint unstarted prompt seq 99 before seq 4 finishes so warm_next builds, then launch seq 3.
    head.runner.set_next_prefill_hint(Some(NextPrefillHint {
        seq_id: 99,
        tokens: tokens3.clone(),
        capacity: cap_long,
    }));
    head_events.push(head.act(&Action::Chunk {
        seq_id: 4,
        start: 0,
        tokens: tokens4,
    }));
    assert!(head.runner.warm_next.is_some());

    head_events.push(head.act(&Action::Chunk {
        seq_id: 3,
        start: 0,
        tokens: tokens3.clone(),
    }));
    assert!(head.runner.warm_next.is_none());
    for start in (TEST_CHUNK..tokens3.len()).step_by(TEST_CHUNK) {
        head_events.push(head.act(&Action::Chunk {
            seq_id: 3,
            start,
            tokens: tokens3.clone(),
        }));
    }
    head_events.push(head.act(&Action::Release(vec![1, 2, 4, 3])));

    let tail_events = tail.join().unwrap();
    assert_eq!(head_events, tail_events);
}

#[test]
fn releasing_hinted_sequence_before_start_drops_warm_next_cleanly() {
    const TEST_CHUNK: usize = 512;
    let mut setup = Setup::new(2).off();
    setup.chunk = TEST_CHUNK;
    let (head_link, tail_link) = SlotLink::pair(setup.depth);
    let tokens1: Vec<u32> = (0..TEST_CHUNK).map(|i| (1 + (i % 50)) as u32).collect();
    let total2 = crate::models::glm5_next::drafter::WINDOW + 2 * TEST_CHUNK;
    let tokens2: Vec<u32> = (0..total2).map(|i| (2 + (i % 50)) as u32).collect();
    let cap2 = (tokens2.len() + 1).next_multiple_of(CAPACITY);

    let tail = std::thread::spawn(move || {
        let mut stage = Stage::new(1, tail_link, setup);
        let e1 = stage.act(&Action::Chunk {
            seq_id: 1,
            start: 0,
            tokens: tokens1,
        });
        let e2 = stage.act(&Action::Release(vec![2]));
        let e3 = stage.act(&Action::Release(vec![1]));
        (e1, e2, e3)
    });

    let mut head = Stage::new(0, head_link, setup);
    head.runner.set_next_prefill_hint(Some(NextPrefillHint {
        seq_id: 2,
        tokens: tokens2,
        capacity: cap2,
    }));
    let h1 = head.act(&Action::Chunk {
        seq_id: 1,
        start: 0,
        tokens: (0..TEST_CHUNK).map(|i| (1 + (i % 50)) as u32).collect(),
    });
    assert!(head.runner.warm_next.is_some());

    let h2 = head.act(&Action::Release(vec![2]));
    assert!(head.runner.warm_next.is_none());
    assert!(head.runner.next_prefill_hint.is_none());
    let h3 = head.act(&Action::Release(vec![1]));

    let (t1, t2, t3) = tail.join().unwrap();
    assert_eq!((h1, h2, h3), (t1, t2, t3));
}
