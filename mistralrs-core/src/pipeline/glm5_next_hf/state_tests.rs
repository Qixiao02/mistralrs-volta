//! The runner's reservations, state growth and state reuse, driven the way the engine drives it: sequences decode in
//! one step, one prompt takes one chunk, finished ones are released at the top of the next iteration.

use std::{
    num::NonZeroUsize,
    sync::{Arc, Mutex},
};

use anyhow::{ensure, Result};
use candle_core::{DType, Device, Tensor, D};

use super::{
    inputs::StepRow,
    options::{Glm5NextDecode, Glm5NextHandoff, Glm5NextHead, Glm5NextMicrobatches},
    reserve::generation_cap,
    runner::{
        ChunkOutcome, ChunkRequest, Glm5NextRunner, PassModel, PrefixInit, PrefixSwap,
        RunnerConfig, SpecDrafts, StepOutput, TapInput,
    },
    serve_tuning::{Glm5NextReserve, Glm5NextServeTuning, Glm5NextSwitch},
    state_pool::StateOps,
};
use crate::{
    models::glm5_next::{
        stage::{Glm5NextHeadMode, Glm5NextStageIn, Glm5NextStageOut, Glm5NextStageSpec},
        Glm5NextKvFormat,
    },
    pipeline_parallel::{
        HandoffSpec, LoopbackLink, PipelineSchedule, RowOutcome, StageLink, StageRuntime,
    },
};

const VOCAB: usize = 16;
const STREAMS: usize = 4;
const HIDDEN: usize = 1;
const LAYERS: usize = 4;
const CHUNK: usize = 5;
const MODEL_LEN: usize = 262_400;
const MODEL_CEILING: usize = 263_168;
const DEFAULT_POOL: usize = 964_146;
const NEVER: usize = usize::MAX;
const MAX_ITERATIONS: usize = 20_000;
const BYTES_PER_SWAPPED_POS: usize = 64;

/// What the model did to a state, or was told about the pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Op {
    Built {
        capacity: usize,
    },
    Recycled {
        capacity: usize,
    },
    Grown {
        from: usize,
        to: usize,
    },
    Hibernated {
        capacity: usize,
        seqlen: usize,
    },
    Resumed {
        capacity: usize,
        seqlen: usize,
    },
    DroppedHibernated {
        seqlen: usize,
    },
    /// The positions and state slots the prefix cache has to leave alone.
    Synced {
        held: usize,
        slots: usize,
    },
}

type Ops = Arc<Mutex<Vec<Op>>>;

struct FakeCache {
    capacity: usize,
    seqlen: usize,
    seen: Vec<u32>,
}

struct FakeHibernated {
    seqlen: usize,
    seen: Vec<u32>,
    bytes: usize,
}

#[derive(Default)]
struct FakeSwapCache {
    enabled: bool,
    swap_bytes: usize,
}

impl PrefixSwap<FakeCache> for FakeSwapCache {
    type Hibernated = FakeHibernated;

    fn can_hibernate(&self) -> bool {
        self.enabled
    }

    fn hibernate(&mut self, state: &FakeCache) -> Result<FakeHibernated> {
        ensure!(self.enabled, "swap cache is disabled");
        let bytes = state.seqlen.max(1) * BYTES_PER_SWAPPED_POS;
        self.swap_bytes += bytes;
        Ok(FakeHibernated {
            seqlen: state.seqlen,
            seen: state.seen.clone(),
            bytes,
        })
    }

    fn resume(
        &mut self,
        hibernated: FakeHibernated,
        capacity: usize,
        state: &mut FakeCache,
    ) -> Result<()> {
        ensure!(self.enabled, "swap cache is disabled");
        ensure!(
            hibernated.seqlen <= capacity && capacity <= state.capacity,
            "hibernated seqlen {} does not fit target {capacity} / state {}",
            hibernated.seqlen,
            state.capacity
        );
        self.swap_bytes = self.swap_bytes.saturating_sub(hibernated.bytes);
        state.seqlen = hibernated.seqlen;
        state.seen = hibernated.seen;
        Ok(())
    }

    fn drop_hibernated(&mut self, hibernated: FakeHibernated) {
        self.swap_bytes = self.swap_bytes.saturating_sub(hibernated.bytes);
    }

    fn hibernated_seqlen(hibernated: &FakeHibernated) -> usize {
        hibernated.seqlen
    }

    fn hibernated_host_bytes(hibernated: &FakeHibernated) -> usize {
        hibernated.bytes
    }

    fn swap_host_bytes(&self) -> usize {
        self.swap_bytes
    }
}

struct FakeModel {
    spec: Glm5NextStageSpec,
    device: Device,
    share: NonZeroUsize,
    keeps_states: bool,
    ops: Ops,
}

impl FakeModel {
    fn whole(ops: &Ops) -> Self {
        Self {
            spec: Glm5NextStageSpec {
                layers: 0..LAYERS,
                embed: true,
                head: true,
            },
            device: Device::Cpu,
            share: NonZeroUsize::MIN,
            keeps_states: true,
            ops: Arc::clone(ops),
        }
    }

    fn stage(index: usize, ops: &Ops) -> Self {
        Self {
            spec: Glm5NextStageSpec {
                layers: if index == 0 { 0..2 } else { 2..LAYERS },
                embed: index == 0,
                head: index == 1,
            },
            ..Self::whole(ops)
        }
    }

    fn record(&self, op: Op) {
        self.ops.lock().unwrap().push(op);
    }
}

impl StateOps<FakeCache> for FakeModel {
    fn recycle(&self, state: &mut FakeCache) -> Result<()> {
        state.seqlen = 0;
        state.seen.clear();
        self.record(Op::Recycled {
            capacity: state.capacity,
        });
        Ok(())
    }

    fn grow(&self, state: &mut FakeCache, capacity: usize) -> Result<()> {
        ensure!(
            capacity > state.capacity,
            "a state of {} positions does not grow to {capacity}",
            state.capacity
        );
        self.record(Op::Grown {
            from: state.capacity,
            to: capacity,
        });
        state.capacity = capacity;
        Ok(())
    }

    fn grow_share(&self) -> NonZeroUsize {
        self.share
    }
}

impl PassModel for FakeModel {
    type Cache = FakeCache;
    type PrefixCache = FakeSwapCache;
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

    fn new_cache(&self, capacity: usize, _kv: Glm5NextKvFormat) -> Result<FakeCache> {
        self.record(Op::Built { capacity });
        Ok(FakeCache {
            capacity,
            seqlen: 0,
            seen: Vec::new(),
        })
    }

    fn new_spec_state(&self) -> Result<()> {
        Ok(())
    }

    fn new_prefix_cache(&self, cfg: &RunnerConfig, _init: PrefixInit) -> FakeSwapCache {
        FakeSwapCache {
            enabled: cfg.ram_cache_mib > 0,
            swap_bytes: 0,
        }
    }

    fn sync_active_slots(
        &self,
        _prefix_cache: &mut FakeSwapCache,
        held: usize,
        slots: usize,
    ) -> Result<()> {
        self.record(Op::Synced { held, slots });
        Ok(())
    }

    fn hibernate_slot(
        &self,
        prefix_cache: &mut FakeSwapCache,
        state: &FakeCache,
    ) -> Result<FakeHibernated> {
        let hib = prefix_cache.hibernate(state)?;
        self.record(Op::Hibernated {
            capacity: state.capacity,
            seqlen: hib.seqlen,
        });
        Ok(hib)
    }

    fn resume_hibernated_slot(
        &self,
        prefix_cache: &mut FakeSwapCache,
        hibernated: FakeHibernated,
        capacity: usize,
        state: &mut FakeCache,
    ) -> Result<()> {
        let seqlen = hibernated.seqlen;
        prefix_cache.resume(hibernated, capacity, state)?;
        self.record(Op::Resumed { capacity, seqlen });
        Ok(())
    }

    fn drop_hibernated_slot(&self, prefix_cache: &mut FakeSwapCache, hibernated: FakeHibernated) {
        let seqlen = hibernated.seqlen;
        prefix_cache.drop_hibernated(hibernated);
        self.record(Op::DroppedHibernated { seqlen });
    }

    fn seqlen(cache: &FakeCache) -> usize {
        cache.seqlen
    }

    fn chunk_rows(_cache: &FakeCache) -> usize {
        CHUNK
    }

    // The embedding spreads each token over the streams; the head predicts the last token plus one. A state takes no
    // position past its capacity, as the device cache would not.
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
        ensure!(
            cache.seen.len() == cache.seqlen,
            "cache seen length {} diverged from seqlen {}",
            cache.seen.len(),
            cache.seqlen
        );
        ensure!(
            cache.seqlen + tokens.len() <= cache.capacity,
            "a state of {} positions was asked for position {}",
            cache.capacity,
            cache.seqlen + tokens.len() - 1
        );
        cache.seqlen += tokens.len();
        cache.seen.extend_from_slice(&tokens);
        if !self.spec.head {
            return Ok(Glm5NextStageOut::Streams(streams));
        }
        let next = (tokens.last().copied().unwrap_or(0) as usize + 1) % VOCAB;
        let mut logits = vec![0f32; VOCAB];
        logits[next] = 1.0;
        Ok(Glm5NextStageOut::Logits(Tensor::from_vec(
            logits,
            (1, 1, VOCAB),
            &self.device,
        )?))
    }

    fn state_ops(&self) -> Option<&dyn StateOps<FakeCache>> {
        self.keeps_states
            .then_some(self as &dyn StateOps<FakeCache>)
    }
}

fn config(serve: Glm5NextServeTuning, kv_tokens: usize) -> RunnerConfig {
    RunnerConfig {
        kv: Glm5NextKvFormat::default(),
        handoff: Glm5NextHandoff::Whole,
        pass_rows: 4096,
        shared_rows: 4096,
        depth: NonZeroUsize::new(2).unwrap(),
        head: Glm5NextHead::Logits,
        decode: Glm5NextDecode::Eager,
        microbatches: Glm5NextMicrobatches::Auto,
        kv_tokens,
        gpu_cache_mib: None,
        ram_cache_mib: 0,
        serve,
        spec_k: 0,
    }
}

// States of 1024 positions that grow by 1024 and are dropped when their sequence ends.
fn growing() -> Glm5NextServeTuning {
    Glm5NextServeTuning {
        reserve: Glm5NextReserve::Tokens(NonZeroUsize::MIN),
        state_reuse: Glm5NextSwitch::Off,
        ..Glm5NextServeTuning::default()
    }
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

fn sampled(token: u32) -> RowOutcome {
    RowOutcome::Sampled(crate::sampler::Logprobs {
        token,
        logprob: 0.0,
        bytes: None,
        top_logprobs: None,
    })
}

#[derive(Clone)]
struct Request {
    id: usize,
    /// The iteration it arrives in.
    at: usize,
    prompt: Vec<u32>,
    max_tokens: Option<usize>,
    /// The model answers with the end of sequence as this generated token.
    eos_after: usize,
}

fn request(id: usize, at: usize, prompt_len: usize, eos_after: usize) -> Request {
    Request {
        id,
        at,
        prompt: (0..prompt_len).map(|at| (at % VOCAB) as u32).collect(),
        max_tokens: None,
        eos_after,
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum End {
    Eos,
    Length,
    ModelLength,
    Refused(String),
}

// The engine's view of a sequence.
struct Seq {
    request: Request,
    tokens: Vec<u32>,
    computed: usize,
    max_len: Option<usize>,
    decoding: bool,
    end: Option<End>,
    released: bool,
}

impl Seq {
    fn generated(&self) -> usize {
        self.tokens.len() - self.request.prompt.len()
    }

    fn max_generation(&self, max_seq_len: usize) -> usize {
        self.max_len.unwrap_or(max_seq_len)
    }

    // The engine's stop rules, in its order, before it adds the token.
    fn take(&mut self, token: u32, max_seq_len: usize) {
        let generated = self.generated() + 1;
        self.end = if generated >= self.request.eos_after {
            Some(End::Eos)
        } else if self.max_len.is_some_and(|max| generated >= max) {
            Some(End::Length)
        } else if self.tokens.len() >= max_seq_len {
            Some(End::ModelLength)
        } else {
            None
        };
        self.tokens.push(token);
    }
}

// One process's engine and runner. A decode row is built as `inputs.rs` builds it: a capped sequence takes its
// generation cap first, and the row carries the sequence's ceiling.
struct Sim {
    runner: Glm5NextRunner<FakeModel>,
    tail: bool,
    max_seq_len: usize,
    arrivals: Vec<Request>,
    seqs: Vec<Seq>,
    log: Vec<String>,
    most_live: usize,
    most_used: usize,
}

impl Sim {
    fn whole(serve: Glm5NextServeTuning, kv_tokens: usize, max_seq_len: usize, ops: &Ops) -> Self {
        let runner =
            Glm5NextRunner::new(FakeModel::whole(ops), config(serve, kv_tokens), 0, 1, None);
        Self::over(runner, false, max_seq_len)
    }

    fn over(runner: Glm5NextRunner<FakeModel>, tail: bool, max_seq_len: usize) -> Self {
        Self {
            runner,
            tail,
            max_seq_len,
            arrivals: Vec::new(),
            seqs: Vec::new(),
            log: Vec::new(),
            most_live: 0,
            most_used: 0,
        }
    }

    // The tokens of a step: this process's argmax, or, between stages, what the last stage published.
    fn tokens(&self, out: StepOutput, rows: usize) -> Vec<u32> {
        let Some(runtime) = self.runner.stage() else {
            let StepOutput::Logits(logits) = out else {
                panic!("the whole model has the head");
            };
            return argmax_rows(&logits);
        };
        let outcomes = if self.tail {
            let StepOutput::Logits(logits) = out else {
                panic!("the last stage has the head");
            };
            let tokens = argmax_rows(&logits);
            runtime
                .exchange_outcomes(rows, || tokens.iter().map(|&t| sampled(t)).collect())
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

    fn release_finished(&mut self) {
        let finished: Vec<usize> = self
            .seqs
            .iter_mut()
            .filter(|seq| seq.end.is_some() && !seq.released)
            .map(|seq| {
                seq.released = true;
                seq.request.id
            })
            .collect();
        if !finished.is_empty() {
            self.runner.release(&finished);
            self.log.push(format!("release {finished:?}"));
        }
    }

    fn decode_step(&mut self) {
        let (policy, caps) = (self.runner.reserve_policy(), self.runner.length_caps());
        let max_seq_len = self.max_seq_len;
        let mut stepping = Vec::new();
        let mut rows = Vec::new();
        for (at, seq) in self.seqs.iter_mut().enumerate() {
            if !seq.decoding || seq.end.is_some() {
                continue;
            }
            let prompt_len = seq.request.prompt.len();
            if let Some(capacity) = caps.capacity(seq.request.id) {
                let cap = generation_cap(capacity, prompt_len);
                seq.max_len = Some(seq.max_len.map_or(cap, |max| max.min(cap)));
            }
            stepping.push(at);
            let max_gen = seq.max_generation(max_seq_len);
            let max_new_remaining = max_gen.saturating_sub(seq.generated());
            rows.push(StepRow {
                seq_id: seq.request.id,
                prompt: false,
                start: seq.tokens.len() - 1,
                tokens: vec![*seq.tokens.last().unwrap()],
                capacity: policy.ceiling(prompt_len, max_gen, max_seq_len),
                max_new_remaining,
                stop_tokens: Vec::new(),
                can_lookahead: true,
                speculate: true,
                microbatch_sample: None,
            });
        }
        if rows.is_empty() {
            return;
        }
        let ids: Vec<usize> = rows.iter().map(|row| row.seq_id).collect();
        match self.runner.run(&rows, false) {
            Ok(out) => {
                let tokens = self.tokens(out, rows.len());
                for (&at, &token) in std::iter::zip(&stepping, &tokens) {
                    self.seqs[at].take(token, max_seq_len);
                }
                self.log.push(format!("step {ids:?} {tokens:?}"));
            }
            Err(error) => {
                for &at in &stepping {
                    self.seqs[at].end = Some(End::Refused(format!("{error:#}")));
                }
                self.log.push(format!("step {ids:?} failed: {error:#}"));
            }
        }
    }

    // The engine gives one chunk to the prompt with the fewest computed tokens.
    fn prompt_quantum(&mut self) {
        let policy = self.runner.reserve_policy();
        let max_seq_len = self.max_seq_len;
        let Some(at) = (0..self.seqs.len())
            .filter(|&at| !self.seqs[at].decoding && self.seqs[at].end.is_none())
            .min_by_key(|&at| (self.seqs[at].computed, self.seqs[at].request.id))
        else {
            return;
        };
        let (id, start) = (self.seqs[at].request.id, self.seqs[at].computed);
        let max_gen = self.seqs[at].max_generation(max_seq_len);
        let capacity = policy.initial(self.seqs[at].request.prompt.len(), max_gen, max_seq_len);
        let outcome = self.runner.run_chunk(
            ChunkRequest {
                seq_id: id,
                start,
                tokens: &self.seqs[at].request.prompt,
                capacity,
                max_new_remaining: max_gen,
                stop_tokens: &[],
                speculate: true,
            },
            false,
        );
        match outcome {
            Ok(ChunkOutcome::Waiting) => self.log.push(format!("chunk {id} waits")),
            Ok(ChunkOutcome::Pending { processed }) => {
                self.seqs[at].computed += processed;
                self.log.push(format!("chunk {id} +{processed}"));
            }
            Ok(ChunkOutcome::Done { processed, output }) => {
                let token = self.tokens(output, 1)[0];
                let seq = &mut self.seqs[at];
                seq.computed += processed;
                seq.decoding = true;
                seq.take(token, max_seq_len);
                self.log.push(format!("chunk {id} +{processed} {token}"));
            }
            Err(error) => {
                self.seqs[at].end = Some(End::Refused(format!("{error:#}")));
                self.log.push(format!("chunk {id} failed: {error:#}"));
            }
        }
    }

    fn run(&mut self, mut requests: Vec<Request>) {
        requests.sort_by_key(|request| request.at);
        self.arrivals = requests;
        for iteration in 0..MAX_ITERATIONS {
            self.release_finished();
            while self
                .arrivals
                .first()
                .is_some_and(|next| next.at <= iteration)
            {
                let request = self.arrivals.remove(0);
                self.seqs.push(Seq {
                    tokens: request.prompt.clone(),
                    max_len: request.max_tokens,
                    request,
                    computed: 0,
                    decoding: false,
                    end: None,
                    released: false,
                });
            }
            if self.arrivals.is_empty() && self.seqs.iter().all(|seq| seq.released) {
                return;
            }
            self.decode_step();
            self.prompt_quantum();
            self.most_live = self.most_live.max(self.runner.live_states());
            self.most_used = self.most_used.max(self.runner.used_positions());
        }
        panic!("the sequences did not end in {MAX_ITERATIONS} iterations");
    }

    // How each sequence ended and how many tokens it generated, by id.
    fn ends(&self) -> Vec<(usize, End, usize)> {
        let mut ends: Vec<(usize, End, usize)> = self
            .seqs
            .iter()
            .map(|seq| (seq.request.id, seq.end.clone().unwrap(), seq.generated()))
            .collect();
        ends.sort_by_key(|end| end.0);
        ends
    }
}

fn state_ops(ops: &Ops) -> Vec<Op> {
    let ops = ops.lock().unwrap();
    ops.iter()
        .copied()
        .filter(|op| !matches!(op, Op::Synced { .. }))
        .collect()
}

fn staged_runner(
    index: usize,
    link: Arc<dyn StageLink>,
    config: RunnerConfig,
    ops: &Ops,
) -> Glm5NextRunner<FakeModel> {
    let mut runner = Glm5NextRunner::new(FakeModel::stage(index, ops), config, 0, 1, None);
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
    runner
}

struct Staged {
    log: Vec<String>,
    ops: Vec<Op>,
    ends: Vec<(usize, End, usize)>,
}

// Both stages run the same engine over the same requests, the first as a mirror and the last as the sampler.
fn two_stages(config: RunnerConfig, max_seq_len: usize, requests: Vec<Request>) -> [Staged; 2] {
    let (head_link, tail_link) = LoopbackLink::pair();
    let play = move |index: usize, link: Arc<dyn StageLink>, requests: Vec<Request>| {
        let ops = Ops::default();
        let mut sim = Sim::over(
            staged_runner(index, link, config, &ops),
            index == 1,
            max_seq_len,
        );
        sim.run(requests);
        let ops = ops.lock().unwrap().clone();
        Staged {
            log: sim.log.clone(),
            ops,
            ends: sim.ends(),
        }
    };
    let tail_requests = requests.clone();
    let tail = std::thread::spawn(move || play(1, tail_link, tail_requests));
    let head = play(0, head_link, requests);
    [head, tail.join().unwrap()]
}

#[test]
fn eight_requests_without_max_tokens_run_together_where_three_full_reservations_fit() {
    let requests: Vec<Request> = (1..=8).map(|id| request(id, 0, 7, 6)).collect();

    let ops = Ops::default();
    let mut baseline = Sim::whole(Glm5NextServeTuning::BASELINE, DEFAULT_POOL, MODEL_LEN, &ops);
    baseline.run(requests.clone());
    let ends = baseline.ends();
    let finished = ends.iter().filter(|end| end.1 == End::Eos).count();
    let refused = ends
        .iter()
        .filter(|end| matches!(&end.1, End::Refused(why) if why.contains("still being prefilled")))
        .count();
    assert_eq!((finished, refused), (3, 5));
    assert_eq!(baseline.most_used, 3 * MODEL_CEILING);

    let ops = Ops::default();
    let mut sim = Sim::whole(
        Glm5NextServeTuning::default(),
        DEFAULT_POOL,
        MODEL_LEN,
        &ops,
    );
    sim.run(requests);
    assert_eq!(
        sim.ends(),
        (1..=8).map(|id| (id, End::Eos, 6)).collect::<Vec<_>>()
    );
    assert_eq!((sim.most_live, sim.most_used), (8, 8 * 8192));
    assert_eq!(state_ops(&ops), vec![Op::Built { capacity: 8192 }; 8]);
    // Two idle states keep their graphs, the newest ones.
    assert_eq!(
        (sim.runner.idle_states(), sim.runner.used_positions()),
        (2, 2 * 8192)
    );
}

#[test]
fn a_state_that_fills_up_grows_and_its_sequence_goes_on() {
    let ops = Ops::default();
    let mut sim = Sim::whole(growing(), DEFAULT_POOL, MODEL_LEN, &ops);
    sim.run(vec![request(1, 0, 7, 3000)]);
    assert_eq!(sim.ends(), vec![(1, End::Eos, 3000)]);
    assert_eq!(
        state_ops(&ops),
        vec![
            Op::Built { capacity: 1024 },
            Op::Grown {
                from: 1024,
                to: 2048
            },
            Op::Grown {
                from: 2048,
                to: 4096
            },
        ]
    );
    // While the 2048 positions moved, the prefix cache was told of them on top of the 4096.
    assert!(ops.lock().unwrap().contains(&Op::Synced {
        held: 4096 + 2048,
        slots: 1
    }));
    assert_eq!(sim.most_used, 4096);
    assert_eq!(
        (sim.runner.idle_states(), sim.runner.used_positions()),
        (0, 0)
    );
}

#[test]
fn the_default_reserve_grows_past_4096_generated_tokens_and_the_state_is_kept() {
    let ops = Ops::default();
    let mut sim = Sim::whole(
        Glm5NextServeTuning::default(),
        DEFAULT_POOL,
        MODEL_LEN,
        &ops,
    );
    sim.run(vec![request(1, 0, 100, 9000)]);
    assert_eq!(sim.ends(), vec![(1, End::Eos, 9000)]);
    assert_eq!(
        state_ops(&ops),
        vec![
            Op::Built { capacity: 8192 },
            Op::Grown {
                from: 8192,
                to: 12_288
            },
        ]
    );
    assert_eq!(
        (sim.runner.idle_states(), sim.runner.used_positions()),
        (1, 12_288)
    );
}

#[test]
fn a_max_tokens_is_reserved_whole_and_never_grows() {
    let ops = Ops::default();
    let mut sim = Sim::whole(growing(), DEFAULT_POOL, MODEL_LEN, &ops);
    let bounded = Request {
        max_tokens: Some(2041),
        ..request(1, 0, 7, NEVER)
    };
    sim.run(vec![bounded]);
    assert_eq!(sim.ends(), vec![(1, End::Length, 2041)]);
    assert_eq!(state_ops(&ops), vec![Op::Built { capacity: 2048 }]);
}

// The pool is full when the first sequence wants to grow: 1024 for it, 3072 for the request with a max_tokens.
fn full_pool_requests() -> Vec<Request> {
    let bounded = Request {
        max_tokens: Some(3000),
        ..request(2, 0, 7, 1500)
    };
    vec![request(1, 0, 7, NEVER), bounded]
}

#[test]
fn a_state_the_pool_cannot_grow_ends_its_sequence_by_length_and_no_other() {
    let ops = Ops::default();
    let mut sim = Sim::whole(growing(), 4096, 4096, &ops);
    sim.run(full_pool_requests());
    // 1024 positions take a prompt of 7 and 1017 fed tokens; the 1018th is sampled and ends the sequence.
    assert_eq!(
        sim.ends(),
        vec![(1, End::Length, 1018), (2, End::Eos, 1500)]
    );
    assert_eq!(
        state_ops(&ops),
        vec![Op::Built { capacity: 1024 }, Op::Built { capacity: 3072 }]
    );
    assert_eq!(sim.most_used, 4096);
}

#[test]
fn the_pool_grows_the_state_once_the_other_sequence_left() {
    let ops = Ops::default();
    let mut sim = Sim::whole(growing(), 4096, 4096, &ops);
    let mut requests = full_pool_requests();
    requests[0].eos_after = 2000;
    requests[1].eos_after = 300;
    sim.run(requests);
    assert_eq!(sim.ends(), vec![(1, End::Eos, 2000), (2, End::Eos, 300)]);
    assert!(state_ops(&ops).contains(&Op::Grown {
        from: 1024,
        to: 2048
    }));
}

#[test]
fn without_growth_a_request_without_max_tokens_ends_at_its_reserve() {
    let ops = Ops::default();
    let serve = Glm5NextServeTuning {
        grow: Glm5NextSwitch::Off,
        ..growing()
    };
    let mut sim = Sim::whole(serve, DEFAULT_POOL, MODEL_LEN, &ops);
    sim.run(vec![request(1, 0, 7, NEVER)]);
    assert_eq!(sim.ends(), vec![(1, End::Length, 1018)]);
    assert_eq!(state_ops(&ops), vec![Op::Built { capacity: 1024 }]);
}

#[test]
fn the_smallest_reserve_still_ends_its_sequence_before_the_state_overruns() {
    let ops = Ops::default();
    let mut sim = Sim::whole(growing(), 1024, 4096, &ops);
    sim.run(vec![request(1, 0, 1022, NEVER)]);
    // The first decode step is refused more room; the next one, the state's last position, ends the sequence.
    assert_eq!(sim.ends(), vec![(1, End::Length, 3)]);
    assert_eq!(state_ops(&ops), vec![Op::Built { capacity: 1024 }]);
}

#[test]
fn a_model_that_cannot_keep_or_grow_states_drops_them_and_caps_its_sequences() {
    let ops = Ops::default();
    let model = FakeModel {
        keeps_states: false,
        ..FakeModel::whole(&ops)
    };
    let runner = Glm5NextRunner::new(
        model,
        config(Glm5NextServeTuning::default(), DEFAULT_POOL),
        0,
        1,
        None,
    );
    let mut sim = Sim::over(runner, false, MODEL_LEN);
    sim.run(vec![request(1, 0, 7, 4), request(2, 40, 7, NEVER)]);
    assert_eq!(sim.ends(), vec![(1, End::Eos, 4), (2, End::Length, 8186)]);
    assert_eq!(state_ops(&ops), vec![Op::Built { capacity: 8192 }; 2]);
    assert_eq!(sim.runner.idle_states(), 0);
}

#[test]
fn the_next_sequence_of_a_capacity_gets_the_finished_state_emptied() {
    let requests = vec![
        request(1, 0, 7, 4),
        request(2, 40, 9, 5),
        request(3, 80, 4100, 3),
        request(4, 1000, 12, 2),
    ];
    let ops = Ops::default();
    let mut sim = Sim::whole(
        Glm5NextServeTuning::default(),
        DEFAULT_POOL,
        MODEL_LEN,
        &ops,
    );
    sim.run(requests.clone());
    assert_eq!(
        state_ops(&ops),
        vec![
            Op::Built { capacity: 8192 },
            Op::Recycled { capacity: 8192 },
            Op::Built { capacity: 12_288 },
            Op::Built { capacity: 8192 },
        ]
    );
    // One sequence was live at a time, so one state is kept: the last one.
    assert_eq!((sim.most_live, sim.runner.idle_states()), (1, 1));
    assert_eq!(sim.runner.used_positions(), 8192);

    let fresh_ops = Ops::default();
    let serve = Glm5NextServeTuning {
        state_reuse: Glm5NextSwitch::Off,
        ..Glm5NextServeTuning::default()
    };
    let mut fresh = Sim::whole(serve, DEFAULT_POOL, MODEL_LEN, &fresh_ops);
    fresh.run(requests);
    assert_eq!(sim.ends(), fresh.ends());
    let tokens = |sim: &Sim| -> Vec<Vec<u32>> {
        sim.seqs
            .iter()
            .map(|seq| seq.tokens[seq.request.prompt.len()..].to_vec())
            .collect()
    };
    assert_eq!(tokens(&sim), tokens(&fresh));
    assert_eq!(fresh.runner.idle_states(), 0);
}

#[test]
fn idle_states_count_as_held_for_the_prefix_cache_and_make_way_for_a_large_sequence() {
    const POOL: usize = 131_072;
    let ops = Ops::default();
    let mut sim = Sim::whole(Glm5NextServeTuning::default(), POOL, POOL, &ops);
    let large = Request {
        max_tokens: Some(126_000),
        ..request(3, 100, 7, 3)
    };
    sim.run(vec![request(1, 0, 7, 3), request(2, 0, 7, 9), large]);
    assert_eq!(sim.most_live, 2);
    let ops = ops.lock().unwrap().clone();
    // The first state is parked while the second sequence still runs, the second takes its place in the sixteenth.
    assert!(ops.contains(&Op::Synced {
        held: 2 * 8192,
        slots: 2
    }));
    assert!(ops.contains(&Op::Synced {
        held: 8192,
        slots: 1
    }));
    let large_at = ops
        .iter()
        .position(|op| *op == Op::Built { capacity: 126_976 })
        .unwrap();
    // The large sequence takes all but 4096 positions: the idle state left before its state was built.
    assert_eq!(
        ops[large_at - 1],
        Op::Synced {
            held: 126_976,
            slots: 1
        }
    );
    assert_eq!(sim.most_used, 126_976);
    assert_eq!(
        (sim.runner.idle_states(), sim.runner.used_positions()),
        (0, 0)
    );
}

#[test]
fn with_every_switch_off_the_model_sees_what_it_saw_before() {
    let ops = Ops::default();
    let mut sim = Sim::whole(Glm5NextServeTuning::BASELINE, DEFAULT_POOL, MODEL_LEN, &ops);
    sim.run(vec![request(1, 0, 7, 3), request(2, 40, 7, 3)]);
    let once = [
        Op::Synced {
            held: MODEL_CEILING,
            slots: 1,
        },
        Op::Built {
            capacity: MODEL_CEILING,
        },
        Op::Synced { held: 0, slots: 0 },
    ];
    assert_eq!(*ops.lock().unwrap(), [once, once].concat());

    let ops = Ops::default();
    let mut sim = Sim::whole(
        Glm5NextServeTuning::default(),
        DEFAULT_POOL,
        MODEL_LEN,
        &ops,
    );
    sim.run(vec![request(1, 0, 7, 3), request(2, 40, 7, 3)]);
    let kept = Op::Synced {
        held: 8192,
        slots: 1,
    };
    assert_eq!(
        *ops.lock().unwrap(),
        vec![
            kept,
            Op::Built { capacity: 8192 },
            kept,
            kept,
            Op::Recycled { capacity: 8192 },
            kept,
        ]
    );
}

#[test]
fn a_decode_row_without_a_ceiling_neither_grows_nor_caps_its_state() {
    let ops = Ops::default();
    let mut runner = Glm5NextRunner::new(
        FakeModel::whole(&ops),
        config(Glm5NextServeTuning::default(), DEFAULT_POOL),
        0,
        1,
        None,
    );
    let row = |prompt: bool, start: usize, tokens: &[u32], capacity: usize| StepRow {
        seq_id: 1,
        prompt,
        start,
        tokens: tokens.to_vec(),
        capacity,
        max_new_remaining: MODEL_LEN,
        stop_tokens: Vec::new(),
        can_lookahead: true,
        speculate: true,
        microbatch_sample: None,
    };
    runner.run(&[row(true, 0, &[1, 2, 3], 8)], false).unwrap();
    for start in 3..8 {
        runner.run(&[row(false, start, &[4], 0)], false).unwrap();
    }
    assert_eq!(runner.capacity_of(1), Some(8));
    assert_eq!(runner.length_caps().capacity(1), None);
    let error = runner.run(&[row(false, 8, &[4], 0)], false).err().unwrap();
    assert!(error.to_string().contains("position 8 of 8"), "{error}");

    runner.release(&[1]);
    runner.run(&[row(true, 0, &[1, 2, 3], 8)], false).unwrap();
    for start in 3..6 {
        runner.run(&[row(false, start, &[4], 20)], false).unwrap();
    }
    assert_eq!(runner.capacity_of(1), Some(8));
    runner.run(&[row(false, 6, &[4], 20)], false).unwrap();
    assert_eq!(runner.capacity_of(1), Some(20));
    assert_eq!(runner.used_positions(), 20);
}

#[test]
fn both_stages_grow_cap_and_reuse_the_same_states_in_the_same_steps() {
    let [head, tail] = two_stages(config(growing(), 4096), 4096, full_pool_requests());
    assert_eq!(head.log, tail.log);
    assert_eq!(head.ops, tail.ops);
    assert_eq!(head.ends, vec![(1, End::Length, 1018), (2, End::Eos, 1500)]);
    assert_eq!(head.ends, tail.ends);

    let mut requests = full_pool_requests();
    requests[0].eos_after = 2000;
    requests[1].eos_after = 300;
    let [head, tail] = two_stages(config(growing(), 4096), 4096, requests);
    assert_eq!(head.log, tail.log);
    assert_eq!(head.ops, tail.ops);
    assert_eq!(head.ends, vec![(1, End::Eos, 2000), (2, End::Eos, 300)]);
    assert!(head.ops.contains(&Op::Grown {
        from: 1024,
        to: 2048
    }));

    let requests = vec![
        request(1, 0, 7, 4),
        request(2, 0, 12, 9),
        request(3, 60, 9, 5),
        request(4, 61, 30, 2),
        request(5, 200, 4100, 3),
    ];
    let [head, tail] = two_stages(
        config(Glm5NextServeTuning::default(), DEFAULT_POOL),
        MODEL_LEN,
        requests,
    );
    assert_eq!(head.log, tail.log);
    assert_eq!(head.ops, tail.ops);
    assert_eq!(head.ends, tail.ends);
    assert!(head.ends.iter().all(|end| end.1 == End::Eos));
    let recycled = head
        .ops
        .iter()
        .filter(|op| matches!(op, Op::Recycled { .. }))
        .count();
    assert_eq!(recycled, 2);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SpecEvent {
    CacheBuilt {
        id: usize,
        capacity: usize,
    },
    CacheRecycled {
        id: usize,
        capacity: usize,
    },
    CacheGrown {
        id: usize,
        from: usize,
        to: usize,
    },
    SpecBuilt {
        id: usize,
    },
    SpecRecycled {
        id: usize,
        ring_warm: bool,
        verify_graphs_warm: bool,
    },
    SpecGrown {
        id: usize,
        ring_warm: bool,
    },
}

struct FakeElasticSpecCache {
    id: usize,
    capacity: usize,
    seqlen: usize,
    seen: Vec<u32>,
    pending_verify: Vec<u32>,
}

struct FakeElasticSpecState {
    id: usize,
    drafts: Vec<u32>,
    ctx_filled: usize,
    ctx_next: usize,
    ring_warm: bool,
    verify_graphs_warm: bool,
}

impl SpecDrafts for FakeElasticSpecState {
    fn drafts(&self) -> &[u32] {
        &self.drafts
    }

    fn set_drafts(&mut self, drafts: Vec<u32>) {
        self.drafts = drafts;
    }
}

struct FakeElasticSpecModel {
    spec: Glm5NextStageSpec,
    device: Device,
    events: Arc<Mutex<Vec<SpecEvent>>>,
    next_cache_id: std::sync::atomic::AtomicUsize,
    next_spec_id: std::sync::atomic::AtomicUsize,
}

impl FakeElasticSpecModel {
    fn new(events: &Arc<Mutex<Vec<SpecEvent>>>) -> Self {
        Self {
            spec: Glm5NextStageSpec {
                layers: 0..LAYERS,
                embed: true,
                head: true,
            },
            device: Device::Cpu,
            events: Arc::clone(events),
            next_cache_id: std::sync::atomic::AtomicUsize::new(1),
            next_spec_id: std::sync::atomic::AtomicUsize::new(1),
        }
    }

    fn push(&self, event: SpecEvent) {
        self.events.lock().unwrap().push(event);
    }

    fn logits_for(&self, tokens: &[u32]) -> Result<Tensor> {
        let mut buf = vec![0f32; tokens.len() * VOCAB];
        for (idx, &tok) in tokens.iter().enumerate() {
            let next = (tok as usize + 1) % VOCAB;
            buf[idx * VOCAB + next] = 1.0;
        }
        Ok(Tensor::from_vec(
            buf,
            (1, tokens.len(), VOCAB),
            &self.device,
        )?)
    }
}

impl StateOps<FakeElasticSpecCache> for FakeElasticSpecModel {
    fn recycle(&self, state: &mut FakeElasticSpecCache) -> Result<()> {
        state.seqlen = 0;
        state.seen.clear();
        state.pending_verify.clear();
        self.push(SpecEvent::CacheRecycled {
            id: state.id,
            capacity: state.capacity,
        });
        Ok(())
    }

    fn grow(&self, state: &mut FakeElasticSpecCache, capacity: usize) -> Result<()> {
        ensure!(capacity > state.capacity, "invalid elastic spec cache grow");
        self.push(SpecEvent::CacheGrown {
            id: state.id,
            from: state.capacity,
            to: capacity,
        });
        state.capacity = capacity;
        Ok(())
    }

    fn grow_share(&self) -> NonZeroUsize {
        NonZeroUsize::new(14).unwrap()
    }
}

impl PassModel for FakeElasticSpecModel {
    type Cache = FakeElasticSpecCache;
    type PrefixCache = ();
    type SpecState = FakeElasticSpecState;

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

    fn new_cache(&self, capacity: usize, _kv: Glm5NextKvFormat) -> Result<FakeElasticSpecCache> {
        let id = self
            .next_cache_id
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.push(SpecEvent::CacheBuilt { id, capacity });
        Ok(FakeElasticSpecCache {
            id,
            capacity,
            seqlen: 0,
            seen: Vec::new(),
            pending_verify: Vec::new(),
        })
    }

    fn new_spec_state(&self) -> Result<FakeElasticSpecState> {
        let id = self
            .next_spec_id
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.push(SpecEvent::SpecBuilt { id });
        Ok(FakeElasticSpecState {
            id,
            drafts: Vec::new(),
            ctx_filled: 0,
            ctx_next: 0,
            ring_warm: true,
            verify_graphs_warm: false,
        })
    }

    fn new_prefix_cache(&self, _cfg: &RunnerConfig, _init: PrefixInit) {}

    fn seqlen(cache: &FakeElasticSpecCache) -> usize {
        cache.seqlen
    }

    fn chunk_rows(_cache: &FakeElasticSpecCache) -> usize {
        CHUNK
    }

    fn forward(
        &self,
        cache: &mut FakeElasticSpecCache,
        input: Glm5NextStageIn<'_>,
        _head: Glm5NextHeadMode,
        _graph: bool,
    ) -> Result<Glm5NextStageOut> {
        let Glm5NextStageIn::Ids(ids) = input else {
            unreachable!("whole fake elastic spec model takes Ids");
        };
        let tokens = ids.flatten_all()?.to_vec1::<u32>()?;
        ensure!(
            cache.seqlen + tokens.len() <= cache.capacity,
            "forward exceeded elastic spec cache capacity"
        );
        cache.seqlen += tokens.len();
        cache.seen.extend_from_slice(&tokens);
        let last = *tokens.last().unwrap();
        Ok(Glm5NextStageOut::Logits(self.logits_for(&[last])?))
    }

    fn state_ops(&self) -> Option<&dyn StateOps<FakeElasticSpecCache>> {
        Some(self)
    }

    fn on_spec_recycled(&self, spec: &mut FakeElasticSpecState) {
        spec.drafts.clear();
        spec.ctx_filled = 0;
        spec.ctx_next = 0;
        self.push(SpecEvent::SpecRecycled {
            id: spec.id,
            ring_warm: spec.ring_warm,
            verify_graphs_warm: spec.verify_graphs_warm,
        });
    }

    fn on_spec_grown(&self, spec: &mut FakeElasticSpecState) {
        spec.verify_graphs_warm = false;
        self.push(SpecEvent::SpecGrown {
            id: spec.id,
            ring_warm: spec.ring_warm,
        });
    }

    fn has_drafter(&self) -> bool {
        true
    }

    fn forward_tapped(
        &self,
        cache: &mut FakeElasticSpecCache,
        input: Glm5NextStageIn<'_>,
        _path: crate::models::glm5_next::spec::TapPath,
    ) -> Result<(Glm5NextStageOut, Vec<Tensor>)> {
        let Glm5NextStageIn::Ids(ids) = input else {
            unreachable!("whole fake elastic spec model takes Ids");
        };
        let tokens = ids.flatten_all()?.to_vec1::<u32>()?;
        ensure!(
            cache.seqlen + tokens.len() <= cache.capacity,
            "tapped forward exceeded elastic spec cache capacity"
        );
        cache.seqlen += tokens.len();
        cache.seen.extend_from_slice(&tokens);
        let tap = Tensor::zeros((tokens.len(), HIDDEN), DType::F32, &self.device)?;
        let last = *tokens.last().unwrap();
        Ok((
            Glm5NextStageOut::Logits(self.logits_for(&[last])?),
            vec![tap],
        ))
    }

    fn forward_verify(
        &self,
        cache: &mut FakeElasticSpecCache,
        spec: &mut FakeElasticSpecState,
        input: Glm5NextStageIn<'_>,
        _graph: bool,
    ) -> Result<(Glm5NextStageOut, Vec<Tensor>)> {
        let Glm5NextStageIn::Ids(ids) = input else {
            unreachable!("whole fake elastic spec model takes Ids");
        };
        let tokens = ids.flatten_all()?.to_vec1::<u32>()?;
        ensure!(
            cache.seqlen + tokens.len() <= cache.capacity,
            "verify of {} tokens at {} overran capacity {}",
            tokens.len(),
            cache.seqlen,
            cache.capacity
        );
        spec.verify_graphs_warm = true;
        cache.pending_verify = tokens.clone();
        let tap = Tensor::zeros((tokens.len(), HIDDEN), DType::F32, &self.device)?;
        Ok((
            Glm5NextStageOut::Logits(self.logits_for(&tokens)?),
            vec![tap],
        ))
    }

    fn commit_verified(
        &self,
        cache: &mut FakeElasticSpecCache,
        accepted_rows: usize,
    ) -> Result<()> {
        ensure!(
            accepted_rows >= 1 && accepted_rows <= cache.pending_verify.len(),
            "invalid commit_verified({accepted_rows})"
        );
        cache
            .seen
            .extend_from_slice(&cache.pending_verify[..accepted_rows]);
        cache.seqlen += accepted_rows;
        cache.pending_verify.clear();
        Ok(())
    }

    fn append_drafter_context(
        &self,
        spec: &mut FakeElasticSpecState,
        tap: TapInput<'_>,
    ) -> Result<()> {
        if spec.ctx_filled > 0 && spec.ctx_next != tap.first_pos {
            spec.ctx_filled = 0;
            spec.ctx_next = 0;
        }
        spec.ctx_filled += tap.len;
        spec.ctx_next = tap.first_pos + tap.len;
        Ok(())
    }

    fn propose_drafts(
        &self,
        spec: &mut FakeElasticSpecState,
        tap: Option<TapInput<'_>>,
        anchor: u32,
        last_pos: usize,
        max_drafts: usize,
    ) -> Result<Vec<u32>> {
        if let Some(tap) = tap {
            self.append_drafter_context(spec, tap)?;
        }
        ensure!(
            spec.ctx_filled > 0 && spec.ctx_next == last_pos + 1,
            "drafter context {} != {}",
            spec.ctx_next,
            last_pos + 1
        );
        let mut cur = anchor;
        let mut out = Vec::with_capacity(max_drafts);
        for _ in 0..max_drafts {
            cur = ((cur as usize + 1) % VOCAB) as u32;
            out.push(cur);
        }
        Ok(out)
    }
}

#[test]
fn drafter_state_pool_recycles_warm_spec_and_grows_dynamically_across_doublings() {
    use super::stage_model::Glm5NextStageModel;
    use crate::models::glm5_next::{
        config::Glm5NextLayerType,
        drafter::DRAFTS,
        model::tests::{tiny_comm, tiny_config, tiny_tensors, TinyWeights},
        Glm5NextModel,
    };

    let dev = Device::Cpu;
    let tiny_cfg = tiny_config(vec![
        Glm5NextLayerType::LinearAttention,
        Glm5NextLayerType::MlaAttention,
    ]);
    let tensors = tiny_tensors(&tiny_cfg, &dev, TinyWeights::Random).unwrap();
    let comm = tiny_comm(&dev).unwrap();
    let vb = mistralrs_quant::ShardedSafeTensors::wrap(tensors, DType::F32, dev);
    let glm_model = Glm5NextModel::new(&tiny_cfg, vb, &comm, DType::F32).unwrap();
    let stage_model = Glm5NextStageModel::plain(glm_model);
    assert!(stage_model.state_ops().is_some());
    let mut stage_spec = stage_model.new_spec_state().unwrap();
    stage_spec.set_drafts(vec![1, 2, 3]);
    stage_model.on_spec_recycled(&mut stage_spec);
    assert!(stage_spec.drafts().is_empty());
    stage_model.on_spec_grown(&mut stage_spec);

    let events = Arc::new(Mutex::new(Vec::new()));
    let serve = Glm5NextServeTuning {
        reserve: Glm5NextReserve::Tokens(NonZeroUsize::new(4092).unwrap()),
        ..Glm5NextServeTuning::default()
    };
    let cfg = RunnerConfig {
        head: Glm5NextHead::Auto,
        spec_k: DRAFTS,
        ..config(serve, DEFAULT_POOL)
    };
    let mut runner = Glm5NextRunner::new(FakeElasticSpecModel::new(&events), cfg, 0, 1, None);
    let policy = runner.reserve_policy();
    let prompt = [1u32, 2, 3, 4];
    let init_cap = policy.initial(prompt.len(), MODEL_LEN, MODEL_LEN);
    let ceiling = policy.ceiling(prompt.len(), MODEL_LEN, MODEL_LEN);
    assert_eq!(init_cap, 4096);

    // Sequential 4096 tool-call requests reuse the exact same warm (Cache, SpecState) pair.
    for (seq_id, seed) in [(1usize, 1u32), (2usize, 5u32)] {
        let req_prompt = [seed, seed + 1, seed + 2, seed + 3];
        let ChunkOutcome::Done { output, .. } = runner
            .run_chunk(
                ChunkRequest {
                    seq_id,
                    start: 0,
                    tokens: &req_prompt,
                    capacity: init_cap,
                    max_new_remaining: MODEL_LEN,
                    stop_tokens: &[],
                    speculate: true,
                },
                true,
            )
            .unwrap()
        else {
            panic!("expected single-chunk speculative prefill Done");
        };
        let StepOutput::ExchangedTokens(first) = output else {
            panic!("expected speculative ExchangedTokens");
        };
        let mut last = first[0];
        let mut pos = req_prompt.len();
        let out = runner
            .run(
                &[StepRow {
                    seq_id,
                    prompt: false,
                    start: pos,
                    tokens: vec![last],
                    capacity: ceiling,
                    max_new_remaining: MODEL_LEN,
                    stop_tokens: Vec::new(),
                    can_lookahead: true,
                    speculate: true,
                    microbatch_sample: None,
                }],
                true,
            )
            .unwrap();
        let StepOutput::ExchangedTokens(emitted) = out else {
            panic!("expected speculative verify ExchangedTokens");
        };
        assert_eq!(emitted.len(), 1 + DRAFTS);
        pos += emitted.len();
        last = *emitted.last().unwrap();
        assert_eq!(
            (pos, last > 0 || last == 0),
            (req_prompt.len() + 1 + DRAFTS, true)
        );
        runner.release(&[seq_id]);
        assert_eq!(runner.idle_states(), 1);
    }

    let warm_events = events.lock().unwrap().clone();
    assert_eq!(
        warm_events
            .iter()
            .filter(|ev| matches!(ev, SpecEvent::CacheBuilt { .. }))
            .count(),
        1
    );
    assert_eq!(
        warm_events
            .iter()
            .filter(|ev| matches!(ev, SpecEvent::SpecBuilt { .. }))
            .count(),
        1
    );
    assert!(warm_events.contains(&SpecEvent::CacheRecycled {
        id: 1,
        capacity: 4096,
    }));
    assert!(warm_events.contains(&SpecEvent::SpecRecycled {
        id: 1,
        ring_warm: true,
        verify_graphs_warm: true,
    }));

    // Request 3 reuses the pooled 4096 pair and dynamically grows 4096 -> 8192 -> 16384 mid-verify.
    events.lock().unwrap().clear();
    let ChunkOutcome::Done { output, .. } = runner
        .run_chunk(
            ChunkRequest {
                seq_id: 3,
                start: 0,
                tokens: &prompt,
                capacity: init_cap,
                max_new_remaining: MODEL_LEN,
                stop_tokens: &[],
                speculate: true,
            },
            true,
        )
        .unwrap()
    else {
        panic!("expected Done");
    };
    let StepOutput::ExchangedTokens(first) = output else {
        panic!("expected ExchangedTokens");
    };
    let mut generated = vec![first[0]];
    while generated.len() < 9000 {
        let pos = prompt.len() + generated.len() - 1;
        let last = *generated.last().unwrap();
        let out = runner
            .run(
                &[StepRow {
                    seq_id: 3,
                    prompt: false,
                    start: pos,
                    tokens: vec![last],
                    capacity: ceiling,
                    max_new_remaining: MODEL_LEN - generated.len(),
                    stop_tokens: Vec::new(),
                    can_lookahead: true,
                    speculate: true,
                    microbatch_sample: None,
                }],
                true,
            )
            .unwrap();
        let StepOutput::ExchangedTokens(step_tokens) = out else {
            panic!("expected ExchangedTokens");
        };
        assert_eq!(step_tokens.len(), 1 + DRAFTS);
        generated.extend(step_tokens);
    }
    assert_eq!(runner.capacity_of(3), Some(16_384));
    runner.release(&[3]);
    assert_eq!((runner.idle_states(), runner.used_positions()), (1, 16_384));

    let grow_events = events.lock().unwrap().clone();
    assert_eq!(
        grow_events
            .iter()
            .filter(|ev| matches!(
                ev,
                SpecEvent::CacheBuilt { .. } | SpecEvent::SpecBuilt { .. }
            ))
            .count(),
        0
    );
    assert!(grow_events.contains(&SpecEvent::CacheGrown {
        id: 1,
        from: 4096,
        to: 8192,
    }));
    assert!(grow_events.contains(&SpecEvent::CacheGrown {
        id: 1,
        from: 8192,
        to: 16_384,
    }));
    let spec_growns: Vec<_> = grow_events
        .iter()
        .copied()
        .filter(|ev| matches!(ev, SpecEvent::SpecGrown { .. }))
        .collect();
    assert_eq!(
        spec_growns,
        vec![
            SpecEvent::SpecGrown {
                id: 1,
                ring_warm: true,
            },
            SpecEvent::SpecGrown {
                id: 1,
                ring_warm: true,
            },
        ]
    );
}

#[test]
fn three_sequences_preempt_deterministically_in_reverse_id_order_across_both_stages() {
    const TIGHT_BUDGET: usize = 8192;
    const SWAP_RAM_MIB: usize = 64;
    let serve = Glm5NextServeTuning {
        reserve: Glm5NextReserve::Tokens(NonZeroUsize::new(4092).unwrap()),
        ..Glm5NextServeTuning::default()
    };
    let requests = vec![
        Request {
            id: 1,
            at: 0,
            prompt: vec![1, 2, 3, 4],
            max_tokens: None,
            eos_after: 8,
        },
        Request {
            id: 2,
            at: 0,
            prompt: vec![5, 6, 7, 8],
            max_tokens: None,
            eos_after: 8,
        },
        Request {
            id: 3,
            at: 2,
            prompt: vec![9, 10, 11, 12],
            max_tokens: None,
            eos_after: 8,
        },
    ];

    let ref_ops = Ops::default();
    let mut unswapped = Sim::whole(serve, DEFAULT_POOL, MODEL_LEN, &ref_ops);
    unswapped.run(requests.clone());

    let swap_cfg = RunnerConfig {
        ram_cache_mib: SWAP_RAM_MIB,
        ..config(serve, TIGHT_BUDGET)
    };
    let ops = Ops::default();
    let mut swapped = Sim::over(
        Glm5NextRunner::new(FakeModel::whole(&ops), swap_cfg, 0, 1, None),
        false,
        MODEL_LEN,
    );
    swapped.run(requests.clone());

    assert_eq!(swapped.ends(), unswapped.ends());
    let transcripts = |sim: &Sim| -> Vec<(usize, Vec<u32>)> {
        let mut out: Vec<_> = sim
            .seqs
            .iter()
            .map(|seq| (seq.request.id, seq.tokens.clone()))
            .collect();
        out.sort_by_key(|(id, _)| *id);
        out
    };
    assert_eq!(transcripts(&swapped), transcripts(&unswapped));
    assert!(swapped.most_used <= TIGHT_BUDGET);
    assert_eq!(swapped.runner.swapped_states(), 0);
    assert_eq!(swapped.runner.prefix_cache().swap_host_bytes(), 0);
    assert_eq!(swapped.runner.used_positions(), 0);

    let recorded = state_ops(&ops);
    // When seq 3 arrives at iteration 2, seq 1 has 4+2=6 tokens and seq 2 has 4+1=5 tokens; Reverse(seq_id) picks seq 2.
    let first_hib = recorded
        .iter()
        .copied()
        .find(|op| matches!(op, Op::Hibernated { .. }))
        .unwrap();
    assert_eq!(
        first_hib,
        Op::Hibernated {
            capacity: 4096,
            seqlen: 5,
        }
    );
    assert!(recorded
        .iter()
        .any(|op| matches!(op, Op::Resumed { capacity: 4096, .. })));

    let [head, tail] = two_stages(swap_cfg, MODEL_LEN, requests);
    assert_eq!(head.log, tail.log);
    assert_eq!(head.ops, tail.ops);
    assert_eq!(head.ends, tail.ends);
    assert_eq!(head.ends, unswapped.ends());
}

#[test]
fn releasing_a_swapped_sequence_drops_its_hibernated_slot_and_grow_preempts_newest_victim() {
    const TIGHT_BUDGET: usize = 8192;
    const SWAP_RAM_MIB: usize = 64;
    let serve = Glm5NextServeTuning {
        reserve: Glm5NextReserve::Tokens(NonZeroUsize::new(4092).unwrap()),
        ..Glm5NextServeTuning::default()
    };
    let ops = Ops::default();
    let mut runner = Glm5NextRunner::new(
        FakeModel::whole(&ops),
        RunnerConfig {
            ram_cache_mib: SWAP_RAM_MIB,
            ..config(serve, TIGHT_BUDGET)
        },
        0,
        1,
        None,
    );
    let prompt_row = |seq_id: usize, tokens: &[u32]| StepRow {
        seq_id,
        prompt: true,
        start: 0,
        tokens: tokens.to_vec(),
        capacity: 4096,
        max_new_remaining: MODEL_LEN,
        stop_tokens: Vec::new(),
        can_lookahead: true,
        speculate: false,
        microbatch_sample: None,
    };
    runner.run(&[prompt_row(1, &[1, 2, 3, 4])], false).unwrap();
    runner
        .run(&[prompt_row(2, &[5, 6, 7, 8, 9])], false)
        .unwrap();
    assert_eq!((runner.live_states(), runner.swapped_states()), (2, 0));

    // Admitting seq 3 preempts newest resident seq 2 (seqlen 5), keeping seq 1 (seqlen 4) on device.
    runner.run(&[prompt_row(3, &[10, 11, 12])], false).unwrap();
    assert_eq!((runner.live_states(), runner.swapped_states()), (2, 1));
    assert!(runner.has_live_sequence(1));
    assert!(runner.has_live_sequence(2));
    assert!(runner.has_live_sequence(3));
    assert_eq!(runner.capacity_of(2), Some(4096));
    assert!(runner.prefix_cache().swap_host_bytes() > 0);

    // Reaping swapped seq 2 directly frees its host slot without touching device reservations of seq 1 and seq 3.
    runner.release(&[2]);
    assert_eq!((runner.live_states(), runner.swapped_states()), (2, 0));
    assert!(!runner.has_live_sequence(2));
    assert_eq!(runner.capacity_of(2), None);
    assert_eq!(runner.prefix_cache().swap_host_bytes(), 0);
    assert!(state_ops(&ops).contains(&Op::DroppedHibernated { seqlen: 5 }));

    runner.release(&[1, 3]);
    assert_eq!(runner.live_states(), 0);
    assert_eq!(runner.swapped_states(), 0);
    assert_eq!(runner.used_positions(), 0);

    // Growth-triggered swap: seq 1 and seq 2 hold 4096 each in a 9216 budget (share=14); seq 1 grows 4096 -> 8192 by swapping out seq 2.
    let grow_ops = Ops::default();
    let mut grow_model = FakeModel::whole(&grow_ops);
    grow_model.share = NonZeroUsize::new(14).unwrap();
    let mut grow_runner = Glm5NextRunner::new(
        grow_model,
        RunnerConfig {
            ram_cache_mib: SWAP_RAM_MIB,
            ..config(serve, 9216)
        },
        0,
        1,
        None,
    );
    let p1: Vec<u32> = (0..4094).map(|i| (i % VOCAB) as u32).collect();
    grow_runner.run(&[prompt_row(1, &p1)], false).unwrap();
    grow_runner
        .run(&[prompt_row(2, &[3, 4, 5, 6])], false)
        .unwrap();
    grow_runner
        .run(
            &[StepRow {
                seq_id: 1,
                prompt: false,
                start: 4094,
                tokens: vec![7],
                capacity: 16_384,
                max_new_remaining: 100,
                stop_tokens: Vec::new(),
                can_lookahead: true,
                speculate: false,
                microbatch_sample: None,
            }],
            false,
        )
        .unwrap();
    assert_eq!(grow_runner.capacity_of(1), Some(8192));
    assert_eq!(grow_runner.swapped_states(), 1);
    assert!(state_ops(&grow_ops).contains(&Op::Hibernated {
        capacity: 4096,
        seqlen: 4,
    }));
    assert!(state_ops(&grow_ops).contains(&Op::Grown {
        from: 4096,
        to: 8192,
    }));
    grow_runner.release(&[1, 2]);
    assert_eq!(grow_runner.swapped_states(), 0);
    assert_eq!(grow_runner.prefix_cache().swap_host_bytes(), 0);
    assert_eq!(grow_runner.used_positions(), 0);
}

#[test]
fn two_stage_real_glm5_active_slot_swap_preserves_exact_mla_and_kda_logits() {
    use super::stage_model::Glm5NextStageModel;
    use crate::models::glm5_next::{
        config::Glm5NextLayerType,
        layer::Glm5NextRoutedExperts,
        model::tests::{stage_tensors, tiny_comm, tiny_config, tiny_tensors, TinyWeights},
        Glm5NextModel,
    };

    const SLOT_CAP: usize = 64;
    const TWO_SLOT_BUDGET: usize = 2 * SLOT_CAP;

    let dev = Device::Cpu;
    let cfg = tiny_config(vec![
        Glm5NextLayerType::LinearAttention,
        Glm5NextLayerType::MlaAttention,
        Glm5NextLayerType::LinearAttention,
        Glm5NextLayerType::MlaAttention,
    ]);
    let tensors = tiny_tensors(&cfg, &dev, TinyWeights::Random).unwrap();
    let comm = tiny_comm(&dev).unwrap();
    let whole_vb =
        mistralrs_quant::ShardedSafeTensors::wrap(tensors.clone(), DType::F32, dev.clone());
    let whole_model = Glm5NextModel::new(&cfg, whole_vb, &comm, DType::F32).unwrap();

    let prompts: [Vec<u32>; 3] = [
        (0..11).map(|i| ((i * 3 + 1) % 29 + 1) as u32).collect(),
        (0..13).map(|i| ((i * 5 + 2) % 29 + 1) as u32).collect(),
        (0..9).map(|i| ((i * 7 + 4) % 29 + 1) as u32).collect(),
    ];
    let step_toks: [[u32; 2]; 3] = [[7, 13], [11, 19], [5, 23]];

    let ref_final_logits: Vec<Tensor> = (0..3)
        .map(|idx| {
            let mut full = prompts[idx].clone();
            full.extend_from_slice(&step_toks[idx]);
            let mut cache = whole_model.new_cache().unwrap();
            whole_model
                .forward(
                    &Tensor::from_vec(full.clone(), (1, full.len()), &dev).unwrap(),
                    &mut cache,
                )
                .unwrap()
                .reshape((1, cfg.vocab_size))
                .unwrap()
        })
        .collect();

    let runner_cfg = RunnerConfig {
        kv: Glm5NextKvFormat::F16,
        handoff: Glm5NextHandoff::Whole,
        pass_rows: 8,
        shared_rows: 8,
        depth: NonZeroUsize::new(2).unwrap(),
        head: Glm5NextHead::Logits,
        decode: Glm5NextDecode::Eager,
        microbatches: Glm5NextMicrobatches::One,
        kv_tokens: TWO_SLOT_BUDGET,
        gpu_cache_mib: Some(0),
        ram_cache_mib: 16,
        serve: Glm5NextServeTuning {
            state_reuse: Glm5NextSwitch::Off,
            ..Glm5NextServeTuning::default()
        },
        spec_k: 0,
    };

    let spec0 = Glm5NextStageSpec {
        layers: 0..2,
        embed: true,
        head: false,
    };
    let spec1 = Glm5NextStageSpec {
        layers: 2..4,
        embed: false,
        head: true,
    };
    let vb0 = mistralrs_quant::ShardedSafeTensors::wrap(
        stage_tensors(&tensors, &spec0),
        DType::F32,
        dev.clone(),
    );
    let vb1 = mistralrs_quant::ShardedSafeTensors::wrap(
        stage_tensors(&tensors, &spec1),
        DType::F32,
        dev.clone(),
    );
    let m0 = Glm5NextStageModel::plain(
        Glm5NextModel::new_stage(
            &cfg,
            vb0,
            &comm,
            DType::F32,
            &Glm5NextRoutedExperts::Stacked,
            &spec0,
        )
        .unwrap(),
    );
    let m1 = Glm5NextStageModel::plain(
        Glm5NextModel::new_stage(
            &cfg,
            vb1,
            &comm,
            DType::F32,
            &Glm5NextRoutedExperts::Stacked,
            &spec1,
        )
        .unwrap(),
    );

    let (head_link, tail_link) = LoopbackLink::pair();
    let handoff_elems = cfg.mhc_expansion_rate * cfg.hidden_size;
    let decode_row = |seq_id: usize, start: usize, tok: u32| StepRow {
        seq_id,
        prompt: false,
        start,
        tokens: vec![tok],
        capacity: SLOT_CAP,
        max_new_remaining: 32,
        stop_tokens: Vec::new(),
        can_lookahead: false,
        speculate: false,
        microbatch_sample: None,
    };

    let prompts_tail = prompts.clone();
    let dev_tail = dev.clone();
    let tail_handle = std::thread::spawn(move || {
        let mut r1 = Glm5NextRunner::new(m1, runner_cfg, 0, 1, None);
        let rt1 = StageRuntime::new(
            "1/2:2@real_swap".parse().unwrap(),
            4,
            HandoffSpec::hidden(DType::F32, handoff_elems).unwrap(),
            PipelineSchedule::Lockstep,
            tail_link,
            dev_tail,
            0,
        )
        .unwrap();
        r1.attach_stage(rt1).unwrap();

        for (i, prompt) in prompts_tail.iter().enumerate() {
            let seq_id = i + 1;
            let mut cur = 0usize;
            loop {
                match r1
                    .run_chunk(
                        ChunkRequest {
                            seq_id,
                            start: cur,
                            tokens: prompt,
                            capacity: SLOT_CAP,
                            max_new_remaining: 32,
                            stop_tokens: &[],
                            speculate: false,
                        },
                        false,
                    )
                    .unwrap()
                {
                    ChunkOutcome::Pending { processed } => cur += processed,
                    ChunkOutcome::Done { output, .. } => {
                        let StepOutput::Logits(l) = output else {
                            panic!("expected logits");
                        };
                        let tok = argmax_rows(&l)[0];
                        r1.stage()
                            .unwrap()
                            .exchange_outcomes(1, || vec![sampled(tok)])
                            .unwrap();
                        break;
                    }
                    ChunkOutcome::Waiting => panic!("unexpected Waiting with swap enabled"),
                }
            }
        }
        assert_eq!(r1.swapped_states(), 1);
        assert!(r1.prefix_cache().swap_host_bytes() > 0);

        let rows_round1 = vec![
            decode_row(1, prompts_tail[0].len(), step_toks[0][0]),
            decode_row(2, prompts_tail[1].len(), step_toks[1][0]),
            decode_row(3, prompts_tail[2].len(), step_toks[2][0]),
        ];
        let StepOutput::Logits(l1) = r1.run(&rows_round1, false).unwrap() else {
            panic!("expected round1 logits");
        };
        let t1 = argmax_rows(&l1);
        r1.stage()
            .unwrap()
            .exchange_outcomes(3, || t1.iter().map(|&t| sampled(t)).collect())
            .unwrap();

        let rows_round2 = vec![
            decode_row(1, prompts_tail[0].len() + 1, step_toks[0][1]),
            decode_row(2, prompts_tail[1].len() + 1, step_toks[1][1]),
            decode_row(3, prompts_tail[2].len() + 1, step_toks[2][1]),
        ];
        let StepOutput::Logits(l2) = r1.run(&rows_round2, false).unwrap() else {
            panic!("expected round2 logits");
        };
        let t2 = argmax_rows(&l2);
        r1.stage()
            .unwrap()
            .exchange_outcomes(3, || t2.iter().map(|&t| sampled(t)).collect())
            .unwrap();

        r1.release(&[1, 2, 3]);
        assert_eq!(r1.swapped_states(), 0);
        assert_eq!(r1.prefix_cache().swap_host_bytes(), 0);
        assert_eq!(r1.used_positions(), 0);
        l2
    });

    let mut r0 = Glm5NextRunner::new(m0, runner_cfg, 0, 1, None);
    let rt0 = StageRuntime::new(
        "0/2:2@real_swap".parse().unwrap(),
        4,
        HandoffSpec::hidden(DType::F32, handoff_elems).unwrap(),
        PipelineSchedule::Lockstep,
        head_link,
        dev,
        0,
    )
    .unwrap();
    r0.attach_stage(rt0).unwrap();

    for (i, prompt) in prompts.iter().enumerate() {
        let seq_id = i + 1;
        let mut cur = 0usize;
        loop {
            match r0
                .run_chunk(
                    ChunkRequest {
                        seq_id,
                        start: cur,
                        tokens: prompt,
                        capacity: SLOT_CAP,
                        max_new_remaining: 32,
                        stop_tokens: &[],
                        speculate: false,
                    },
                    false,
                )
                .unwrap()
            {
                ChunkOutcome::Pending { processed } => cur += processed,
                ChunkOutcome::Done { output, .. } => {
                    assert!(matches!(output, StepOutput::Placeholder));
                    r0.stage().unwrap().exchange_outcomes(1, Vec::new).unwrap();
                    break;
                }
                ChunkOutcome::Waiting => panic!("unexpected Waiting with swap enabled"),
            }
        }
    }
    assert_eq!(r0.swapped_states(), 1);
    assert!(r0.prefix_cache().swap_host_bytes() > 0);
    assert!(!r0.has_live_sequence(99));
    assert!(r0.has_live_sequence(2));

    let rows_round1 = vec![
        decode_row(1, prompts[0].len(), step_toks[0][0]),
        decode_row(2, prompts[1].len(), step_toks[1][0]),
        decode_row(3, prompts[2].len(), step_toks[2][0]),
    ];
    assert!(matches!(
        r0.run(&rows_round1, false).unwrap(),
        StepOutput::Placeholder
    ));
    r0.stage().unwrap().exchange_outcomes(3, Vec::new).unwrap();

    let rows_round2 = vec![
        decode_row(1, prompts[0].len() + 1, step_toks[0][1]),
        decode_row(2, prompts[1].len() + 1, step_toks[1][1]),
        decode_row(3, prompts[2].len() + 1, step_toks[2][1]),
    ];
    assert!(matches!(
        r0.run(&rows_round2, false).unwrap(),
        StepOutput::Placeholder
    ));
    r0.stage().unwrap().exchange_outcomes(3, Vec::new).unwrap();

    r0.release(&[1, 2, 3]);
    assert_eq!(r0.swapped_states(), 0);
    assert_eq!(r0.prefix_cache().swap_host_bytes(), 0);
    assert_eq!(r0.used_positions(), 0);

    let final_logits = tail_handle.join().unwrap();
    for idx in 0..3 {
        let row_logits = final_logits.narrow(0, idx, 1).unwrap();
        let diff = (&row_logits - &ref_final_logits[idx])
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(diff < 1e-4, "seq {} max logit diff {diff}", idx + 1);
    }
}
