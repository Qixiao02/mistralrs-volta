//! Real-weight PP2xTP4 tests of the verify round.
//!
//! `glm5_next_spec_run` is one stage process ($GLM5_SPEC_STAGE 0 or 1) of the pipeline, the other stage runs the same
//! test in a second process (agents/vf-run.sh). Phases, all after one weight load:
//! `baseline`: the multi-token and the verify path teacher-forced along the b1 stream of long contexts, eager;
//! `w1`: batch decode of identical rows against b1 decode;
//! `tf`: the verify path teacher-forced along the b1 stream of every prompt, per k and KDA mode;
//! `correct`: the speculative loop with oracle drafts against the b1 stream, and against its own fixed:0 stream;
//! `bench`: graph-mode verify rounds per context, row count and KDA mode, and the head alone.

use std::{
    fmt::Display,
    num::NonZeroUsize,
    path::Path,
    str::FromStr,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Barrier,
    },
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use anyhow::{ensure, Result};
use candle_core::{
    cuda_backend::cudarc::driver::{sys::CUevent_flags, CudaEvent},
    DType, Device, Tensor,
};
use mistralrs_quant::{
    distributed::{AllGather, InProcessPush},
    Comm, Id,
};
use tokenizers::Tokenizer;

use super::{
    config::{Glm5NextHfConfig, Glm5NextKvFormat, Glm5NextLayerType},
    hf_weights::{Glm5NextHfCheckpoint, HF_INDEX_FILE},
    model::Glm5NextModel,
    pp::{
        compare_ids, connect_stage, generate, handoff_spec, mailbox_rows, stage_plan, top_two,
        Comparison, DriverSetup, GenerationPlan, HandoffMode, LinkSetup, PassMode, StageDriver,
        StageIndex, StagePlan, Transport, DEFAULT_MAILBOX_DEPTH, MAILBOX_ROWS, PP_SESSION,
        STAGE_TP_WORLD,
    },
    spec::{
        run_rounds, Corruption, OracleDrafts, RoundTimes, SpecConfig, SpecDriver, SpecPlan,
        SpecRounds, SpecSetup, SpecTokens, VerifyAttention, VerifyHead, MAX_BLOCK, MAX_VERIFY_ROWS,
    },
    stage::{Glm5NextHeadMode, Glm5NextStageIn, STREAM_DTYPE},
    tuning::{set_glm5_next_tuning, DecodeRows, Glm5NextTuning},
};
use crate::{
    pipeline_parallel::{
        link::with_links, set_pipeline_stage, stop_group, SessionName, StageRuntime,
    },
    v100::glm5_kda_verify::KdaVerifyMode,
};

const HF_DIR: &str = "/models/GLM-5.3-Flash-NVFP4-caca4e6a";
const STAGE_ENV: &str = "GLM5_SPEC_STAGE";
const SESSION_ENV: &str = "GLM5_SPEC_SESSION";
const PHASES_ENV: &str = "GLM5_SPEC_PHASES";
const KS_ENV: &str = "GLM5_SPEC_KS";
const PATTERNS_ENV: &str = "GLM5_SPEC_PATTERNS";
const CONTEXTS_ENV: &str = "GLM5_SPEC_CONTEXTS";
const ROUNDS_ENV: &str = "GLM5_SPEC_ROUNDS";
const KV_ENV: &str = "GLM5_SPEC_KV";
const TOKENS_ENV: &str = "GLM5_SPEC_TOKENS";
const MODES_ENV: &str = "GLM5_SPEC_MODES";
const KDA_ENV: &str = "GLM5_SPEC_KDA";
const BENCH_PATTERN_ENV: &str = "GLM5_SPEC_BENCH_PATTERN";
const BASE_ROUNDS_ENV: &str = "GLM5_SPEC_BASE_ROUNDS";
const W1_BATCHES_ENV: &str = "GLM5_SPEC_W1_BATCHES";
const W1_STEPS_ENV: &str = "GLM5_SPEC_W1_STEPS";
const EXPECT_ENV: &str = "GLM5_SPEC_EXPECT";
const GIB: f64 = (1u64 << 30) as f64;

const DEFAULT_KS: [usize; 3] = [3, 5, 7];
const DEFAULT_CONTEXTS: [usize; 3] = [1 << 10, 8 << 10, 32 << 10];
const DEFAULT_PATTERNS: &str = "none;mean:2.7;mean:3.3;mean:4.5;mean:5.5;fixed:0;cycle:all";
const DEFAULT_KDA: [KdaVerifyMode; 2] = [KdaVerifyMode::Sequential, KdaVerifyMode::Fused];
const DEFAULT_W1_BATCHES: [usize; 2] = [4, 8];
const DEFAULT_W1_STEPS: usize = 64;
const DEFAULT_TOKENS: usize = 160;
const DEFAULT_BENCH_ROUNDS: usize = 40;
const DEFAULT_BASE_ROUNDS: usize = 8;
const BASE_WARM_ROUNDS: usize = 2;
const BENCH_WARM_ROUNDS: usize = 4;
const HEAD_WARM: usize = 3;
const HEAD_ITERS: usize = 20;
const CACHE_ROOM: usize = 64;
const CORRECTNESS_CACHE_TOKENS: usize = 16_384;
const PROMPT: &str = "[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>What is the capital of France? Answer with one word, then name one famous museum there.<|assistant|><think></think>";
const EXPLAIN_PROMPT: &str = "[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>Explain in detail how a CPU cache works.<|assistant|><think></think>";
const LONG_HEAD: &str =
    "[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>Here is a list of numbers: ";
const LONG_TAIL: &str = ". Ignore the list. What is the capital of France? Answer with one word, then name one famous museum there.<|assistant|><think></think>";
const EXPLAIN_TAIL: &str =
    ". Ignore the list. Explain in detail how a CPU cache works.<|assistant|><think></think>";
const SWITCH_PROMPT_TOKENS: usize = 2036;
const LONG_PROMPT_TOKENS: usize = 8192;
const MAX_FILLER_NUMBERS: usize = 1 << 16;
// The W1 probe runs on these prompts, whose answers run long without an EOS.
const W1_PROMPTS: [&str; 2] = ["explain", "2k-explain"];

fn env_value<T>(name: &str) -> Result<Option<T>>
where
    T: FromStr,
    T::Err: Display,
{
    match std::env::var(name) {
        Ok(raw) => raw
            .parse::<T>()
            .map(Some)
            .map_err(|e| anyhow::anyhow!("{name}={raw:?}: {e}")),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(e) => Err(e.into()),
    }
}

fn parse_list<T>(raw: &str, sep: char) -> Result<Vec<T>, String>
where
    T: FromStr,
    T::Err: Display,
{
    raw.split(sep)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<T>().map_err(|e| format!("{s:?}: {e}")))
        .collect()
}

fn env_list<T>(name: &str, sep: char, default: Vec<T>) -> Result<Vec<T>>
where
    T: FromStr,
    T::Err: Display,
{
    match std::env::var(name) {
        Ok(raw) => parse_list(&raw, sep).map_err(|e| anyhow::anyhow!("{name}: {e}")),
        Err(_) => Ok(default),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Phases {
    baseline: bool,
    w1: bool,
    tf: bool,
    layer: bool,
    correct: bool,
    bench: bool,
}

impl Phases {
    const ALL: Self = Self {
        baseline: true,
        w1: true,
        tf: true,
        layer: true,
        correct: true,
        bench: true,
    };
    const ROW_INVARIANCE: Self = Self {
        baseline: false,
        w1: true,
        tf: true,
        layer: true,
        correct: false,
        bench: false,
    };
}

impl FromStr for Phases {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let mut phases = Self {
            baseline: false,
            w1: false,
            tf: false,
            layer: false,
            correct: false,
            bench: false,
        };
        for item in raw.split(',').map(str::trim) {
            match item {
                "all" => phases = Self::ALL,
                "baseline" => phases.baseline = true,
                "w1" => phases.w1 = true,
                "tf" => phases.tf = true,
                "layer" => phases.layer = true,
                "correct" => phases.correct = true,
                "bench" => phases.bench = true,
                other => return Err(format!("unknown phase {other:?}")),
            }
        }
        Ok(phases)
    }
}

// A corruption pattern, or `cycle:all`: every target 0..=k in turn.
#[derive(Clone, Debug, PartialEq)]
enum Pattern {
    Fixed(Corruption),
    CycleAll,
}

impl Pattern {
    fn corruption(&self, block: usize) -> Corruption {
        match self {
            Self::Fixed(c) => c.clone(),
            Self::CycleAll => Corruption::Cycle((0..=block).collect()),
        }
    }
}

impl FromStr for Pattern {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim() {
            "cycle:all" => Ok(Self::CycleAll),
            other => other.parse().map(Self::Fixed),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Mode(PassMode);

impl FromStr for Mode {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim() {
            "eager" => Ok(Self(PassMode::Eager)),
            "graph" => Ok(Self(PassMode::Graph)),
            other => Err(format!("mode {other:?} must be eager or graph")),
        }
    }
}

fn attention_label(attention: VerifyAttention) -> &'static str {
    match attention {
        VerifyAttention::Verify => "verify",
        VerifyAttention::Prefill => "prefill",
    }
}

fn mode_label(mode: PassMode) -> &'static str {
    match mode {
        PassMode::Eager => "eager",
        PassMode::Graph => "graph",
    }
}

fn kda_label(mode: KdaVerifyMode) -> &'static str {
    match mode {
        KdaVerifyMode::Sequential => "sequential",
        KdaVerifyMode::Fused => "fused",
        KdaVerifyMode::LeapQuant => "leapquant",
    }
}

/// What a row-invariance probe does with its agreement counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Expect {
    Report,
    /// Fail unless every compared id and logits row equals the single-row decode.
    BitEqual,
}

impl Expect {
    const fn for_rows(rows: DecodeRows) -> Self {
        match rows {
            DecodeRows::Exact => Self::BitEqual,
            DecodeRows::Fast => Self::Report,
        }
    }

    fn check(self, agreement: &Agreement, what: &str) -> Result<()> {
        if self == Self::BitEqual {
            ensure!(
                agreement.ids_equal == agreement.ids && agreement.rows_bitequal == agreement.rows,
                "{what} is not bit-equal to single-row decode: {}",
                agreement.line(true)
            );
        }
        Ok(())
    }
}

impl FromStr for Expect {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim() {
            "report" => Ok(Self::Report),
            "bitequal" => Ok(Self::BitEqual),
            other => Err(format!("expectation {other:?} must be report or bitequal")),
        }
    }
}

struct SpecEnv {
    stage: StageIndex,
    session: SessionName,
    rows: DecodeRows,
    expect: Expect,
    phases: Phases,
    ks: Vec<SpecConfig>,
    patterns: Vec<Pattern>,
    contexts: Vec<usize>,
    rounds: usize,
    base_rounds: usize,
    kv: Glm5NextKvFormat,
    tokens: usize,
    modes: Vec<PassMode>,
    // The first mode is the exact one every correctness check runs; the others are compared and benched.
    kda: Vec<KdaVerifyMode>,
    bench_pattern: Corruption,
    w1_batches: Vec<usize>,
    w1_steps: usize,
}

impl SpecEnv {
    fn from_env() -> Result<Option<Self>> {
        let Some(stage) = env_value::<StageIndex>(STAGE_ENV)? else {
            return Ok(None);
        };
        let default_ks = DEFAULT_KS
            .iter()
            .map(|&k| SpecConfig::from_str(&k.to_string()))
            .collect::<Result<Vec<_>, _>>()
            .map_err(anyhow::Error::msg)?;
        let patterns = env_list(
            PATTERNS_ENV,
            ';',
            parse_list(DEFAULT_PATTERNS, ';').map_err(anyhow::Error::msg)?,
        )?;
        let modes = env_list(MODES_ENV, ',', vec![Mode(PassMode::Graph)])?;
        let kda = env_list(KDA_ENV, ',', DEFAULT_KDA.to_vec())?;
        ensure!(!kda.is_empty(), "{KDA_ENV} names no KDA verify mode");
        let tuning = Glm5NextTuning::from_env().map_err(anyhow::Error::msg)?;
        set_glm5_next_tuning(tuning).map_err(|rejected| {
            anyhow::anyhow!("the process already declared another GLM-5.3 tuning than {rejected}")
        })?;
        Ok(Some(Self {
            stage,
            session: env_value(SESSION_ENV)?.unwrap_or_else(|| PP_SESSION.parse().unwrap()),
            rows: tuning.rows,
            expect: env_value(EXPECT_ENV)?.unwrap_or(Expect::for_rows(tuning.rows)),
            phases: env_value(PHASES_ENV)?.unwrap_or(Phases::ALL),
            ks: env_list(KS_ENV, ',', default_ks)?,
            patterns,
            contexts: env_list(CONTEXTS_ENV, ',', DEFAULT_CONTEXTS.to_vec())?,
            rounds: env_value(ROUNDS_ENV)?.unwrap_or(DEFAULT_BENCH_ROUNDS),
            base_rounds: env_value(BASE_ROUNDS_ENV)?.unwrap_or(DEFAULT_BASE_ROUNDS),
            kv: env_value(KV_ENV)?.unwrap_or(Glm5NextKvFormat::I8G64),
            tokens: env_value(TOKENS_ENV)?.unwrap_or(DEFAULT_TOKENS),
            modes: modes.into_iter().map(|m| m.0).collect(),
            kda,
            bench_pattern: env_value(BENCH_PATTERN_ENV)?.unwrap_or(Corruption::None),
            w1_batches: env_list(W1_BATCHES_ENV, ',', DEFAULT_W1_BATCHES.to_vec())?,
            w1_steps: env_value(W1_STEPS_ENV)?.unwrap_or(DEFAULT_W1_STEPS),
        }))
    }

    fn exact_kda(&self) -> KdaVerifyMode {
        self.kda[0]
    }
}

fn unix_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}

fn median(values: &[f64]) -> f64 {
    let mut v = values.to_vec();
    v.sort_by(f64::total_cmp);
    v.get(v.len() / 2).copied().unwrap_or(0.0)
}

// min / median / max of `values`, or dashes when empty.
fn spread(values: &[f32]) -> String {
    if values.is_empty() {
        return "-/-/-".into();
    }
    let mut v = values.to_vec();
    v.sort_by(f32::total_cmp);
    format!("{:.4}/{:.4}/{:.4}", v[0], v[v.len() / 2], v[v.len() - 1])
}

// Indices and values of the best and second-best logit.
fn top2(row: &[f32]) -> (usize, f32, usize, f32) {
    let (mut i1, mut v1, mut i2, mut v2) = (0, f32::NEG_INFINITY, 0, f32::NEG_INFINITY);
    for (i, &v) in row.iter().enumerate() {
        if v > v1 {
            (i2, v2) = (i1, v1);
            (i1, v1) = (i, v);
        } else if v > v2 {
            (i2, v2) = (i, v);
        }
    }
    (i1, v1, i2, v2)
}

fn bit_equal(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max)
}

fn tokenizer() -> Result<Tokenizer> {
    Tokenizer::from_file(Path::new(HF_DIR).join("tokenizer.json")).map_err(anyhow::Error::msg)
}

fn encode(tokenizer: &Tokenizer, text: &str) -> Result<Vec<u32>> {
    Ok(tokenizer
        .encode(text, false)
        .map_err(anyhow::Error::msg)?
        .get_ids()
        .to_vec())
}

// The shortest number list that makes the long prompt ending in `tail` at least `tokens` tokens.
fn long_prompt_ids(tokenizer: &Tokenizer, tokens: usize, tail: &str) -> Result<Vec<u32>> {
    let ids = |n: usize| {
        let list = (1..=n).map(|i| i.to_string()).collect::<Vec<_>>();
        encode(tokenizer, &format!("{LONG_HEAD}{}{tail}", list.join(", ")))
    };
    let (mut lo, mut hi) = (0, MAX_FILLER_NUMBERS);
    while lo < hi {
        let mid = (lo + hi) / 2;
        if ids(mid)?.len() >= tokens {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    let out = ids(lo)?;
    ensure!(
        out.len() >= tokens,
        "the long prompt reaches only {} tokens",
        out.len()
    );
    Ok(out)
}

struct Agree {
    stage_min: AtomicU64,
    result: AtomicU64,
}

struct RankCtx<'a> {
    rank: usize,
    dev: Device,
    model: Glm5NextModel,
    runtime: StageRuntime,
    plan: &'a StagePlan,
    barrier: &'a Barrier,
    agree: &'a Agree,
    env: &'a SpecEnv,
    hf: &'a Glm5NextHfConfig,
    gather: AllGather,
}

impl RankCtx<'_> {
    fn reference_driver(&self, cache_tokens: usize) -> Result<StageDriver<'_>> {
        StageDriver::new(DriverSetup {
            model: &self.model,
            runtime: &self.runtime,
            cache_tokens,
            pass_rows: MAILBOX_ROWS,
            format: self.env.kv,
            depth: NonZeroUsize::new(DEFAULT_MAILBOX_DEPTH).unwrap(),
            handoff: HandoffMode::Sliced,
            rank: self.rank,
            tp_size: STAGE_TP_WORLD,
            gather: Some(self.gather.clone()),
        })
    }

    fn spec_driver(&self, cache_tokens: usize, kda: KdaVerifyMode) -> Result<SpecDriver<'_>> {
        let mut driver = SpecDriver::new(SpecSetup {
            model: &self.model,
            runtime: &self.runtime,
            cache_tokens,
            pass_rows: MAILBOX_ROWS,
            format: self.env.kv,
            handoff: HandoffMode::Sliced,
            rank: self.rank,
            tp_size: STAGE_TP_WORLD,
            gather: Some(self.gather.clone()),
        })?;
        driver.set_kda_mode(kda);
        Ok(driver)
    }

    // Smallest `local` over the ranks of this stage, and over the other stage too when `across` is set.
    fn agree_min(&self, local: u64, across: bool) -> Result<u64> {
        self.agree.stage_min.fetch_min(local, Ordering::SeqCst);
        self.barrier.wait();
        if self.rank == 0 {
            let mut min = self.agree.stage_min.swap(u64::MAX, Ordering::SeqCst);
            if across {
                min = with_links(|links| links.all_min(min))?;
            }
            self.agree.result.store(min, Ordering::SeqCst);
        }
        self.barrier.wait();
        Ok(self.agree.result.load(Ordering::SeqCst))
    }

    // A value only the last stage has (its rank 0's), on every rank of both stages.
    fn from_last(&self, value: u64) -> Result<u64> {
        let mine = if self.plan.spec.head && self.rank == 0 {
            value
        } else {
            u64::MAX
        };
        self.agree_min(mine, true)
    }

    fn log(&self) -> bool {
        self.rank == 0
    }

    fn head(&self) -> bool {
        self.plan.spec.head
    }

    // The rank that holds full logits: the last stage's rank 0.
    fn logits_rank(&self) -> bool {
        self.head() && self.log()
    }

    fn tag(&self) -> &'static str {
        match self.plan.index {
            StageIndex::First => "S0",
            StageIndex::Last => "S1",
        }
    }

    fn phase(&self, name: &str, edge: &str) {
        if self.log() {
            println!(
                "SPECPHASE {} {name} {edge} unix={:.3}",
                self.tag(),
                unix_secs()
            );
        }
    }

    fn free_bytes(&self) -> Result<u64> {
        let (free, _) = self
            .dev
            .as_cuda_device()?
            .cuda_stream()
            .context()
            .mem_get_info()
            .map_err(candle_core::Error::wrap)?;
        Ok(free as u64)
    }

    // `batch` copies of the prompt `[batch, len]`, on the first stage only.
    fn prompt_rows(&self, ids: &[u32], batch: usize) -> Result<Option<Tensor>> {
        if !self.plan.spec.embed {
            return Ok(None);
        }
        let rows = ids.repeat(batch);
        Ok(Some(Tensor::from_vec(rows, (batch, ids.len()), &self.dev)?))
    }

    fn prompt_tensor(&self, ids: &[u32]) -> Result<Option<Tensor>> {
        self.prompt_rows(ids, 1)
    }
}

// Loads this stage's layers on the visible GPUs, one thread per rank, joins the pipeline and runs `work` on every rank.
fn run_stage<F>(env: &SpecEnv, work: F) -> Result<()>
where
    F: Fn(&RankCtx<'_>) -> Result<()> + Sync,
{
    let dir = Path::new(HF_DIR);
    ensure!(
        dir.join(HF_INDEX_FILE).exists(),
        "no checkpoint at {HF_DIR}"
    );
    mistralrs_quant::v100_set_enabled(true);
    let ckpt = Glm5NextHfCheckpoint::open(dir)?;
    let hf = ckpt.config()?;
    let plan = stage_plan(
        env.stage,
        hf.model.num_hidden_layers,
        None,
        env.session.clone(),
    )?;
    set_pipeline_stage(plan.pipeline.clone())
        .map_err(|_| anyhow::anyhow!("the process already has another pipeline stage"))?;
    let nccl_id = Id::new();
    let barrier = Barrier::new(STAGE_TP_WORLD);
    let agree = Agree {
        stage_min: AtomicU64::new(u64::MAX),
        result: AtomicU64::new(0),
    };
    std::thread::scope(|s| {
        let handles: Vec<_> =
            (0..STAGE_TP_WORLD)
                .map(|rank| {
                    let (ckpt, hf, plan, barrier, agree, work) =
                        (&ckpt, &hf, &plan, &barrier, &agree, &work);
                    s.spawn(move || {
                        let body =
                            || -> Result<()> {
                                let dev = Device::new_cuda(rank)?;
                                dev.as_cuda_device()?
                                    .cuda_stream()
                                    .context()
                                    .bind_to_thread()
                                    .map_err(candle_core::Error::wrap)?;
                                // The NCCL ring sums an element in an order that moves with the message size; the push
                                // all-reduce sums in rank order, as the IPC one of serving does.
                                let comm = Arc::new(Comm::from_device_in_process(
                                    nccl_id,
                                    &dev,
                                    rank,
                                    STAGE_TP_WORLD,
                                    InProcessPush::On,
                                )?);
                                let begin = Instant::now();
                                let (vb, experts) =
                                    crate::models::glm5_next::test_load::TestLoad::from_env()
                                        .weights(&ckpt, &hf, DType::F16, &dev)?;
                                let mut model = Glm5NextModel::new_stage(
                                    &hf.model,
                                    vb,
                                    &comm,
                                    DType::F16,
                                    &experts,
                                    &plan.spec,
                                )?;
                                if plan.spec.embed {
                                    model.move_embedding_to_host()?;
                                }
                                crate::pipeline::cuda_graph::trim_cuda_graph_memory(
                                    &dev.as_cuda_device()?.cuda_stream(),
                                )?;
                                dev.synchronize()?;
                                if rank == 0 {
                                    println!("load {:.1} s", begin.elapsed().as_secs_f64());
                                }
                                barrier.wait();
                                let runtime = connect_stage(LinkSetup {
                                    plan,
                                    num_layers: hf.model.num_hidden_layers,
                                    spec: handoff_spec(
                                        hf.model.mhc_expansion_rate * hf.model.hidden_size,
                                        STREAM_DTYPE,
                                    )?,
                                    max_rows: mailbox_rows(
                                        HandoffMode::Sliced,
                                        MAILBOX_ROWS,
                                        STAGE_TP_WORLD,
                                    ),
                                    depth: NonZeroUsize::new(DEFAULT_MAILBOX_DEPTH).unwrap(),
                                    rank,
                                    tp_size: STAGE_TP_WORLD,
                                    transport: Transport::Host,
                                    handoff: HandoffMode::Sliced,
                                    device: &dev,
                                })?;
                                work(&RankCtx {
                                    rank,
                                    dev,
                                    model,
                                    runtime,
                                    plan,
                                    barrier,
                                    agree,
                                    env,
                                    hf,
                                    gather: AllGather::new(&comm, 0),
                                })
                            };
                        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(body)) {
                            Ok(Ok(())) => {}
                            Ok(Err(e)) => {
                                eprintln!("rank {rank} failed: {e:?}");
                                stop_group(&format!("rank {rank} failed"));
                            }
                            Err(_) => stop_group(&format!("rank {rank} panicked")),
                        }
                    })
                })
                .collect();
        for h in handles {
            h.join().expect("rank thread panicked");
        }
    });
    Ok(())
}

// Greedy decode with the existing driver (graph single-token steps, no stop) of `batch` copies of the prompt: every
// row's ids, and row 0's logits per step on the logits rank when `logits` is set. The driver is gone after.
struct Reference {
    rows: Vec<Vec<u32>>,
    logits: Vec<Vec<f32>>,
    step_ms: f64,
}

impl Reference {
    fn ids(&self) -> &[u32] {
        &self.rows[0]
    }
}

fn decode_rows(
    r: &RankCtx<'_>,
    prompt: &[u32],
    batch: usize,
    tokens: usize,
    logits: bool,
) -> Result<Reference> {
    let mut driver = r.reference_driver(prompt.len() + tokens + CACHE_ROOM)?;
    driver.set_keep_logits(logits && r.log());
    let ids = r.prompt_rows(prompt, batch)?;
    let g = generate(
        &mut driver,
        ids.as_ref(),
        &GenerationPlan {
            batch,
            prompt_len: prompt.len(),
            max_new: tokens,
            stop: &[],
            mode: PassMode::Graph,
        },
    )?;
    let kept = driver.take_logit_log();
    drop(driver);
    r.dev.synchronize()?;
    Ok(Reference {
        rows: g.rows,
        logits: kept,
        step_ms: median(&g.step_ms),
    })
}

fn reference_stream(
    r: &RankCtx<'_>,
    prompt: &[u32],
    tokens: usize,
    logits: bool,
) -> Result<Reference> {
    decode_rows(r, prompt, 1, tokens, logits)
}

// The b1 stream with the greedy head kernels picking every id, as serving decodes; it keeps no logits.
fn greedy_stream(r: &RankCtx<'_>, prompt: &[u32], tokens: usize) -> Result<Reference> {
    let mut driver = r.reference_driver(prompt.len() + tokens + CACHE_ROOM)?;
    driver.set_head(Glm5NextHeadMode::Greedy);
    let ids = r.prompt_rows(prompt, 1)?;
    let g = generate(
        &mut driver,
        ids.as_ref(),
        &GenerationPlan {
            batch: 1,
            prompt_len: prompt.len(),
            max_new: tokens,
            stop: &[],
            mode: PassMode::Graph,
        },
    )?;
    drop(driver);
    r.dev.synchronize()?;
    Ok(Reference {
        rows: g.rows,
        logits: Vec::new(),
        step_ms: median(&g.step_ms),
    })
}

fn vocab(r: &RankCtx<'_>) -> u32 {
    r.hf.model.vocab_size as u32
}

// Medians of the measured rounds' GPU times (the first `skip` rounds are warm-up).
fn time_medians(times: &[RoundTimes], skip: usize) -> RoundTimes {
    let t = &times[skip.min(times.len())..];
    let of = |f: fn(&RoundTimes) -> f64| median(&t.iter().map(f).collect::<Vec<_>>());
    RoundTimes {
        compute_ms: of(|t| t.compute_ms),
        io_ms: of(|t| t.io_ms),
        argmax_ms: of(|t| t.argmax_ms),
        commit_ms: of(|t| t.commit_ms),
    }
}

// Agreement of teacher-forced verify rows with b1 decode at the same positions.
#[derive(Default)]
struct Agreement {
    ids_equal: usize,
    ids: usize,
    rows_bitequal: usize,
    row0_bitequal: usize,
    rows: usize,
    row0s: usize,
    max_diff: f32,
    // b1's top1-top2 gap where the verify argmax differs from b1's.
    mismatch_gaps: Vec<f32>,
    // |dlogit| of b1's two best ids between the verify row and b1, at every compared position.
    top2_diffs: Vec<f32>,
}

impl Agreement {
    fn line(&self, logits: bool) -> String {
        let ids = format!("ids_equal_b1={}/{}", self.ids_equal, self.ids);
        if !logits {
            return ids;
        }
        format!(
            "{ids} rows_bitequal_b1={}/{} row0_bitequal_b1={}/{} max_abs_logit_diff={:.4} mismatch_gap_min/med/max={} top2_dlogit_min/med/max={}",
            self.rows_bitequal,
            self.rows,
            self.row0_bitequal,
            self.row0s,
            self.max_diff,
            spread(&self.mismatch_gaps),
            spread(&self.top2_diffs)
        )
    }
}

// `rounds` rounds of `rows` true tokens from position `n` along the b1 stream, every row kept whatever the verify
// argmax says; returns the next position.
struct Forced<'a> {
    reference: &'a Reference,
    rows: usize,
    rounds: usize,
    warm: usize,
    mode: PassMode,
    attention: VerifyAttention,
}

fn teacher_forced(
    r: &RankCtx<'_>,
    driver: &mut SpecDriver<'_>,
    mut n: usize,
    f: &Forced<'_>,
    agreement: &mut Agreement,
) -> Result<usize> {
    let s = f.reference.ids();
    for round in 0..f.rounds {
        let input = &s[n - 1..n - 1 + f.rows];
        let measured = round >= f.warm;
        let out = driver.round(input, f.mode, f.attention, measured && r.logits_rank())?;
        driver.commit(f.rows, f.rows, f.attention)?;
        if measured {
            for (i, &g) in out.argmax.iter().enumerate() {
                agreement.ids += 1;
                agreement.ids_equal += usize::from(g == s[n + i]);
            }
            if let Some(logits) = &out.logits {
                let rows = logits.squeeze(0)?.to_dtype(DType::F32)?.to_vec2::<f32>()?;
                for (i, row) in rows.iter().enumerate() {
                    let Some(b1) = f.reference.logits.get(n + i) else {
                        continue;
                    };
                    let same = bit_equal(row, b1);
                    agreement.rows += 1;
                    agreement.rows_bitequal += usize::from(same);
                    if i == 0 {
                        agreement.row0s += 1;
                        agreement.row0_bitequal += usize::from(same);
                    }
                    agreement.max_diff = agreement.max_diff.max(max_abs_diff(row, b1));
                    let (i1, v1, i2, v2) = top2(b1);
                    agreement
                        .top2_diffs
                        .push((row[i1] - v1).abs().max((row[i2] - v2).abs()));
                    if out.argmax[i] != s[n + i] {
                        agreement.mismatch_gaps.push(v1 - v2);
                    }
                }
            }
        }
        n += f.rows;
    }
    Ok(n)
}

// The multi-token and the verify path teacher-forced along the b1 stream of long contexts, eager, with GPU times.
fn baseline_phase(r: &RankCtx<'_>, tokenizer: &Tokenizer) -> Result<()> {
    r.phase("baseline", "start");
    let rows_list = r.env.ks.iter().map(SpecConfig::rows).collect::<Vec<_>>();
    let per_leg = BASE_WARM_ROUNDS + r.env.base_rounds;
    for &ctx in &r.env.contexts {
        let prompt = long_prompt_ids(tokenizer, ctx, LONG_TAIL)?;
        let total = 1 + per_leg * rows_list.iter().sum::<usize>() + MAX_BLOCK;
        let reference = reference_stream(r, &prompt, total, true)?;
        if r.log() {
            println!(
                "SPECBASE {} ctx={} b1 graph median step ms {:.2} over {} tokens",
                r.tag(),
                prompt.len(),
                reference.step_ms,
                reference.ids().len()
            );
        }
        for attention in [VerifyAttention::Prefill, VerifyAttention::Verify] {
            let mut driver = r.spec_driver(prompt.len() + total + CACHE_ROOM, r.env.exact_kda())?;
            driver.set_timing(true);
            let ids = r.prompt_tensor(&prompt)?;
            let first = driver.prefill(ids.as_ref(), prompt.len())?;
            ensure!(
                first == reference.ids()[0],
                "the prefill token {first} is not the b1 token {}",
                reference.ids()[0]
            );
            let mut n = 1;
            for &rows in &rows_list {
                let mut agreement = Agreement::default();
                n = teacher_forced(
                    r,
                    &mut driver,
                    n,
                    &Forced {
                        reference: &reference,
                        rows,
                        rounds: per_leg,
                        warm: BASE_WARM_ROUNDS,
                        mode: PassMode::Eager,
                        attention,
                    },
                    &mut agreement,
                )?;
                let (times, _) = driver.round_times()?;
                let t = time_medians(&times, BASE_WARM_ROUNDS);
                if r.log() {
                    println!(
                        "SPECBASE {} ctx={} rows={rows} path={} kda={} eager rounds={} gpu_compute_ms={:.3} io_ms={:.3} {}",
                        r.tag(),
                        prompt.len(),
                        attention_label(attention),
                        kda_label(r.env.exact_kda()),
                        r.env.base_rounds,
                        t.compute_ms,
                        t.io_ms,
                        agreement.line(r.head())
                    );
                }
            }
            drop(driver);
            r.dev.synchronize()?;
        }
        r.agree_min(0, true)?;
    }
    r.phase("baseline", "end");
    Ok(())
}

struct Prompt {
    name: &'static str,
    ids: Vec<u32>,
}

fn prompts(tokenizer: &Tokenizer) -> Result<Vec<Prompt>> {
    Ok(vec![
        Prompt {
            name: "short",
            ids: encode(tokenizer, PROMPT)?,
        },
        Prompt {
            name: "2k",
            ids: long_prompt_ids(tokenizer, SWITCH_PROMPT_TOKENS, LONG_TAIL)?,
        },
        Prompt {
            name: "8k",
            ids: long_prompt_ids(tokenizer, LONG_PROMPT_TOKENS, LONG_TAIL)?,
        },
        Prompt {
            name: "explain",
            ids: encode(tokenizer, EXPLAIN_PROMPT)?,
        },
        Prompt {
            name: "2k-explain",
            ids: long_prompt_ids(tokenizer, SWITCH_PROMPT_TOKENS, EXPLAIN_TAIL)?,
        },
    ])
}

// Batch decode of `batch` identical rows against b1 decode: row 0's logits bitwise per step while the contexts agree,
// and whether every row picks the same ids.
fn w1_phase(r: &RankCtx<'_>, prompts: &[Prompt]) -> Result<()> {
    r.phase("w1", "start");
    let steps = r.env.w1_steps;
    for prompt in prompts.iter().filter(|p| W1_PROMPTS.contains(&p.name)) {
        let b1 = reference_stream(r, &prompt.ids, steps, true)?;
        for &batch in &r.env.w1_batches {
            let run = decode_rows(r, &prompt.ids, batch, steps, true)?;
            let rows_identical = run.rows.iter().all(|row| row == &run.rows[0]);
            let first_div = run.ids().iter().zip(b1.ids()).position(|(a, b)| a != b);
            // Step i's logits come from the context of ids 0..i, the same in both runs up to the first divergence.
            let compared = first_div
                .map_or(steps, |d| d + 1)
                .min(run.logits.len())
                .min(b1.logits.len());
            let bitequal = (0..compared)
                .filter(|&i| bit_equal(&run.logits[i], &b1.logits[i]))
                .count();
            let first_logit_diff =
                (0..compared).find(|&i| !bit_equal(&run.logits[i], &b1.logits[i]));
            let max_diff = (0..compared)
                .map(|i| max_abs_diff(&run.logits[i], &b1.logits[i]))
                .fold(0f32, f32::max);
            if r.log() {
                let logits = if r.head() {
                    format!(
                        " logits_bitequal_steps={bitequal}/{compared} first_logit_mismatch_step={} max_abs_logit_diff={max_diff:.4}",
                        first_logit_diff.map_or("none".into(), |s| s.to_string())
                    )
                } else {
                    String::new()
                };
                println!(
                    "SPECW1 {} {} batch={batch} steps={steps} rows_identical_ids={rows_identical} first_id_divergence_vs_b1={} b{batch}_step_ms={:.2} b1_step_ms={:.2}{logits}",
                    r.tag(),
                    prompt.name,
                    first_div.map_or("none".into(), |s| s.to_string()),
                    run.step_ms,
                    b1.step_ms
                );
            }
            if r.env.expect == Expect::BitEqual {
                ensure!(
                    rows_identical && first_div.is_none() && bitequal == compared,
                    "{} batch {batch}: batched decode is not bit-equal to single-row decode (identical rows {rows_identical}, first id divergence {first_div:?}, {bitequal}/{compared} logits steps bit-equal)",
                    prompt.name
                );
            }
        }
        r.agree_min(0, true)?;
    }
    r.phase("w1", "end");
    Ok(())
}

// The verify path teacher-forced along every prompt's b1 stream, per k, KDA mode and pass mode.
fn tf_phase(r: &RankCtx<'_>, prompts: &[Prompt]) -> Result<()> {
    r.phase("tf", "start");
    let tokens = r.env.tokens;
    for prompt in prompts {
        let reference = reference_stream(r, &prompt.ids, tokens + MAX_VERIFY_ROWS, true)?;
        let mut driver = r.spec_driver(
            CORRECTNESS_CACHE_TOKENS.max(prompt.ids.len() + tokens + CACHE_ROOM),
            r.env.exact_kda(),
        )?;
        let ids = r.prompt_tensor(&prompt.ids)?;
        for &kda in &r.env.kda {
            driver.set_kda_mode(kda);
            for k in &r.env.ks {
                for &mode in &r.env.modes {
                    driver.reset();
                    driver.prefill(ids.as_ref(), prompt.ids.len())?;
                    let mut agreement = Agreement::default();
                    let rows = k.rows();
                    teacher_forced(
                        r,
                        &mut driver,
                        1,
                        &Forced {
                            reference: &reference,
                            rows,
                            rounds: (tokens - 1) / rows,
                            warm: 0,
                            mode,
                            attention: VerifyAttention::Verify,
                        },
                        &mut agreement,
                    )?;
                    if r.log() {
                        println!(
                            "SPECTF {} {} k={} kda={} {}: positions={} match={:.4} {}",
                            r.tag(),
                            prompt.name,
                            k.block(),
                            kda_label(kda),
                            mode_label(mode),
                            agreement.ids,
                            agreement.ids_equal as f64 / agreement.ids.max(1) as f64,
                            agreement.line(r.head())
                        );
                    }
                    r.env.expect.check(
                        &agreement,
                        &format!(
                            "{} verify rows k={} kda={} {}",
                            prompt.name,
                            k.block(),
                            kda_label(kda),
                            mode_label(mode)
                        ),
                    )?;
                }
            }
        }
        // One-row verify passes: bit-equal to b1 decode unless the verify machinery itself differs.
        driver.set_kda_mode(r.env.exact_kda());
        for mode in [PassMode::Eager, PassMode::Graph] {
            driver.reset();
            driver.prefill(ids.as_ref(), prompt.ids.len())?;
            let mut agreement = Agreement::default();
            teacher_forced(
                r,
                &mut driver,
                1,
                &Forced {
                    reference: &reference,
                    rows: 1,
                    rounds: tokens - 1,
                    warm: 0,
                    mode,
                    attention: VerifyAttention::Verify,
                },
                &mut agreement,
            )?;
            if r.log() {
                println!(
                    "SPECR1 {} {} kda={} {} rows=1 against b1 graph decode: positions={} {}",
                    r.tag(),
                    prompt.name,
                    kda_label(r.env.exact_kda()),
                    mode_label(mode),
                    agreement.ids,
                    agreement.line(r.head())
                );
            }
            r.env.expect.check(
                &agreement,
                &format!("{} one-row verify {}", prompt.name, mode_label(mode)),
            )?;
        }
        // The greedy head: verify rows against the b1 stream that the same head kernels picked.
        let greedy = greedy_stream(r, &prompt.ids, tokens + MAX_VERIFY_ROWS)?;
        driver.set_head(VerifyHead::Greedy);
        for &mode in &r.env.modes {
            driver.reset();
            driver.prefill(ids.as_ref(), prompt.ids.len())?;
            let mut agreement = Agreement::default();
            teacher_forced(
                r,
                &mut driver,
                1,
                &Forced {
                    reference: &greedy,
                    rows: MAX_VERIFY_ROWS,
                    rounds: (tokens - 1) / MAX_VERIFY_ROWS,
                    warm: 0,
                    mode,
                    attention: VerifyAttention::Verify,
                },
                &mut agreement,
            )?;
            if r.log() {
                println!(
                    "SPECGREEDY {} {} rows={MAX_VERIFY_ROWS} {} greedy head against greedy b1 decode: {}",
                    r.tag(),
                    prompt.name,
                    mode_label(mode),
                    agreement.line(false)
                );
            }
            r.env.expect.check(
                &agreement,
                &format!("{} greedy-head verify {}", prompt.name, mode_label(mode)),
            )?;
        }
        driver.set_head(VerifyHead::Logits);
        drop(driver);
        r.dev.synchronize()?;
        r.agree_min(0, true)?;
    }
    r.phase("tf", "end");
    Ok(())
}

// Row 0 of every layer's output streams of two paths: the first layer that differs and every layer's max |diff|.
fn layer_line(r: &RankCtx<'_>, decode: &[Tensor], verify: &[Tensor]) -> Result<(bool, String)> {
    let cfg = &r.hf.model;
    let row = |t: &Tensor| -> Result<Vec<f32>> {
        Ok(t.narrow(1, 0, 1)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?)
    };
    let mut first = None;
    let mut diffs = Vec::with_capacity(decode.len());
    for (i, (a, b)) in decode.iter().zip(verify).enumerate() {
        let (a, b) = (row(a)?, row(b)?);
        let idx = r.plan.spec.layers.start + i;
        let attn = match cfg.layer_type(idx) {
            Glm5NextLayerType::LinearAttention => "kda",
            Glm5NextLayerType::MlaAttention => "mla",
        };
        let ffn = if cfg.is_moe_layer(idx) {
            "moe"
        } else {
            "dense"
        };
        if first.is_none() && !bit_equal(&a, &b) {
            first = Some(format!("L{idx}({attn}+{ffn})"));
        }
        diffs.push(format!("L{idx}:{:.2e}", max_abs_diff(&a, &b)));
    }
    Ok((
        first.is_none(),
        format!(
            "first_nonequal={} per_layer=[{}]",
            first.unwrap_or_else(|| "none".into()),
            diffs.join(" ")
        ),
    ))
}

fn logits_row0(r: &RankCtx<'_>, streams: &Tensor) -> Result<Vec<f32>> {
    Ok(r.model
        .head_rows(streams)?
        .narrow(1, 0, 1)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?)
}

// The next token after the prompt through the single-token decode layers and through verify passes of R rows (row 0
// the same token and position), on identical caches, eager. Stage 1 runs both paths on the same incoming row 0 (the
// stage-0 decode output) so each stage's own first difference shows.
fn layer_phase(r: &RankCtx<'_>, prompts: &[Prompt]) -> Result<()> {
    use super::spec::TapPath;
    r.phase("layer", "start");
    let cfg = &r.hf.model;
    let (n, d) = (cfg.mhc_expansion_rate, cfg.hidden_size);
    for prompt in prompts.iter().filter(|p| p.name == W1_PROMPTS[0]) {
        let reference = reference_stream(r, &prompt.ids, MAX_VERIFY_ROWS, false)?;
        let s = reference.ids();
        let ids = r.prompt_tensor(&prompt.ids)?;
        let cache_tokens = prompt.ids.len() + MAX_VERIFY_ROWS + CACHE_ROOM;
        for rows in [2, MAX_VERIFY_ROWS] {
            let mut a = r.spec_driver(cache_tokens, r.env.exact_kda())?;
            let mut b = r.spec_driver(cache_tokens, r.env.exact_kda())?;
            a.prefill(ids.as_ref(), prompt.ids.len())?;
            b.prefill(ids.as_ref(), prompt.ids.len())?;
            let forward = r.runtime.begin_forward();
            let (decode, verify) = if r.plan.spec.embed {
                let one = Tensor::from_slice(&s[..1], (1, 1), &r.dev)?;
                let many = Tensor::from_slice(&s[..rows], (1, rows), &r.dev)?;
                let decode = r.model.forward_stage_layer_streams(
                    Glm5NextStageIn::Ids(&one),
                    a.cache_mut(),
                    TapPath::Decode,
                )?;
                let verify = r.model.forward_stage_layer_streams(
                    Glm5NextStageIn::Ids(&many),
                    b.cache_mut(),
                    TapPath::Verify,
                )?;
                let (Some(a_out), Some(b_out)) = (decode.last(), verify.last()) else {
                    anyhow::bail!("the stage ran no layers");
                };
                let send =
                    Tensor::cat(&[a_out, &b_out.narrow(1, 1, rows - 1)?], 1)?.contiguous()?;
                forward.hand_off(rows, &[&send])?;
                (decode, verify)
            } else {
                let incoming = forward
                    .receive(rows)?
                    .pop()
                    .ok_or_else(|| anyhow::anyhow!("the handoff carried no streams"))?
                    .reshape((1, rows, n, d))?;
                let first = incoming.narrow(1, 0, 1)?.contiguous()?;
                let decode = r.model.forward_stage_layer_streams(
                    Glm5NextStageIn::Streams(&first),
                    a.cache_mut(),
                    TapPath::Decode,
                )?;
                let verify = r.model.forward_stage_layer_streams(
                    Glm5NextStageIn::Streams(&incoming),
                    b.cache_mut(),
                    TapPath::Verify,
                )?;
                forward.finish()?;
                (decode, verify)
            };
            let (layers_equal, line) = layer_line(r, &decode, &verify)?;
            // The head on the decode streams, on the verify streams' row 0 alone and on all verify rows.
            let (head_equal, head) = match (r.head(), decode.last(), verify.last()) {
                (true, Some(a_out), Some(b_out)) => {
                    let la = logits_row0(r, a_out)?;
                    let lb = logits_row0(r, &b_out.narrow(1, 0, 1)?.contiguous()?)?;
                    let lr = logits_row0(r, b_out)?;
                    (
                        bit_equal(&la, &lb) && bit_equal(&la, &lr),
                        format!(
                            " head row0 vs decode: one-row head on the verify streams bitequal={} max {:.4}; R-row head bitequal={} max {:.4}",
                            bit_equal(&la, &lb),
                            max_abs_diff(&la, &lb),
                            bit_equal(&la, &lr),
                            max_abs_diff(&la, &lr)
                        ),
                    )
                }
                _ => (true, String::new()),
            };
            r.runtime.exchange_outcomes(0, Vec::new)?;
            if r.log() {
                println!(
                    "SPECLAYER {} {} R={rows} kda={} eager: {line}{head}",
                    r.tag(),
                    prompt.name,
                    kda_label(r.env.exact_kda())
                );
            }
            if r.env.expect == Expect::BitEqual {
                ensure!(
                    layers_equal && head_equal,
                    "{} R={rows}: row 0 of the verify pass is not bit-equal to the decode step: {line}{head}",
                    prompt.name
                );
            }
            drop((a, b));
            r.dev.synchronize()?;
            r.agree_min(0, true)?;
        }
    }
    r.phase("layer", "end");
    Ok(())
}

fn describe_divergence(
    r: &RankCtx<'_>,
    label: &str,
    run: &SpecRounds,
    tokens: &[u32],
    reference: &[u32],
) {
    match compare_ids(tokens, &reference[..reference.len().min(tokens.len())]) {
        Comparison::Same | Comparison::Length { .. } => {
            println!(
                "SPECCHECK {} {label}: PASS {} ids equal b1",
                r.tag(),
                tokens.len()
            );
        }
        Comparison::Diverged {
            step,
            got,
            expected,
        } => {
            let detail = run
                .divergence
                .as_ref()
                .and_then(|d| {
                    let row = d.logits.as_ref()?.get(step.checked_sub(d.round_start)?)?;
                    let (best, top, second) = top_two(row);
                    Some(format!(
                        "row {} logit chosen {:.4} b1 id {:.4} gap {:.4} (top {best} {top:.4}, second {second:.4})",
                        step - d.round_start,
                        row[got as usize],
                        row[expected as usize],
                        row[got as usize] - row[expected as usize]
                    ))
                })
                .unwrap_or_else(|| "no logits on this stage".into());
            println!(
                "SPECCHECK {} {label}: FAIL step {step} chose {got}, b1 chose {expected}; {detail}",
                r.tag()
            );
        }
    }
}

// One speculative run with oracle drafts from `stream`: prefill, then rounds until `tokens` tokens.
struct SpecCase<'a> {
    prompt: &'a Prompt,
    stream: &'a [u32],
    block: usize,
    corruption: &'a Corruption,
    mode: PassMode,
    tokens: usize,
}

impl<'a> SpecCase<'a> {
    fn new(
        prompt: &'a Prompt,
        block: usize,
        mode: PassMode,
        corruption: &'a Corruption,
        stream: &'a [u32],
        tokens: usize,
    ) -> Self {
        Self {
            prompt,
            stream,
            block,
            corruption,
            mode,
            tokens,
        }
    }
}

fn spec_case(
    r: &RankCtx<'_>,
    driver: &mut SpecDriver<'_>,
    ids: Option<&Tensor>,
    case: &SpecCase<'_>,
) -> Result<(Vec<u32>, SpecRounds)> {
    let mut oracle = OracleDrafts::new(case.stream.to_vec(), vocab(r), case.block, case.corruption)
        .map_err(anyhow::Error::msg)?;
    driver.reset();
    let first = driver.prefill(ids, case.prompt.ids.len())?;
    let mut emitted = SpecTokens::new(first);
    let run = run_rounds(
        driver,
        &mut emitted,
        &mut oracle,
        &SpecPlan {
            mode: case.mode,
            attention: VerifyAttention::Verify,
            tokens: case.tokens,
            rounds: None,
            reference: Some(case.stream),
        },
    )?;
    let got = emitted.emitted()[..case.tokens.min(emitted.len())].to_vec();
    Ok((got, run))
}

fn run_line(run: &SpecRounds) -> String {
    format!(
        "rounds={} mean_len={:.3} hist={:?} round_ms_median={:.2} first_short={}",
        run.metrics.rounds(),
        run.metrics.mean_length(),
        run.metrics.histogram(),
        median(&run.round_ms),
        run.first_short
            .map_or("none".into(), |(round, at, kept)| format!(
                "round {round} after {at} tokens kept {kept}"
            ))
    )
}

// The speculative loop per k x pattern x mode against the b1 stream with the exact KDA mode; the fixed:0 run (every
// round commits one token through the verify rows) is the verify path's own greedy stream, which `selfcheck` drafts
// from with pattern none. The other KDA modes run none and fixed:0 at the largest k.
fn correct_phase(r: &RankCtx<'_>, prompts: &[Prompt]) -> Result<()> {
    r.phase("correct", "start");
    let tokens = r.env.tokens;
    let exact = r.env.exact_kda();
    let largest = r
        .env
        .ks
        .iter()
        .map(SpecConfig::block)
        .max()
        .unwrap_or(MAX_BLOCK);
    let (mut pass, mut fail, mut self_pass, mut self_fail) = (0, 0, 0, 0);
    for prompt in prompts {
        let reference = reference_stream(r, &prompt.ids, tokens + MAX_BLOCK, false)?;
        let b1 = reference.ids();
        if r.log() {
            println!(
                "SPECREF {} {} prompt={} tokens={} b1 graph median step ms {:.2} first ids {:?}",
                r.tag(),
                prompt.name,
                prompt.ids.len(),
                b1.len(),
                reference.step_ms,
                &b1[..b1.len().min(16)]
            );
        }
        let mut driver = r.spec_driver(
            CORRECTNESS_CACHE_TOKENS.max(prompt.ids.len() + tokens + CACHE_ROOM),
            exact,
        )?;
        let ids = r.prompt_tensor(&prompt.ids)?;
        for &kda in &r.env.kda {
            driver.set_kda_mode(kda);
            for k in &r.env.ks {
                if kda != exact && k.block() != largest {
                    continue;
                }
                for &mode in &r.env.modes {
                    let tag = format!(
                        "{} k={} kda={} {}",
                        prompt.name,
                        k.block(),
                        kda_label(kda),
                        mode_label(mode)
                    );
                    let zero = Corruption::Fixed(0);
                    let (greedy, greedy_run) = spec_case(
                        r,
                        &mut driver,
                        ids.as_ref(),
                        &SpecCase::new(prompt, k.block(), mode, &zero, b1, tokens),
                    )?;
                    let mut runs = vec![(format!("{tag} fixed:0"), greedy.clone(), greedy_run)];
                    for pattern in &r.env.patterns {
                        let corruption = pattern.corruption(k.block());
                        let fits = corruption.targets(k.block()).is_ok();
                        let wanted = kda == exact || corruption == Corruption::None;
                        if corruption == zero || !wanted {
                            continue;
                        }
                        let label = format!("{tag} {corruption}");
                        if !fits {
                            if r.log() {
                                println!("SPECSKIP {} {label}: does not fit k", r.tag());
                            }
                            continue;
                        }
                        let (got, run) = spec_case(
                            r,
                            &mut driver,
                            ids.as_ref(),
                            &SpecCase::new(prompt, k.block(), mode, &corruption, b1, tokens),
                        )?;
                        runs.push((label, got, run));
                    }
                    for (label, got, run) in &runs {
                        let same = got.as_slice() == &b1[..got.len()];
                        if same {
                            pass += 1;
                        } else {
                            fail += 1;
                        }
                        if r.log() {
                            println!(
                                "SPECRUN {} {label}: {} emitted={}",
                                r.tag(),
                                run_line(run),
                                got.len()
                            );
                            describe_divergence(r, label, run, got, b1);
                            let verdict =
                                match compare_ids(got, &greedy[..greedy.len().min(got.len())]) {
                                    Comparison::Same | Comparison::Length { .. } => {
                                        "same".to_string()
                                    }
                                    Comparison::Diverged {
                                        step,
                                        got,
                                        expected,
                                    } => format!("differs at step {step} ({got} vs {expected})"),
                                };
                            println!(
                                "SPECCHECK {} {label}: vs verify-greedy (fixed:0) {verdict}; vs b1 {}",
                                r.tag(),
                                if same { "equal" } else { "differs" }
                            );
                        }
                    }
                    // Drafts from the verify path's own greedy stream: a deterministic, row-position invariant
                    // verify path accepts every draft and reproduces that stream.
                    let self_tokens = greedy.len().saturating_sub(k.block());
                    let (got, run) = spec_case(
                        r,
                        &mut driver,
                        ids.as_ref(),
                        &SpecCase::new(
                            prompt,
                            k.block(),
                            mode,
                            &Corruption::None,
                            &greedy,
                            self_tokens,
                        ),
                    )?;
                    let same = got.as_slice() == &greedy[..got.len()];
                    if same && run.first_short.is_none() {
                        self_pass += 1;
                    } else {
                        self_fail += 1;
                    }
                    if r.log() {
                        let off = got.iter().zip(&greedy).position(|(a, b)| a != b);
                        println!(
                            "SPECSELF {} {tag} none on the fixed:0 stream: {} emitted={} equal_to_fixed0={same} first_difference={}",
                            r.tag(),
                            run_line(&run),
                            got.len(),
                            off.map_or("none".into(), |s| s.to_string())
                        );
                    }
                }
            }
        }
        drop(driver);
        r.dev.synchronize()?;
        r.agree_min(0, true)?;
    }
    if r.log() {
        println!(
            "SPECSUMMARY {} correct: {pass} runs equal b1, {fail} differ; selfcheck {self_pass} accept everything, {self_fail} do not",
            r.tag()
        );
    }
    r.phase("correct", "end");
    Ok(())
}

fn record(device: &Device) -> Result<CudaEvent> {
    Ok(device
        .as_cuda_device()?
        .cuda_stream()
        .record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))
        .map_err(candle_core::Error::wrap)?)
}

// GPU time of the head alone (final norm, lm_head shard, all-gather) on `rows` rows, last stage only.
fn head_ms(r: &RankCtx<'_>, rows: usize) -> Result<f64> {
    let cfg = &r.hf.model;
    let streams = Tensor::randn(
        0f32,
        1.0,
        (1, rows, cfg.mhc_expansion_rate, cfg.hidden_size),
        &r.dev,
    )?;
    for _ in 0..HEAD_WARM {
        r.model.head_rows(&streams)?;
    }
    let begin = record(&r.dev)?;
    for _ in 0..HEAD_ITERS {
        r.model.head_rows(&streams)?;
    }
    let end = record(&r.dev)?;
    r.dev.synchronize()?;
    Ok(f64::from(begin.elapsed_ms(&end).map_err(candle_core::Error::wrap)?) / HEAD_ITERS as f64)
}

// Graph-mode verify rounds per context, row count and KDA mode: wall time per round on stage 0, GPU time per stage,
// argmax and commit, the verify state's memory, and the head alone.
fn bench_phase(r: &RankCtx<'_>, tokenizer: &Tokenizer) -> Result<()> {
    r.phase("bench", "start");
    let per_leg = BENCH_WARM_ROUNDS + r.env.rounds;
    for &ctx in &r.env.contexts {
        let prompt = long_prompt_ids(tokenizer, ctx, LONG_TAIL)?;
        let total = 1 + per_leg * r.env.ks.iter().map(SpecConfig::rows).sum::<usize>() + MAX_BLOCK;
        let reference = reference_stream(r, &prompt, total, false)?;
        if r.log() {
            println!(
                "SPECB1 {} ctx={} b1 graph median step ms {:.2}",
                r.tag(),
                prompt.len(),
                reference.step_ms
            );
        }
        for &kda in &r.env.kda {
            let free_before = r.free_bytes()?;
            let mut driver = r.spec_driver(prompt.len() + total + CACHE_ROOM, kda)?;
            let ids = r.prompt_tensor(&prompt)?;
            let first = driver.prefill(ids.as_ref(), prompt.len())?;
            r.dev.synchronize()?;
            let free_prefilled = r.free_bytes()?;
            let mut emitted = SpecTokens::new(first);
            let mut free_verify = None;
            for k in &r.env.ks {
                let rows = k.rows();
                let mut oracle = OracleDrafts::new(
                    reference.ids().to_vec(),
                    vocab(r),
                    k.block(),
                    &r.env.bench_pattern,
                )
                .map_err(anyhow::Error::msg)?;
                driver.set_timing(true);
                r.agree_min(0, true)?;
                let run = run_rounds(
                    &mut driver,
                    &mut emitted,
                    &mut oracle,
                    &SpecPlan {
                        mode: PassMode::Graph,
                        attention: VerifyAttention::Verify,
                        tokens: usize::MAX,
                        rounds: Some(per_leg),
                        reference: None,
                    },
                )?;
                r.dev.synchronize()?;
                if free_verify.is_none() {
                    free_verify = Some(r.free_bytes()?);
                }
                driver.set_timing(false);
                let (times, commit_host) = driver.round_times()?;
                let t = time_medians(&times, BENCH_WARM_ROUNDS);
                let round = median(&run.round_ms[BENCH_WARM_ROUNDS.min(run.round_ms.len())..]);
                let commit_host_ms =
                    median(&commit_host[BENCH_WARM_ROUNDS.min(commit_host.len())..]);
                let us = |ms: f64| (ms * 1e3).round() as u64;
                let s1_compute = r.from_last(us(t.compute_ms))? as f64 / 1e3;
                let s1_io = r.from_last(us(t.io_ms))? as f64 / 1e3;
                if r.log() {
                    println!(
                        "SPECROUND {} ctx={} rows={rows} k={} kda={} pattern={} rounds={} mean_len={:.3} round_ms={round:.3} gpu_compute_ms={:.3} io_ms={:.3} argmax_gpu_ms={:.3} commit_ms={:.3} commit_host_ms={commit_host_ms:.3}",
                        r.tag(),
                        prompt.len(),
                        k.block(),
                        kda_label(kda),
                        r.env.bench_pattern,
                        r.env.rounds,
                        run.metrics.mean_length(),
                        t.compute_ms,
                        t.io_ms,
                        t.argmax_ms,
                        t.commit_ms,
                    );
                    if !r.head() {
                        println!(
                            "SPECSPLIT ctx={} rows={rows} kda={}: round {round:.3} = s0 compute {:.3} + s0 send {:.3} + s1 compute {s1_compute:.3} + token return/host {:.3} (s1 wait {s1_io:.3}); b1 step {:.2}",
                            prompt.len(),
                            kda_label(kda),
                            t.compute_ms,
                            t.io_ms,
                            round - t.compute_ms - t.io_ms - s1_compute,
                            reference.step_ms
                        );
                    }
                }
            }
            drop(driver);
            r.dev.synchronize()?;
            let free_after = r.free_bytes()?;
            println!(
                "SPECMEM {} rank {} ctx={} kda={}: free before {:.3} GiB, after prefill {:.3}, after the first verify leg {:.3} (verify state + graphs {:.3} GiB), after drop {:.3}",
                r.tag(),
                r.rank,
                prompt.len(),
                kda_label(kda),
                free_before as f64 / GIB,
                free_prefilled as f64 / GIB,
                free_verify.unwrap_or(0) as f64 / GIB,
                free_prefilled.saturating_sub(free_verify.unwrap_or(free_prefilled)) as f64 / GIB,
                free_after as f64 / GIB
            );
            r.agree_min(0, true)?;
        }
    }
    if r.head() {
        for k in &r.env.ks {
            let ms = head_ms(r, k.rows())?;
            if r.log() {
                println!(
                    "SPECHEAD S1 rows={}: head (hc mean norm, lm_head shard, all-gather) {ms:.3} ms",
                    k.rows()
                );
            }
        }
        let one = head_ms(r, 1)?;
        if r.log() {
            println!("SPECHEAD S1 rows=1: head {one:.3} ms");
        }
    }
    r.agree_min(0, true)?;
    r.phase("bench", "end");
    Ok(())
}

#[test]
#[ignore]
fn glm5_next_spec_run() -> Result<()> {
    let Some(env) = SpecEnv::from_env()? else {
        println!("set {STAGE_ENV}=0|1 (and run the other stage in a second process)");
        return Ok(());
    };
    run_phases(&env)
}

/// One stage process of the row-invariance phases (batched decode, teacher-forced verify rows, per-layer row 0), every
/// compared id and logits row required bit-equal to single-row decode.
pub(super) fn rowinv_run() -> Result<()> {
    let Some(mut env) = SpecEnv::from_env()? else {
        println!("set {STAGE_ENV}=0|1 (and run the other stage in a second process)");
        return Ok(());
    };
    env.phases = Phases::ROW_INVARIANCE;
    env.expect = Expect::BitEqual;
    run_phases(&env)
}

fn run_phases(env: &SpecEnv) -> Result<()> {
    let tokenizer = tokenizer()?;
    let prompts = if env.phases.correct || env.phases.tf || env.phases.w1 || env.phases.layer {
        prompts(&tokenizer)?
    } else {
        Vec::new()
    };
    run_stage(env, |r| {
        r.agree_min(0, true)?;
        if r.log() {
            println!(
                "SPECCONF {} rows={} expect={:?} phases={:?} ks={:?} patterns={:?} contexts={:?} kv={:?} tokens={} modes={:?} kda={:?} bench_pattern={} w1={:?}x{} prompts={:?} free_gib={:.2}",
                r.tag(),
                r.env.rows,
                r.env.expect,
                r.env.phases,
                r.env.ks.iter().map(SpecConfig::block).collect::<Vec<_>>(),
                r.env.patterns,
                r.env.contexts,
                r.env.kv,
                r.env.tokens,
                r.env.modes.iter().map(|&m| mode_label(m)).collect::<Vec<_>>(),
                r.env.kda.iter().map(|&m| kda_label(m)).collect::<Vec<_>>(),
                r.env.bench_pattern,
                r.env.w1_batches,
                r.env.w1_steps,
                prompts.iter().map(|p| (p.name, p.ids.len())).collect::<Vec<_>>(),
                r.free_bytes()? as f64 / GIB
            );
        }
        if env.phases.baseline {
            baseline_phase(r, &tokenizer)?;
        }
        if env.phases.w1 {
            w1_phase(r, &prompts)?;
        }
        if env.phases.tf {
            tf_phase(r, &prompts)?;
        }
        if env.phases.layer {
            layer_phase(r, &prompts)?;
        }
        if env.phases.correct {
            correct_phase(r, &prompts)?;
        }
        if env.phases.bench {
            bench_phase(r, &tokenizer)?;
        }
        r.agree_min(0, true)?;
        println!(
            "SPECMEM {} rank {} end: free {:.3} GiB",
            r.tag(),
            r.rank,
            r.free_bytes()? as f64 / GIB
        );
        Ok(())
    })
}

// Dense projections of a GLM layer at TP4 (rows x columns of the rank's weight): KDA merged in_proj and o_proj, MLA
// x_proj, q_proj and o_proj, dense MLP gate/up and down, shared expert gate/up and down, lm_head shard.
const GEMV_SHAPES: [(&str, usize, usize); 10] = [
    ("kda_in_proj", 6416, 4096),
    ("kda_o_proj", 4096, 2048),
    ("mla_x_proj", 2176, 4096),
    ("mla_q_proj", 4608, 1536),
    ("mla_o_proj", 4096, 4096),
    ("mlp_gate_up", 3072, 4096),
    ("mlp_down", 4096, 3072),
    ("shared_gate_up", 512, 4096),
    ("shared_down", 4096, 512),
    ("lm_head_shard", 38720, 4096),
];

// Row invariance of the f16 dense GEMV the layers run for at most 8 rows: one row against R copies of it.
#[test]
fn spec_gemv_row_invariance() -> Result<()> {
    mistralrs_quant::v100_set_enabled(true);
    let dev = Device::new_cuda(0)?;
    let mut variant = 0;
    for (name, n, k) in GEMV_SHAPES {
        let w = (Tensor::randn(0f32, 0.02, (n, k), &dev)?).to_dtype(DType::F16)?;
        let x = Tensor::randn(0f32, 1.0, (1, k), &dev)?.to_dtype(DType::F16)?;
        let Some(one) = mistralrs_quant::v100_dense_gemv(&x, &w, None)? else {
            println!("SPECGEMV {name} {n}x{k}: no V100 GEMV for one row");
            continue;
        };
        let one = one.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        for rows in 2..=MAX_VERIFY_ROWS {
            let xr = x.repeat((rows, 1))?.contiguous()?;
            let Some(out) = mistralrs_quant::v100_dense_gemv(&xr, &w, None)? else {
                println!("SPECGEMV {name} {n}x{k} R={rows}: no V100 GEMV");
                continue;
            };
            let out = out.to_dtype(DType::F32)?.to_vec2::<f32>()?;
            let differing = out.iter().filter(|row| !bit_equal(row, &one)).count();
            let max = out
                .iter()
                .map(|row| max_abs_diff(row, &one))
                .fold(0f32, f32::max);
            if differing > 0 {
                variant += 1;
            }
            println!(
                "SPECGEMV {name} {n}x{k} R={rows}: rows differing from the single row {differing}/{rows}, max abs diff {max:.6}"
            );
        }
    }
    println!("SPECGEMV summary: {variant} shape x R combinations not row invariant");
    Ok(())
}

#[test]
fn spec_env_lists_parse() {
    assert_eq!(
        "baseline,bench,w1".parse::<Phases>(),
        Ok(Phases {
            baseline: true,
            w1: true,
            tf: false,
            layer: false,
            correct: false,
            bench: true
        })
    );
    let patterns: Vec<Pattern> = parse_list(DEFAULT_PATTERNS, ';').unwrap();
    assert_eq!(patterns.len(), 7);
    assert_eq!(
        patterns[6].corruption(3),
        Corruption::Cycle(vec![0, 1, 2, 3])
    );
    assert_eq!("graph".parse::<Mode>(), Ok(Mode(PassMode::Graph)));
    assert_eq!(
        parse_list::<KdaVerifyMode>("sequential,fused", ','),
        Ok(DEFAULT_KDA.to_vec())
    );
    assert_eq!(top2(&[1.0, 5.0, 3.0, 4.0]), (1, 5.0, 3, 4.0));
}
