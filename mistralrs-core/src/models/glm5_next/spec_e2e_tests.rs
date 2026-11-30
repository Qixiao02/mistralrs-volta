//! Real-weight PP2xTP4 tests of end-to-end speculative decoding.
//!
//! `glm5_next_spec_e2e` is one stage process ($GLM5_SPEC_STAGE 0 or 1), m2-run.sh starts both. After one weight load,
//! per prompt set and prompt: the b1 greedy reference through the single-token graph path, then per k the speculative
//! loop with real drafts (`spec`) and the same loop teacher-forced along the b1 stream (`tf`); `det` runs one prompt
//! twice.

use std::{
    fmt::Display,
    num::NonZeroUsize,
    path::{Path, PathBuf},
    str::FromStr,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Barrier,
    },
    time::Instant,
};

use anyhow::{ensure, Context, Result};
use candle_core::{DType, Device, Tensor};
use mistralrs_quant::{
    distributed::{AllGather, InProcessPush},
    Comm, Id,
};
use tokenizers::Tokenizer;

use super::{
    config::{Glm5NextHfConfig, Glm5NextKvFormat, Glm5NextLayerType},
    drafter::{Drafter, DrafterEmbedding, DrafterExec, DrafterPrecision},
    hf_weights::{Glm5NextHfCheckpoint, HF_INDEX_FILE},
    model::Glm5NextModel,
    pass_route::PassKind,
    pp::{
        connect_stage, generate, handoff_spec, mailbox_rows, stage_plan, DriverSetup,
        GenerationPlan, HandoffMode, LinkSetup, PassMode, StageDriver, StageIndex, StagePlan,
        Transport, DEFAULT_MAILBOX_DEPTH, MAILBOX_ROWS, PP_SESSION, STAGE_TP_WORLD,
    },
    spec::{SpecConfig, SpecMetrics, VerifyHead},
    spec_e2e::{
        e2e_handoff_spec, run_e2e, AcceptSource, DraftSide, E2eDriver, E2ePlan, E2eRun, E2eSetup,
        RoundStat,
    },
    stage::{Glm5NextHeadMode, STREAM_DTYPE},
    tuning::{set_glm5_next_tuning, Glm5NextTuning},
};
use crate::{
    pipeline_parallel::{link::with_links, set_pipeline_stage, stop_group, SessionName},
    v100::glm5_kda_verify::KdaVerifyMode,
};

const HF_DIR: &str = "/models/GLM-5.3-Flash-NVFP4-caca4e6a";
const DRAFTER_DIR: &str = "/models/GLM-5.3-Flash-DFlash2-6cc6c481";
const DEFAULT_PROMPT_DIR: &str = "/tmp/glm5-test/prompts";
const STAGE_ENV: &str = "GLM5_SPEC_STAGE";
const SESSION_ENV: &str = "GLM5_SPEC_SESSION";
const PHASES_ENV: &str = "GLM5_E2E_PHASES";
const SETS_ENV: &str = "GLM5_E2E_SETS";
const KS_ENV: &str = "GLM5_E2E_KS";
const TOKENS_ENV: &str = "GLM5_E2E_TOKENS";
const PRECISION_ENV: &str = "GLM5_E2E_PRECISION";
const KDA_ENV: &str = "GLM5_E2E_KDA";
const MODE_ENV: &str = "GLM5_E2E_MODE";
const PROMPT_DIR_ENV: &str = "GLM5_E2E_PROMPT_DIR";
const MAX_PROMPTS_ENV: &str = "GLM5_E2E_MAX_PROMPTS";
const KV_ENV: &str = "GLM5_E2E_KV";
const B1_HEAD_ENV: &str = "GLM5_E2E_B1_HEAD";
const EXEC_ENV: &str = "GLM5_E2E_DRAFTER_EXEC";
const VERIFY_HEAD_ENV: &str = "GLM5_E2E_VERIFY_HEAD";
const CONTEXTS_ENV: &str = "GLM5_E2E_CONTEXTS";
const BENCH_PROMPT_DIR_ENV: &str = "GLM5_BENCH_PROMPT_DIR";
const BENCH_HEADROOM_BYTES: u64 = 768 << 20;
// The b1 reference runs on its own pipeline link, whose handoff carries the streams alone.
const B1_SESSION_SUFFIX: &str = "-b1";
const PROMPT_EXT: &str = "txt";
const GIB: f64 = (1u64 << 30) as f64;

const DEFAULT_KS: [usize; 3] = [3, 5, 7];
const DEFAULT_SETS: [PromptSet; 4] = [
    PromptSet::Mixed,
    PromptSet::Coding,
    PromptSet::Math,
    PromptSet::Gsm,
];
const DEFAULT_TOKENS: usize = 256;
const CACHE_ROOM: usize = 64;
const MIN_CACHE_TOKENS: usize = 16_384;
const PROMPT: &str = "[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>What is the capital of France? Answer with one word, then name one famous museum there.<|assistant|><think></think>";
const EXPLAIN_PROMPT: &str = "[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>Explain in detail how a CPU cache works.<|assistant|><think></think>";
const LONG_HEAD: &str =
    "[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>Here is a list of numbers: ";
const EXPLAIN_TAIL: &str =
    ". Ignore the list. Explain in detail how a CPU cache works.<|assistant|><think></think>";
const SWITCH_PROMPT_TOKENS: usize = 2036;
const MAX_FILLER_NUMBERS: usize = 1 << 16;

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
    spec: bool,
    tf: bool,
    det: bool,
}

impl Phases {
    const ALL: Self = Self {
        spec: true,
        tf: true,
        det: true,
    };
}

impl FromStr for Phases {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let mut phases = Self {
            spec: false,
            tf: false,
            det: false,
        };
        for item in raw.split(',').map(str::trim) {
            match item {
                "all" => phases = Self::ALL,
                "b1" => {}
                "spec" => phases.spec = true,
                "tf" => phases.tf = true,
                "det" => phases.det = true,
                other => return Err(format!("unknown phase {other:?}")),
            }
        }
        Ok(phases)
    }
}

/// A prompt set: the `.txt` files of `<prompt dir>/<set>/`, or the built-in development prompts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PromptSet {
    Mixed,
    Coding,
    Math,
    Gsm,
    Builtin,
}

impl PromptSet {
    fn label(self) -> &'static str {
        match self {
            Self::Mixed => "mixed",
            Self::Coding => "coding",
            Self::Math => "math",
            Self::Gsm => "gsm",
            Self::Builtin => "builtin",
        }
    }
}

impl FromStr for PromptSet {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim() {
            "mixed" => Ok(Self::Mixed),
            "coding" => Ok(Self::Coding),
            "math" => Ok(Self::Math),
            "gsm" => Ok(Self::Gsm),
            "builtin" => Ok(Self::Builtin),
            other => Err(format!(
                "prompt set {other:?} must be mixed, coding, math, gsm or builtin"
            )),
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

/// How the drafter runs in the spec phase: one mode, or each mode in turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExecChoice {
    Eager,
    Graph,
    Both,
}

impl ExecChoice {
    fn execs(self) -> Vec<DrafterExec> {
        match self {
            Self::Eager => vec![DrafterExec::Eager],
            Self::Graph => vec![DrafterExec::Graph],
            Self::Both => vec![DrafterExec::Eager, DrafterExec::Graph],
        }
    }
}

impl FromStr for ExecChoice {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim() {
            "eager" => Ok(Self::Eager),
            "graph" => Ok(Self::Graph),
            "both" => Ok(Self::Both),
            other => Err(format!(
                "drafter exec {other:?} must be eager, graph or both"
            )),
        }
    }
}

fn exec_label(exec: DrafterExec) -> &'static str {
    match exec {
        DrafterExec::Eager => "eager",
        DrafterExec::Graph => "graph",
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

struct E2eEnv {
    stage: StageIndex,
    session: SessionName,
    phases: Phases,
    sets: Vec<PromptSet>,
    ks: Vec<SpecConfig>,
    tokens: usize,
    precision: DrafterPrecision,
    kda: KdaVerifyMode,
    mode: PassMode,
    prompt_dir: PathBuf,
    max_prompts: Option<usize>,
    kv: Glm5NextKvFormat,
    b1_head: Glm5NextHeadMode,
    exec: ExecChoice,
    verify_head: VerifyHead,
    contexts: Vec<usize>,
    tuning: Glm5NextTuning,
}

impl E2eEnv {
    fn from_env() -> Result<Option<Self>> {
        let Some(stage) = env_value::<StageIndex>(STAGE_ENV)? else {
            return Ok(None);
        };
        let default_ks = DEFAULT_KS
            .iter()
            .map(|&k| SpecConfig::from_str(&k.to_string()))
            .collect::<Result<Vec<_>, _>>()
            .map_err(anyhow::Error::msg)?;
        let ks: Vec<SpecConfig> = env_list(KS_ENV, ',', default_ks)?;
        ensure!(!ks.is_empty(), "{KS_ENV} names no block size");
        let tokens = env_value(TOKENS_ENV)?.unwrap_or(DEFAULT_TOKENS);
        ensure!(tokens >= 2, "{TOKENS_ENV} must allow at least one round");
        let mode = env_value::<Mode>(MODE_ENV)?.map_or(PassMode::Graph, |m| m.0);
        let verify_head = env_value(VERIFY_HEAD_ENV)?.unwrap_or_default();
        ensure!(
            verify_head == VerifyHead::Logits || mode == PassMode::Graph,
            "{VERIFY_HEAD_ENV}=greedy needs {MODE_ENV}=graph"
        );
        let tuning = Glm5NextTuning::from_env().map_err(anyhow::Error::msg)?;
        set_glm5_next_tuning(tuning).map_err(|rejected| {
            anyhow::anyhow!("the process already declared another GLM-5.3 tuning than {rejected}")
        })?;
        Ok(Some(Self {
            stage,
            session: env_value(SESSION_ENV)?.unwrap_or_else(|| PP_SESSION.parse().unwrap()),
            phases: env_value(PHASES_ENV)?.unwrap_or(Phases::ALL),
            sets: env_list(SETS_ENV, ',', DEFAULT_SETS.to_vec())?,
            ks,
            tokens,
            precision: env_value(PRECISION_ENV)?.unwrap_or_default(),
            kda: env_value(KDA_ENV)?.unwrap_or(match tuning.kda_state {
                crate::models::glm5_next::tuning::KdaStateCodec::Leapquant => {
                    KdaVerifyMode::LeapQuant
                }
                crate::models::glm5_next::tuning::KdaStateCodec::F32 => KdaVerifyMode::Fused,
            }),
            mode,
            prompt_dir: env_value::<PathBuf>(PROMPT_DIR_ENV)?
                .unwrap_or_else(|| PathBuf::from(DEFAULT_PROMPT_DIR)),
            max_prompts: env_value(MAX_PROMPTS_ENV)?,
            kv: env_value(KV_ENV)?.unwrap_or(Glm5NextKvFormat::I8G64),
            b1_head: env_value(B1_HEAD_ENV)?.unwrap_or_default(),
            exec: env_value(EXEC_ENV)?.unwrap_or(ExecChoice::Eager),
            verify_head,
            contexts: env_list(CONTEXTS_ENV, ',', Vec::new())?,
            tuning,
        }))
    }

    fn largest_k(&self) -> SpecConfig {
        *self
            .ks
            .iter()
            .max_by_key(|k| k.block())
            .expect("ks is not empty")
    }
}

fn median(values: &[f64]) -> f64 {
    let mut v = values.to_vec();
    v.sort_by(f64::total_cmp);
    v.get(v.len() / 2).copied().unwrap_or(0.0)
}

fn list<T: Display>(values: &[T]) -> String {
    let items = values.iter().map(T::to_string).collect::<Vec<_>>();
    format!("[{}]", items.join(","))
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

fn decode(tokenizer: &Tokenizer, ids: &[u32]) -> Result<String> {
    tokenizer.decode(ids, true).map_err(anyhow::Error::msg)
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

struct Prompt {
    name: String,
    ids: Vec<u32>,
}

fn builtin_prompts(tokenizer: &Tokenizer) -> Result<Vec<Prompt>> {
    Ok(vec![
        Prompt {
            name: "short".into(),
            ids: encode(tokenizer, PROMPT)?,
        },
        Prompt {
            name: "explain".into(),
            ids: encode(tokenizer, EXPLAIN_PROMPT)?,
        },
        Prompt {
            name: "2k-explain".into(),
            ids: long_prompt_ids(tokenizer, SWITCH_PROMPT_TOKENS, EXPLAIN_TAIL)?,
        },
    ])
}

// The prompts of `set` in file name order, or none when its directory does not exist.
fn set_prompts(tokenizer: &Tokenizer, env: &E2eEnv, set: PromptSet) -> Result<Option<Vec<Prompt>>> {
    let mut prompts = if set == PromptSet::Builtin {
        builtin_prompts(tokenizer)?
    } else {
        let dir = env.prompt_dir.join(set.label());
        if !dir.is_dir() {
            return Ok(None);
        }
        let mut files = std::fs::read_dir(&dir)?
            .map(|e| Ok(e?.path()))
            .collect::<Result<Vec<PathBuf>>>()?;
        files.retain(|p| p.extension().is_some_and(|e| e == PROMPT_EXT));
        files.sort();
        files
            .iter()
            .map(|path| {
                let text = std::fs::read_to_string(path)
                    .with_context(|| format!("reading {}", path.display()))?;
                let text = text.strip_suffix('\n').unwrap_or(&text);
                Ok(Prompt {
                    name: path
                        .file_stem()
                        .map(|s| s.to_string_lossy().into_owned())
                        .unwrap_or_default(),
                    ids: encode(tokenizer, text)?,
                })
            })
            .collect::<Result<Vec<_>>>()?
    };
    if let Some(max) = env.max_prompts {
        prompts.truncate(max);
    }
    Ok(Some(prompts))
}

struct Agree {
    stage_min: AtomicU64,
    result: AtomicU64,
}

/// Free device bytes of one rank around the drafter's load.
#[derive(Clone, Copy, Debug)]
struct LoadMem {
    model: u64,
    drafter: u64,
    embedding: u64,
    state: u64,
}

struct RankCtx<'a> {
    rank: usize,
    dev: Device,
    model: Glm5NextModel,
    runtime: crate::pipeline_parallel::StageRuntime,
    b1_runtime: crate::pipeline_parallel::StageRuntime,
    plan: &'a StagePlan,
    barrier: &'a Barrier,
    agree: &'a Agree,
    env: &'a E2eEnv,
    hf: &'a Glm5NextHfConfig,
    gather: AllGather,
    drafter: Option<Drafter>,
    embedding: Option<DrafterEmbedding>,
    load_mem: LoadMem,
}

fn free_bytes(dev: &Device) -> Result<u64> {
    let (free, _) = dev
        .as_cuda_device()?
        .cuda_stream()
        .context()
        .mem_get_info()
        .map_err(candle_core::Error::wrap)?;
    Ok(free as u64)
}

impl RankCtx<'_> {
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
        let mine = if self.head() && self.rank == 0 {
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

    // The rank that prints what both stages know once: the last stage's rank 0.
    fn report(&self) -> bool {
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
            println!("SPECPHASE {} {name} {edge}", self.tag());
        }
    }

    fn free(&self) -> Result<u64> {
        free_bytes(&self.dev)
    }

    fn prompt_tensor(&self, ids: &[u32]) -> Result<Option<Tensor>> {
        if !self.plan.spec.embed {
            return Ok(None);
        }
        let home = self.model.token_device(PassKind::Prefill, ids.len());
        Ok(Some(Tensor::from_slice(ids, (1, ids.len()), &home)?))
    }

    fn cache_tokens(&self, prompt: &Prompt) -> usize {
        MIN_CACHE_TOKENS.max(prompt.ids.len() + self.env.tokens + CACHE_ROOM)
    }

    fn e2e_driver(&self, prompt: &Prompt) -> Result<E2eDriver<'_>> {
        self.e2e_driver_with(self.cache_tokens(prompt))
    }

    fn e2e_driver_with(&self, cache_tokens: usize) -> Result<E2eDriver<'_>> {
        let draft = match (&self.drafter, &self.embedding) {
            (Some(drafter), Some(embedding)) => Some(DraftSide { drafter, embedding }),
            _ => None,
        };
        let mut driver = E2eDriver::new(E2eSetup {
            model: &self.model,
            runtime: &self.runtime,
            cache_tokens,
            pass_rows: MAILBOX_ROWS,
            format: self.env.kv,
            handoff: HandoffMode::Sliced,
            rank: self.rank,
            tp_size: STAGE_TP_WORLD,
            gather: Some(self.gather.clone()),
            kda: self.env.kda,
            draft,
            exec: self.env.exec.execs()[0],
        })?;
        driver.set_head(self.env.verify_head);
        Ok(driver)
    }
}

fn link_setup<'a>(
    plan: &'a StagePlan,
    hf: &Glm5NextHfConfig,
    spec: crate::pipeline_parallel::HandoffSpec,
    rank: usize,
    dev: &'a Device,
) -> LinkSetup<'a> {
    LinkSetup {
        plan,
        num_layers: hf.model.num_hidden_layers,
        spec,
        max_rows: mailbox_rows(HandoffMode::Sliced, MAILBOX_ROWS, STAGE_TP_WORLD),
        depth: NonZeroUsize::new(DEFAULT_MAILBOX_DEPTH).unwrap(),
        rank,
        tp_size: STAGE_TP_WORLD,
        transport: Transport::Host,
        handoff: HandoffMode::Sliced,
        device: dev,
    }
}

// Loads this stage's layers (and on the last stage the drafter) on the visible GPUs, one thread per rank, joins the
// pipeline twice (the speculative link and the b1 link) and runs `work` on every rank.
fn run_stage<F>(env: &E2eEnv, work: F) -> Result<()>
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
    let layers = hf.model.num_hidden_layers;
    let plan = stage_plan(env.stage, layers, None, env.session.clone())?;
    let b1_session: SessionName = format!("{}{B1_SESSION_SUFFIX}", env.session)
        .parse()
        .map_err(|e| anyhow::anyhow!("b1 session: {e:?}"))?;
    let b1_plan = stage_plan(env.stage, layers, None, b1_session)?;
    set_pipeline_stage(plan.pipeline.clone())
        .map_err(|_| anyhow::anyhow!("the process already has another pipeline stage"))?;
    let nccl_id = Id::new();
    let barrier = Barrier::new(STAGE_TP_WORLD);
    let agree = Agree {
        stage_min: AtomicU64::new(u64::MAX),
        result: AtomicU64::new(0),
    };
    let stream_elems = hf.model.mhc_expansion_rate * hf.model.hidden_size;
    std::thread::scope(|s| {
        let handles: Vec<_> = (0..STAGE_TP_WORLD)
            .map(|rank| {
                let (ckpt, hf, plan, b1_plan, barrier, agree, work) =
                    (&ckpt, &hf, &plan, &b1_plan, &barrier, &agree, &work);
                s.spawn(move || {
                    let body = || -> Result<()> {
                        let dev = Device::new_cuda(rank)?;
                        dev.as_cuda_device()?
                            .cuda_stream()
                            .context()
                            .bind_to_thread()
                            .map_err(candle_core::Error::wrap)?;
                        // push all-reduces sum in rank order as serving's do; the NCCL ring's order moves with size
                        let comm = Arc::new(Comm::from_device_in_process(
                            nccl_id,
                            &dev,
                            rank,
                            STAGE_TP_WORLD,
                            InProcessPush::On,
                        )?);
                        let begin = Instant::now();
                        let (vb, experts) =
                            crate::models::glm5_next::test_load::TestLoad::from_env().weights(
                                &ckpt,
                                &hf,
                                DType::F16,
                                &dev,
                            )?;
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
                        let free_model = free_bytes(&dev)?;
                        let drafter = if plan.spec.head {
                            Some(Drafter::load(Path::new(DRAFTER_DIR), &dev, env.precision)?)
                        } else {
                            None
                        };
                        dev.synchronize()?;
                        let free_drafter = free_bytes(&dev)?;
                        let embedding = if plan.spec.head {
                            Some(DrafterEmbedding::load(dir, &dev)?)
                        } else {
                            None
                        };
                        dev.synchronize()?;
                        let free_embedding = free_bytes(&dev)?;
                        let free_state = match &drafter {
                            Some(d) => {
                                let state = d.new_state()?;
                                dev.synchronize()?;
                                let free = free_bytes(&dev)?;
                                drop(state);
                                free
                            }
                            None => free_embedding,
                        };
                        if rank == 0 {
                            println!("load {:.1} s", begin.elapsed().as_secs_f64());
                        }
                        barrier.wait();
                        let runtime = connect_stage(link_setup(
                            plan,
                            hf,
                            e2e_handoff_spec(stream_elems)?,
                            rank,
                            &dev,
                        ))?;
                        let b1_runtime = connect_stage(link_setup(
                            b1_plan,
                            hf,
                            handoff_spec(stream_elems, STREAM_DTYPE)?,
                            rank,
                            &dev,
                        ))?;
                        work(&RankCtx {
                            rank,
                            dev,
                            model,
                            runtime,
                            b1_runtime,
                            plan,
                            barrier,
                            agree,
                            env,
                            hf,
                            gather: AllGather::new(&comm, 0),
                            drafter,
                            embedding,
                            load_mem: LoadMem {
                                model: free_model,
                                drafter: free_drafter,
                                embedding: free_embedding,
                                state: free_state,
                            },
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

struct B1 {
    ids: Vec<u32>,
    step_ms: Vec<f64>,
    prefill_ms: f64,
}

// Non-speculative greedy decode with the existing driver (graph single-token steps), stopping at an EOS.
fn b1_reference(r: &RankCtx<'_>, prompt: &Prompt) -> Result<B1> {
    let mut driver = StageDriver::new(DriverSetup {
        model: &r.model,
        runtime: &r.b1_runtime,
        cache_tokens: r.cache_tokens(prompt),
        pass_rows: MAILBOX_ROWS,
        format: r.env.kv,
        depth: NonZeroUsize::new(DEFAULT_MAILBOX_DEPTH).unwrap(),
        handoff: HandoffMode::Sliced,
        rank: r.rank,
        tp_size: STAGE_TP_WORLD,
        gather: Some(r.gather.clone()),
    })?;
    driver.set_head(r.env.b1_head);
    let ids = r.prompt_tensor(&prompt.ids)?;
    let g = generate(
        &mut driver,
        ids.as_ref(),
        &GenerationPlan {
            batch: 1,
            prompt_len: prompt.ids.len(),
            max_new: r.env.tokens,
            stop: &r.hf.eos_token_ids,
            mode: PassMode::Graph,
        },
    )?;
    drop(driver);
    r.dev.synchronize()?;
    Ok(B1 {
        ids: g.rows.into_iter().next().context("b1 produced no row")?,
        step_ms: g.step_ms,
        prefill_ms: g.prefill_ms,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RunKind {
    Spec,
    Forced,
}

impl RunKind {
    fn label(self) -> &'static str {
        match self {
            Self::Spec => "spec",
            Self::Forced => "tf",
        }
    }
}

/// One kind of run per prompt and k, with the drafter's execution mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RunSpec {
    kind: RunKind,
    exec: DrafterExec,
}

// The runs of every prompt and k: spec once per drafter exec mode, tf once with the first.
fn run_specs(env: &E2eEnv) -> Vec<RunSpec> {
    let execs = env.exec.execs();
    let mut runs = Vec::new();
    if env.phases.spec {
        runs.extend(execs.iter().map(|&exec| RunSpec {
            kind: RunKind::Spec,
            exec,
        }));
    }
    if env.phases.tf {
        runs.push(RunSpec {
            kind: RunKind::Forced,
            exec: execs[0],
        });
    }
    runs
}

// The rounds of every run of one set, k and kind.
struct Tally {
    rounds: Vec<RoundStat>,
    metrics: SpecMetrics,
    runs: usize,
    draft_match: Vec<usize>,
    draft_rounds: usize,
    argmax_equal: usize,
    argmax_rows: usize,
}

impl Tally {
    fn new(k: usize) -> Self {
        Self {
            rounds: Vec::new(),
            metrics: SpecMetrics::new(k),
            runs: 0,
            draft_match: vec![0; k],
            draft_rounds: 0,
            argmax_equal: 0,
            argmax_rows: 0,
        }
    }

    fn add(&mut self, run: &E2eRun) {
        self.runs += 1;
        for stat in &run.rounds {
            self.metrics.record(stat.accepted);
        }
        self.rounds.extend_from_slice(&run.rounds);
        if let Some(f) = &run.forced {
            for (a, b) in self.draft_match.iter_mut().zip(&f.draft_match) {
                *a += b;
            }
            self.draft_rounds += f.draft_rounds;
            self.argmax_equal += f.argmax_equal;
            self.argmax_rows += f.argmax_rows;
        }
    }

    fn med(&self, f: fn(&RoundStat) -> f64) -> f64 {
        median(&self.rounds.iter().map(f).collect::<Vec<_>>())
    }

    fn wall_ms(&self) -> f64 {
        self.rounds.iter().map(|s| s.wall_ms).sum()
    }

    fn tok_s(&self) -> f64 {
        self.metrics.tokens() as f64 / (self.wall_ms() / 1e3).max(f64::MIN_POSITIVE)
    }

    fn line(&self) -> String {
        let round = self.med(|s| s.wall_ms);
        format!(
            "runs={} rounds={} mean_len={:.3} hist={} round_ms_median={round:.3} drafter_ms_median={:.3} tok_s={:.2} tok_s_median={:.2} compute_ms_median={:.3} io_ms_median={:.3} exchange_ms_median={:.3} {}",
            self.runs,
            self.metrics.rounds(),
            self.metrics.mean_length(),
            list(self.metrics.histogram()),
            self.med(|s| s.drafter_ms),
            self.tok_s(),
            self.metrics.mean_length() / round.max(f64::MIN_POSITIVE) * 1e3,
            self.med(|s| s.compute_ms),
            self.med(|s| s.io_ms),
            self.med(|s| s.exchange_ms),
            draft_split(&self.rounds),
        )
    }

    fn forced_line(&self) -> String {
        let pos = self
            .draft_match
            .iter()
            .map(|&c| format!("{:.4}", c as f64 / self.draft_rounds.max(1) as f64))
            .collect::<Vec<_>>();
        format!(
            "draft_pos_match=[{}] argmax_agree={}/{} argmax_agree_frac={:.4}",
            pos.join(","),
            self.argmax_equal,
            self.argmax_rows,
            self.argmax_equal as f64 / self.argmax_rows.max(1) as f64
        )
    }
}

#[derive(Default)]
struct B1Tally {
    tokens: usize,
    ms: f64,
}

impl B1Tally {
    fn add(&mut self, b1: &B1) {
        self.tokens += b1.ids.len().saturating_sub(1);
        self.ms += b1.step_ms.iter().sum::<f64>();
    }

    fn tok_s(&self) -> f64 {
        self.tokens as f64 / (self.ms / 1e3).max(f64::MIN_POSITIVE)
    }
}

fn run_kind(
    r: &RankCtx<'_>,
    driver: &mut E2eDriver<'_>,
    prompt: &Prompt,
    k: SpecConfig,
    accept: AcceptSource<'_>,
) -> Result<E2eRun> {
    let ids = r.prompt_tensor(&prompt.ids)?;
    run_e2e(
        driver,
        ids.as_ref(),
        prompt.ids.len(),
        &E2ePlan {
            config: k,
            mode: r.env.mode,
            tokens: r.env.tokens,
            stop: &r.hf.eos_token_ids,
            accept,
        },
    )
    .with_context(|| format!("k={} on {}", k.block(), prompt.name))
}

// Medians of the drafter's parts over `rounds`: GPU time of each call, and the host time none of them covers.
fn draft_split(rounds: &[RoundStat]) -> String {
    let med = |f: fn(&RoundStat) -> f64| median(&rounds.iter().map(f).collect::<Vec<_>>());
    format!(
        "embed_ms_median={:.3} ctx_ms_median={:.3} block_ms_median={:.3} cands_ms_median={:.3} lm_head_ms_median={:.3} gather_ms_median={:.3} topk_ms_median={:.3} select_ms_median={:.3} draft_host_ms_median={:.3}",
        med(|s| s.embed_ms),
        med(|s| s.ctx_ms),
        med(|s| s.block_ms),
        med(|s| s.cands_ms),
        med(|s| s.lm_head_ms),
        med(|s| s.gather_ms),
        med(|s| s.topk_ms),
        med(|s| s.select_ms),
        med(|s| s.draft_host_ms)
    )
}

fn run_line(run: &E2eRun) -> String {
    let med = |f: fn(&RoundStat) -> f64| median(&run.rounds.iter().map(f).collect::<Vec<_>>());
    format!(
        "rounds={} mean_len={:.3} hist={} round_ms_median={:.3} compute_ms_median={:.3} io_ms_median={:.3} drafter_ms_median={:.3} exchange_ms_median={:.3} emitted={} prefill_ms={:.1} prefill_drafter_ms={:.2} {}",
        run.metrics.rounds(),
        run.metrics.mean_length(),
        list(run.metrics.histogram()),
        med(|s| s.wall_ms),
        med(|s| s.compute_ms),
        med(|s| s.io_ms),
        med(|s| s.drafter_ms),
        med(|s| s.exchange_ms),
        run.emitted.len(),
        run.prefill.wall_ms,
        run.prefill.drafter_ms,
        draft_split(&run.rounds)
    )
}

struct OutLine<'a> {
    set: PromptSet,
    name: &'a str,
    mode: &'a str,
    k: usize,
    ids: &'a [u32],
}

fn print_out(tokenizer: &Tokenizer, o: &OutLine<'_>) -> Result<()> {
    let text = serde_json::to_string(&decode(tokenizer, o.ids)?)?;
    println!(
        "SPECOUT S1 set={} name={} mode={} k={} n={} text={text}",
        o.set.label(),
        o.name,
        o.mode,
        o.k,
        o.ids.len()
    );
    Ok(())
}

fn agree_line(spec: &[u32], b1: &[u32]) -> String {
    let common = spec.len().min(b1.len());
    let first = spec.iter().zip(b1).position(|(a, b)| a != b);
    let matched = first.unwrap_or(common);
    format!(
        "first_divergence={} matched_prefix={:.4} spec_n={} b1_n={}",
        first.map_or("none".into(), |s| s.to_string()),
        matched as f64 / common.max(1) as f64,
        spec.len(),
        b1.len()
    )
}

fn us(ms: f64) -> u64 {
    (ms * 1e3).round() as u64
}

// Per set: b1, then spec and tf per k on every prompt, then the summaries; one driver per prompt.
fn set_phase(
    r: &RankCtx<'_>,
    tokenizer: &Tokenizer,
    set: PromptSet,
    prompts: &[Prompt],
    min_free: &mut u64,
) -> Result<()> {
    let label = set.label();
    r.phase(label, "start");
    let runs = run_specs(r.env);
    let first_exec = r.env.exec.execs()[0];
    let mut tallies = r
        .env
        .ks
        .iter()
        .map(|k| {
            runs.iter()
                .map(|&run| (run, Tally::new(k.block())))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let mut b1_tally = B1Tally::default();
    for prompt in prompts {
        let b1 = b1_reference(r, prompt)?;
        b1_tally.add(&b1);
        if r.log() {
            println!(
                "SPECB1 {} set={label} name={} prompt={} n={} step_ms_median={:.3} prefill_ms={:.1}",
                r.tag(),
                prompt.name,
                prompt.ids.len(),
                b1.ids.len(),
                median(&b1.step_ms),
                b1.prefill_ms
            );
        }
        if r.report() {
            print_out(
                tokenizer,
                &OutLine {
                    set,
                    name: &prompt.name,
                    mode: "b1",
                    k: 0,
                    ids: &b1.ids,
                },
            )?;
        }
        let mut driver = r.e2e_driver(prompt)?;
        for (k, per_kind) in r.env.ks.iter().zip(tallies.iter_mut()) {
            for (spec, tally) in per_kind.iter_mut() {
                let accept = match spec.kind {
                    RunKind::Spec => AcceptSource::Target,
                    RunKind::Forced => AcceptSource::Forced(&b1.ids),
                };
                driver.set_exec(spec.exec)?;
                let run = run_kind(r, &mut driver, prompt, *k, accept)
                    .with_context(|| format!("{} {}", spec.kind.label(), exec_label(spec.exec)))?;
                *min_free = (*min_free).min(r.free()?);
                tally.add(&run);
                if r.log() {
                    println!(
                        "SPECRUN {} set={label} name={} mode={} exec={} k={} {}",
                        r.tag(),
                        prompt.name,
                        spec.kind.label(),
                        exec_label(spec.exec),
                        k.block(),
                        run_line(&run)
                    );
                }
                if !r.report() {
                    continue;
                }
                match spec.kind {
                    RunKind::Spec => {
                        if spec.exec == first_exec {
                            print_out(
                                tokenizer,
                                &OutLine {
                                    set,
                                    name: &prompt.name,
                                    mode: "spec",
                                    k: k.block(),
                                    ids: &run.emitted,
                                },
                            )?;
                        }
                        println!(
                            "SPECAGREE S1 set={label} name={} k={} exec={} {}",
                            prompt.name,
                            k.block(),
                            exec_label(spec.exec),
                            agree_line(&run.emitted, &b1.ids)
                        );
                    }
                    RunKind::Forced => {
                        let mut one = Tally::new(k.block());
                        one.add(&run);
                        println!(
                            "SPECTF S1 set={label} name={} k={} first_equal={} mean_len={:.3} {}",
                            prompt.name,
                            k.block(),
                            run.forced.as_ref().is_some_and(|f| f.first_equal),
                            run.metrics.mean_length(),
                            one.forced_line()
                        );
                    }
                }
            }
        }
        drop(driver);
        r.dev.synchronize()?;
        r.agree_min(0, true)?;
    }
    for (k, per_kind) in r.env.ks.iter().zip(&tallies) {
        for (spec, tally) in per_kind {
            let s1_compute = r.from_last(us(tally.med(|s| s.compute_ms)))? as f64 / 1e3;
            let s1_drafter = r.from_last(us(tally.med(|s| s.drafter_ms)))? as f64 / 1e3;
            let s1_wait = r.from_last(us(tally.med(|s| s.io_ms)))? as f64 / 1e3;
            if !r.log() {
                continue;
            }
            let forced = if spec.kind == RunKind::Forced {
                format!(" {}", tally.forced_line())
            } else {
                String::new()
            };
            println!(
                "SPECAL {} set={label} k={} mode={} exec={} {} b1_tok_s={:.2} b1_tokens={}{forced}",
                r.tag(),
                k.block(),
                spec.kind.label(),
                exec_label(spec.exec),
                tally.line(),
                b1_tally.tok_s(),
                b1_tally.tokens
            );
            if !r.head() {
                let round = tally.med(|s| s.wall_ms);
                let s0_compute = tally.med(|s| s.compute_ms);
                let s0_send = tally.med(|s| s.io_ms);
                println!(
                    "SPECSPLIT set={label} k={} mode={} exec={}: round {round:.3} = s0 compute {s0_compute:.3} + s0 send {s0_send:.3} + s1 compute {s1_compute:.3} + s1 drafter {s1_drafter:.3} + handoff/return/host {:.3} (s1 wait {s1_wait:.3})",
                    k.block(),
                    spec.kind.label(),
                    exec_label(spec.exec),
                    round - s0_compute - s0_send - s1_compute - s1_drafter
                );
            }
        }
    }
    r.agree_min(0, true)?;
    r.phase(label, "end");
    Ok(())
}

// One prompt twice with the same block size: equal ids and equal accepted counts per round.
fn det_phase(r: &RankCtx<'_>, set: PromptSet, prompt: &Prompt) -> Result<()> {
    r.phase("det", "start");
    let k = r.env.largest_k();
    let mut driver = r.e2e_driver(prompt)?;
    let a = run_kind(r, &mut driver, prompt, k, AcceptSource::Target)?;
    let b = run_kind(r, &mut driver, prompt, k, AcceptSource::Target)?;
    drop(driver);
    r.dev.synchronize()?;
    let accepted = |run: &E2eRun| run.rounds.iter().map(|s| s.accepted).collect::<Vec<_>>();
    if r.log() {
        println!(
            "SPECDET {} set={} name={} k={} equal_ids={} equal_accepts={} n={}/{} first_difference={}",
            r.tag(),
            set.label(),
            prompt.name,
            k.block(),
            a.emitted == b.emitted,
            accepted(&a) == accepted(&b),
            a.emitted.len(),
            b.emitted.len(),
            a.emitted
                .iter()
                .zip(&b.emitted)
                .position(|(x, y)| x != y)
                .map_or("none".into(), |s| s.to_string())
        );
    }
    r.agree_min(0, true)?;
    r.phase("det", "end");
    Ok(())
}

fn mem_line(r: &RankCtx<'_>) -> String {
    let m = r.load_mem;
    let gib = |b: u64| b as f64 / GIB;
    let weights = r.drafter.as_ref().map_or(0, Drafter::weight_bytes);
    format!(
        "SPECMEM {} rank {} load: free after the target {:.3} GiB, after the drafter {:.3} (drafter {:.3} GiB, weight_bytes={weights}), after the embedding {:.3}, with a drafter state {:.3} (state {:.3} GiB)",
        r.tag(),
        r.rank,
        gib(m.model),
        gib(m.drafter),
        gib(m.model.saturating_sub(m.drafter)),
        gib(m.embedding),
        gib(m.state),
        gib(m.embedding.saturating_sub(m.state))
    )
}

fn bench_texts(tokenizer: &Tokenizer) -> Result<Vec<Vec<u32>>> {
    let dir = std::env::var_os(BENCH_PROMPT_DIR_ENV)
        .with_context(|| format!("set {BENCH_PROMPT_DIR_ENV} to a directory of prompt texts"))?;
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)?
        .map(|e| e.map(|e| e.path()))
        .collect::<Result<_, _>>()?;
    paths.sort();
    let mut texts = Vec::with_capacity(paths.len());
    for path in paths {
        let ids = encode(tokenizer, &String::from_utf8_lossy(&std::fs::read(&path)?))?;
        ensure!(!ids.is_empty(), "{} has no tokens", path.display());
        texts.push(ids);
    }
    ensure!(!texts.is_empty(), "the bench prompt directory is empty");
    Ok(texts)
}

fn bench_row(texts: &[Vec<u32>], ctx: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(ctx);
    let (mut left, mut k) = (ctx, 0);
    while left > 0 {
        let text = &texts[k % texts.len()];
        let take = left.min(text.len());
        out.extend_from_slice(&text[..take]);
        left -= take;
        k += 1;
    }
    out
}

fn ctx_bench_phase(r: &RankCtx<'_>, texts: Option<&[Vec<u32>]>, min_free: &mut u64) -> Result<()> {
    let free_after_load = r.agree_min(r.free()?, false)?;
    let mla_layers = r.hf.model.layer_types[r.plan.spec.layers.clone()]
        .iter()
        .filter(|&&t| t == Glm5NextLayerType::MlaAttention)
        .count();
    let token_bytes = mla_layers * r.env.kv.token_bytes();
    let capacity_tokens =
        free_after_load.saturating_sub(BENCH_HEADROOM_BYTES) as usize / token_bytes.max(1);
    for &ctx in &r.env.contexts {
        for &k in &r.env.ks {
            let label = format!("{ctx}x1-k{}-{:?}", k.block(), r.env.kv);
            r.phase(&format!("ctx-{label}"), "start");
            let prompt = match texts {
                Some(t) => {
                    let home = r.model.token_device(PassKind::Prefill, ctx);
                    Some(Tensor::from_vec(bench_row(t, ctx), (1, ctx), &home)?)
                }
                None => None,
            };
            let free_before = r.free()?;
            let cache_tokens = ctx + r.env.tokens + CACHE_ROOM;
            let mut driver = r.e2e_driver_with(cache_tokens)?;
            r.agree_min(0, true)?;
            let run = run_e2e(
                &mut driver,
                prompt.as_ref(),
                ctx,
                &E2ePlan {
                    config: k,
                    mode: r.env.mode,
                    tokens: r.env.tokens,
                    stop: &[],
                    accept: AcceptSource::Target,
                },
            )
            .with_context(|| format!("ctx bench {label}"))?;
            r.dev.synchronize()?;
            let free_after = r.free()?;
            *min_free = (*min_free).min(free_after);
            if r.log() {
                let decode_ms: f64 = run.rounds.iter().map(|s| s.wall_ms).sum();
                let med = |f: fn(&RoundStat) -> f64| {
                    median(&run.rounds.iter().map(f).collect::<Vec<_>>())
                };
                let held_tokens = ctx + run.emitted.len().saturating_sub(1);
                let mem_delta = free_before.saturating_sub(free_after);
                println!(
                    "SPECREQ {} {label}: ctx={ctx} k={} kv={:?} emitted={} rounds={} mean_len={:.3} prefill_ms={:.1} prefill_drafter_ms={:.2} decode_ms={decode_ms:.1} round_ms_median={:.3} drafter_ms_median={:.3} compute_ms_median={:.3} io_ms_median={:.3} request_ms={:.1} kv_layers={mla_layers} kv_tokens={held_tokens} kv_gib={:.3} kv_capacity_tokens={capacity_tokens} kv_capacity_gib={:.3} kv_pct={:.1} free_after_load_gib={:.2} mem_delta_gib={:.3}",
                    r.tag(),
                    k.block(),
                    r.env.kv,
                    run.emitted.len(),
                    run.metrics.rounds(),
                    run.metrics.mean_length(),
                    run.prefill.wall_ms,
                    run.prefill.drafter_ms,
                    med(|s| s.wall_ms),
                    med(|s| s.drafter_ms),
                    med(|s| s.compute_ms),
                    med(|s| s.io_ms),
                    run.prefill.wall_ms + decode_ms,
                    (held_tokens * token_bytes) as f64 / GIB,
                    (capacity_tokens * token_bytes) as f64 / GIB,
                    100.0 * held_tokens as f64 / capacity_tokens.max(1) as f64,
                    free_after_load as f64 / GIB,
                    mem_delta as f64 / GIB,
                );
            }
            drop(driver);
            r.dev.synchronize()?;
            r.agree_min(0, true)?;
            r.phase(&format!("ctx-{label}"), "end");
        }
    }
    Ok(())
}

#[test]
#[ignore]
fn glm5_next_spec_e2e() -> Result<()> {
    let Some(env) = E2eEnv::from_env()? else {
        println!("set {STAGE_ENV}=0|1 (and run the other stage in a second process)");
        return Ok(());
    };
    let tokenizer = tokenizer()?;
    let texts = (!env.contexts.is_empty() && env.stage == StageIndex::First)
        .then(|| bench_texts(&tokenizer))
        .transpose()?;
    let mut sets = Vec::new();
    if env.contexts.is_empty() {
        for &set in &env.sets {
            match set_prompts(&tokenizer, &env, set)? {
                Some(prompts) if !prompts.is_empty() => sets.push((set, prompts)),
                _ => println!(
                    "SPECNOTE set {} has no prompts under {}, skipped",
                    set.label(),
                    env.prompt_dir.display()
                ),
            }
        }
        ensure!(!sets.is_empty(), "no prompt set to run");
    }
    run_stage(&env, |r| {
        r.agree_min(0, true)?;
        if r.log() {
            println!(
                "SPECCONF {} phases={:?} sets={:?} contexts={:?} ks={:?} tokens={} precision={:?} kda={} mode={} kv={:?} b1_head={:?} drafter_exec={:?} verify_head={} tuning={} free_gib={:.2}",
                r.tag(),
                r.env.phases,
                sets.iter()
                    .map(|(s, p)| format!("{}:{}", s.label(), p.len()))
                    .collect::<Vec<_>>(),
                r.env.contexts,
                r.env.ks.iter().map(SpecConfig::block).collect::<Vec<_>>(),
                r.env.tokens,
                r.env.precision,
                kda_label(r.env.kda),
                mode_label(r.env.mode),
                r.env.kv,
                r.env.b1_head,
                r.env.exec,
                r.env.verify_head.label(),
                r.env.tuning,
                r.free()? as f64 / GIB
            );
        }
        println!("{}", mem_line(r));
        let mut min_free = u64::MAX;
        if !r.env.contexts.is_empty() {
            ctx_bench_phase(r, texts.as_deref(), &mut min_free)?;
        } else {
            for (set, prompts) in &sets {
                set_phase(r, &tokenizer, *set, prompts, &mut min_free)?;
            }
            if r.env.phases.det {
                let (set, prompts) = &sets[0];
                det_phase(r, *set, &prompts[0])?;
            }
        }
        r.agree_min(0, true)?;
        println!(
            "SPECMEM {} rank {} end: free {:.3} GiB, least free after a run {:.3} GiB",
            r.tag(),
            r.rank,
            r.free()? as f64 / GIB,
            if min_free == u64::MAX {
                0.0
            } else {
                min_free as f64 / GIB
            }
        );
        Ok(())
    })
}

#[test]
fn e2e_env_lists_parse() {
    assert_eq!(
        "spec,det".parse::<Phases>(),
        Ok(Phases {
            spec: true,
            tf: false,
            det: true
        })
    );
    assert_eq!("all".parse::<Phases>(), Ok(Phases::ALL));
    assert!("bench".parse::<Phases>().is_err());
    assert_eq!(
        parse_list::<PromptSet>("mixed, gsm,builtin", ','),
        Ok(vec![PromptSet::Mixed, PromptSet::Gsm, PromptSet::Builtin])
    );
    assert!("prose".parse::<PromptSet>().is_err());
    assert_eq!("eager".parse::<Mode>(), Ok(Mode(PassMode::Eager)));
    assert_eq!(
        "both".parse::<ExecChoice>().map(ExecChoice::execs),
        Ok(vec![DrafterExec::Eager, DrafterExec::Graph])
    );
    assert!("fast".parse::<ExecChoice>().is_err());
    assert_eq!(list(&[1, 0, 3]), "[1,0,3]");
    assert_eq!(
        agree_line(&[1, 2, 3], &[1, 2, 4, 5]),
        "first_divergence=2 matched_prefix=0.6667 spec_n=3 b1_n=4"
    );
}
