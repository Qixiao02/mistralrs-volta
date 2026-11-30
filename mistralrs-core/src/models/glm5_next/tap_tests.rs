//! Real-weight dump of the drafter taps and the target greedy streams.
//!
//! `glm5_next_tap_dump` is one stage process ($GLM5_SPEC_STAGE 0 or 1); the other stage runs the same test in a second
//! process (agents/m2-run.sh). Per prompt, after one weight load: the b1 graph decode as the reference stream, then a
//! prefill with taps and greedy one-row verify rounds (graph, taps captured) for every generated token; each stage
//! writes `<out>/<set>/<name>.s{0,1}.npz` with its taps of every position, the ids and the prompt length.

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

use anyhow::{bail, ensure, Context, Result};
use candle_core::{DType, Device, Tensor};
use mistralrs_quant::{distributed::AllGather, Comm, Id};
use tokenizers::Tokenizer;

use super::{
    config::{Glm5NextHfConfig, Glm5NextKvFormat},
    hf_weights::{Glm5NextHfCheckpoint, HF_INDEX_FILE},
    model::{Glm5NextCache, Glm5NextModel},
    pp::{
        chunk_plan, connect_stage, generate, handoff_spec, mailbox_rows, sampled_outcome,
        slice_rows, stage_plan, tokens_of, DriverSetup, GenerationPlan, HandoffMode, LinkSetup,
        PassMode, StageDriver, StageIndex, StagePlan, Transport, DEFAULT_MAILBOX_DEPTH,
        MAILBOX_ROWS, PP_SESSION, STAGE_TP_WORLD,
    },
    spec::{greedy_ids, Glm5NextVerifyGraphs, TapPath},
    stage::{Glm5NextStageIn, Glm5NextStageOut, STREAM_DTYPE},
};
use crate::{
    pipeline_parallel::{
        link::with_links, set_pipeline_stage, stop_group, SessionName, StageForward, StageRuntime,
    },
    v100::glm5_kda_verify::KdaVerifyMode,
};

const HF_DIR: &str = "/models/GLM-5.3-Flash-NVFP4-caca4e6a";
const STAGE_ENV: &str = "GLM5_SPEC_STAGE";
const SESSION_ENV: &str = "GLM5_SPEC_SESSION";
const PROMPTS_ENV: &str = "GLM5_TAP_PROMPTS";
const SETS_ENV: &str = "GLM5_TAP_SETS";
const LIMIT_ENV: &str = "GLM5_TAP_LIMIT";
const TOKENS_ENV: &str = "GLM5_TAP_TOKENS";
const OUT_ENV: &str = "GLM5_TAP_OUT";
const KV_ENV: &str = "GLM5_TAP_KV";
const CHECK_ENV: &str = "GLM5_TAP_CHECK_STEPS";
const DEFAULT_PROMPTS: &str = "/tmp/glm5-test/prompts";
const DEFAULT_OUT: &str = "/tmp/glm5-test/dump";
const DEFAULT_SETS: &str = "mixed,coding,math,gsm";
const DEFAULT_TOKENS: usize = 200;
// Covers the warm eager pass, the capture and two replays of the first verify graph.
const DEFAULT_CHECK_STEPS: usize = 4;
const CACHE_ROOM: usize = 64;
const PROMPT_EXTENSION: &str = "txt";
const BUILTIN_NAME: &str = "short";
const SHORT_PROMPT: &str = "[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>What is the capital of France? Answer with one word, then name one famous museum there.<|assistant|><think></think>";
const DUMP_KDA: KdaVerifyMode = KdaVerifyMode::Fused;
const F16_MAX: f32 = 65504.0;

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

fn parse_list<T>(raw: &str) -> Result<Vec<T>, String>
where
    T: FromStr,
    T::Err: Display,
{
    raw.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<T>().map_err(|e| format!("{s:?}: {e}")))
        .collect()
}

/// Where the prompts of one set come from: P's files `<dir>/<set>/NN.txt`, or the built-in short prompt.
#[derive(Clone, Debug, PartialEq, Eq)]
enum PromptSet {
    Builtin,
    Files(String),
}

impl PromptSet {
    fn name(&self) -> &str {
        match self {
            Self::Builtin => "builtin",
            Self::Files(set) => set,
        }
    }
}

impl FromStr for PromptSet {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim() {
            "" => Err("an empty prompt set name".into()),
            "builtin" => Ok(Self::Builtin),
            set if set.contains(['/', '\\', '.']) => {
                Err(format!("prompt set {set:?} is not a plain name"))
            }
            set => Ok(Self::Files(set.to_string())),
        }
    }
}

struct TapEnv {
    stage: StageIndex,
    session: SessionName,
    prompts: PathBuf,
    sets: Vec<PromptSet>,
    limit: Option<usize>,
    tokens: usize,
    out: PathBuf,
    kv: Glm5NextKvFormat,
    check_steps: usize,
}

impl TapEnv {
    fn from_env() -> Result<Option<Self>> {
        let Some(stage) = env_value::<StageIndex>(STAGE_ENV)? else {
            return Ok(None);
        };
        let sets = match std::env::var(SETS_ENV) {
            Ok(raw) => parse_list(&raw).map_err(|e| anyhow::anyhow!("{SETS_ENV}: {e}"))?,
            Err(_) => parse_list(DEFAULT_SETS).map_err(anyhow::Error::msg)?,
        };
        ensure!(!sets.is_empty(), "{SETS_ENV} names no prompt set");
        let tokens = env_value(TOKENS_ENV)?.unwrap_or(DEFAULT_TOKENS);
        ensure!(tokens > 0, "{TOKENS_ENV} must be at least 1");
        Ok(Some(Self {
            stage,
            session: env_value(SESSION_ENV)?.unwrap_or_else(|| PP_SESSION.parse().unwrap()),
            prompts: env_value::<String>(PROMPTS_ENV)?
                .unwrap_or_else(|| DEFAULT_PROMPTS.into())
                .into(),
            sets,
            limit: env_value(LIMIT_ENV)?,
            tokens,
            out: env_value::<String>(OUT_ENV)?
                .unwrap_or_else(|| DEFAULT_OUT.into())
                .into(),
            kv: env_value(KV_ENV)?.unwrap_or(Glm5NextKvFormat::I8G64),
            check_steps: env_value(CHECK_ENV)?.unwrap_or(DEFAULT_CHECK_STEPS),
        }))
    }
}

struct Prompt {
    set: String,
    name: String,
    ids: Vec<u32>,
}

fn encode(tokenizer: &Tokenizer, text: &str) -> Result<Vec<u32>> {
    let ids = tokenizer
        .encode(text, false)
        .map_err(anyhow::Error::msg)?
        .get_ids()
        .to_vec();
    ensure!(!ids.is_empty(), "an empty prompt");
    Ok(ids)
}

// Every set's prompt files in name order (at most `limit` per set), read identically by both stages.
fn load_prompts(env: &TapEnv, tokenizer: &Tokenizer) -> Result<Vec<Prompt>> {
    let mut prompts = Vec::new();
    for set in &env.sets {
        let PromptSet::Files(name) = set else {
            prompts.push(Prompt {
                set: set.name().into(),
                name: BUILTIN_NAME.into(),
                ids: encode(tokenizer, SHORT_PROMPT)?,
            });
            continue;
        };
        let dir = env.prompts.join(name);
        let mut files = std::fs::read_dir(&dir)
            .with_context(|| format!("prompt set {}", dir.display()))?
            .map(|e| Ok(e?.path()))
            .collect::<Result<Vec<PathBuf>>>()?;
        files.retain(|p| p.extension().is_some_and(|e| e == PROMPT_EXTENSION));
        files.sort();
        files.truncate(env.limit.unwrap_or(usize::MAX));
        ensure!(!files.is_empty(), "no prompt files in {}", dir.display());
        for file in files {
            let text = std::fs::read_to_string(&file)?;
            prompts.push(Prompt {
                set: name.clone(),
                name: file
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .context("a prompt file name is not UTF-8")?
                    .into(),
                ids: encode(tokenizer, text.trim_end_matches(['\n', '\r']))?,
            });
        }
    }
    Ok(prompts)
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
    env: &'a TapEnv,
    gather: AllGather,
}

impl RankCtx<'_> {
    // Smallest `local` over the ranks of both stages.
    fn agree_min(&self, local: u64) -> Result<u64> {
        self.agree.stage_min.fetch_min(local, Ordering::SeqCst);
        self.barrier.wait();
        if self.rank == 0 {
            let min = self.agree.stage_min.swap(u64::MAX, Ordering::SeqCst);
            let min = with_links(|links| links.all_min(min))?;
            self.agree.result.store(min, Ordering::SeqCst);
        }
        self.barrier.wait();
        Ok(self.agree.result.load(Ordering::SeqCst))
    }

    fn log(&self) -> bool {
        self.rank == 0
    }

    fn first(&self) -> bool {
        self.plan.spec.embed
    }

    fn tag(&self) -> &'static str {
        match self.plan.index {
            StageIndex::First => "S0",
            StageIndex::Last => "S1",
        }
    }

    fn stage_suffix(&self) -> &'static str {
        match self.plan.index {
            StageIndex::First => "s0",
            StageIndex::Last => "s1",
        }
    }

    // Whole, or this rank's quarter of the rows with the tail padded to equal quarters.
    fn hand_off(&self, forward: &StageForward<'_>, streams: &Tensor, rows: usize) -> Result<()> {
        let Some(per_rank) = slice_rows(HandoffMode::Sliced, rows, STAGE_TP_WORLD) else {
            return Ok(forward.hand_off(rows, &[streams])?);
        };
        let cfg = self.model.config();
        let row_elems = cfg.mhc_expansion_rate * cfg.hidden_size;
        let flat = streams.reshape((rows, row_elems))?;
        let padded_rows = per_rank * STAGE_TP_WORLD;
        let padded = if padded_rows == rows {
            flat
        } else {
            let pad = Tensor::zeros((padded_rows - rows, row_elems), flat.dtype(), flat.device())?;
            Tensor::cat(&[&flat, &pad], 0)?
        };
        let mine = padded.narrow(0, self.rank * per_rank, per_rank)?;
        Ok(forward.hand_off(per_rank, &[&mine])?)
    }

    fn receive_streams(&self, forward: &StageForward<'_>, rows: usize) -> Result<Tensor> {
        let incoming = match slice_rows(HandoffMode::Sliced, rows, STAGE_TP_WORLD) {
            None => forward.receive(rows)?.pop(),
            Some(per_rank) => match forward.receive(per_rank)?.pop() {
                Some(mine) => Some(self.gather.all_gather(&mine)?.narrow(0, 0, rows)?),
                None => None,
            },
        };
        let cfg = self.model.config();
        Ok(incoming
            .context("the handoff carried no streams")?
            .reshape((1, rows, cfg.mhc_expansion_rate, cfg.hidden_size))?)
    }

    // The b1 graph decode of `prompt` (no stop): `tokens` ids from the prefill token on.
    fn reference(&self, prompt: &[u32], tokens: usize) -> Result<Vec<u32>> {
        let mut driver = StageDriver::new(DriverSetup {
            model: &self.model,
            runtime: &self.runtime,
            cache_tokens: prompt.len() + tokens + CACHE_ROOM,
            pass_rows: MAILBOX_ROWS,
            format: self.env.kv,
            depth: NonZeroUsize::new(DEFAULT_MAILBOX_DEPTH).unwrap(),
            handoff: HandoffMode::Sliced,
            rank: self.rank,
            tp_size: STAGE_TP_WORLD,
            gather: Some(self.gather.clone()),
        })?;
        let ids = self
            .first()
            .then(|| Tensor::from_slice(prompt, (1, prompt.len()), &self.dev))
            .transpose()?;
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
        self.dev.synchronize()?;
        g.rows
            .into_iter()
            .next()
            .context("the reference produced no row")
    }
}

// Loads this stage's layers on the visible GPUs, one thread per rank, joins the pipeline and runs `work` on every rank.
fn run_stage<F>(env: &TapEnv, work: F) -> Result<()>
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
    let hf: Glm5NextHfConfig = ckpt.config()?;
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
        let handles: Vec<_> = (0..STAGE_TP_WORLD)
            .map(|rank| {
                let (ckpt, hf, plan, barrier, agree, work) =
                    (&ckpt, &hf, &plan, &barrier, &agree, &work);
                s.spawn(move || {
                    let body = || -> Result<()> {
                        let dev = Device::new_cuda(rank)?;
                        dev.as_cuda_device()?
                            .cuda_stream()
                            .context()
                            .bind_to_thread()
                            .map_err(candle_core::Error::wrap)?;
                        let comm =
                            Arc::new(Comm::from_device(nccl_id, &dev, rank, STAGE_TP_WORLD)?);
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

fn to_host(taps: &[Tensor], rows: &mut [Vec<Tensor>]) -> Result<()> {
    for (t, keep) in taps.iter().zip(rows.iter_mut()) {
        keep.push(t.to_device(&Device::Cpu)?);
    }
    Ok(())
}

fn values(t: &Tensor) -> Result<Vec<f32>> {
    Ok(t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?)
}

fn bit_equal(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

// The prompt through the prefill path with taps, chunk by chunk in lockstep; returns the first generated token.
fn prefill_taps(
    r: &RankCtx<'_>,
    cache: &mut Glm5NextCache,
    prompt: &Prompt,
    taps_of: &[usize],
    rows: &mut [Vec<Tensor>],
) -> Result<u32> {
    let len = prompt.ids.len();
    let chunks = chunk_plan(1, len, len + r.env.tokens + CACHE_ROOM, MAILBOX_ROWS);
    let last = chunks.len() - 1;
    let ids = r
        .first()
        .then(|| Tensor::from_slice(&prompt.ids, (1, len), &r.dev))
        .transpose()?;
    let mut token = None;
    for (k, range) in chunks.iter().enumerate() {
        let n = range.len();
        let sampled = k == last;
        let forward = r.runtime.begin_forward();
        if let Some(ids) = &ids {
            let chunk = ids.narrow(1, range.start, n)?;
            let (out, taps) = r.model.forward_stage_taps(
                Glm5NextStageIn::Ids(&chunk),
                cache,
                taps_of,
                TapPath::Prefill,
            )?;
            to_host(&taps, rows)?;
            let Glm5NextStageOut::Streams(streams) = out else {
                bail!("the first stage returned no streams");
            };
            r.hand_off(&forward, &streams, n)?;
            let outcomes = r
                .runtime
                .exchange_outcomes(usize::from(sampled), Vec::new)?;
            if sampled {
                token = tokens_of(&outcomes)?.first().copied();
            }
            continue;
        }
        let incoming = r.receive_streams(&forward, n)?;
        let (out, taps) = r.model.forward_stage_taps(
            Glm5NextStageIn::Streams(&incoming),
            cache,
            taps_of,
            TapPath::Prefill,
        )?;
        to_host(&taps, rows)?;
        let Glm5NextStageOut::Logits(logits) = out else {
            bail!("the last stage returned no logits");
        };
        if !sampled {
            forward.finish()?;
            r.runtime.exchange_outcomes(0, Vec::new)?;
            continue;
        }
        let picked = greedy_ids(&logits)?;
        let outcomes = r
            .runtime
            .exchange_outcomes(1, || picked.iter().map(|&t| sampled_outcome(t)).collect())?;
        forward.finish()?;
        token = tokens_of(&outcomes)?.first().copied();
    }
    token.context("the prefill produced no token")
}

// What one decode round of the dump checked: the eager taps against the graph pass's taps.
#[derive(Default)]
struct GraphCheck {
    steps: usize,
    bitequal: usize,
    max_diff: f32,
}

// One greedy verify round of the newest token `last` with taps on both stages; returns the next token.
fn decode_round(
    r: &RankCtx<'_>,
    cache: &mut Glm5NextCache,
    graphs: &mut Glm5NextVerifyGraphs,
    last: u32,
    taps_of: &[usize],
    check: Option<&mut GraphCheck>,
) -> Result<u32> {
    let forward = r.runtime.begin_forward();
    let incoming = if r.first() {
        Tensor::from_slice(&[last], (1, 1), &r.dev)?
    } else {
        r.receive_streams(&forward, 1)?
    };
    let input = if r.first() {
        Glm5NextStageIn::Ids(&incoming)
    } else {
        Glm5NextStageIn::Streams(&incoming)
    };
    let eager = if check.is_some() {
        r.model.sync_verify_past(cache, graphs)?;
        let (_, taps) = r
            .model
            .forward_stage_taps(input, cache, taps_of, TapPath::Verify)?;
        Some(taps)
    } else {
        None
    };
    let out = r.model.forward_stage_verify_graph(input, cache, graphs)?;
    if let (Some(check), Some(eager)) = (check, eager) {
        check.steps += 1;
        let mut same = true;
        for (a, b) in eager.iter().zip(graphs.tap_outputs()) {
            let (a, b) = (values(a)?, values(b)?);
            same &= bit_equal(&a, &b);
            let diff = a
                .iter()
                .zip(&b)
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max);
            check.max_diff = check.max_diff.max(diff);
        }
        check.bitequal += usize::from(same);
    }
    let next = match out {
        Glm5NextStageOut::Streams(streams) => {
            r.hand_off(&forward, &streams, 1)?;
            tokens_of(&r.runtime.exchange_outcomes(1, Vec::new)?)?
        }
        Glm5NextStageOut::Logits(logits) => {
            let picked = greedy_ids(&logits)?;
            let outcomes = r
                .runtime
                .exchange_outcomes(1, || picked.iter().map(|&t| sampled_outcome(t)).collect())?;
            forward.finish()?;
            tokens_of(&outcomes)?
        }
        Glm5NextStageOut::Tokens(_) => bail!("a verify pass returned tokens"),
    };
    next.first().copied().context("the round produced no token")
}

// Largest |x| and the count of non-finite or beyond-f16 values of a tap.
fn tap_range(t: &Tensor) -> Result<(f32, usize)> {
    let v = values(t)?;
    let absmax = v.iter().fold(0f32, |m, x| m.max(x.abs()));
    let bad = v
        .iter()
        .filter(|x| !x.is_finite() || x.abs() > F16_MAX)
        .count();
    Ok((absmax, bad))
}

fn dump_prompt(r: &RankCtx<'_>, prompt: &Prompt) -> Result<()> {
    let tokens = r.env.tokens;
    let begin = Instant::now();
    let b1 = r.reference(&prompt.ids, tokens + 1)?;
    let b1_ms = begin.elapsed().as_secs_f64() * 1e3;
    let taps_of = r.model.tap_layers();
    let mut cache = r
        .model
        .new_stage_cache(prompt.ids.len() + tokens + CACHE_ROOM, r.env.kv)?;
    cache.set_kda_verify_mode(DUMP_KDA);
    let mut graphs = Glm5NextVerifyGraphs::default();
    graphs.set_taps(&taps_of);
    let mut rows = vec![Vec::new(); taps_of.len()];
    let begin = Instant::now();
    let mut last = prefill_taps(r, &mut cache, prompt, &taps_of, &mut rows)?;
    let prefill_ms = begin.elapsed().as_secs_f64() * 1e3;
    let mut ids = prompt.ids.clone();
    let mut generated = vec![last];
    let mut check = GraphCheck::default();
    let begin = Instant::now();
    for step in 0..tokens {
        let checked = (step < r.env.check_steps).then_some(&mut check);
        let next = decode_round(r, &mut cache, &mut graphs, last, &taps_of, checked)?;
        to_host(graphs.tap_outputs(), &mut rows)?;
        cache.commit_verified(1)?;
        ids.push(last);
        generated.push(next);
        last = next;
    }
    let decode_ms = begin.elapsed().as_secs_f64() * 1e3 / tokens as f64;
    drop((cache, graphs));
    r.dev.synchronize()?;
    let n = ids.len();
    let taps = rows
        .iter()
        .map(|chunks| Ok(Tensor::cat(chunks, 0)?))
        .collect::<Result<Vec<_>>>()?;
    for t in &taps {
        ensure!(t.dim(0)? == n, "{} tap rows for {n} positions", t.dim(0)?);
    }
    if !r.log() {
        return Ok(());
    }
    let b1_off = generated.iter().zip(&b1).position(|(a, b)| a != b);
    let dir = r.env.out.join(&prompt.set);
    std::fs::create_dir_all(&dir)?;
    let path = dir.join(format!("{}.{}.npz", prompt.name, r.stage_suffix()));
    let mut entries = taps_of
        .iter()
        .zip(&taps)
        .map(|(l, t)| (format!("t{l}"), t.clone()))
        .collect::<Vec<_>>();
    entries.push(("ids".into(), Tensor::from_vec(ids, n, &Device::Cpu)?));
    entries.push((
        "n_prompt".into(),
        Tensor::new(&[prompt.ids.len() as u32], &Device::Cpu)?,
    ));
    entries.push(("next_id".into(), Tensor::new(&[last], &Device::Cpu)?));
    Tensor::write_npz(&entries, &path)?;
    let ranges = taps_of
        .iter()
        .zip(&taps)
        .map(|(l, t)| {
            let (absmax, bad) = tap_range(t)?;
            Ok(format!("t{l}:absmax={absmax:.1},bad={bad}"))
        })
        .collect::<Result<Vec<_>>>()?;
    println!(
        "TAPDUMP {} {}/{} prompt={} generated={tokens} rows={n} b1_vs_taprun={} eager_vs_graph_taps_bitequal={}/{} max_diff={:.3e} {} prefill_ms={prefill_ms:.0} decode_ms_per_token={decode_ms:.2} b1_ms={b1_ms:.0} file={}",
        r.tag(),
        prompt.set,
        prompt.name,
        prompt.ids.len(),
        b1_off.map_or("equal".to_string(), |s| format!("differs at step {s}")),
        check.bitequal,
        check.steps,
        check.max_diff,
        ranges.join(" "),
        path.display()
    );
    Ok(())
}

#[test]
#[ignore]
fn glm5_next_tap_dump() -> Result<()> {
    let Some(env) = TapEnv::from_env()? else {
        println!("set {STAGE_ENV}=0|1 (and run the other stage in a second process)");
        return Ok(());
    };
    let tokenizer = Tokenizer::from_file(Path::new(HF_DIR).join("tokenizer.json"))
        .map_err(anyhow::Error::msg)?;
    let prompts = load_prompts(&env, &tokenizer)?;
    run_stage(&env, |r| {
        r.agree_min(0)?;
        if r.log() {
            println!(
                "TAPCONF {} sets={:?} prompts={} tokens={} kv={:?} kda=fused check_steps={} tap_layers={:?} out={}",
                r.tag(),
                r.env.sets.iter().map(PromptSet::name).collect::<Vec<_>>(),
                prompts.len(),
                r.env.tokens,
                r.env.kv,
                r.env.check_steps,
                r.model.tap_layers(),
                r.env.out.display()
            );
        }
        for prompt in &prompts {
            dump_prompt(r, prompt)?;
            r.agree_min(0)?;
        }
        if r.log() {
            println!("TAPDONE {} {} prompts", r.tag(), prompts.len());
        }
        Ok(())
    })
}

#[test]
fn tap_env_parses() {
    assert_eq!("builtin".parse::<PromptSet>(), Ok(PromptSet::Builtin));
    assert_eq!(
        parse_list::<PromptSet>("mixed, gsm"),
        Ok(vec![
            PromptSet::Files("mixed".into()),
            PromptSet::Files("gsm".into())
        ])
    );
    assert!("../x".parse::<PromptSet>().is_err());
}
