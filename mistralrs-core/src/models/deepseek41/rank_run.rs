//! Multi-process tensor-parallel run of a DeepSeek-V4.1 GGUF on reserved GPUs: one-shot prefill, chunked
//! prefill and greedy decode, per-layer hidden states and logits written to files, self-consistency
//! checks, and the comparison with a golden directory when one is given.
//!
//! Environment: `DSV41_TEST_MODEL` (shard paths joined by `;`), `DSV41_TEST_OUTPUT`, `DSV41_TEST_WORLD`
//! (default 4), `DSV41_TEST_LAYERS` (load only the first N layers), `DSV41_TEST_TOKENS` (file of token
//! ids), `DSV41_TEST_PROMPT_LEN`, `DSV41_TEST_CHUNKS` (comma list), `DSV41_TEST_DECODE_STEPS`,
//! `DSV41_TEST_BASELINE` (output directory of an earlier run to compare with), `DSV41_TEST_HOST_EXPERTS_FROM` (the
//! first layer whose routed experts sit in pinned host memory; earlier layers' on the device alone), `DSV41_TEST_PROMPTS`
//! (a JSON array of prompt texts to continue greedily for `DSV41_TEST_GENERATE` tokens each instead of the checks below),
//! `DSV41_TEST_GOLDEN` (a `.npz` of
//! the reference: `ids`, optional `prefill_len`, `prefill_h_<layer>`, `prefill_logits` or
//! `prefill_logits_after_<layer>`, and `decode<i>_logits` of the teacher-forced steps).

use std::{
    fs::File,
    io::Write,
    path::{Path, PathBuf},
    process::{Child, Command},
    sync::Arc,
    time::{Duration, Instant},
};

use anyhow::{bail, ensure, Context, Result};
use candle_core::{DType, Device, Tensor};
use mistralrs_quant::{Comm, GgufArchive, GgufWeightSource, Id};
use sha2::{Digest, Sha256};

use super::{
    attn::{AttnBackend, FastOptions},
    config::{Deepseek41Config, ExpertTpPolicy, HostExperts, SegmentSpec},
    fast::{DecodeMode, FfnBackend, MemoryMode, Observe},
    load::LoadOptions,
    metrics::{logit_metrics, vector_metrics, LogitMetrics, VectorMetrics},
    model::{Deepseek41Model, LogitRows, SegmentInput},
    npz::Npz,
    route::RouteReplay,
};
use crate::gguf::{
    convert_gguf_metadata_to_hf_tokenizer,
    deepseek41::{build_deepseek41_bindings, open_engram, prepare_deepseek41_config},
};

const MODEL_ENV: &str = "DSV41_TEST_MODEL";
const OUTPUT_ENV: &str = "DSV41_TEST_OUTPUT";
const WORLD_ENV: &str = "DSV41_TEST_WORLD";
const LOAD_BARRIER_ENV: &str = "DSV41_TEST_LOAD_BARRIER";
const LOAD_BARRIER_DIR: &str = "cpu8-barrier";
const LOAD_BARRIER_CPU: u64 = 8;
const LOAD_BARRIER_TIMEOUT: Duration = Duration::from_secs(600);
const LOAD_BARRIER_POLL: Duration = Duration::from_millis(50);
const LAYERS_ENV: &str = "DSV41_TEST_LAYERS";
const TOKENS_ENV: &str = "DSV41_TEST_TOKENS";
const PROMPT_LEN_ENV: &str = "DSV41_TEST_PROMPT_LEN";
const CHUNKS_ENV: &str = "DSV41_TEST_CHUNKS";
const DECODE_ENV: &str = "DSV41_TEST_DECODE_STEPS";
const BASELINE_ENV: &str = "DSV41_TEST_BASELINE";
const GOLDEN_ENV: &str = "DSV41_TEST_GOLDEN";
const SEGMENT_ENV: &str = "DSV41_TEST_SEGMENT";
const HANDOVER_ENV: &str = "DSV41_TEST_HANDOVER";
const HOST_EXPERTS_ENV: &str = "DSV41_TEST_HOST_EXPERTS_FROM";
const PROMPTS_ENV: &str = "DSV41_TEST_PROMPTS";
#[cfg(feature = "v100")]
const GENERATION_PROFILE_ENV: &str = "DSV41_TEST_GENERATION_PROFILE";
const PROFILER_POLL_INTERVAL: Duration = Duration::from_millis(5);
const GENERATE_ENV: &str = "DSV41_TEST_GENERATE";
const ADD_BOS_ENV: &str = "DSV41_TEST_ADD_BOS";
const STOP_EOS_ENV: &str = "DSV41_TEST_STOP_EOS";
const GENERATION_AUDIT_ENV: &str = "DSV41_TEST_GENERATION_AUDIT";
const GROUPED_AB_ENV: &str = "DSV41_TEST_GROUPED_AB";
const GROUPED_AB_VARIANTS: [bool; 9] = [true, false, true, true, false, false, true, true, false];
const ROUTE_AUDIT_ENV: &str = "DSV41_TEST_ROUTE_AUDIT";
const ROUTE_AUDIT_PROBES: [&str; 7] = [
    "attn_pre", "attn_in", "attn_out", "h_mid", "ffn_pre", "h_out", "pre_out",
];
const MEMORY_ENV: &str = "DSV41_TEST_MEMORY";
const HOST_CACHE_BACKEND_ENV: &str = "DSV41_TEST_HOST_CACHE";
const HOST_CACHE_ENV: &str = "DSV41_TEST_HOST_CACHE_SLOTS";
const DECODE_MODE_ENV: &str = "DSV41_TEST_DECODE_MODE";
const GRAPH_CHECK_ENV: &str = "DSV41_TEST_GRAPH_CHECK";
const DEVICE_ENV: &str = "DSV41_TEST_DEVICE";
const ATTN_ENV: &str = "DSV41_TEST_ATTN";
const ATTN_FOLD_ENV: &str = "DSV41_TEST_ATTN_FOLD";
const ATTN_GROUPED_ENV: &str = "DSV41_TEST_ATTN_GROUPED";
const MAX_POSITIONS_ENV: &str = "DSV41_TEST_MAX_POSITIONS";
const OBSERVE_ENV: &str = "DSV41_TEST_OBSERVE";
const FFN_OBSERVE_ENV: &str = "DSV41_TEST_FFN_OBSERVE";
const BENCH_ENV: &str = "DSV41_TEST_ATTN_BENCH";
const BENCH_CACHE_ENV: &str = "DSV41_TEST_BENCH_CACHE";
const DEFAULT_MAX_POSITIONS: usize = 4096;
const PIPELINE_ENV: &str = "DSV41_TEST_PIPELINE";
const TEXT_ENV: &str = "DSV41_TEST_TEXT";
const TOP_LOGPROBS: usize = 5;
const FFN_ENV: &str = "DSV41_TEST_FFN";
const DENSE_KERNEL_ENV: &str = "MISTRALRS_V100_DSV41_DENSE_KERNEL";
const TIMING_ENV: &str = "DSV41_TEST_TIMING";
const PROBE_HASH_ENV: &str = "DSV41_TEST_PROBE_HASH";
const ROUTING_ENV: &str = "DSV41_TEST_ROUTING";
const STREAM_FILE: &str = "stream.bin";
const NEXT_INPUT_FILE: &str = "next-input.bin";
const RANK_ENV: &str = "DSV41_TEST_RANK";
const ID_ENV: &str = "DSV41_TEST_NCCL_ID";
const TEST_NAME: &str = "models::deepseek41::rank_run::deepseek41_tp_run";
#[cfg(all(feature = "v100", feature = "nccl"))]
const ACTIVE_RAM_TEST_NAME: &str = "models::deepseek41::rank_run::deepseek41_active_ram_tp4";
#[cfg(all(feature = "v100", feature = "nccl"))]
const ACTIVE_RAM_DRAFT_ENV: &str = "DSV41_TEST_ACTIVE_RAM_DRAFT";
const ACTIVE_RAM_PROMPT_LEN: usize = 161;
const ACTIVE_RAM_OUTPUTS: usize = 64;
const ACTIVE_RAM_DRAFT_PREFIX: usize = 3;
const CHILD_POLL_INTERVAL: Duration = Duration::from_millis(50);
const DEFAULT_WORLD: usize = 4;
const DEFAULT_PROMPT_LEN: usize = 48;
const DEFAULT_DECODE_STEPS: usize = 4;
const DEFAULT_GENERATE: usize = 32;
const TOKEN_STRIDE: usize = 7919;
const TOKEN_FIRST: usize = 101;
const CACHE_HEADROOM: usize = 64;
const LOGITS_FILE: &str = "prefill-logits.f32";
const LAST_LOGITS_FILE: &str = "prefill-last-logits.f32";
const HIDDEN_DIR: &str = "hidden";
const ROUTE_INDICES: &str = "route_indices";
const TOPK: &str = "topk";

mod attn_bench;
mod block;
#[cfg(feature = "v100")]
mod ced_check;
mod chunk_check;
mod dspark_check;
mod fast_bench;
mod graph_check;

#[derive(Clone)]
struct RunConfig {
    paths: Vec<PathBuf>,
    output: PathBuf,
    world: usize,
    load_barrier: bool,
    layers: Option<usize>,
    tokens: Option<PathBuf>,
    prompt_len: usize,
    chunks: Vec<usize>,
    decode_steps: usize,
    baseline: Option<PathBuf>,
    golden: Option<PathBuf>,
    segment: Option<std::ops::Range<usize>>,
    handover: Option<PathBuf>,
    host_experts: HostExperts,
    host_cache_slots: Option<std::num::NonZeroUsize>,
    host_cache_backend: super::fast::HostCacheBackend,
    expert_tp: ExpertTpPolicy,
    memory: MemoryMode,
    /// A JSON array of prompt texts, and how many tokens to generate after each (greedy).
    prompts: Option<PathBuf>,
    generate: usize,
    add_bos: bool,
    stop_eos: bool,
    device: TestDevice,
    attn: AttnBackend,
    bench: Option<attn_bench::BenchSpec>,
    bench_cache: attn_bench::BenchCache,
    pipeline: bool,
    chunk_check: bool,
    ffn: FfnBackend,
    decode_mode: DecodeMode,
    observe: Observe,
    routing: RoutingMode,
    timing: Vec<usize>,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum RoutingMode {
    #[default]
    Natural,
    Golden,
}

impl std::str::FromStr for RoutingMode {
    type Err = anyhow::Error;

    fn from_str(value: &str) -> Result<Self> {
        match value {
            "natural" => Ok(Self::Natural),
            "golden" => Ok(Self::Golden),
            other => bail!("invalid {ROUTING_ENV} setting {other:?}"),
        }
    }
}

/// Where a rank runs: a reserved GPU, or the host (one rank, slow, for checking the model without the GPU build).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
enum TestDevice {
    #[default]
    Cuda,
    Cpu,
}

impl std::str::FromStr for TestDevice {
    type Err = anyhow::Error;

    fn from_str(value: &str) -> Result<Self> {
        match value {
            "cuda" => Ok(Self::Cuda),
            "cpu" => Ok(Self::Cpu),
            other => bail!("invalid {DEVICE_ENV} setting {other:?}"),
        }
    }
}

impl TestDevice {
    fn open(self, rank: usize) -> Result<Device> {
        match self {
            Self::Cuda => Ok(Device::new_cuda_with_stream(rank)?),
            Self::Cpu => Ok(Device::Cpu),
        }
    }
}

/// `START..END`: the layers a segment run owns.
struct SegmentRange(std::ops::Range<usize>);

impl std::str::FromStr for SegmentRange {
    type Err = anyhow::Error;

    fn from_str(value: &str) -> Result<Self> {
        let (start, end) = value
            .split_once("..")
            .with_context(|| format!("segment `{value}` is not START..END"))?;
        Ok(Self(start.trim().parse()?..end.trim().parse()?))
    }
}

fn parse_env<T: std::str::FromStr>(name: &str) -> Result<Option<T>>
where
    T::Err: Into<anyhow::Error>,
{
    std::env::var(name)
        .ok()
        .map(|value| {
            value
                .parse::<T>()
                .map_err(Into::into)
                .with_context(|| name.to_string())
        })
        .transpose()
}

/// `DSV41_TEST_ATTN` picks the attention backend; the fast one is sized by `DSV41_TEST_MAX_POSITIONS` and copies its
/// selections to the host for the probes unless `DSV41_TEST_OBSERVE=0`.
fn attn_backend() -> Result<AttnBackend> {
    let backend = parse_env(ATTN_ENV)?.unwrap_or(AttnBackend::Reference);
    Ok(match backend {
        AttnBackend::Reference => backend,
        AttnBackend::Fast(options) => AttnBackend::Fast(FastOptions {
            max_positions: parse_env(MAX_POSITIONS_ENV)?.unwrap_or(DEFAULT_MAX_POSITIONS),
            observe_selection: parse_env::<u8>(OBSERVE_ENV)?.is_none_or(|flag| flag != 0),
            fold_decode: parse_env(ATTN_FOLD_ENV)?.unwrap_or(options.fold_decode),
            grouped_output: parse_env(ATTN_GROUPED_ENV)?.unwrap_or(options.grouped_output),
            ..options
        }),
    })
}

impl RunConfig {
    fn from_env() -> Result<Self> {
        let run = Self {
            paths: std::env::var(MODEL_ENV)
                .with_context(|| MODEL_ENV.to_string())?
                .split(';')
                .map(PathBuf::from)
                .collect(),
            output: PathBuf::from(
                std::env::var(OUTPUT_ENV).with_context(|| OUTPUT_ENV.to_string())?,
            ),
            world: parse_env(WORLD_ENV)?.unwrap_or(DEFAULT_WORLD),
            load_barrier: std::env::var_os(LOAD_BARRIER_ENV).is_some_and(|value| value == "1"),
            layers: parse_env(LAYERS_ENV)?,
            tokens: std::env::var_os(TOKENS_ENV).map(PathBuf::from),
            prompt_len: parse_env(PROMPT_LEN_ENV)?.unwrap_or(DEFAULT_PROMPT_LEN),
            chunks: std::env::var(CHUNKS_ENV)
                .ok()
                .map(|list| {
                    list.split(',')
                        .map(|part| part.trim().parse::<usize>().context(CHUNKS_ENV))
                        .collect::<Result<Vec<_>>>()
                })
                .transpose()?
                .unwrap_or_default(),
            decode_steps: parse_env(DECODE_ENV)?.unwrap_or(DEFAULT_DECODE_STEPS),
            baseline: std::env::var_os(BASELINE_ENV).map(PathBuf::from),
            golden: std::env::var_os(GOLDEN_ENV).map(PathBuf::from),
            segment: parse_env::<SegmentRange>(SEGMENT_ENV)?.map(|range| range.0),
            handover: std::env::var_os(HANDOVER_ENV).map(PathBuf::from),
            host_experts: parse_env::<usize>(HOST_EXPERTS_ENV)?
                .map_or(HostExperts::None, HostExperts::FromLayer),
            host_cache_slots: parse_env(HOST_CACHE_ENV)?,
            host_cache_backend: parse_env(HOST_CACHE_BACKEND_ENV)?.unwrap_or_default(),
            expert_tp: ExpertTpPolicy::from_env(),
            memory: parse_env(MEMORY_ENV)?.unwrap_or_default(),
            prompts: std::env::var_os(PROMPTS_ENV).map(PathBuf::from),
            generate: parse_env(GENERATE_ENV)?.unwrap_or(DEFAULT_GENERATE),
            add_bos: parse_env(ADD_BOS_ENV)?.unwrap_or(true),
            stop_eos: parse_env(STOP_EOS_ENV)?.unwrap_or(true),
            device: parse_env(DEVICE_ENV)?.unwrap_or_default(),
            attn: attn_backend()?,
            bench: parse_env(BENCH_ENV)?,
            bench_cache: parse_env(BENCH_CACHE_ENV)?.unwrap_or_default(),
            pipeline: std::env::var_os(PIPELINE_ENV).is_some(),
            chunk_check: std::env::var_os(chunk_check::ENV).is_some(),
            ffn: parse_env(FFN_ENV)?.unwrap_or_default(),
            decode_mode: parse_env(DECODE_MODE_ENV)?.unwrap_or_default(),
            observe: parse_env(FFN_OBSERVE_ENV)?.unwrap_or(Observe::Full),
            routing: parse_env(ROUTING_ENV)?.unwrap_or_default(),
            timing: std::env::var(TIMING_ENV)
                .ok()
                .map(|list| {
                    list.split(',')
                        .map(|part| part.trim().parse::<usize>().context(TIMING_ENV))
                        .collect::<Result<Vec<_>>>()
                })
                .transpose()?
                .unwrap_or_default(),
        };
        check_load_barrier(run.world, run.load_barrier)?;
        check_generation_observation(run.attn, run.ffn, run.observe, run.prompts.is_some())?;
        check_comparison_observation(
            run.ffn,
            run.observe,
            run.golden.is_some() || run.baseline.is_some(),
        )?;
        if run.chunk_check {
            chunk_check::validate(&run)?;
        }
        Ok(run)
    }

    fn prompt(&self, vocab: usize) -> Result<Vec<u32>> {
        match &self.tokens {
            Some(path) => std::fs::read_to_string(path)
                .with_context(|| path.display().to_string())?
                .split(|c: char| c == ',' || c.is_whitespace())
                .filter(|part| !part.is_empty())
                .map(|part| part.parse::<u32>().context("token id"))
                .collect(),
            None => Ok((0..self.prompt_len)
                .map(|i| ((TOKEN_FIRST + i * TOKEN_STRIDE) % vocab) as u32)
                .collect()),
        }
    }
}

fn check_generation_observation(
    attn: AttnBackend,
    ffn: FfnBackend,
    observe: Observe,
    generation: bool,
) -> Result<()> {
    if generation {
        ensure!(
            !matches!(attn, AttnBackend::Fast(options) if options.observe_selection),
            "generation timing needs DSV41_TEST_OBSERVE=0"
        );
        ensure!(
            ffn != FfnBackend::Fast || observe == Observe::Off,
            "generation timing needs DSV41_TEST_FFN_OBSERVE=off"
        );
    }
    Ok(())
}

fn check_comparison_observation(
    ffn: FfnBackend,
    observe: Observe,
    has_comparison: bool,
) -> Result<()> {
    ensure!(
        !has_comparison || ffn == FfnBackend::Reference || observe != Observe::Off,
        "golden and baseline comparisons need DSV41_TEST_FFN_OBSERVE=layers or full on the fast FFN backend"
    );
    Ok(())
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn read_f32(path: &Path) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path).with_context(|| path.display().to_string())?;
    ensure!(bytes.len() % 4 == 0, "{} is not f32 data", path.display());
    Ok(bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

fn sha(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn flat(tensor: &Tensor) -> Result<Vec<f32>> {
    Ok(tensor
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?)
}

fn argmax(row: &[f32]) -> u32 {
    row.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i as u32)
}

/// Rows of `ours` (`[rows, topk]`, expert ids as f32) whose expert set differs from the reference's.
fn route_mismatches(ours: &[f32], reference: &[i64], topk: usize) -> usize {
    let sorted = |row: Vec<i64>| {
        let mut row = row;
        row.sort_unstable();
        row
    };
    (0..reference.len() / topk)
        .filter(|&r| {
            let a = ours[r * topk..(r + 1) * topk]
                .iter()
                .map(|&v| v as i64)
                .collect();
            sorted(a) != sorted(reference[r * topk..(r + 1) * topk].to_vec())
        })
        .count()
}

/// Per layer of one call: width and values of the compressed-entry selection, when the layer has one.
type LayerTopks = Vec<Option<(usize, Vec<f32>)>>;

/// How a compressed-entry selection differs from the golden's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TopkDiff {
    rows: usize,
    differing_rows: usize,
    /// Golden entries missing from ours, summed over rows.
    missing: usize,
}

/// `ours` is `[rows, width]` entry indices (-1 unused); the golden row holds window slots first and the entries
/// after `offset` (`offset + entry`), `golden_width` values per row.
fn topk_diff(
    ours: &[f32],
    width: usize,
    golden: &[i64],
    golden_width: usize,
    offset: usize,
) -> TopkDiff {
    let rows = golden.len() / golden_width;
    let (mut differing_rows, mut missing) = (0, 0);
    for row in 0..rows {
        let mut theirs: Vec<i64> = golden[row * golden_width..(row + 1) * golden_width]
            .iter()
            .filter(|&&v| v >= offset as i64)
            .map(|&v| v - offset as i64)
            .collect();
        let mut mine: Vec<i64> = ours[row * width..(row + 1) * width]
            .iter()
            .filter(|&&v| v >= 0.0)
            .map(|&v| v as i64)
            .collect();
        theirs.sort_unstable();
        mine.sort_unstable();
        let lost = theirs
            .iter()
            .filter(|v| mine.binary_search(v).is_err())
            .count();
        missing += lost;
        differing_rows += usize::from(theirs != mine);
    }
    TopkDiff {
        rows,
        differing_rows,
        missing,
    }
}

/// Compares the selections of one call (`topks[layer]`: width and values) with `<call>_l<layer>_sparse_idxs`.
fn topk_report(
    golden: &Golden,
    call: &str,
    first_layer: usize,
    topks: &[Option<(usize, Vec<f32>)>],
    offset: usize,
) -> Result<Vec<serde_json::Value>> {
    let mut report = Vec::new();
    for (index, ours) in topks.iter().enumerate() {
        let layer = first_layer + index;
        let key = format!("{call}_l{layer}_sparse_idxs");
        let (Some((width, values)), true) = (ours, golden.npz.contains(&key)) else {
            continue;
        };
        let npy = golden.npz.get(&key)?;
        let diff = topk_diff(values, *width, &npy.ints()?, npy.shape[1], offset);
        report.push(serde_json::json!({
            "call": call,
            "layer": layer,
            "rows": diff.rows,
            "differing_rows": diff.differing_rows,
            "missing_entries": diff.missing,
        }));
    }
    Ok(report)
}

/// Compares the routes of one call (`routes[layer]`, all rows) with the golden `<call>_l<layer>_route_indices`.
fn route_report(
    golden: &Golden,
    call: &str,
    first_layer: usize,
    routes: &[Vec<f32>],
    topk: usize,
) -> Result<Vec<serde_json::Value>> {
    let mut report = Vec::new();
    for (index, ours) in routes.iter().enumerate() {
        let layer = first_layer + index;
        let key = format!("{call}_l{layer}_route_indices");
        if !golden.npz.contains(&key) {
            continue;
        }
        let reference = golden.npz.get(&key)?.ints()?;
        report.push(serde_json::json!({
            "call": call,
            "layer": layer,
            "rows": reference.len() / topk,
            "mismatched_rows": route_mismatches(ours, &reference, topk),
        }));
    }
    Ok(report)
}

fn audit_route_probe(
    model: &Deepseek41Model,
    layer: usize,
    name: &str,
    x: &Tensor,
    phase: &str,
) -> candle_core::Result<()> {
    let Some(root) = std::env::var_os(ROUTE_AUDIT_ENV) else {
        return Ok(());
    };
    let is_input = name == "ffn_in";
    if !is_input && !ROUTE_AUDIT_PROBES.contains(&name) {
        return Ok(());
    }
    let rank = std::env::var(RANK_ENV).map_err(candle_core::Error::wrap)?;
    let dir = PathBuf::from(root).join(format!("rank{rank}")).join(phase);
    std::fs::create_dir_all(&dir)?;
    let input = x.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    let label = if is_input {
        format!("input-rows{}", x.dim(0)?)
    } else {
        let shape = x
            .dims()
            .iter()
            .map(|dim| dim.to_string())
            .collect::<Vec<_>>();
        format!("probe-{name}-shape{}", shape.join("x"))
    };
    std::fs::write(
        dir.join(format!("layer{layer}-{label}.f32")),
        f32_bytes(&input),
    )?;
    if !is_input {
        return Ok(());
    }
    let scores = model
        .block(layer)
        .map_err(|error| candle_core::Error::msg(format!("{error:#}")))?
        .moe
        .selection_scores(x)?;
    std::fs::write(
        dir.join(format!("layer{layer}-rows{}.f32", x.dim(0)?)),
        f32_bytes(&scores),
    )?;
    Ok(())
}

struct Prefill {
    logits: Vec<f32>,
    routes: Vec<Vec<f32>>,
    topks: LayerTopks,
    hidden: Vec<Vec<u8>>,
    /// `layer:name:hash` of every probed tensor when `DSV41_TEST_PROBE_HASH` is set: ranks must agree on all of them.
    probe_hashes: Vec<String>,
    elapsed_ms: f64,
}

/// Runs `tokens` in `chunks` (one chunk when empty) on a fresh state; `keep_hidden` collects every layer's streams.
fn prefill(
    model: &Deepseek41Model,
    tokens: &[u32],
    chunks: &[usize],
    keep_hidden: bool,
    rows: LogitRows,
    device: &Device,
) -> Result<(Prefill, super::state::SeqState)> {
    let mut state = model.new_state(tokens.len() + CACHE_HEADROOM)?;
    let layers = model.spec.layer_end - model.spec.layer_start;
    let mut hidden: Vec<Vec<u8>> = vec![Vec::new(); layers];
    let mut routes: Vec<Vec<f32>> = vec![Vec::new(); layers];
    let mut topks: LayerTopks = vec![None; layers];
    let mut probe_hashes: Vec<String> = Vec::new();
    let mut logits = Vec::new();
    let whole = [tokens.len()];
    let chunks = if chunks.is_empty() {
        &whole[..]
    } else {
        chunks
    };
    ensure!(
        chunks.iter().sum::<usize>() == tokens.len(),
        "chunks {chunks:?} do not cover {} tokens",
        tokens.len()
    );
    device.synchronize()?;
    let start = Instant::now();
    let mut at = 0;
    let audit_label = format!(
        "prefill-{}",
        &sha(&tokens
            .iter()
            .flat_map(|id| id.to_le_bytes())
            .collect::<Vec<_>>())[..12]
    );
    for &len in chunks {
        let out = model.forward_prefill_probed(
            SegmentInput {
                start: at,
                tokens: Some(&tokens[at..at + len]),
                stream: None,
            },
            rows,
            &mut state,
            &mut |layer, stream| {
                if keep_hidden {
                    let mut rows = stream
                        .h
                        .to_dtype(DType::F32)?
                        .flatten_all()?
                        .to_vec1::<f32>()?;
                    hidden[layer - model.spec.layer_start]
                        .extend(f32_bytes(&std::mem::take(&mut rows)));
                }
                Ok(())
            },
            &mut |layer, name, tensor| {
                audit_route_probe(model, layer, name, tensor, &format!("{audit_label}-{at}"))?;
                if std::env::var_os(PROBE_HASH_ENV).is_some() {
                    let values = tensor
                        .to_dtype(DType::F32)?
                        .flatten_all()?
                        .to_vec1::<f32>()?;
                    let bytes = f32_bytes(&values);
                    probe_hashes.push(format!("{layer}:{name}:{}", &sha(&bytes)[..12]));
                }
                if name == ROUTE_INDICES {
                    routes[layer - model.spec.layer_start].extend(
                        tensor
                            .to_dtype(DType::F32)?
                            .flatten_all()?
                            .to_vec1::<f32>()?,
                    );
                }
                if name == TOPK {
                    topks[layer - model.spec.layer_start] =
                        Some((tensor.dim(1)?, tensor.flatten_all()?.to_vec1::<f32>()?));
                }
                Ok(())
            },
        )?;
        logits.extend(flat(&out.logits.context("no logits")?)?);
        at += len;
    }
    device.synchronize()?;
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    ensure!(logits.iter().all(|v| v.is_finite()), "non-finite logits");
    Ok((
        Prefill {
            logits,
            routes,
            topks,
            hidden,
            probe_hashes,
            elapsed_ms,
        },
        state,
    ))
}

fn log_metrics(label: &str, metrics: &LogitMetrics) -> serde_json::Value {
    serde_json::json!({
        "label": label,
        "mean_kl": metrics.mean_kl,
        "top1_agreement": metrics.top1_agreement,
        "rel_l2": metrics.rel_l2,
        "within_g2": metrics.passes_g2(),
    })
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

/// The row of `ours` (rows of `row_values`) furthest from `reference` in relative L2, with that error.
fn worst_row(ours: &[f32], reference: &[f32], row_values: usize) -> (usize, f64) {
    ours.chunks_exact(row_values)
        .zip(reference.chunks_exact(row_values))
        .map(|(a, b)| vector_metrics(a, b).rel_l2)
        .enumerate()
        .fold(
            (0, 0.0),
            |best, (row, rel)| {
                if rel > best.1 {
                    (row, rel)
                } else {
                    best
                }
            },
        )
}

fn hidden_json(layer: usize, metrics: &VectorMetrics) -> serde_json::Value {
    serde_json::json!({
        "layer": layer,
        "rel_l2": metrics.rel_l2,
        "cosine": metrics.cosine,
        "max_abs_error": metrics.max_abs_error,
        "max_abs_reference": metrics.max_abs_reference,
        "within_g1": metrics.passes_g1(),
    })
}

fn decode_hidden_json(
    source: &str,
    step: usize,
    layer: usize,
    metrics: &VectorMetrics,
) -> serde_json::Value {
    let mut json = hidden_json(layer, metrics);
    json["source"] = source.into();
    json["step"] = step.into();
    json
}

/// Per-layer metrics of the layers `reference` (asked by absolute layer) knows; a golden may keep only some.
fn compare_hidden(
    first_layer: usize,
    ours: &[Vec<u8>],
    reference: impl Fn(usize) -> Result<Option<Vec<f32>>>,
) -> Result<Vec<serde_json::Value>> {
    let mut report = Vec::new();
    for (index, bytes) in ours.iter().enumerate() {
        let layer = first_layer + index;
        let Some(reference) = reference(layer)? else {
            continue;
        };
        let ours: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        ensure!(
            ours.len() == reference.len(),
            "layer {layer}: hidden size differs"
        );
        report.push(hidden_json(layer, &vector_metrics(&ours, &reference)));
    }
    Ok(report)
}

struct Golden {
    npz: Npz,
    prompt: Vec<u32>,
    forced: Vec<u32>,
}

impl Golden {
    fn open(path: &Path) -> Result<Self> {
        let npz = Npz::open(path)?;
        let ids: Vec<u32> = npz.get("ids")?.i64()?.iter().map(|&id| id as u32).collect();
        let prompt_len = match npz.contains("prefill_len") {
            true => npz.get("prefill_len")?.i64()?[0] as usize,
            false => npz.get("ids_prompt")?.len(),
        };
        ensure!(prompt_len <= ids.len(), "golden prompt longer than its ids");
        Ok(Self {
            prompt: ids[..prompt_len].to_vec(),
            forced: ids[prompt_len..].to_vec(),
            npz,
        })
    }

    /// The last logits row(s) of a call: the key of a model cut after `layers`, or the full-model one.
    fn logits(&self, label: &str, layers: usize, total_layers: usize) -> Result<Option<Vec<f32>>> {
        let mut keys = vec![format!("{label}_logits_after_{}", layers - 1)];
        if layers == total_layers {
            keys.push(format!("{label}_logits"));
        }
        for key in keys {
            if self.npz.contains(&key) {
                return Ok(Some(self.npz.get(&key)?.f32()?.to_vec()));
            }
        }
        Ok(None)
    }

    /// The residual streams after `layer` for the prompt, when the golden keeps that layer.
    fn prefill_hidden(&self, layer: usize) -> Result<Option<Vec<f32>>> {
        let key = format!("prefill_h_{layer}");
        if !self.npz.contains(&key) {
            return Ok(None);
        }
        Ok(Some(self.npz.get(&key)?.f32()?.to_vec()))
    }
}

fn last_rows(values: &[f32], rows: usize, vocab: usize) -> &[f32] {
    &values[values.len() - rows * vocab..]
}

struct Loaded {
    device: Device,
    config: Deepseek41Config,
    model: Deepseek41Model,
    load_seconds: f64,
}

fn check_load_barrier(world: usize, enabled: bool) -> Result<()> {
    ensure!(
        !enabled || world == DEFAULT_WORLD,
        "{LOAD_BARRIER_ENV} requires world={DEFAULT_WORLD}"
    );
    Ok(())
}

fn load_barrier_release_matches(
    release: &serde_json::Value,
    rank: usize,
    world: usize,
    pid: u32,
) -> bool {
    let Some(ranks) = release["ranks"].as_array() else {
        return false;
    };
    let pids: Vec<_> = ranks.iter().filter_map(|row| row["pid"].as_u64()).collect();
    release["world"].as_u64() == Some(world as u64)
        && release["cpu_limit"].as_u64() == Some(LOAD_BARRIER_CPU)
        && ranks.len() == world
        && pids.len() == world
        && pids
            .iter()
            .enumerate()
            .all(|(i, pid)| *pid > 0 && !pids[..i].contains(pid))
        && ranks
            .iter()
            .enumerate()
            .all(|(i, row)| row["rank"].as_u64() == Some(i as u64))
        && ranks[rank]["pid"].as_u64() == Some(u64::from(pid))
}

fn quality_load_barrier(rank: usize, world: usize, output: &Path, timeout: Duration) -> Result<()> {
    let root = output.join(LOAD_BARRIER_DIR);
    std::fs::create_dir_all(&root)?;
    let ready = root.join(format!("rank{rank}.ready.json"));
    ensure!(!ready.exists(), "load barrier ready file already exists");
    let temporary = root.join(format!("rank{rank}.ready.tmp"));
    let pid = std::process::id();
    let bytes = serde_json::to_vec(&serde_json::json!({"rank":rank,"world":world,"pid":pid}))?;
    File::options()
        .write(true)
        .create_new(true)
        .open(&temporary)?
        .write_all(&bytes)?;
    std::fs::rename(&temporary, ready)?;
    let released = root.join("release.json");
    let clock = Instant::now();
    loop {
        if released.try_exists()? {
            let release = serde_json::from_reader(File::open(&released)?)?;
            ensure!(
                load_barrier_release_matches(&release, rank, world, pid),
                "load barrier release identity or CPU limit differs"
            );
            return Ok(());
        }
        ensure!(clock.elapsed() < timeout, "load barrier release timed out");
        std::thread::sleep(LOAD_BARRIER_POLL);
    }
}

/// Opens the GGUF, binds it and loads the segment `spec_of` picks for this rank.
fn load_model(
    rank: usize,
    run: &RunConfig,
    id: Id,
    spec_of: impl FnOnce(&Deepseek41Config) -> SegmentSpec,
) -> Result<Loaded> {
    let device = run.device.open(rank)?;
    let comm = Arc::new(Comm::from_device(id, &device, rank, run.world)?);
    let archive = Arc::new(GgufArchive::open(&run.paths)?);
    let bindings = build_deepseek41_bindings(&archive)?;
    let config = Deepseek41Config::from_json(&prepare_deepseek41_config(None, &archive)?)?;
    let spec = spec_of(&config);
    #[allow(unused_mut)]
    let mut source = GgufWeightSource::new(archive.clone(), &bindings, DType::F16)?;
    #[cfg(feature = "v100")]
    {
        let fast = matches!(run.attn, AttnBackend::Fast(_)) || run.ffn == FfnBackend::Fast;
        source = source.with_v100_q8_backend(if fast {
            mistralrs_quant::GgufQ8Backend::Auto
        } else {
            mistralrs_quant::GgufQ8Backend::Reference
        })?;
        if fast {
            let dense_kernel = if std::env::var_os(dspark_check::ENV).is_some() {
                match std::env::var(DENSE_KERNEL_ENV) {
                    Ok(value) => value.parse()?,
                    Err(std::env::VarError::NotPresent) => mistralrs_quant::GgufDenseKernel::Dsv41,
                    Err(error) => return Err(error.into()),
                }
            } else if ced_check::chunk_compare_enabled()
                || ced_check::prefix_probe_enabled()
                || ced_check::serving_drift_enabled()
            {
                mistralrs_quant::GgufDenseKernel::Generic
            } else {
                mistralrs_quant::GgufDenseKernel::Dsv41
            };
            eprintln!("DSV41 rank {rank} effective Q8 backend Auto, dense kernel {dense_kernel:?}");
            source = source.with_v100_iq_policy(
                mistralrs_quant::GgufIqPolicy::new(
                    mistralrs_quant::GgufIqProfile::TensorCoreGemvAll,
                )
                .with_prefill(mistralrs_quant::GgufPrefillGemm::Tile)
                .with_dense_kernel(dense_kernel)
                .with_compact_memory(run.memory == MemoryMode::Compact),
            );
        }
    }
    let source = Arc::new(source);
    let engram = match &config.engram {
        Some(engram) if engram.layer_ids.iter().any(|&layer| spec.contains(layer)) => {
            Some(open_engram(&archive, &run.paths, engram)?)
        }
        _ => None,
    };
    let start = Instant::now();
    let mut model = Deepseek41Model::load(
        &config,
        source.sharded_var_builder(device.clone()),
        &comm,
        spec,
        LoadOptions {
            act: if run.device == TestDevice::Cpu {
                DType::F32
            } else {
                DType::F16
            },
            engram,
            host_experts: run.host_experts,
            host_cache_slots: run.host_cache_slots,
            host_cache_backend: run.host_cache_backend,
            expert_tp: run.expert_tp,
        },
    )?
    .with_attention(run.attn)?
    .with_ffn_backend(run.ffn, run.observe)?;
    if run.routing == RoutingMode::Golden {
        let golden = Golden::open(
            run.golden
                .as_deref()
                .context("golden routing needs DSV41_TEST_GOLDEN")?,
        )?;
        for block in &mut model.blocks {
            let layer = block.plan.index;
            let mut ids = Vec::new();
            let mut weights = Vec::new();
            for label in std::iter::once("prefill".to_string())
                .chain((1..=golden.forced.len()).map(|step| format!("decode{step}")))
            {
                ids.extend(
                    golden
                        .npz
                        .get(&format!("{label}_l{layer}_route_indices"))?
                        .ints()?
                        .into_iter()
                        .map(|id| id as u32),
                );
                weights.extend_from_slice(
                    golden
                        .npz
                        .get(&format!("{label}_l{layer}_route_weights"))?
                        .f32()?,
                );
            }
            ensure!(
                ids.len() == weights.len(),
                "layer {layer}: route ids and weights differ in length"
            );
            let rows = golden.prompt.len() + golden.forced.len();
            block.moe.route_replay = Some(RouteReplay {
                ids: Tensor::from_vec(ids, (rows, config.n_activated_experts), &device)?,
                weights: Tensor::from_vec(weights, (rows, config.n_activated_experts), &device)?,
            });
        }
    }
    model = model.with_decode_mode(run.decode_mode)?;
    device.synchronize()?;
    let load_seconds = start.elapsed().as_secs_f64();
    eprintln!(
        "DSV41 rank {rank} loaded layers {:?} in {load_seconds:.1}s",
        spec.layers()
    );
    if run.load_barrier {
        quality_load_barrier(rank, run.world, &run.output, LOAD_BARRIER_TIMEOUT)?;
    }
    Ok(Loaded {
        device,
        config,
        model,
        load_seconds,
    })
}

fn quant_memory(model: &Deepseek41Model) -> Vec<serde_json::Value> {
    #[cfg(feature = "v100")]
    {
        let mut result = Vec::new();
        for block in &model.blocks {
            let attn = &block.attn.weights;
            let routed = &block.moe.routed;
            let shared = &block.moe.shared;
            let mut planes = vec![
                ("wq_a", &attn.wq_a),
                ("wq_b", &attn.wq_b),
                ("wkv", &attn.wkv),
                ("wo_b", &attn.wo_b),
                ("routed_gate", &routed.gate),
                ("routed_up", &routed.up),
                ("routed_down", &routed.down),
                ("shared_gate", &shared.gate),
                ("shared_up", &shared.up),
                ("shared_down", &shared.down),
            ];
            planes.extend(attn.wo_a.iter().map(|weight| ("wo_a", weight)));
            for (name, weight) in planes {
                if let Some(plane) = weight.v100_gguf_plane() {
                    let info = plane.memory();
                    result.push(serde_json::json!({"layer":block.plan.index,"name":name,"device_plane_bytes":info.device_plane_bytes,
                        "host_plane_bytes":info.host_plane_bytes,"decode_copy_bytes":info.decode_copy_bytes,"prefill_workspace_bytes_shared":info.prefill_workspace_bytes}));
                }
            }
        }
        result
    }
    #[cfg(not(feature = "v100"))]
    {
        let _ = model;
        Vec::new()
    }
}

fn expert_cache_stats(model: &Deepseek41Model) -> Result<Vec<serde_json::Value>> {
    let mut stats = Vec::new();
    for block in &model.blocks {
        if let Some((routes, fills, bytes)) = block.moe.expert_cache_stats()? {
            stats.push(serde_json::json!({"layer": block.plan.index, "routes": routes, "fills": fills, "bytes": bytes}));
        }
    }
    Ok(stats)
}

fn generation_ids(mut ids: Vec<u32>, bos: Option<u32>, enabled: bool) -> Vec<u32> {
    if let Some(bos) = bos.filter(|bos| enabled && ids.first() != Some(bos)) {
        ids.insert(0, bos);
    }
    ids
}

fn generation_prediction(row: &[f32], audit: Option<&Path>, step: usize) -> Result<u32> {
    if let Some(dir) = audit {
        std::fs::write(dir.join(format!("logits-{step:04}.f32")), f32_bytes(row))?;
    }
    Ok(argmax(row))
}

fn profiler_rendezvous(
    root: &Path,
    rank: usize,
    world: usize,
    signal: impl FnOnce() -> Result<()>,
) -> Result<()> {
    std::fs::create_dir_all(root)?;
    std::fs::write(root.join(format!("rank{rank}.ready")), [])?;
    let released = root.join("released");
    if rank == 0 {
        while !(0..world).all(|peer| root.join(format!("rank{peer}.ready")).exists()) {
            std::thread::sleep(PROFILER_POLL_INTERVAL);
        }
        signal()?;
        std::fs::write(&released, [])?;
    } else {
        while !released.exists() {
            std::thread::sleep(PROFILER_POLL_INTERVAL);
        }
    }
    Ok(())
}

#[cfg(feature = "v100")]
fn generation_profiler(
    run: &RunConfig,
    rank: usize,
    case: usize,
    phase: &str,
    device: &Device,
) -> Result<()> {
    device.synchronize()?;
    let session = sha(std::env::var(ID_ENV)?.as_bytes());
    let root = run
        .output
        .join("profiler")
        .join(session)
        .join(format!("case{case}-{phase}"));
    profiler_rendezvous(&root, rank, run.world, || {
        match phase {
            "start" => candle_core::cuda_backend::cudarc::driver::profiler_start(),
            "stop" => candle_core::cuda_backend::cudarc::driver::profiler_stop(),
            _ => unreachable!("profiler phases are internal"),
        }
        .map_err(Into::into)
    })
}

/// Greedy continuations of the prompt texts of `DSV41_TEST_PROMPTS`: prompt and per-token times and the text, in the report.
fn generate_run(rank: usize, run: &RunConfig, id: Id, prompts: &Path) -> Result<()> {
    let texts: Vec<String> = serde_json::from_str(
        &std::fs::read_to_string(prompts).with_context(|| prompts.display().to_string())?,
    )?;
    let grouped_ab = std::env::var_os(GROUPED_AB_ENV).is_some();
    #[allow(unused_mut)]
    let mut grouped_output =
        matches!(run.attn, AttnBackend::Fast(options) if options.grouped_output);
    ensure!(
        !grouped_ab || grouped_output && texts.len() == GROUPED_AB_VARIANTS.len() && texts.windows(2).all(|pair| pair[0] == pair[1]),
        "grouped AB needs grouped fast attention and nine identical prompts (warmup then two ABBA repetitions)"
    );
    #[cfg(not(feature = "v100"))]
    ensure!(!grouped_ab, "grouped AB needs a v100 build");
    let loaded = load_model(rank, run, id, |config| SegmentSpec {
        layer_start: 0,
        layer_end: run.layers.unwrap_or(config.num_hidden_layers),
        has_embed: true,
        has_head: true,
    })?;
    #[allow(unused_mut)]
    let Loaded {
        device,
        mut model,
        config,
        load_seconds,
        ..
    } = loaded;
    let archive = GgufArchive::open(&run.paths)?;
    let tokenizer = convert_gguf_metadata_to_hf_tokenizer(archive.metadata())?.tokenizer;
    let mut generations = Vec::new();
    let mut produced: Vec<u32> = Vec::new();
    #[cfg(feature = "v100")]
    ensure!(
        !grouped_ab || model.blocks.iter().all(|block| matches!(&block.attn.engine, super::attn::AttnEngine::Fast(attn) if attn.grouped_output_active())),
        "grouped output unavailable in an AB layer"
    );
    #[cfg(feature = "v100")]
    let mut held_grouped: Vec<_> = model.blocks.iter().map(|_| None).collect();
    for (case, text) in texts.iter().enumerate() {
        #[cfg(feature = "v100")]
        if grouped_ab && grouped_output != GROUPED_AB_VARIANTS[case] {
            for (block, held) in model.blocks.iter_mut().zip(&mut held_grouped) {
                let super::attn::AttnEngine::Fast(attn) = &mut block.attn.engine else {
                    unreachable!("grouped AB requires fast attention");
                };
                attn.swap_grouped_output(held);
                ensure!(
                    attn.grouped_output_active() == GROUPED_AB_VARIANTS[case],
                    "grouped output unavailable"
                );
            }
            grouped_output = GROUPED_AB_VARIANTS[case];
        }
        let ids = tokenizer
            .encode_fast(text.as_str(), false)
            .map_err(anyhow::Error::msg)?
            .get_ids()
            .to_vec();
        let prompt = generation_ids(ids, config.bos_token_id, run.add_bos);
        ensure!(!prompt.is_empty(), "empty prompt {text:?}");
        let audit_dir = std::env::var_os(GENERATION_AUDIT_ENV).map(|_| {
            run.output
                .join(format!("rank{rank}/generation-audit/case{case}"))
        });
        if let Some(dir) = &audit_dir {
            std::fs::create_dir_all(dir)?;
        }
        let mut state = model.new_state(prompt.len() + run.generate + CACHE_HEADROOM)?;
        device.synchronize()?;
        let clock = Instant::now();
        let out = model.forward(
            SegmentInput {
                start: 0,
                tokens: Some(&prompt),
                stream: None,
            },
            LogitRows::Last,
            &mut state,
        )?;
        let mut next = generation_prediction(
            &flat(&out.logits.context("no logits")?)?,
            audit_dir.as_deref(),
            0,
        )?;
        device.synchronize()?;
        let prefill_ms = clock.elapsed().as_secs_f64() * 1000.0;
        let prefill_expert_cache = expert_cache_stats(&model)?;
        let mut generated = Vec::new();
        let mut step_ms = Vec::new();
        let mut step_paths = Vec::new();
        let mut stopped_at_eos = false;
        #[cfg(feature = "v100")]
        let profiled = std::env::var_os(GENERATION_PROFILE_ENV).is_some();
        #[cfg(feature = "v100")]
        if profiled {
            generation_profiler(run, rank, case, "start", &device)?;
        }
        for step in 0..run.generate {
            generated.push(next);
            if run.stop_eos && config.eos_token_id == Some(next) {
                stopped_at_eos = true;
                break;
            }
            if step + 1 == run.generate {
                break;
            }
            #[cfg(feature = "v100")]
            let had_graph = state.decode.has_graph();
            let clock = Instant::now();
            let out = model.forward(
                SegmentInput {
                    start: prompt.len() + step,
                    tokens: Some(&[next]),
                    stream: None,
                },
                LogitRows::Last,
                &mut state,
            )?;
            let row = flat(&out.logits.context("no logits")?)?;
            ensure!(row.iter().all(|v| v.is_finite()), "non-finite logits");
            next = generation_prediction(&row, audit_dir.as_deref(), step + 1)?;
            step_ms.push(clock.elapsed().as_secs_f64() * 1000.0);
            #[cfg(feature = "v100")]
            let path = if state.decode.executed_graph() {
                if had_graph {
                    "replay"
                } else {
                    "capture"
                }
            } else {
                "eager"
            };
            #[cfg(not(feature = "v100"))]
            let path = "eager";
            step_paths.push(path);
        }
        #[cfg(feature = "v100")]
        if profiled {
            generation_profiler(run, rank, case, "stop", &device)?;
        }
        let continuation = tokenizer
            .decode(&generated, true)
            .map_err(anyhow::Error::msg)?;
        eprintln!(
            "DSV41 rank {rank} prompt {text:?}: prefill {} tokens {prefill_ms:.0} ms, {} steps, mean {:.0} ms",
            prompt.len(),
            step_ms.len(),
            step_ms.iter().sum::<f64>() / step_ms.len().max(1) as f64
        );
        eprintln!("DSV41 rank {rank} continuation {continuation:?}");
        produced.extend(&generated);
        generations.push(serde_json::json!({
            "prompt": text,
            "prompt_ids": prompt,
            "attention_grouped_output": grouped_output,
            "grouped_ab_phase": if grouped_ab { Some(if case == 0 { "warmup" } else { "measured" }) } else { None },
            "prefill_ms": prefill_ms,
            "generated_ids": generated,
            "decode_ms": step_ms,
            "decode_paths": step_paths,
            "continuation": continuation,
            "expert_cache_after_prefill": prefill_expert_cache,
            "expert_cache": expert_cache_stats(&model)?,
            "quant_memory": quant_memory(&model),
            "finish_reason": if stopped_at_eos { "eos" } else { "length" },
        }));
    }
    let dir = run.output.join(format!("rank{rank}"));
    std::fs::create_dir_all(&dir)?;
    serde_json::to_writer_pretty(
        File::create(dir.join("report.json"))?,
        &serde_json::json!({
            "rank": rank,
            "world": run.world,
            "layers": model.spec.layer_end,
            "load_seconds": load_seconds,
            "add_bos": run.add_bos,
            "stop_eos": run.stop_eos,
            "decode_mode": run.decode_mode.to_string(),
            "attention_observation": matches!(run.attn, AttnBackend::Fast(options) if options.observe_selection),
            "ffn_observation": format!("{:?}", run.observe),
            "attention_backend": if matches!(run.attn, AttnBackend::Fast(_)) { "fast" } else { "reference" },
            "ffn_backend": if run.ffn == FfnBackend::Fast { "fast" } else { "reference" },
            "host_cache": run.host_cache_backend.to_string(),
            "host_cache_slots": run.host_cache_slots.map(std::num::NonZeroUsize::get),
            "expert_tp_policy": format!("{:?}", run.expert_tp),
            "host_experts_from": match run.host_experts { HostExperts::None => None, HostExperts::FromLayer(layer) => Some(layer) },
            "memory_mode": run.memory.to_string(),
            "generation_logit_audit": std::env::var_os(GENERATION_AUDIT_ENV).is_some(),
            "decode_timing_scope": if std::env::var_os(GENERATION_AUDIT_ENV).is_some() { "diagnostic only: includes logit audit file writes" } else { "forwards after the first generated token, excluding any unused post-EOS forward" },
            "generations": generations,
            "hashes": [sha(&produced.iter().flat_map(|id| id.to_le_bytes()).collect::<Vec<u8>>())],
            "checks": [],
            "hidden": [],
        }),
    )?;
    Ok(())
}

fn rank_run(rank: usize, run: &RunConfig, id: Id) -> Result<()> {
    let loaded = load_model(rank, run, id, |config| SegmentSpec {
        layer_start: 0,
        layer_end: run.layers.unwrap_or(config.num_hidden_layers),
        has_embed: true,
        has_head: true,
    })?;
    let Loaded {
        device,
        config,
        model,
        load_seconds,
    } = loaded;
    let layers = model.spec.layer_end;

    let golden = run.golden.as_deref().map(Golden::open).transpose()?;
    let prompt = match &golden {
        Some(golden) => golden.prompt.clone(),
        None => run.prompt(config.vocab_size)?,
    };
    ensure!(!prompt.is_empty(), "empty prompt");
    let decode_steps = golden
        .as_ref()
        .map_or(run.decode_steps, |g| run.decode_steps.min(g.forced.len()));
    // the host run only needs the last row; the full-row consistency checks are for the GPUs
    let all_rows = run.device == TestDevice::Cuda;
    let rows = if all_rows {
        LogitRows::All
    } else {
        LogitRows::Last
    };
    let (one_shot, _) = prefill(&model, &prompt, &[], true, rows, &device)?;
    eprintln!(
        "DSV41 rank {rank} prefill {} tokens in {:.0} ms",
        prompt.len(),
        one_shot.elapsed_ms
    );
    // The first call pays one-off setup (kernel module loads, cuBLAS handles); this one is the steady state.
    let (warm, _) = prefill(&model, &prompt, &[], false, rows, &device)?;
    eprintln!(
        "DSV41 rank {rank} warm prefill in {:.0} ms",
        warm.elapsed_ms
    );
    let dir = run.output.join(format!("rank{rank}"));
    std::fs::create_dir_all(dir.join(HIDDEN_DIR))?;
    let logits_bytes = f32_bytes(&one_shot.logits);
    std::fs::write(dir.join(LOGITS_FILE), &logits_bytes)?;
    let mut hashes = vec![sha(&logits_bytes)];
    for (layer, bytes) in one_shot.hidden.iter().enumerate() {
        if rank == 0 {
            std::fs::write(
                dir.join(HIDDEN_DIR).join(format!("layer{layer:02}.f32")),
                bytes,
            )?;
        }
        hashes.push(sha(bytes));
    }

    let mut checks = Vec::new();
    let mut chunked_hidden = Vec::new();
    let vocab = config.vocab_size;
    if !run.chunks.is_empty() && all_rows {
        let (chunked, _) = prefill(&model, &prompt, &run.chunks, true, rows, &device)?;
        checks.push(log_metrics(
            &format!("chunked prefill {:?} vs one-shot", run.chunks),
            &logit_metrics(&chunked.logits, &one_shot.logits, vocab),
        ));
        let row_values = config.hc_mult * config.hidden_size;
        for (layer, (ours, reference)) in chunked.hidden.iter().zip(&one_shot.hidden).enumerate() {
            let (ours, reference) = (f32s(ours), f32s(reference));
            let (worst, worst_rel) = worst_row(&ours, &reference, row_values);
            let mut json = hidden_json(layer, &vector_metrics(&ours, &reference));
            json["worst_row"] = worst.into();
            json["worst_row_rel_l2"] = worst_rel.into();
            chunked_hidden.push(json);
        }
    }

    let mut generated = Vec::new();
    let mut decode_logits = Vec::new();
    let mut state = model.new_state(prompt.len() + decode_steps + CACHE_HEADROOM)?;
    let mut next = if decode_steps > 0 {
        let pieces = if run.chunks.is_empty() {
            vec![prompt.len()]
        } else {
            run.chunks.clone()
        };
        ensure!(
            pieces.iter().sum::<usize>() == prompt.len(),
            "chunks {pieces:?} do not cover {} tokens",
            prompt.len()
        );
        let (mut at, mut last) = (0, None);
        for (index, &len) in pieces.iter().enumerate() {
            let wanted = if index + 1 == pieces.len() {
                LogitRows::Last
            } else {
                LogitRows::None
            };
            last = model
                .forward_prefill_probed(
                    SegmentInput {
                        start: at,
                        tokens: Some(&prompt[at..at + len]),
                        stream: None,
                    },
                    wanted,
                    &mut state,
                    &mut |_, _| Ok(()),
                    &mut |_, _, _| Ok(()),
                )?
                .logits;
            at += len;
        }
        let row = flat(&last.context("no logits")?)?;
        std::fs::write(dir.join(LAST_LOGITS_FILE), f32_bytes(&row))?;
        argmax(&row)
    } else {
        0
    };
    let mut decode_ms = Vec::new();
    let mut decode_hidden: Vec<Vec<Vec<f32>>> = Vec::new();
    let mut decode_routes: Vec<Vec<Vec<f32>>> = Vec::new();
    let mut decode_topks: Vec<LayerTopks> = Vec::new();
    for step in 0..decode_steps {
        if let Some(golden) = &golden {
            next = golden.forced[step];
        }
        generated.push(next);
        let at = prompt.len() + step;
        device.synchronize()?;
        let clock = Instant::now();
        let mut step_hidden = vec![Vec::new(); layers];
        let mut step_routes = vec![Vec::new(); layers];
        let mut step_topks: LayerTopks = vec![None; layers];
        let out = model.forward_probed(
            SegmentInput {
                start: at,
                tokens: Some(&[next]),
                stream: None,
            },
            LogitRows::Last,
            &mut state,
            &mut |layer, stream| {
                step_hidden[layer] = flat(&stream.h)?;
                Ok(())
            },
            &mut |layer, name, tensor| {
                audit_route_probe(&model, layer, name, tensor, &format!("decode-{step}"))?;
                if name == ROUTE_INDICES {
                    step_routes[layer] = tensor
                        .to_dtype(DType::F32)?
                        .flatten_all()?
                        .to_vec1::<f32>()?;
                }
                if name == TOPK {
                    step_topks[layer] =
                        Some((tensor.dim(1)?, tensor.flatten_all()?.to_vec1::<f32>()?));
                }
                Ok(())
            },
        )?;
        decode_hidden.push(step_hidden);
        decode_routes.push(step_routes);
        decode_topks.push(step_topks);
        let row = flat(&out.logits.context("no logits")?)?;
        decode_ms.push(clock.elapsed().as_secs_f64() * 1000.0);
        ensure!(
            row.iter().all(|v| v.is_finite()),
            "non-finite decode logits"
        );
        next = argmax(&row);
        decode_logits.extend(row);
    }
    std::fs::write(dir.join("decode-logits.f32"), f32_bytes(&decode_logits))?;
    hashes.push(sha(&f32_bytes(&decode_logits)));
    let mut decode_hidden_report = Vec::new();
    let mut decode_route_flips = Vec::new();
    if decode_steps > 0 {
        let mut full = prompt.clone();
        full.extend(&generated);
        let (teacher, _) = prefill(&model, &full, &[], true, rows, &device)?;
        let compared = (teacher.logits.len() / vocab).min(decode_steps);
        checks.push(log_metrics(
            "decode vs one-shot prefill of prompt and generated tokens",
            &logit_metrics(
                last_rows(&decode_logits, compared, vocab),
                last_rows(&teacher.logits, compared, vocab),
                vocab,
            ),
        ));
        let experts = config.n_activated_experts;
        // A fast run with observation off reports no routes or hidden states to compare.
        let observed = run.ffn == FfnBackend::Reference || run.observe != Observe::Off;
        for (step, step_routes) in decode_routes.iter().enumerate().filter(|_| observed) {
            let position = prompt.len() + step;
            for (layer, ours) in step_routes.iter().enumerate() {
                let theirs: Vec<i64> = teacher.routes[layer]
                    [position * experts..(position + 1) * experts]
                    .iter()
                    .map(|&v| v as i64)
                    .collect();
                if route_mismatches(ours, &theirs, experts) > 0 {
                    decode_route_flips.push(serde_json::json!({"step": step, "layer": layer}));
                }
            }
        }
        let row_values = config.hc_mult * config.hidden_size;
        for (step, step_hidden) in decode_hidden.iter().enumerate().filter(|_| observed) {
            let position = prompt.len() + step;
            for (layer, ours) in step_hidden.iter().enumerate() {
                let all: Vec<f32> = teacher.hidden[layer]
                    [position * row_values * 4..(position + 1) * row_values * 4]
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect();
                decode_hidden_report.push(decode_hidden_json(
                    "prefill",
                    step,
                    layer,
                    &vector_metrics(ours, &all),
                ));
            }
        }
    }
    let mut route_log = Vec::new();
    let mut topk_log = Vec::new();
    if let Some(golden) = &golden {
        route_log.extend(route_report(
            golden,
            "prefill",
            0,
            &one_shot.routes,
            config.n_activated_experts,
        )?);
        topk_log.extend(topk_report(
            golden,
            "prefill",
            0,
            &one_shot.topks,
            prompt.len(),
        )?);
        for (step, topks) in decode_topks.iter().enumerate() {
            topk_log.extend(topk_report(
                golden,
                &format!("decode{}", step + 1),
                0,
                topks,
                config.window_size,
            )?);
        }
        for (step, routes) in decode_routes.iter().enumerate() {
            route_log.extend(route_report(
                golden,
                &format!("decode{}", step + 1),
                0,
                routes,
                config.n_activated_experts,
            )?);
        }
        for (step, step_hidden) in decode_hidden.iter().enumerate() {
            for (layer, ours) in step_hidden.iter().enumerate() {
                let key = format!("decode{}_h_{layer}", step + 1);
                if golden.npz.contains(&key) {
                    decode_hidden_report.push(decode_hidden_json(
                        "golden",
                        step,
                        layer,
                        &vector_metrics(ours, golden.npz.get(&key)?.f32()?),
                    ));
                }
            }
        }
    }

    let mut hidden_report = Vec::new();
    if let Some(baseline) = &run.baseline {
        let reference = read_f32(&baseline.join("rank0").join(LOGITS_FILE))?;
        checks.push(log_metrics(
            "logits vs baseline run",
            &logit_metrics(&one_shot.logits, &reference, vocab),
        ));
        hidden_report = compare_hidden(0, &one_shot.hidden, |layer| {
            read_f32(
                &baseline
                    .join("rank0")
                    .join(HIDDEN_DIR)
                    .join(format!("layer{layer:02}.f32")),
            )
            .map(Some)
        })?;
    }
    if let Some(golden) = &golden {
        if let Some(reference) = golden.logits("prefill", layers, config.num_hidden_layers)? {
            let rows = reference.len() / vocab;
            checks.push(log_metrics(
                "prefill logits vs golden",
                &logit_metrics(last_rows(&one_shot.logits, rows, vocab), &reference, vocab),
            ));
        }
        for step in 0..decode_steps {
            if let Some(reference) = golden.logits(
                &format!("decode{}", step + 1),
                layers,
                config.num_hidden_layers,
            )? {
                checks.push(log_metrics(
                    &format!("decode step {} logits vs golden", step + 1),
                    &logit_metrics(
                        &decode_logits[step * vocab..(step + 1) * vocab],
                        last_rows(&reference, 1, vocab),
                        vocab,
                    ),
                ));
            }
        }
        hidden_report = compare_hidden(0, &one_shot.hidden, |layer| golden.prefill_hidden(layer))?;
    }
    let fast_timing = if run.timing.is_empty() {
        serde_json::Value::Null
    } else {
        fast_bench::time_layers(&model, &run.timing, &device)?
    };
    serde_json::to_writer_pretty(
        File::create(dir.join("report.json"))?,
        &serde_json::json!({
            "rank": rank,
            "world": run.world,
            "layers": layers,
            "fast_timing": fast_timing,
            "memory_mode": run.memory.to_string(),
            "expert_cache": expert_cache_stats(&model)?,
            "quant_memory": quant_memory(&model),
            "routing": if run.routing == RoutingMode::Golden { "golden" } else { "natural" },
            "prompt_tokens": prompt.len(),
            "generated": generated,
            "prompt": prompt,
            "load_seconds": load_seconds,
            "prefill_ms": one_shot.elapsed_ms,
            "prefill_warm_ms": warm.elapsed_ms,
            "decode_ms": decode_ms,
            "hashes": hashes,
            "probe_hashes": one_shot.probe_hashes,
            "checks": checks,
            "hidden": hidden_report,
            "decode_hidden": decode_hidden_report,
            "routes": route_log,
            "topk": topk_log,
            "chunked_hidden": chunked_hidden,
            "decode_route_flips_vs_prefill": decode_route_flips,
        }),
    )?;
    Ok(())
}

/// One segment of the model, prefill only: the first segment hands its streams over in files, a later one reads
/// them. With a head the last segment's logits are compared as in a whole run.
fn segment_run(rank: usize, run: &RunConfig, range: std::ops::Range<usize>, id: Id) -> Result<()> {
    let loaded = load_model(rank, run, id, |config| SegmentSpec {
        layer_start: range.start,
        layer_end: range.end,
        has_embed: range.start == 0,
        has_head: range.end == config.num_hidden_layers,
    })?;
    let Loaded {
        device,
        config,
        model,
        load_seconds,
    } = loaded;
    let handover = run
        .handover
        .as_deref()
        .with_context(|| HANDOVER_ENV.to_string())?;
    let golden = run.golden.as_deref().map(Golden::open).transpose()?;
    let layers = range.len();
    let mut hidden: Vec<Vec<u8>> = vec![Vec::new(); layers];
    let mut observe = |layer: usize, stream: &super::layer::Stream| -> Result<()> {
        let rows = stream
            .h
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        hidden[layer - range.start] = f32_bytes(&rows);
        Ok(())
    };
    let rows = if model.head.is_some() {
        LogitRows::All
    } else {
        LogitRows::None
    };
    let mut state;
    device.synchronize()?;
    let clock = Instant::now();
    let out = if range.start == 0 {
        let prompt = match &golden {
            Some(golden) => golden.prompt.clone(),
            None => run.prompt(config.vocab_size)?,
        };
        state = model.new_state(prompt.len() + CACHE_HEADROOM)?;
        model.forward_observed(
            SegmentInput {
                start: 0,
                tokens: Some(&prompt),
                stream: None,
            },
            rows,
            &mut state,
            &mut observe,
        )?
    } else {
        let (start, stream) = super::hidden_io::read_stream(&handover.join(STREAM_FILE), &device)?;
        state = model.new_state(start + stream.h.dim(0)? + CACHE_HEADROOM)?;
        state.skip_to(start);
        model.forward_observed(
            SegmentInput {
                start,
                tokens: None,
                stream: Some(stream),
            },
            rows,
            &mut state,
            &mut observe,
        )?
    };
    device.synchronize()?;
    let elapsed_ms = clock.elapsed().as_secs_f64() * 1000.0;
    eprintln!("DSV41 rank {rank} segment {range:?} ran in {elapsed_ms:.0} ms");
    let dir = run.output.join(format!("rank{rank}"));
    std::fs::create_dir_all(dir.join(HIDDEN_DIR))?;
    let mut hashes = Vec::new();
    for (index, bytes) in hidden.iter().enumerate() {
        if rank == 0 {
            std::fs::write(
                dir.join(HIDDEN_DIR)
                    .join(format!("layer{:02}.f32", range.start + index)),
                bytes,
            )?;
        }
        hashes.push(sha(bytes));
    }
    if rank == 0 && model.head.is_none() {
        std::fs::create_dir_all(handover)?;
        super::hidden_io::write_stream(&handover.join(STREAM_FILE), 0, &out.stream)?;
        if let Some(next) = &out.next_input {
            super::hidden_io::write_matrix(&handover.join(NEXT_INPUT_FILE), 0, next)?;
        }
    }
    let vocab = config.vocab_size;
    let mut checks = Vec::new();
    let mut hidden_report = Vec::new();
    if let Some(logits) = &out.logits {
        let values = flat(logits)?;
        ensure!(values.iter().all(|v| v.is_finite()), "non-finite logits");
        std::fs::write(dir.join(LOGITS_FILE), f32_bytes(&values))?;
        hashes.push(sha(&f32_bytes(&values)));
        if let Some(golden) = &golden {
            if let Some(reference) = golden.logits(
                "prefill",
                config.num_hidden_layers,
                config.num_hidden_layers,
            )? {
                let count = reference.len() / vocab;
                checks.push(log_metrics(
                    "prefill logits vs golden",
                    &logit_metrics(last_rows(&values, count, vocab), &reference, vocab),
                ));
            }
        }
    }
    if let Some(golden) = &golden {
        hidden_report = compare_hidden(range.start, &hidden, |layer| golden.prefill_hidden(layer))?;
    }
    serde_json::to_writer_pretty(
        File::create(dir.join("report.json"))?,
        &serde_json::json!({
            "rank": rank,
            "world": run.world,
            "segment": [range.start, range.end],
            "load_seconds": load_seconds,
            "segment_ms": elapsed_ms,
            "hashes": hashes,
            "checks": checks,
            "hidden": hidden_report,
        }),
    )?;
    Ok(())
}

/// The `count` most likely tokens of a logits row with their log-probabilities.
fn top_logprobs(logits: &[f32], count: usize) -> Vec<(u32, f64)> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = logits.iter().map(|&v| f64::from(v - max).exp()).sum();
    let log_sum = f64::from(max) + sum.ln();
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    order
        .into_iter()
        .take(count)
        .map(|index| (index as u32, f64::from(logits[index]) - log_sum))
        .collect()
}

/// The prefill and decode of `rank_run` through the serving pipeline's model and runner: logits must equal those of the
/// plain run bit for bit when the baseline is given.
fn pipeline_run(
    rank: usize,
    run: &RunConfig,
    id: Id,
    active_ram_draft: Option<&Path>,
) -> Result<()> {
    use crate::{
        gguf::convert_gguf_metadata_to_hf_tokenizer,
        pipeline::{
            chat_template::ChatTemplate,
            deepseek41::{assemble, LoadArgs, StepInputs, StepRow},
            ForwardInputsResult, ModelKind, Pipeline, QuantizationKind,
        },
    };

    let device = run.device.open(rank)?;
    let comm = Arc::new(Comm::from_device(id, &device, rank, run.world)?);
    let archive = Arc::new(GgufArchive::open(&run.paths)?);
    let bindings = build_deepseek41_bindings(&archive)?;
    let config = Deepseek41Config::from_json(&prepare_deepseek41_config(None, &archive)?)?;
    let golden = run.golden.as_deref().map(Golden::open).transpose()?;
    let tokenizer = convert_gguf_metadata_to_hf_tokenizer(archive.metadata())?.tokenizer;
    let active_ram = active_ram_draft.is_some();
    let prompt = if active_ram {
        (0..ACTIVE_RAM_PROMPT_LEN)
            .map(|i| ((TOKEN_FIRST + i * TOKEN_STRIDE) % config.vocab_size) as u32)
            .collect()
    } else {
        match (&golden, std::env::var(TEXT_ENV)) {
            (Some(golden), _) => golden.prompt.clone(),
            (None, Ok(text)) => tokenizer
                .encode_fast(text, true)
                .map_err(anyhow::Error::msg)?
                .get_ids()
                .to_vec(),
            (None, Err(_)) => run.prompt(config.vocab_size)?,
        }
    };
    ensure!(!prompt.is_empty(), "empty prompt");
    let decode_steps = if active_ram {
        ACTIVE_RAM_OUTPUTS
    } else {
        run.decode_steps
    };
    let capacity = prompt.len() + decode_steps + CACHE_HEADROOM;
    let mut options = crate::Deepseek41Options {
        decode: run.decode_mode,
        memory: run.memory,
        host_cache_slots: run.host_cache_slots,
        host_cache_backend: run.host_cache_backend,
        host_experts_from: match run.host_experts {
            HostExperts::None => None,
            HostExperts::FromLayer(first) => Some(first),
        },
        attention: match run.attn {
            AttnBackend::Reference => crate::Deepseek41Backend::Reference,
            AttnBackend::Fast(_) => crate::Deepseek41Backend::Fast,
        },
        ffn: match run.ffn {
            FfnBackend::Reference => crate::Deepseek41Backend::Reference,
            FfnBackend::Fast => crate::Deepseek41Backend::Fast,
        },
        layers: run.layers.and_then(std::num::NonZeroUsize::new),
        prefill_chunk: std::num::NonZeroUsize::new(
            run.chunks.first().copied().unwrap_or(prompt.len()),
        )
        .context("a zero chunk")?,
        ..Default::default()
    };
    if let Some(draft) = active_ram_draft {
        options.attention = crate::Deepseek41Backend::Fast;
        options.ffn = crate::Deepseek41Backend::Fast;
        options.decode = crate::Deepseek41Decode::Eager;
        options.dspark = Some(draft.to_path_buf());
        options.dspark_tokens = ACTIVE_RAM_DRAFT_PREFIX;
    }
    let start = Instant::now();
    let mut pipeline = assemble(
        LoadArgs {
            archive: archive.clone(),
            model_files: &run.paths,
            mmproj_files: &[],
            config: config.clone(),
            bindings,
            tokenizer: tokenizer.clone(),
            chat_template: ChatTemplate::default(),
            generation_config: None,
            model_id: "dsv41-pipeline-run".to_string(),
            kind: ModelKind::GgufQuantized {
                quant: QuantizationKind::Gguf,
            },
            max_model_len: active_ram.then_some(capacity),
            options,
        },
        device.clone(),
        comm.clone(),
    )?;
    device.synchronize()?;
    let load_seconds = start.elapsed().as_secs_f64();
    eprintln!("DSV41 rank {rank} pipeline loaded in {load_seconds:.1}s");

    #[cfg(all(feature = "v100", feature = "nccl"))]
    if active_ram {
        let mut result = crate::pipeline::deepseek41::run_active_ram_diagnostic(
            &mut pipeline,
            comm,
            &prompt,
            capacity,
            decode_steps,
            ACTIVE_RAM_DRAFT_PREFIX,
        )?;
        result["load_seconds"] = load_seconds.into();
        let dir = run.output.join(format!("rank{rank}"));
        std::fs::create_dir_all(&dir)?;
        serde_json::to_writer_pretty(File::create(dir.join("report.json"))?, &result)?;
        return Ok(());
    }
    let mut step = |row: StepRow| -> Result<Vec<f32>> {
        let result = pipeline.forward_inputs(
            Box::new(StepInputs {
                rows: vec![row],
                speculative_prefixes: vec![0],
            }),
            false,
        )?;
        let ForwardInputsResult::CausalGeneration { logits } = result else {
            bail!("the pipeline did not return logits");
        };
        flat(&logits)
    };
    device.synchronize()?;
    let clock = Instant::now();
    let first = step(StepRow {
        seq_id: 1,
        prompt: true,
        start: 0,
        tokens: prompt.clone(),
        capacity,
        images: None,
    })?;
    device.synchronize()?;
    let prefill_ms = clock.elapsed().as_secs_f64() * 1000.0;
    ensure!(first.iter().all(|v| v.is_finite()), "non-finite logits");
    let mut generated = Vec::new();
    let mut decode_logits = Vec::new();
    let mut next = argmax(&first);
    let mut decode_ms = Vec::new();
    for index in 0..decode_steps {
        generated.push(next);
        let clock = Instant::now();
        let row = step(StepRow {
            seq_id: 1,
            prompt: false,
            start: prompt.len() + index,
            tokens: vec![next],
            capacity: 0,
            images: None,
        })?;
        decode_ms.push(clock.elapsed().as_secs_f64() * 1000.0);
        ensure!(
            row.iter().all(|v| v.is_finite()),
            "non-finite decode logits"
        );
        next = argmax(&row);
        decode_logits.extend(row);
    }
    let dir = run.output.join(format!("rank{rank}"));
    std::fs::create_dir_all(&dir)?;
    let first_bytes = f32_bytes(&first);
    let decode_bytes = f32_bytes(&decode_logits);
    std::fs::write(dir.join(LAST_LOGITS_FILE), &first_bytes)?;
    std::fs::write(dir.join("decode-logits.f32"), &decode_bytes)?;
    let mut checks = Vec::new();
    if let Some(baseline) = &run.baseline {
        for (label, ours, file) in [
            ("prefill last row", &first, LAST_LOGITS_FILE),
            ("decode rows", &decode_logits, "decode-logits.f32"),
        ] {
            let reference = read_f32(&baseline.join(format!("rank{rank}")).join(file))?;
            ensure!(
                reference.len() == ours.len(),
                "{label}: {} values against the baseline's {}",
                ours.len(),
                reference.len()
            );
            let differing = ours
                .iter()
                .zip(&reference)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            checks.push(serde_json::json!({
                "label": format!("{label} against the plain run"),
                "values": ours.len(),
                "differing_values": differing,
            }));
        }
    }
    serde_json::to_writer_pretty(
        File::create(dir.join("report.json"))?,
        &serde_json::json!({
            "rank": rank,
            "world": run.world,
            "layers": run.layers,
            "prompt_tokens": prompt.len(),
            "generated": generated,
            "prompt_ids": prompt,
            "first_top": top_logprobs(&first, TOP_LOGPROBS),
            "load_seconds": load_seconds,
            "prefill_ms": prefill_ms,
            "decode_ms": decode_ms,
            "hashes": [sha(&first_bytes), sha(&decode_bytes)],
            "checks": checks,
        }),
    )?;
    for check in &checks {
        ensure!(
            check["differing_values"] == 0,
            "pipeline logits differ from the plain run: {check}"
        );
    }
    Ok(())
}

struct RankProcesses(Vec<Child>);

impl Drop for RankProcesses {
    fn drop(&mut self) {
        for child in &mut self.0 {
            if !matches!(child.try_wait(), Ok(Some(_))) {
                let _ = child.kill();
            }
        }
        for child in &mut self.0 {
            let _ = child.wait();
        }
    }
}

fn report(dir: &Path, rank: usize) -> Result<serde_json::Value> {
    Ok(serde_json::from_reader(File::open(
        dir.join(format!("rank{rank}")).join("report.json"),
    )?)?)
}

#[test]
#[ignore = "requires the DeepSeek-V4.1 GGUF shards and reserved SM70 devices"]
fn deepseek41_tp_run() -> Result<()> {
    run_tp_test(TEST_NAME, None)
}

#[cfg(all(feature = "v100", feature = "nccl"))]
#[test]
#[ignore = "requires target and DSpark GGUFs, RAM-only snapshots and reserved GPUs 4-7"]
fn deepseek41_active_ram_tp4() -> Result<()> {
    ensure!(
        std::env::var("CUDA_VISIBLE_DEVICES").as_deref() == Ok("4,5,6,7")
            && std::env::var("CUDA_DEVICE_ORDER").as_deref() == Ok("PCI_BUS_ID"),
        "active RAM diagnostic requires physical GPUs 4-7 in PCI bus order"
    );
    ensure!(
        std::env::var_os("DSV41_KV_OFFLOAD_DISK_DIR").is_none(),
        "active RAM diagnostic requires SSD snapshots disabled"
    );
    let draft = std::env::var_os(ACTIVE_RAM_DRAFT_ENV)
        .map(PathBuf::from)
        .filter(|path| path.is_file())
        .with_context(|| format!("{ACTIVE_RAM_DRAFT_ENV} must name the DSpark checkpoint"))?;
    run_tp_test(ACTIVE_RAM_TEST_NAME, Some(&draft))
}

fn run_tp_test(test_name: &str, active_ram_draft: Option<&Path>) -> Result<()> {
    let run = RunConfig::from_env()?;
    let active_ram = active_ram_draft.is_some();
    if active_ram {
        ensure!(
            run.world == DEFAULT_WORLD && run.device == TestDevice::Cuda && run.layers.is_none(),
            "active RAM diagnostic requires the full target model on four CUDA ranks"
        );
    }
    if let Ok(rank) = std::env::var(RANK_ENV) {
        let rank = rank.parse::<usize>()?;
        let internal = serde_json::from_str::<Vec<std::ffi::c_char>>(&std::env::var(ID_ENV)?)?;
        let id = Id::uninit(
            internal
                .try_into()
                .map_err(|_| anyhow::anyhow!("invalid NCCL id"))?,
        );
        let result = match (&run.bench, run.segment.clone(), run.prompts.as_deref()) {
            _ if active_ram => pipeline_run(rank, &run, id, active_ram_draft),
            _ if std::env::var_os(dspark_check::ENV).is_some() => dspark_check::run(rank, &run, id),
            #[cfg(feature = "v100")]
            _ if std::env::var_os(ced_check::ENV).is_some() => ced_check::run(rank, &run, id),
            _ if run.chunk_check => chunk_check::run(rank, &run, id),
            (Some(spec), _, _) => attn_bench::run(rank, &run, spec, id),
            _ if std::env::var_os(GRAPH_CHECK_ENV).is_some() => graph_check::run(rank, &run, id),
            _ if run.pipeline => pipeline_run(rank, &run, id, None),
            (None, Some(range), _) => segment_run(rank, &run, range, id),
            (None, None, Some(prompts)) => generate_run(rank, &run, id, prompts),
            (None, None, None) => rank_run(rank, &run, id),
        };
        if let Err(error) = result {
            eprintln!("DSV41 rank {rank} failed: {error:#}");
            std::process::exit(1);
        }
        return Ok(());
    }
    std::fs::create_dir_all(&run.output)?;
    let id = serde_json::to_string(&Id::new().internal().to_vec())?;
    let mut children = RankProcesses(Vec::new());
    for rank in 0..run.world {
        children.0.push(
            Command::new(std::env::current_exe()?)
                .args([
                    test_name,
                    "--ignored",
                    "--exact",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env(RANK_ENV, rank.to_string())
                .env(ID_ENV, &id)
                .spawn()?,
        );
    }
    loop {
        let mut complete = 0;
        for (rank, child) in children.0.iter_mut().enumerate() {
            if let Some(status) = child.try_wait()? {
                ensure!(status.success(), "rank {rank} exited with {status}");
                complete += 1;
            }
        }
        if complete == run.world {
            break;
        }
        std::thread::sleep(CHILD_POLL_INTERVAL);
    }
    #[cfg(feature = "v100")]
    if !active_ram && ced_check::prefix_probe_enabled() && !ced_check::chunk_compare_enabled() {
        return Ok(());
    }
    if !active_ram && std::env::var_os(dspark_check::ENV).is_some() {
        return Ok(());
    }
    if !active_ram && run.chunk_check {
        return chunk_check::finish(&run);
    }
    let first = report(&run.output, 0)?;
    for rank in 1..run.world {
        let other = report(&run.output, rank)?;
        if other["hashes"] != first["hashes"] {
            bail!("rank {rank} disagrees with rank 0 on the logits or the hidden states");
        }
    }
    let summary = serde_json::json!({
        "world": run.world,
        "ranks_identical": true,
        "layers": first["layers"],
        "checks": first["checks"],
        "hidden_layers_compared": first["hidden"].as_array().map_or(0, Vec::len),
    });
    let mut out = File::create(run.output.join("summary.json"))?;
    out.write_all(serde_json::to_string_pretty(&summary)?.as_bytes())?;
    for check in first["checks"].as_array().into_iter().flatten() {
        if check["label"]
            .as_str()
            .is_some_and(|l| l.contains("golden"))
        {
            ensure!(
                check["within_g2"] == true,
                "golden logits outside G2: {check}"
            );
        }
    }
    for layer in first["hidden"].as_array().into_iter().flatten() {
        if run.golden.is_some() {
            ensure!(
                layer["within_g1"] == true,
                "golden hidden state outside G1: {layer}"
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load_release() -> serde_json::Value {
        let pid = u64::from(std::process::id());
        serde_json::json!({
            "world": DEFAULT_WORLD,
            "cpu_limit": LOAD_BARRIER_CPU,
            "ranks": (0..DEFAULT_WORLD).map(|rank| serde_json::json!({"rank":rank,"pid":pid+rank as u64})).collect::<Vec<_>>()
        })
    }

    #[test]
    fn load_barrier_requires_four_ranks_only_when_enabled() {
        assert!(check_load_barrier(1, false).is_ok());
        assert!(check_load_barrier(1, true).is_err());
        assert!(check_load_barrier(DEFAULT_WORLD, true).is_ok());
        assert!(check_load_barrier(DEFAULT_WORLD * 2, true).is_err());
    }

    #[test]
    fn load_barrier_release_binds_cpu_rank_and_live_pid() {
        let release = load_release();
        let pid = std::process::id();
        assert!(load_barrier_release_matches(
            &release,
            0,
            DEFAULT_WORLD,
            pid
        ));
        let mut wrong = release.clone();
        wrong["cpu_limit"] = 2.into();
        assert!(!load_barrier_release_matches(&wrong, 0, DEFAULT_WORLD, pid));
        let mut wrong = release.clone();
        wrong["ranks"][0]["pid"] = u64::from(pid + 1).into();
        assert!(!load_barrier_release_matches(&wrong, 0, DEFAULT_WORLD, pid));
        let mut wrong = release.clone();
        wrong["ranks"][1]["pid"] = u64::from(pid).into();
        assert!(!load_barrier_release_matches(&wrong, 0, DEFAULT_WORLD, pid));
        let mut wrong = release;
        wrong["ranks"][1]["rank"] = 0.into();
        assert!(!load_barrier_release_matches(&wrong, 0, DEFAULT_WORLD, pid));
    }

    #[test]
    fn load_barrier_publishes_ready_and_times_out_without_release() {
        let dir = tempfile::tempdir().unwrap();
        let error = quality_load_barrier(0, DEFAULT_WORLD, dir.path(), Duration::ZERO).unwrap_err();
        assert!(error.to_string().contains("timed out"));
        let root = dir.path().join(LOAD_BARRIER_DIR);
        let ready: serde_json::Value =
            serde_json::from_reader(File::open(root.join("rank0.ready.json")).unwrap()).unwrap();
        assert_eq!(ready["pid"].as_u64(), Some(u64::from(std::process::id())));
        assert!(!root.join("rank0.ready.tmp").exists());
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join(LOAD_BARRIER_DIR);
        std::fs::create_dir(&root).unwrap();
        std::fs::write(
            root.join("release.json"),
            serde_json::to_vec(&load_release()).unwrap(),
        )
        .unwrap();
        quality_load_barrier(0, DEFAULT_WORLD, dir.path(), LOAD_BARRIER_TIMEOUT).unwrap();
    }

    #[test]
    fn generation_bos_is_added_once_and_can_be_disabled() {
        assert_eq!(generation_ids(vec![5, 6], Some(0), true), [0, 5, 6]);
        assert_eq!(generation_ids(vec![0, 5], Some(0), true), [0, 5]);
        assert_eq!(generation_ids(vec![5, 6], Some(0), false), [5, 6]);
        assert_eq!(generation_ids(vec![5, 6], None, true), [5, 6]);
    }

    #[test]
    fn comparison_runs_require_observations_before_loading_the_model() {
        assert!(check_comparison_observation(FfnBackend::Fast, Observe::Off, true).is_err());
        assert!(check_comparison_observation(FfnBackend::Fast, Observe::Layers, true).is_ok());
        assert!(check_comparison_observation(FfnBackend::Fast, Observe::Full, true).is_ok());
        assert!(check_comparison_observation(FfnBackend::Fast, Observe::Off, false).is_ok());
        assert!(check_comparison_observation(FfnBackend::Reference, Observe::Off, true).is_ok());
    }

    #[test]
    fn segment_ranges_and_devices_parse_once_and_reject_nonsense() {
        let range: SegmentRange = "20..40".parse().unwrap();
        assert_eq!(range.0, 20..40);
        assert_eq!(" 0 .. 20".trim().parse::<SegmentRange>().unwrap().0, 0..20);
        for bad in ["20", "a..b", "..", "20-40"] {
            assert!(bad.parse::<SegmentRange>().is_err(), "{bad}");
        }
        assert_eq!("cpu".parse::<TestDevice>().unwrap(), TestDevice::Cpu);
        assert_eq!("cuda".parse::<TestDevice>().unwrap(), TestDevice::Cuda);
        assert!("gpu".parse::<TestDevice>().is_err());
        assert_eq!(TestDevice::default(), TestDevice::Cuda);
    }

    #[test]
    fn top_logprobs_rank_tokens_and_normalize() {
        let top = top_logprobs(&[0.0, 2.0, 1.0, 2.5], 2);
        assert_eq!(top.iter().map(|t| t.0).collect::<Vec<_>>(), [3, 1]);
        let sum: f64 = top_logprobs(&[0.0, 2.0, 1.0, 2.5], 4)
            .iter()
            .map(|t| t.1.exp())
            .sum();
        assert!((sum - 1.0).abs() < 1e-9);
    }

    #[test]
    fn the_last_rows_of_a_flat_logit_array_are_sliced_by_vocabulary() {
        let values: Vec<f32> = (0..12).map(|v| v as f32).collect();
        assert_eq!(last_rows(&values, 1, 4), [8.0, 9.0, 10.0, 11.0]);
        assert_eq!(last_rows(&values, 3, 4), &values[..]);
    }

    #[test]
    fn selections_compare_entries_after_the_offset() {
        // golden rows: two window columns, then entries at offset 10
        let golden = [0i64, 1, 10, 12, 0, 1, 11, 12];
        let ours = [0.0f32, 2.0, -1.0, 0.0, 2.0, -1.0];
        let diff = topk_diff(&ours, 3, &golden, 4, 10);
        assert_eq!(
            diff,
            TopkDiff {
                rows: 2,
                differing_rows: 1,
                missing: 1
            }
        );
    }

    #[test]
    fn the_worst_row_is_the_one_with_the_largest_relative_error() {
        let reference = [1.0f32, 0.0, 2.0, 0.0, 3.0, 0.0];
        let ours = [1.0f32, 0.0, 2.0, 0.1, 3.0, 0.0];
        assert_eq!(worst_row(&ours, &reference, 2).0, 1);
        assert_eq!(worst_row(&reference, &reference, 2), (0, 0.0));
    }

    #[test]
    fn routes_match_as_sets_per_row() {
        let ours = [3.0f32, 1.0, 2.0, 7.0, 8.0, 9.0];
        assert_eq!(route_mismatches(&ours, &[1, 2, 3, 7, 8, 9], 3), 0);
        assert_eq!(route_mismatches(&ours, &[1, 2, 3, 7, 8, 10], 3), 1);
        assert_eq!(route_mismatches(&ours, &[4, 5, 6, 0, 1, 2], 3), 2);
    }

    #[test]
    fn f32_files_round_trip_through_bytes() {
        let values = [1.5f32, -2.0, 0.0];
        let path = std::env::temp_dir().join(format!("dsv41-rank-run-{}", std::process::id()));
        std::fs::write(&path, f32_bytes(&values)).unwrap();
        assert_eq!(read_f32(&path).unwrap(), values);
        std::fs::write(&path, [0u8; 5]).unwrap();
        assert!(read_f32(&path).is_err());
        std::fs::remove_file(&path).unwrap();
    }
}

#[test]
fn generation_rejects_observation_before_loading() {
    let fast = AttnBackend::Fast(FastOptions {
        observe_selection: false,
        ..FastOptions::default()
    });
    let observed = AttnBackend::Fast(FastOptions {
        observe_selection: true,
        ..FastOptions::default()
    });
    assert!(check_generation_observation(fast, FfnBackend::Fast, Observe::Off, true).is_ok());
    assert!(check_generation_observation(observed, FfnBackend::Fast, Observe::Off, true).is_err());
    assert!(check_generation_observation(fast, FfnBackend::Fast, Observe::Full, true).is_err());
    assert!(check_generation_observation(
        AttnBackend::Reference,
        FfnBackend::Reference,
        Observe::Full,
        true
    )
    .is_ok());
    assert!(check_generation_observation(observed, FfnBackend::Fast, Observe::Full, false).is_ok());
}

#[test]
fn profiler_rendezvous_waits_for_all_ranks_and_releases_them() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    const RANKS: usize = 3;
    let root = tempfile::tempdir().unwrap();
    let arrivals = AtomicUsize::new(0);
    let signals = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for rank in 0..RANKS {
            let (arrivals, signals, root) = (&arrivals, &signals, root.path());
            scope.spawn(move || {
                arrivals.fetch_add(1, Ordering::SeqCst);
                profiler_rendezvous(root, rank, RANKS, || {
                    assert_eq!(arrivals.load(Ordering::SeqCst), RANKS);
                    signals.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                })
                .unwrap();
            });
        }
    });
    assert_eq!(signals.load(Ordering::SeqCst), 1);
}
