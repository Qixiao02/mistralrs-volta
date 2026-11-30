// KL(f16 || run) over the answer steps (up to the first EOS) and the steps after it, for the int8 cache and for f16 caches
// whose decode-time latents are rewritten as int8 or with relative noise (none at all must leave the run bit-identical).
// It separates what the format costs from the noise floor of the model.//! Real-weight TP8 tests of the HF NVFP4 checkpoint on GPUs 0-7: greedy smoke, benchmark matrix, quality and decode profile.

use std::{
    path::Path,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Barrier,
    },
    time::{Duration, Instant},
};

use candle_core::{DType, Device, Tensor, D};
use mistralrs_quant::{Comm, Id};
use tokenizers::Tokenizer;

use crate::models::glm5_next::{
    config::Glm5NextHfConfig,
    hf_weights::{Glm5NextHfCheckpoint, HF_INDEX_FILE},
    layer::Glm5NextLayerCache,
    mla::fake_quant::SimFormat,
    Glm5NextCache, Glm5NextKvFormat, Glm5NextLayerType, Glm5NextModel,
};

const HF_DIR: &str = "/models/GLM-5.3-Flash-NVFP4-caca4e6a";
const TP_WORLD: usize = 8;
const MAX_NEW_TOKENS: usize = 32;
const WARMUP_STEPS: usize = 2;
const PROMPT: &str = "[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>What is the capital of France? Answer with one word, then name one famous museum there.<|assistant|><think></think>";
const LONG_HEAD: &str =
    "[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>Here is a list of numbers: ";
const LONG_TAIL: &str = ". Ignore the list. What is the capital of France? Answer with one word, then name one famous museum there.<|assistant|><think></think>";
// Decode of a prompt this long crosses 2052 tokens, where the MLA layers turn sparse and the graph bucket changes.
const SWITCH_PROMPT_TOKENS: usize = 2036;
const LONG_PROMPT_TOKENS: usize = 8192;
const MAX_FILLER_NUMBERS: usize = 16_384;

// A directory of text files (one per row, cycled), so that the rows of a batch route to different experts.
const BENCH_PROMPT_DIR_ENV: &str = "GLM5_BENCH_PROMPT_DIR";
const BENCH_CONTEXTS: [usize; 6] = [1 << 10, 8 << 10, 16 << 10, 32 << 10, 128 << 10, 256 << 10];
const BENCH_BATCHES: [usize; 3] = [1, 4, 8];
// Comma-separated CONTEXTxBATCH configs (e.g. 131072x1) that replace the default matrix.
const BENCH_CONFIGS_ENV: &str = "GLM5_BENCH_CONFIGS";
const BENCH_DECODE_STEPS: usize = 24;
// The first step of a graph key runs eagerly, the second captures.
const BENCH_GRAPH_WARM_STEPS: usize = 2;
const BENCH_CACHE_ROOM: usize = 64;
// The MLA cache format of the benchmark (i8g64 unless f16 is asked for) and the memory left unestimated per config, in MiB.
const BENCH_KV_ENV: &str = "GLM5_BENCH_KV";
const BENCH_HEADROOM_ENV: &str = "GLM5_BENCH_HEADROOM_MIB";
const DEFAULT_HEADROOM_MIB: u64 = 128;
const MIB: u64 = 1 << 20;
// A prefill chunk's f32 indexer scores take 4 bytes per row per pool of 4 tokens, within the MLA layer's budget.
const SCORE_BYTES_PER_ROW_TOKEN: usize = 1;
// Measured peak beyond the caches and scores: 0.35-0.43 MiB per row of a prefill chunk (4x32K and 1x256K, TP8).
const ACTIVATION_BYTES_PER_ROW: usize = 400 << 10;
const GIB: f64 = (1u64 << 30) as f64;
// Sampling period of the peak memory of a bench config.
const PEAK_POLL: Duration = Duration::from_millis(2);

// KV quality gate: greedy tokens per prompt, prompts cut from the bench texts, thresholds.
const KV_GATE_NEW_TOKENS: usize = 64;
const KV_GATE_TEXT_TOKENS: [usize; 3] = [4 << 10, 16 << 10, 32 << 10];
const KV_GATE_HEAD: &str = "[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>";
const KV_GATE_TAIL: &str =
    "\n\nWrite a detailed summary of the text above.<|assistant|><think></think>";
// Decodes past the dense-to-sparse switch, so it also gets the eager-versus-graph check.
const KV_GATE_EAGER_PROMPT: &str = "2k";
const KV_GATE_MEAN_KL: f64 = 5e-4;
const KV_GATE_TOP1: f64 = 0.97;
// Two cold f16 runs of one prompt must agree to this (a determinism check; `kv_floor` measures the noise floor).
const KV_GATE_REPEAT_KL: f64 = 1e-5;
const KV_GATE_PERCENTILE: f64 = 0.99;
// Prompts whose latents get the int8 diagnostics, and the format they simulate.
const KV_GATE_DIAG_PROMPTS: [&str; 2] = ["8k", "text4k"];
const LATENT_DIM: usize = 512;
const LATENT_GROUP: usize = 64;
const LATENT_QMAX: f32 = 127.0;
const LATENT_MIN_SCALE: f32 = 1.0 / 16_777_216.0;
// A Gaussian group of 64 has max/rms of about 2.4.
const LATENT_OUTLIER_CREST: f32 = 6.0;
const LATENT_TOP_CHANNELS: usize = 3;
const LATENT_HEAD_TOKENS: usize = 4;
// The bit-width study: the fake-quantized formats it runs, and the latents it dumps for offline statistics.
const KV_BITS_SPECS: [&str; 6] = [
    "int8g64",
    "int9g64",
    "int10g64",
    "int12g64",
    "e4m3g64p2",
    "int8g64s4",
];
const KV_DUMP_DIR: &str = "/tmp/glm5-test/kv-dump";
const KV_DUMP_LAYERS: [usize; 3] = [3, 15, 43];
const KV_DUMP_PROMPTS: [&str; 2] = ["2k", "text16k"];
// Prompts of the gate study, the widths and noise levels its rewritten caches take, and the first step it scores.
const KV_STUDY_PROMPTS: [&str; 3] = ["2k", "8k", "text16k"];
const KV_STUDY_QUANT: [(u32, usize); 5] = [(8, 64), (8, 32), (8, 16), (9, 64), (10, 64)];
const KV_STUDY_NOISE: [f32; 5] = [3e-4, 1e-3, 3e-3, 6e-3, 1.2e-2];
const KV_STUDY_FIRST_STEP: usize = 1;
// Noise levels of the floor test: none (a control), about the f16 rounding step, and about the int8 error.
const KV_FLOOR_NOISE: [f32; 3] = [0.0, 3e-4, 6e-3];
// Mixed caches of `kv_mixed`: f16 on this many of the first MLA layers, int8 on the rest.
const KV_MIXED_F16_LAYERS: [usize; 3] = [0, 4, 5];
const PROFILE_CONTEXT: usize = 1 << 10;
const PROFILE_BATCHES: [usize; 2] = [1, 8];
const PROFILE_WARM_STEPS: usize = 4;
const PROFILE_STEPS: usize = 16;
// Idle time between the profiled windows, so they separate cleanly in the trace.
const PROFILE_GAP: Duration = Duration::from_millis(200);

fn greedy_next(logits: &Tensor) -> candle_core::Result<u32> {
    logits
        .flatten_all()?
        .to_dtype(DType::F32)?
        .argmax(D::Minus1)?
        .to_scalar::<u32>()
}

fn greedy_rows(logits: &Tensor) -> candle_core::Result<Vec<u32>> {
    let rows = logits.dim(0)?;
    logits
        .reshape((rows, ()))?
        .to_dtype(DType::F32)?
        .argmax(D::Minus1)?
        .to_vec1::<u32>()
}

fn encode(tokenizer: &Tokenizer, text: &str) -> anyhow::Result<Vec<u32>> {
    Ok(tokenizer
        .encode(text, false)
        .map_err(anyhow::Error::msg)?
        .get_ids()
        .to_vec())
}

// The shortest number list that makes the long prompt at least `tokens` tokens.
fn long_prompt_ids(tokenizer: &Tokenizer, tokens: usize) -> anyhow::Result<Vec<u32>> {
    let ids = |n: usize| {
        let list = (1..=n).map(|i| i.to_string()).collect::<Vec<_>>();
        encode(
            tokenizer,
            &format!("{LONG_HEAD}{}{LONG_TAIL}", list.join(", ")),
        )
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
    ids(lo)
}

fn tokenizer() -> anyhow::Result<Tokenizer> {
    Tokenizer::from_file(Path::new(HF_DIR).join("tokenizer.json")).map_err(anyhow::Error::msg)
}

/// One TP rank of the whole checkpoint, loaded and synchronized with the others.
struct Rank<'a> {
    rank: usize,
    dev: Device,
    model: Glm5NextModel,
    barrier: &'a Barrier,
    hf: &'a Glm5NextHfConfig,
}

// Loads the HF NVFP4 checkpoint at TP8 on GPUs 0-7, one thread per rank, with the embedding table in host memory,
// and runs `work` on every rank; rank 0 prints the load time. Skips when the checkpoint is not on this machine.
fn run_tp8<F>(work: F) -> anyhow::Result<()>
where
    F: Fn(&Rank<'_>) -> anyhow::Result<()> + Sync,
{
    let dir = Path::new(HF_DIR);
    if !dir.join(HF_INDEX_FILE).exists() {
        return Ok(());
    }
    mistralrs_quant::v100_set_enabled(true);
    let ckpt = Glm5NextHfCheckpoint::open(dir)?;
    let hf = ckpt.config()?;
    let nccl_id = Id::new();
    let barrier = Barrier::new(TP_WORLD);
    std::thread::scope(|s| -> anyhow::Result<()> {
        let handles: Vec<_> =
            (0..TP_WORLD)
                .map(|rank| {
                    let (barrier, ckpt, hf, work) = (&barrier, &ckpt, &hf, &work);
                    s.spawn(move || -> anyhow::Result<()> {
                        let res =
                            (|| -> anyhow::Result<()> {
                                let dev = Device::new_cuda(rank)?;
                                dev.as_cuda_device()?
                                    .cuda_stream()
                                    .context()
                                    .bind_to_thread()
                                    .map_err(candle_core::Error::wrap)?;
                                let comm =
                                    Arc::new(Comm::from_device(nccl_id, &dev, rank, TP_WORLD)?);
                                let t_load = Instant::now();
                                let (vb, experts) =
                                    crate::models::glm5_next::test_load::TestLoad::from_env()
                                        .weights(&ckpt, &hf, DType::F16, &dev)?;
                                let mut model = Glm5NextModel::new_with_experts(
                                    &hf.model,
                                    vb,
                                    &comm,
                                    DType::F16,
                                    &experts,
                                )?;
                                model.move_embedding_to_host()?;
                                // The freed table goes back to the pool, which only a trim hands back to the device.
                                crate::pipeline::cuda_graph::trim_cuda_graph_memory(
                                    &dev.as_cuda_device()?.cuda_stream(),
                                )?;
                                dev.synchronize()?;
                                if rank == 0 {
                                    println!("load {:.1} s", t_load.elapsed().as_secs_f64());
                                }
                                barrier.wait();
                                work(&Rank {
                                    rank,
                                    dev,
                                    model,
                                    barrier,
                                    hf,
                                })
                            })();
                        if let Err(e) = &res {
                            eprintln!("rank {rank} failed: {e:?}");
                        }
                        res
                    })
                })
                .collect();
        for h in handles {
            h.join().expect("rank thread panicked")?;
        }
        Ok(())
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Decode {
    Eager,
    Graph,
}

struct Generation {
    ids: Vec<u32>,
    prefill_ms: f64,
    step_ms: Vec<f64>,
}

impl Generation {
    fn warm_mean(&self) -> f64 {
        let warm = &self.step_ms[self.step_ms.len().min(WARMUP_STEPS)..];
        warm.iter().sum::<f64>() / warm.len().max(1) as f64
    }

    fn median(&self) -> f64 {
        median(&self.step_ms)
    }
}

fn median(values: &[f64]) -> f64 {
    let mut v = values.to_vec();
    v.sort_by(f64::total_cmp);
    v.get(v.len() / 2).copied().unwrap_or(0.0)
}

fn generate(
    model: &Glm5NextModel,
    cache: &mut Glm5NextCache,
    prompt: &[u32],
    eos: &[u32],
    mode: Decode,
) -> anyhow::Result<Generation> {
    let dev = model.device();
    cache.reset();
    let input = Tensor::new(prompt, dev)?.unsqueeze(0)?;
    let t_prefill = Instant::now();
    let logits = model.forward(&input, cache)?;
    let mut next = greedy_next(&logits)?;
    let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1e3;
    let mut ids = vec![next];
    let mut step_ms = Vec::with_capacity(MAX_NEW_TOKENS);
    while ids.len() < MAX_NEW_TOKENS && !eos.contains(&next) {
        let input = Tensor::new(&[next], dev)?.unsqueeze(0)?;
        let t_step = Instant::now();
        let logits = match mode {
            Decode::Eager => model.forward(&input, cache)?,
            Decode::Graph => model.forward_graph(&input, cache)?,
        };
        next = greedy_next(&logits)?;
        step_ms.push(t_step.elapsed().as_secs_f64() * 1e3);
        ids.push(next);
    }
    Ok(Generation {
        ids,
        prefill_ms,
        step_ms,
    })
}

// Greedy generation from a short and two long chat prompts, eager and with decode graphs, which must pick the
// same tokens; rank 0 prints the timings.
#[test]
#[ignore]
fn glm5_next_hf_tp8_greedy_smoke() -> anyhow::Result<()> {
    if !Path::new(HF_DIR).join(HF_INDEX_FILE).exists() {
        return Ok(());
    }
    let tokenizer = tokenizer()?;
    // The long prompts decode past EOS so that every run is MAX_NEW_TOKENS steps.
    let prompts = [
        ("short", encode(&tokenizer, PROMPT)?, true),
        (
            "2k",
            long_prompt_ids(&tokenizer, SWITCH_PROMPT_TOKENS)?,
            false,
        ),
        (
            "8k",
            long_prompt_ids(&tokenizer, LONG_PROMPT_TOKENS)?,
            false,
        ),
    ];
    for (name, ids, _) in &prompts {
        println!("{name} prompt tokens: {}", ids.len());
    }
    run_tp8(|r| {
        let mut cache = r.model.new_cache()?;
        for (name, prompt, stop_at_eos) in &prompts {
            let eos: &[u32] = if *stop_at_eos {
                &r.hf.eos_token_ids
            } else {
                &[]
            };
            let eager = generate(&r.model, &mut cache, prompt, eos, Decode::Eager)?;
            let graph = generate(&r.model, &mut cache, prompt, eos, Decode::Graph)?;
            if r.rank == 0 {
                let text = tokenizer
                    .decode(&graph.ids, false)
                    .map_err(anyhow::Error::msg)?;
                println!(
                    "{name}: prefill {} tokens {:.1} ms (graph run {:.1} ms)",
                    prompt.len(),
                    eager.prefill_ms,
                    graph.prefill_ms
                );
                println!(
                    "{name}: eager {} steps, mean after warmup {:.2} ms/token, median {:.2}",
                    eager.step_ms.len(),
                    eager.warm_mean(),
                    eager.median()
                );
                println!(
                    "{name}: graph {} steps, mean after warmup {:.2} ms/token, median {:.2}",
                    graph.step_ms.len(),
                    graph.warm_mean(),
                    graph.median()
                );
                let rounded: Vec<f64> = graph
                    .step_ms
                    .iter()
                    .map(|t| (t * 100.0).round() / 100.0)
                    .collect();
                println!("{name}: graph steps ms {rounded:?}");
                println!("{name}: eager ids {:?}", eager.ids);
                println!("{name}: graph ids {:?}", graph.ids);
                println!("{name}: graph text {text:?}");
            }
            anyhow::ensure!(
                eager.ids == graph.ids,
                "{name}: graph decode picked other tokens than eager"
            );
            anyhow::ensure!(
                cache.has_decode_graph(),
                "{name}: decode never replayed a graph"
            );
        }
        Ok(())
    })
}

// Every file of the prompt directory, tokenized, in name order; `None` without the directory.
fn bench_texts(tokenizer: &Tokenizer) -> anyhow::Result<Option<Vec<Vec<u32>>>> {
    let Some(dir) = std::env::var_os(BENCH_PROMPT_DIR_ENV) else {
        return Ok(None);
    };
    let mut paths: Vec<_> = std::fs::read_dir(dir)?
        .map(|e| e.map(|e| e.path()))
        .collect::<Result<_, _>>()?;
    paths.sort();
    let mut texts = Vec::with_capacity(paths.len());
    for path in paths {
        // The texts are byte-truncated, so the last character may be cut.
        let ids = encode(tokenizer, &String::from_utf8_lossy(&std::fs::read(&path)?))?;
        anyhow::ensure!(!ids.is_empty(), "{} has no tokens", path.display());
        texts.push(ids);
    }
    anyhow::ensure!(!texts.is_empty(), "the bench prompt directory is empty");
    Ok(Some(texts))
}

// `ctx` tokens of row `row`, which reads the texts from the row-th one on, cycling.
fn bench_row(texts: &[Vec<u32>], row: usize, ctx: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(ctx);
    let mut left = ctx;
    let mut k = row;
    while left > 0 {
        let text = &texts[k % texts.len()];
        let take = left.min(text.len());
        out.extend_from_slice(&text[..take]);
        left -= take;
        k += 1;
    }
    out
}

fn bench_rows(texts: &[Vec<u32>], batch: usize, ctx: usize) -> Vec<u32> {
    (0..batch)
        .flat_map(|row| bench_row(texts, row, ctx))
        .collect()
}

fn mla_layers(r: &Rank<'_>) -> usize {
    r.hf.model
        .layer_types
        .iter()
        .filter(|&&t| t == Glm5NextLayerType::MlaAttention)
        .count()
}

// The benchmark's cache format and the allowance per config for activations, top-k work and graph pools.
struct BenchKv {
    format: Glm5NextKvFormat,
    headroom: u64,
}

fn env_or<T: std::str::FromStr>(name: &str, default: T) -> anyhow::Result<T>
where
    T::Err: std::fmt::Display,
{
    match std::env::var(name) {
        Ok(value) => value
            .parse()
            .map_err(|e| anyhow::anyhow!("{name}={value:?}: {e}")),
        Err(std::env::VarError::NotPresent) => Ok(default),
        Err(e) => Err(e.into()),
    }
}

fn bench_kv() -> anyhow::Result<BenchKv> {
    Ok(BenchKv {
        format: env_or(BENCH_KV_ENV, Glm5NextKvFormat::default())?,
        headroom: env_or(BENCH_HEADROOM_ENV, DEFAULT_HEADROOM_MIB)? * MIB,
    })
}

// What one rank allocates at its peak for a config beyond the weights: the MLA caches, a prefill chunk's activations and
// indexer scores, and the headroom.
fn bench_need(kv: &BenchKv, mla_layers: usize, batch: usize, ctx: usize) -> u64 {
    let slots = batch * (ctx + BENCH_CACHE_ROOM);
    let cache = mla_layers * slots * kv.format.token_bytes();
    let rows = super::model::prefill_chunk_rows(batch, ctx + BENCH_CACHE_ROOM);
    let scores =
        (rows * ctx * SCORE_BYTES_PER_ROW_TOKEN).min(super::mla::prefill_score_bytes(slots));
    (cache + scores + rows * ACTIVATION_BYTES_PER_ROW) as u64 + kv.headroom
}

fn bench_configs() -> anyhow::Result<Vec<(usize, usize)>> {
    let Ok(list) = std::env::var(BENCH_CONFIGS_ENV) else {
        return Ok(BENCH_CONTEXTS
            .iter()
            .flat_map(|&ctx| BENCH_BATCHES.iter().map(move |&batch| (ctx, batch)))
            .collect());
    };
    list.split(',')
        .map(|item| {
            let (ctx, batch) = item.trim().split_once('x').ok_or_else(|| {
                anyhow::anyhow!("{BENCH_CONFIGS_ENV} item {item:?} is not CONTEXTxBATCH")
            })?;
            Ok((ctx.parse()?, batch.parse()?))
        })
        .collect()
}

fn free_bytes(dev: &Device) -> anyhow::Result<u64> {
    let (free, _) = dev
        .as_cuda_device()?
        .cuda_stream()
        .context()
        .mem_get_info()
        .map_err(candle_core::Error::wrap)?;
    Ok(free as u64)
}

struct Primed {
    batch: usize,
    cache: Glm5NextCache,
    next: Vec<u32>,
    prefill_ms: f64,
}

fn prime(
    r: &Rank<'_>,
    texts: &[Vec<u32>],
    batch: usize,
    ctx: usize,
    format: Glm5NextKvFormat,
) -> anyhow::Result<Primed> {
    let mut cache = r
        .model
        .new_cache_with_capacity(ctx + BENCH_CACHE_ROOM, format)?;
    let input = Tensor::from_vec(bench_rows(texts, batch, ctx), (batch, ctx), &r.dev)?;
    r.barrier.wait();
    let t = Instant::now();
    let logits = r.model.forward(&input, &mut cache)?;
    let next = greedy_rows(&logits)?;
    Ok(Primed {
        batch,
        cache,
        next,
        prefill_ms: t.elapsed().as_secs_f64() * 1e3,
    })
}

fn decode_steps(r: &Rank<'_>, p: &mut Primed, steps: usize) -> anyhow::Result<Vec<f64>> {
    let mut step_ms = Vec::with_capacity(steps);
    for _ in 0..steps {
        let input = Tensor::from_vec(p.next.clone(), (p.batch, 1), &r.dev)?;
        let t = Instant::now();
        let logits = r.model.forward_graph(&input, &mut p.cache)?;
        p.next = greedy_rows(&logits)?;
        step_ms.push(t.elapsed().as_secs_f64() * 1e3);
    }
    Ok(step_ms)
}

// Every rank agrees on the smallest free memory after the load, and a config whose estimate does not fit it is skipped on
// all of them. Rank 0 prints one table row per config.
// Runs `work` while a second thread samples this device's free memory; returns its result and the lowest sample.
fn lowest_free_during<T>(
    dev: &Device,
    work: impl FnOnce() -> anyhow::Result<T>,
) -> anyhow::Result<(T, u64)> {
    let stop = AtomicBool::new(false);
    let lowest = AtomicU64::new(free_bytes(dev)?);
    std::thread::scope(|s| {
        let sampler = s.spawn(|| {
            while !stop.load(Ordering::Relaxed) {
                if let Ok(free) = free_bytes(dev) {
                    lowest.fetch_min(free, Ordering::Relaxed);
                }
                std::thread::sleep(PEAK_POLL);
            }
        });
        let out = work();
        stop.store(true, Ordering::Relaxed);
        sampler.join().expect("the memory sampler panicked");
        out.map(|v| (v, lowest.load(Ordering::Relaxed)))
    })
}

fn bench_matrix(
    r: &Rank<'_>,
    texts: &[Vec<u32>],
    configs: &[(usize, usize)],
    kv: &BenchKv,
    min_free: &AtomicU64,
) -> anyhow::Result<()> {
    min_free.fetch_min(free_bytes(&r.dev)?, Ordering::Relaxed);
    r.barrier.wait();
    let budget = min_free.load(Ordering::Relaxed);
    let mla = mla_layers(r);
    if r.rank == 0 {
        println!(
            "kv format {:?}: {} B/token/layer, headroom {} MiB, {mla} MLA layers",
            kv.format,
            kv.format.token_bytes(),
            kv.headroom / MIB
        );
        println!(
            "smallest free memory after load {:.2} GiB",
            budget as f64 / GIB
        );
        println!("| context | batch | prefill ms | prefill tok/s | decode ms (median) | tok/s per row | tok/s total | free GiB | peak GiB |");
    }
    for &(ctx, batch) in configs {
        let need = bench_need(kv, mla, batch, ctx);
        if need > budget {
            if r.rank == 0 {
                println!(
                    "| {ctx} | {batch} | skipped: needs about {:.2} GiB of {:.2} | | | | | | |",
                    need as f64 / GIB,
                    budget as f64 / GIB
                );
            }
            continue;
        }
        let before = free_bytes(&r.dev)?;
        let ((p, step_ms), lowest) = lowest_free_during(&r.dev, || {
            let mut p = prime(r, texts, batch, ctx, kv.format)?;
            let step_ms = decode_steps(r, &mut p, BENCH_DECODE_STEPS)?;
            r.dev.synchronize()?;
            Ok((p, step_ms))
        })?;
        let free = free_bytes(&r.dev)?;
        if r.rank == 0 {
            let decode = median(&step_ms[BENCH_GRAPH_WARM_STEPS..]);
            let prefill_tps = (batch * ctx) as f64 / (p.prefill_ms / 1e3);
            println!(
                "| {ctx} | {batch} | {:.0} | {prefill_tps:.0} | {decode:.2} | {:.1} | {:.1} | {:.2} | {:.2} |",
                p.prefill_ms,
                1e3 / decode,
                batch as f64 * 1e3 / decode,
                free as f64 / GIB,
                before.saturating_sub(lowest) as f64 / GIB
            );
            let rounded: Vec<f64> = step_ms
                .iter()
                .map(|t| (t * 100.0).round() / 100.0)
                .collect();
            println!(
                "  estimate {:.2} GiB, steps ms {rounded:?}",
                need as f64 / GIB
            );
        }
        drop(p);
        r.dev.synchronize()?;
        r.barrier.wait();
    }
    Ok(())
}

// Prefill and graph decode over contexts of 1K to 256K tokens and batches of 1, 4 and 8 rows of different texts
// from $GLM5_BENCH_PROMPT_DIR, with the MLA cache stored as $GLM5_BENCH_KV (i8g64, the default format, or f16).
#[test]
#[ignore]
fn glm5_next_hf_tp8_bench() -> anyhow::Result<()> {
    if !Path::new(HF_DIR).join(HF_INDEX_FILE).exists() {
        return Ok(());
    }
    let tokenizer = tokenizer()?;
    let Some(texts) = bench_texts(&tokenizer)? else {
        println!("set {BENCH_PROMPT_DIR_ENV} to a directory of prompt texts");
        return Ok(());
    };
    println!(
        "bench texts: {} files, {} tokens",
        texts.len(),
        texts.iter().map(Vec::len).sum::<usize>()
    );
    let kv = bench_kv()?;
    let configs = bench_configs()?;
    let min_free = AtomicU64::new(u64::MAX);
    run_tp8(|r| bench_matrix(r, &texts, &configs, &kv, &min_free))
}

// What a teacher-forced run keeps per step: the token and, on rank 0, the full log-softmax of the step's logits.
#[derive(Default)]
struct Trace {
    ids: Vec<u32>,
    logprobs: Vec<Vec<f32>>,
}

#[derive(Clone, Copy)]
enum Drive<'a> {
    Greedy,
    Forced(&'a [u32]),
}

fn log_probs(logits: &Tensor) -> candle_core::Result<Tensor> {
    let flat = logits.flatten_all()?.to_dtype(DType::F32)?;
    candle_nn::ops::log_softmax(&flat, D::Minus1)
}

// What a traced run caches: one format for every MLA layer, an f16 cache with some layers int8, an f16 cache whose
// prefilled latents are rewritten before the first decode step (so only the decode steps see the change), or an f16 cache
// whose every written latent row is fake-quantized as it is written (prefill included; eager decode only).
#[derive(Clone, Copy)]
enum CacheSpec<'a> {
    Uniform(Glm5NextKvFormat),
    Int8Layers(&'a [usize]),
    Perturbed(Perturb),
    Sim(SimFormat),
}

#[derive(Clone, Copy)]
enum Perturb {
    // Signed integers of `bits` bits with one scale (the group's max over the largest level) per `group` values.
    Quant { bits: u32, group: usize },
    // Every value times 1 + rel * u, u of zero mean and unit variance.
    Noise { rel: f32 },
}

const NOISE_SEED: u64 = 0x9e37_79b9_7f4a_7c15;
const NOISE_MIX: u64 = 0x2545_f491_4f6c_dd1d;
const NOISE_BITS: u32 = 24;
const SQRT_3: f32 = 1.732_050_8;

fn next_noise(state: &mut u64) -> f32 {
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    let bits = state.wrapping_mul(NOISE_MIX) >> (64 - NOISE_BITS);
    let unit = bits as f32 / (1u32 << NOISE_BITS) as f32;
    (2.0 * unit - 1.0) * SQRT_3
}

fn perturb_rows(rows: &mut [Vec<f32>], p: Perturb, layer: usize) {
    let mut state = NOISE_SEED ^ (layer as u64 + 1);
    for row in rows {
        match p {
            Perturb::Quant { bits, group } => {
                let qmax = ((1u32 << (bits - 1)) - 1) as f32;
                for vals in row.chunks_mut(group) {
                    let gmax = vals.iter().fold(0f32, |m, v| m.max(v.abs()));
                    let scale = (gmax / qmax).max(LATENT_MIN_SCALE);
                    for v in vals {
                        *v = (*v / scale).round_ties_even().clamp(-qmax, qmax) * scale;
                    }
                }
            }
            Perturb::Noise { rel } => {
                for v in row {
                    *v *= 1.0 + rel * next_noise(&mut state);
                }
            }
        }
    }
}

// Rewrites the first `tokens` latents of every MLA layer of an f16 cache. Every rank applies the same change.
fn perturb_latents(
    r: &Rank<'_>,
    cache: &Glm5NextCache,
    tokens: usize,
    p: Perturb,
) -> anyhow::Result<()> {
    for (index, layer) in cache.layers.iter().enumerate() {
        let Glm5NextLayerCache::Mla(mla) = layer else {
            continue;
        };
        let mut rows = mla.latent_rows(tokens)?.to_vec2::<f32>()?;
        perturb_rows(&mut rows, p, index);
        let flat: Vec<f32> = rows.into_iter().flatten().collect();
        let rows = Tensor::from_vec(flat, (tokens, LATENT_DIM), &r.dev)?.to_dtype(DType::F16)?;
        mla.set_latent_rows(&rows)?;
    }
    Ok(())
}

// Prefills `prompt` into a fresh cache as `spec` says, then takes KV_GATE_NEW_TOKENS steps, each fed the token `drive`
// picks from the previous step's distribution. The first distribution is the prefill's.
fn kv_trace(
    r: &Rank<'_>,
    prompt: &[u32],
    spec: CacheSpec<'_>,
    mode: Decode,
    drive: Drive<'_>,
) -> anyhow::Result<Trace> {
    let capacity = prompt.len() + KV_GATE_NEW_TOKENS + BENCH_CACHE_ROOM;
    let format = match spec {
        CacheSpec::Uniform(format) => format,
        _ => Glm5NextKvFormat::F16,
    };
    let mut cache = r.model.new_cache_with_capacity(capacity, format)?;
    let mode = if matches!(spec, CacheSpec::Sim(_)) {
        Decode::Eager
    } else {
        mode
    };
    if let CacheSpec::Sim(sim) = spec {
        for layer in &mut cache.layers {
            if let Glm5NextLayerCache::Mla(mla) = layer {
                mla.set_fake_quant(Arc::new(move |rows, first| sim.apply(rows, first)));
            }
        }
    }
    if let CacheSpec::Int8Layers(layers) = spec {
        for &layer in layers {
            cache.layers[layer] = Glm5NextLayerCache::new(
                Glm5NextLayerType::MlaAttention,
                Some(capacity),
                Glm5NextKvFormat::I8G64,
            );
        }
    }
    let input = Tensor::new(prompt, &r.dev)?.unsqueeze(0)?;
    let mut logits = r.model.forward(&input, &mut cache)?;
    if let CacheSpec::Perturbed(p) = spec {
        perturb_latents(r, &cache, prompt.len(), p)?;
    }
    let mut trace = Trace::default();
    for step in 0..KV_GATE_NEW_TOKENS {
        let lp = log_probs(&logits)?;
        let next = match drive {
            Drive::Greedy => lp.argmax(D::Minus1)?.to_scalar::<u32>()?,
            Drive::Forced(ids) => ids[step],
        };
        if r.rank == 0 {
            trace.logprobs.push(lp.to_vec1::<f32>()?);
        }
        trace.ids.push(next);
        if step + 1 < KV_GATE_NEW_TOKENS {
            let input = Tensor::new(&[next], &r.dev)?.unsqueeze(0)?;
            logits = match mode {
                Decode::Eager => r.model.forward(&input, &mut cache)?,
                Decode::Graph => r.model.forward_graph(&input, &mut cache)?,
            };
        }
    }
    Ok(trace)
}

fn argmax(values: &[f32]) -> usize {
    values
        .iter()
        .enumerate()
        .fold((0, f32::NEG_INFINITY), |best, (i, &v)| {
            if v > best.1 {
                (i, v)
            } else {
                best
            }
        })
        .0
}

// KL(p || q) in nats of two log-softmax vectors.
fn kl_nats(p: &[f32], q: &[f32]) -> f64 {
    p.iter()
        .zip(q)
        .map(|(&lp, &lq)| {
            let prob = f64::from(lp).exp();
            if prob == 0.0 {
                0.0
            } else {
                prob * (f64::from(lp) - f64::from(lq))
            }
        })
        .sum()
}

// Steps of a greedy run up to and including its first EOS token, or all of them when it has none; the rest is the model
// continuing past the end of its answer.
fn answer_steps(ids: &[u32], eos: &[u32]) -> usize {
    ids.iter()
        .position(|id| eos.contains(id))
        .map_or(ids.len(), |i| i + 1)
}

// KL(reference || other) at each step and how often both pick the same top token.
#[derive(Default)]
struct Divergence {
    kl: Vec<f64>,
    agree: usize,
}

impl Divergence {
    fn between(reference: &Trace, other: &Trace, steps: std::ops::Range<usize>) -> Self {
        let mut d = Self::default();
        let skip = steps.start;
        for (p, q) in reference
            .logprobs
            .iter()
            .zip(&other.logprobs)
            .skip(skip)
            .take(steps.len())
        {
            d.kl.push(kl_nats(p, q));
            d.agree += usize::from(argmax(p) == argmax(q));
        }
        d
    }

    fn merge(&mut self, other: &Divergence) {
        self.kl.extend_from_slice(&other.kl);
        self.agree += other.agree;
    }

    fn mean(&self) -> f64 {
        self.kl.iter().sum::<f64>() / self.kl.len().max(1) as f64
    }

    fn percentile(&self, fraction: f64) -> f64 {
        let mut sorted = self.kl.clone();
        sorted.sort_by(f64::total_cmp);
        let rank = ((sorted.len() as f64 * fraction).ceil() as usize).clamp(1, sorted.len().max(1));
        sorted.get(rank - 1).copied().unwrap_or(0.0)
    }

    fn max(&self) -> f64 {
        self.kl.iter().copied().fold(0.0, f64::max)
    }

    fn top1(&self) -> f64 {
        self.agree as f64 / self.kl.len().max(1) as f64
    }

    fn summary(&self) -> String {
        format!(
            "KL mean {:.3e} p99 {:.3e} max {:.3e}, top-1 {}/{}",
            self.mean(),
            self.percentile(KV_GATE_PERCENTILE),
            self.max(),
            self.agree,
            self.kl.len()
        )
    }
}

fn max_logprob_diff(a: &Trace, b: &Trace) -> f64 {
    a.logprobs
        .iter()
        .zip(&b.logprobs)
        .flat_map(|(x, y)| x.iter().zip(y).map(|(&u, &v)| f64::from((u - v).abs())))
        .fold(0.0, f64::max)
}

// The gate prompts: a chat question, the 2K and 8K number lists, and chat summaries of texts cut at about 4K, 16K and 32K
// tokens, each starting at another file of the prompt directory.
fn kv_gate_prompts(
    tokenizer: &Tokenizer,
    texts: &[Vec<u32>],
) -> anyhow::Result<Vec<(String, Vec<u32>)>> {
    let mut prompts = vec![
        ("short".to_string(), encode(tokenizer, PROMPT)?),
        (
            "2k".to_string(),
            long_prompt_ids(tokenizer, SWITCH_PROMPT_TOKENS)?,
        ),
        (
            "8k".to_string(),
            long_prompt_ids(tokenizer, LONG_PROMPT_TOKENS)?,
        ),
    ];
    let head = encode(tokenizer, KV_GATE_HEAD)?;
    let tail = encode(tokenizer, KV_GATE_TAIL)?;
    for (row, &target) in KV_GATE_TEXT_TOKENS.iter().enumerate() {
        let mut ids = head.clone();
        ids.extend(bench_row(texts, row, target - head.len() - tail.len()));
        ids.extend_from_slice(&tail);
        prompts.push((format!("text{}k", target >> 10), ids));
    }
    Ok(prompts)
}

// The int8 format simulated on an f16 prefill's latents, per MLA layer: its relative RMS error, how peaked the groups of 64
// are (a Gaussian group has max/rms of about 2.4) and which channels run large.
struct LatentStats {
    rel_rms_err: f64,
    mean_crest: f64,
    outlier_groups: f64,
    top_channels: Vec<(usize, f64)>,
    head_rel_err: f64,
    worst_token: (usize, f64),
}

fn latent_stats(rows: &[Vec<f32>]) -> LatentStats {
    let (mut err2, mut sig2, mut crest_sum) = (0f64, 0f64, 0f64);
    let (mut groups, mut outliers) = (0usize, 0usize);
    let mut channel2 = vec![0f64; LATENT_DIM];
    let (mut head_err2, mut head_sig2) = (0f64, 0f64);
    let mut worst_token = (0usize, 0f64);
    for (t, row) in rows.iter().enumerate() {
        let (mut row_err2, mut row_sig2) = (0f64, 0f64);
        for (g, vals) in row.chunks(LATENT_GROUP).enumerate() {
            let gmax = vals.iter().fold(0f32, |m, v| m.max(v.abs()));
            let scale = half::f16::from_f32((gmax / LATENT_QMAX).max(LATENT_MIN_SCALE)).to_f32();
            let rms =
                (vals.iter().map(|v| f64::from(v * v)).sum::<f64>() / LATENT_GROUP as f64).sqrt();
            if rms > 0.0 {
                let crest = f64::from(gmax) / rms;
                crest_sum += crest;
                outliers += usize::from(crest > f64::from(LATENT_OUTLIER_CREST));
                groups += 1;
            }
            for (j, &v) in vals.iter().enumerate() {
                let q = (v / scale)
                    .round_ties_even()
                    .clamp(-LATENT_QMAX, LATENT_QMAX);
                let e2 = f64::from((q * scale - v).powi(2));
                row_err2 += e2;
                row_sig2 += f64::from(v * v);
                channel2[g * LATENT_GROUP + j] += f64::from(v * v);
            }
        }
        err2 += row_err2;
        sig2 += row_sig2;
        if t < LATENT_HEAD_TOKENS {
            head_err2 += row_err2;
            head_sig2 += row_sig2;
        }
        let rel = (row_err2 / row_sig2.max(f64::MIN_POSITIVE)).sqrt();
        if rel > worst_token.1 {
            worst_token = (t, rel);
        }
    }
    let tokens = rows.len().max(1) as f64;
    let channel_rms: Vec<f64> = channel2.iter().map(|s| (s / tokens).sqrt()).collect();
    let mut sorted = channel_rms.clone();
    sorted.sort_by(f64::total_cmp);
    let median = sorted[sorted.len() / 2].max(f64::MIN_POSITIVE);
    let mut top: Vec<(usize, f64)> = channel_rms
        .iter()
        .enumerate()
        .map(|(c, rms)| (c, rms / median))
        .collect();
    top.sort_by(|a, b| b.1.total_cmp(&a.1));
    top.truncate(LATENT_TOP_CHANNELS);
    LatentStats {
        rel_rms_err: (err2 / sig2.max(f64::MIN_POSITIVE)).sqrt(),
        mean_crest: crest_sum / groups.max(1) as f64,
        outlier_groups: outliers as f64 / groups.max(1) as f64,
        top_channels: top,
        head_rel_err: (head_err2 / head_sig2.max(f64::MIN_POSITIVE)).sqrt(),
        worst_token,
    }
}

// Prefills `prompt` into an f16 cache and prints `latent_stats` of every MLA layer's latents on rank 0.
fn kv_latent_diagnostics(r: &Rank<'_>, name: &str, prompt: &[u32]) -> anyhow::Result<()> {
    let capacity = prompt.len() + BENCH_CACHE_ROOM;
    let mut cache = r
        .model
        .new_cache_with_capacity(capacity, Glm5NextKvFormat::F16)?;
    let input = Tensor::new(prompt, &r.dev)?.unsqueeze(0)?;
    r.model.advance_prefill(&input, &mut cache)?;
    if r.rank == 0 {
        for (index, layer) in cache.layers.iter().enumerate() {
            let Glm5NextLayerCache::Mla(mla) = layer else {
                continue;
            };
            let rows = mla.latent_rows(prompt.len())?.to_vec2::<f32>()?;
            let s = latent_stats(&rows);
            let top: Vec<String> = s
                .top_channels
                .iter()
                .map(|(c, ratio)| format!("{c}:{ratio:.1}x"))
                .collect();
            println!(
                "kv latent {name} layer {index}: int8 relative RMS error {:.3e}, mean group max/rms {:.2}, groups above {LATENT_OUTLIER_CREST}x {:.2e}, first {LATENT_HEAD_TOKENS} tokens error {:.3e}, worst token {} error {:.3e}, largest channels (rms / median) {}",
                s.rel_rms_err,
                s.mean_crest,
                s.outlier_groups,
                s.head_rel_err,
                s.worst_token.0,
                s.worst_token.1,
                top.join(" ")
            );
        }
    }
    r.barrier.wait();
    Ok(())
}

// f16 greedy run, a second cold f16 run and a run of the default format, both fed the first run's tokens (graph decode), per
// prompt. The gate is KL(f16 || default) and top-1 agreement over the answer steps: the steps up to the first EOS, or all of
// them when a run has none. Past an EOS the continuation is chaotic (any perturbation of the cache gives the same KL there),
// so those steps are printed but not gated. The two f16 runs and eager-versus-graph decode are the yardsticks. Every rank
// runs everything; rank 0 compares and returns what failed (nothing on the others).
fn kv_quality(r: &Rank<'_>, prompts: &[(String, Vec<u32>)]) -> anyhow::Result<Vec<String>> {
    for (name, prompt) in prompts
        .iter()
        .filter(|(name, _)| KV_GATE_DIAG_PROMPTS.contains(&name.as_str()))
    {
        kv_latent_diagnostics(r, name, prompt)?;
    }
    let mut gate = Divergence::default();
    let mut repeat = Divergence::default();
    let mut answers = Divergence::default();
    let mut eager_gap = None;
    for (name, prompt) in prompts {
        let uniform = |format| CacheSpec::Uniform(format);
        let f16 = kv_trace(
            r,
            prompt,
            uniform(Glm5NextKvFormat::F16),
            Decode::Graph,
            Drive::Greedy,
        )?;
        let forced = Drive::Forced(&f16.ids);
        let again = kv_trace(
            r,
            prompt,
            uniform(Glm5NextKvFormat::F16),
            Decode::Graph,
            forced,
        )?;
        let i8g64 = kv_trace(
            r,
            prompt,
            uniform(Glm5NextKvFormat::default()),
            Decode::Graph,
            forced,
        )?;
        let eager = if name == KV_GATE_EAGER_PROMPT {
            Some(kv_trace(
                r,
                prompt,
                uniform(Glm5NextKvFormat::default()),
                Decode::Eager,
                forced,
            )?)
        } else {
            None
        };
        if r.rank == 0 {
            let d = Divergence::between(&f16, &i8g64, 0..KV_GATE_NEW_TOKENS);
            let same_f16 = Divergence::between(&f16, &again, 0..KV_GATE_NEW_TOKENS);
            println!(
                "kv gate {name} ({} prompt tokens): f16 vs i8g64 {}; prefill-logits KL {:.3e}; f16 vs f16 repeat {}",
                prompt.len(),
                d.summary(),
                d.kl[0],
                same_f16.summary()
            );
            let series: Vec<String> = d.kl.iter().map(|k| format!("{k:.1e}")).collect();
            println!("  KL per step {}", series.join(" "));
            let answer = answer_steps(&f16.ids, &r.hf.eos_token_ids);
            let answer_d = Divergence::between(&f16, &i8g64, 0..answer);
            println!(
                "  first {answer} steps (up to the first EOS): {}",
                answer_d.summary()
            );
            answers.merge(&answer_d);
            if let Some(eager) = &eager {
                let gap = max_logprob_diff(&i8g64, eager);
                println!("  i8g64 graph vs eager: max |log-prob difference| {gap:.3e}");
                eager_gap = Some(gap);
            }
            gate.merge(&d);
            repeat.merge(&same_f16);
        }
        r.barrier.wait();
    }
    if r.rank != 0 {
        return Ok(Vec::new());
    }
    println!(
        "kv gate all {} steps, past-EOS ones included (not gated): f16 vs default {}; f16 vs f16 repeat {}",
        gate.kl.len(),
        gate.summary(),
        repeat.summary()
    );
    println!(
        "kv gate answer steps ({} steps, gated): f16 vs default {}",
        answers.kl.len(),
        answers.summary()
    );
    let mut failures = Vec::new();
    if answers.mean() >= KV_GATE_MEAN_KL {
        failures.push(format!(
            "answer-step mean KL {:.3e} >= {KV_GATE_MEAN_KL:.0e}",
            answers.mean()
        ));
    }
    if answers.top1() < KV_GATE_TOP1 {
        failures.push(format!(
            "answer-step top-1 agreement {:.4} < {KV_GATE_TOP1}",
            answers.top1()
        ));
    }
    if repeat.max() > KV_GATE_REPEAT_KL {
        failures.push(format!(
            "two f16 runs differ by KL {:.3e} > {KV_GATE_REPEAT_KL:.0e}",
            repeat.max()
        ));
    }
    if let Some(gap) = eager_gap.filter(|&gap| gap != 0.0) {
        failures.push(format!("i8g64 eager and graph decode differ by {gap:.3e}"));
    }
    Ok(failures)
}

// The freed caches' graph pools and allocator blocks go back to the device, so that free memory is comparable between
// the phases of one process.
fn release_pools(r: &Rank<'_>) -> anyhow::Result<()> {
    crate::pipeline::cuda_graph::trim_cuda_graph_memory(&r.dev.as_cuda_device()?.cuda_stream())?;
    r.dev.synchronize()?;
    r.barrier.wait();
    Ok(())
}

fn kv_gate_inputs(
    tokenizer: &Tokenizer,
) -> anyhow::Result<Option<(Vec<Vec<u32>>, Vec<(String, Vec<u32>)>)>> {
    let Some(texts) = bench_texts(tokenizer)? else {
        println!("set {BENCH_PROMPT_DIR_ENV} to a directory of prompt texts");
        return Ok(None);
    };
    let prompts = kv_gate_prompts(tokenizer, &texts)?;
    for (name, ids) in &prompts {
        println!("kv gate prompt {name}: {} tokens", ids.len());
    }
    Ok(Some((texts, prompts)))
}

// Teacher-forced quality gate of the default MLA cache against the f16 one over six prompts (see `kv_quality`): over the answer
// steps, mean KL under KV_GATE_MEAN_KL nats and top-1 agreement of at least KV_GATE_TOP1.
#[test]
#[ignore]
fn glm5_next_hf_tp8_kv_quality() -> anyhow::Result<()> {
    if !Path::new(HF_DIR).join(HF_INDEX_FILE).exists() {
        return Ok(());
    }
    let tokenizer = tokenizer()?;
    let Some((_, prompts)) = kv_gate_inputs(&tokenizer)? else {
        return Ok(());
    };
    run_tp8(|r| {
        let failures = kv_quality(r, &prompts)?;
        anyhow::ensure!(
            failures.is_empty(),
            "kv gate failed: {}",
            failures.join("; ")
        );
        Ok(())
    })
}

// The quality gate, then the benchmark matrix, on one weight load. A failed gate still lets the benchmark run (the ranks
// must not part ways) and fails the test at the end.
#[test]
#[ignore]
fn glm5_next_hf_tp8_kv_quality_bench() -> anyhow::Result<()> {
    if !Path::new(HF_DIR).join(HF_INDEX_FILE).exists() {
        return Ok(());
    }
    let tokenizer = tokenizer()?;
    let Some((texts, prompts)) = kv_gate_inputs(&tokenizer)? else {
        return Ok(());
    };
    let kv = bench_kv()?;
    let configs = bench_configs()?;
    let min_free = AtomicU64::new(u64::MAX);
    run_tp8(|r| {
        let failures = kv_quality(r, &prompts)?;
        release_pools(r)?;
        bench_matrix(r, &texts, &configs, &kv, &min_free)?;
        anyhow::ensure!(
            failures.is_empty(),
            "kv gate failed: {}",
            failures.join("; ")
        );
        Ok(())
    })
}

fn mla_layer_indices(r: &Rank<'_>) -> Vec<usize> {
    r.hf.model
        .layer_types
        .iter()
        .enumerate()
        .filter(|(_, t)| **t == Glm5NextLayerType::MlaAttention)
        .map(|(i, _)| i)
        .collect()
}

// Where the int8 gate's divergence comes from, on a few prompts: int8 on one MLA layer at a time, and the decode steps over
// a cache rewritten after the prefill as k-bit group quantization of other widths or as plain relative noise. Rank 0 prints
// KL(f16 || run) over the decode steps (the prefill's distribution is unchanged by a rewrite).
fn kv_study(r: &Rank<'_>, prompts: &[(String, Vec<u32>)]) -> anyhow::Result<()> {
    let mla_layers = mla_layer_indices(r);
    for (name, prompt) in prompts
        .iter()
        .filter(|(name, _)| KV_STUDY_PROMPTS.contains(&name.as_str()))
    {
        let f16 = kv_trace(
            r,
            prompt,
            CacheSpec::Uniform(Glm5NextKvFormat::F16),
            Decode::Graph,
            Drive::Greedy,
        )?;
        let forced = Drive::Forced(&f16.ids);
        let report = |label: String, spec: CacheSpec<'_>| -> anyhow::Result<()> {
            let run = kv_trace(r, prompt, spec, Decode::Graph, forced)?;
            if r.rank == 0 {
                let d = Divergence::between(&f16, &run, KV_STUDY_FIRST_STEP..KV_GATE_NEW_TOKENS);
                println!("kv study {name} {label}: decode steps {}", d.summary());
            }
            Ok(())
        };
        report(
            "int8 on every layer".to_string(),
            CacheSpec::Uniform(Glm5NextKvFormat::I8G64),
        )?;
        for &layer in &mla_layers {
            report(
                format!("int8 on layer {layer} only"),
                CacheSpec::Int8Layers(&[layer]),
            )?;
        }
        for (bits, group) in KV_STUDY_QUANT {
            report(
                format!("rewritten as {bits}-bit groups of {group}"),
                CacheSpec::Perturbed(Perturb::Quant { bits, group }),
            )?;
        }
        for rel in KV_STUDY_NOISE {
            report(
                format!("rewritten with {rel:e} relative noise"),
                CacheSpec::Perturbed(Perturb::Noise { rel }),
            )?;
        }
        r.barrier.wait();
    }
    Ok(())
}

// The latent statistics of the gate prompts, then `kv_study`, `kv_floor` and `kv_mixed`.
fn kv_diagnose(r: &Rank<'_>, prompts: &[(String, Vec<u32>)]) -> anyhow::Result<()> {
    for (name, prompt) in prompts
        .iter()
        .filter(|(name, _)| KV_GATE_DIAG_PROMPTS.contains(&name.as_str()))
    {
        kv_latent_diagnostics(r, name, prompt)?;
    }
    kv_study(r, prompts)?;
    kv_floor(r, prompts)?;
    kv_mixed(r, prompts)
}

#[test]
#[ignore]
fn glm5_next_hf_tp8_kv_study() -> anyhow::Result<()> {
    if !Path::new(HF_DIR).join(HF_INDEX_FILE).exists() {
        return Ok(());
    }
    let tokenizer = tokenizer()?;
    let Some((_, prompts)) = kv_gate_inputs(&tokenizer)? else {
        return Ok(());
    };
    run_tp8(|r| kv_diagnose(r, &prompts))
}

// The mixed f16 and int8 caches alone.
#[test]
#[ignore]
fn glm5_next_hf_tp8_kv_mixed() -> anyhow::Result<()> {
    if !Path::new(HF_DIR).join(HF_INDEX_FILE).exists() {
        return Ok(());
    }
    let tokenizer = tokenizer()?;
    let Some((_, prompts)) = kv_gate_inputs(&tokenizer)? else {
        return Ok(());
    };
    run_tp8(|r| kv_mixed(r, &prompts))
}

// The study, then the benchmark matrix, on one weight load.
#[test]
#[ignore]
fn glm5_next_hf_tp8_kv_study_bench() -> anyhow::Result<()> {
    if !Path::new(HF_DIR).join(HF_INDEX_FILE).exists() {
        return Ok(());
    }
    let tokenizer = tokenizer()?;
    let Some((texts, prompts)) = kv_gate_inputs(&tokenizer)? else {
        return Ok(());
    };
    let kv = bench_kv()?;
    let configs = bench_configs()?;
    let min_free = AtomicU64::new(u64::MAX);
    run_tp8(|r| {
        kv_diagnose(r, &prompts)?;
        release_pools(r)?;
        bench_matrix(r, &texts, &configs, &kv, &min_free)
    })
}

// KL(f16 || run) over the answer steps (up to the first EOS) and the steps after it, for the int8 cache, mixed caches that
// keep the first MLA layers f16, and f16 caches whose decode-time latents are rewritten as int8 or with relative noise (none
// at all must leave the run bit-identical). It separates what a format costs from the noise floor of the model.
fn kv_floor(r: &Rank<'_>, prompts: &[(String, Vec<u32>)]) -> anyhow::Result<()> {
    for (name, prompt) in prompts {
        let f16 = kv_trace(
            r,
            prompt,
            CacheSpec::Uniform(Glm5NextKvFormat::F16),
            Decode::Graph,
            Drive::Greedy,
        )?;
        let forced = Drive::Forced(&f16.ids);
        let answer = answer_steps(&f16.ids, &r.hf.eos_token_ids).max(KV_STUDY_FIRST_STEP);
        if r.rank == 0 {
            println!(
                "kv floor {name}: greedy ids {:?}, answer steps {answer}",
                f16.ids
            );
        }
        let mut specs = vec![(
            "int8 cache".to_string(),
            CacheSpec::Uniform(Glm5NextKvFormat::I8G64),
        )];
        specs.push((
            "decode-time int8 rewrite of an f16 prefill".to_string(),
            CacheSpec::Perturbed(Perturb::Quant { bits: 8, group: 64 }),
        ));
        for rel in KV_FLOOR_NOISE {
            specs.push((
                format!("noise {rel:e}"),
                CacheSpec::Perturbed(Perturb::Noise { rel }),
            ));
        }
        for (label, spec) in specs {
            let run = kv_trace(r, prompt, spec, Decode::Graph, forced)?;
            if r.rank == 0 {
                let before = Divergence::between(&f16, &run, KV_STUDY_FIRST_STEP..answer);
                let after = Divergence::between(&f16, &run, answer..KV_GATE_NEW_TOKENS);
                let all = Divergence::between(&f16, &run, KV_STUDY_FIRST_STEP..KV_GATE_NEW_TOKENS);
                println!(
                    "kv floor {name} {label}: answer steps {}; steps after EOS {}; all decode steps {}",
                    before.summary(),
                    after.summary(),
                    all.summary()
                );
            }
        }
        r.barrier.wait();
    }
    Ok(())
}

// The gate of `kv_quality` (KL(f16 || run) and top-1 over the answer steps, and over all steps for reference) for caches that
// keep the first MLA layers f16 and store the rest int8, with the bytes per token each costs; none kept is all int8.
fn kv_mixed(r: &Rank<'_>, prompts: &[(String, Vec<u32>)]) -> anyhow::Result<()> {
    let mla_layers = mla_layer_indices(r);
    let label = |keep: usize| {
        let bytes = keep * Glm5NextKvFormat::F16.token_bytes()
            + (mla_layers.len() - keep) * Glm5NextKvFormat::I8G64.token_bytes();
        format!("f16 on the first {keep} MLA layers, int8 on the rest ({bytes} B/token)")
    };
    let mut totals: Vec<(Divergence, Divergence)> = KV_MIXED_F16_LAYERS
        .iter()
        .map(|_| Default::default())
        .collect();
    for (name, prompt) in prompts {
        let f16 = kv_trace(
            r,
            prompt,
            CacheSpec::Uniform(Glm5NextKvFormat::F16),
            Decode::Graph,
            Drive::Greedy,
        )?;
        let forced = Drive::Forced(&f16.ids);
        let answer = answer_steps(&f16.ids, &r.hf.eos_token_ids);
        for ((answers, all), &keep) in totals.iter_mut().zip(&KV_MIXED_F16_LAYERS) {
            let spec = CacheSpec::Int8Layers(&mla_layers[keep..]);
            let run = kv_trace(r, prompt, spec, Decode::Graph, forced)?;
            if r.rank == 0 {
                let a = Divergence::between(&f16, &run, 0..answer);
                let d = Divergence::between(&f16, &run, 0..KV_GATE_NEW_TOKENS);
                println!(
                    "kv mixed {name} {}: answer steps {}; all steps {}",
                    label(keep),
                    a.summary(),
                    d.summary()
                );
                answers.merge(&a);
                all.merge(&d);
            }
        }
        r.barrier.wait();
    }
    if r.rank == 0 {
        for ((answers, all), &keep) in totals.iter().zip(&KV_MIXED_F16_LAYERS) {
            println!(
                "kv mixed overall {}: answer steps {} (gate: mean KL under {KV_GATE_MEAN_KL:.0e}, top-1 of {KV_GATE_TOP1}); all steps {}",
                label(keep),
                answers.summary(),
                all.summary()
            );
        }
    }
    Ok(())
}

// Writes the f16 latents of a few MLA layers after a prefill of `prompt`, as raw little-endian f16 `[tokens, 512]` plus a
// small JSON of the shape, for offline statistics.
fn kv_dump(r: &Rank<'_>, name: &str, prompt: &[u32]) -> anyhow::Result<()> {
    let capacity = prompt.len() + BENCH_CACHE_ROOM;
    let mut cache = r
        .model
        .new_cache_with_capacity(capacity, Glm5NextKvFormat::F16)?;
    let input = Tensor::new(prompt, &r.dev)?.unsqueeze(0)?;
    r.model.advance_prefill(&input, &mut cache)?;
    if r.rank == 0 {
        std::fs::create_dir_all(KV_DUMP_DIR)?;
        for layer in KV_DUMP_LAYERS {
            let Glm5NextLayerCache::Mla(mla) = &cache.layers[layer] else {
                anyhow::bail!("layer {layer} is not an MLA layer");
            };
            let rows = mla.latent_rows(prompt.len())?.to_vec2::<f32>()?;
            let bytes: Vec<u8> = rows
                .iter()
                .flatten()
                .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
                .collect();
            let stem = format!("{KV_DUMP_DIR}/l{layer}_{name}");
            std::fs::write(format!("{stem}.f16"), bytes)?;
            std::fs::write(
                format!("{stem}.json"),
                format!(
                    "{{\"layer\": {layer}, \"prompt\": \"{name}\", \"tokens\": {}, \"dim\": {LATENT_DIM}, \"dtype\": \"f16\", \"file\": \"l{layer}_{name}.f16\"}}\n",
                    prompt.len()
                ),
            )?;
        }
        println!(
            "kv dump {name}: {} tokens of layers {KV_DUMP_LAYERS:?} in {KV_DUMP_DIR}",
            prompt.len()
        );
    }
    r.barrier.wait();
    Ok(())
}

// log2 of the KL ratio per extra bit between two int formats of `rows` (name, answer-step KL), 2.0 if KL goes as error^2.
fn bits_slope(rows: &[(String, usize, f64)], from: &str, to: &str, bits: f64) -> Option<f64> {
    let kl = |name: &str| rows.iter().find(|(n, ..)| n == name).map(|r| r.2);
    Some((kl(from)? / kl(to)?).log2() / bits)
}

// Real-weight bit-width study: for every gate prompt, the real I8G64 kernel (a cross-check of the fake quantization), fake
// quantization of the latents as they are written (prefill and decode) at several widths and formats, and two f16 repeats
// (yardsticks that must have KL 0), all fed the tokens of the f16 greedy run. Prints KL(f16 || spec) and top-1 over the
// answer steps and over all steps, then a Markdown table against the gate and the KL slope per bit. Asserts nothing.
fn kv_bits(r: &Rank<'_>, prompts: &[(String, Vec<u32>)]) -> anyhow::Result<()> {
    for (name, prompt) in prompts
        .iter()
        .filter(|(name, _)| KV_DUMP_PROMPTS.contains(&name.as_str()))
    {
        kv_dump(r, name, prompt)?;
    }
    let sims = KV_BITS_SPECS
        .iter()
        .map(|s| s.parse::<SimFormat>().map_err(anyhow::Error::msg))
        .collect::<anyhow::Result<Vec<_>>>()?;
    let f16 = Glm5NextKvFormat::F16;
    let i8g64 = Glm5NextKvFormat::I8G64;
    let mut specs: Vec<(String, usize, CacheSpec<'static>, Decode)> = vec![(
        "real i8g64 kernel".to_string(),
        i8g64.token_bytes(),
        CacheSpec::Uniform(i8g64),
        Decode::Graph,
    )];
    for sim in sims {
        specs.push((
            format!("sim {sim}"),
            sim.token_bytes(),
            CacheSpec::Sim(sim),
            Decode::Eager,
        ));
    }
    specs.push((
        "f16 repeat (graph)".to_string(),
        f16.token_bytes(),
        CacheSpec::Uniform(f16),
        Decode::Graph,
    ));
    specs.push((
        "f16 repeat (eager)".to_string(),
        f16.token_bytes(),
        CacheSpec::Uniform(f16),
        Decode::Eager,
    ));
    let mut totals: Vec<(Divergence, Divergence)> =
        specs.iter().map(|_| Default::default()).collect();
    for (name, prompt) in prompts {
        let reference = kv_trace(
            r,
            prompt,
            CacheSpec::Uniform(f16),
            Decode::Graph,
            Drive::Greedy,
        )?;
        let forced = Drive::Forced(&reference.ids);
        let answer = answer_steps(&reference.ids, &r.hf.eos_token_ids);
        for ((label, _, spec, mode), (answers, all)) in specs.iter().zip(totals.iter_mut()) {
            let run = kv_trace(r, prompt, *spec, *mode, forced)?;
            if r.rank == 0 {
                let a = Divergence::between(&reference, &run, 0..answer);
                let d = Divergence::between(&reference, &run, 0..KV_GATE_NEW_TOKENS);
                println!(
                    "kv bits {name} ({answer} answer steps) {label}: answer steps {}; all steps {}",
                    a.summary(),
                    d.summary()
                );
                answers.merge(&a);
                all.merge(&d);
            }
        }
        r.barrier.wait();
    }
    if r.rank != 0 {
        return Ok(());
    }
    println!(
        "bytes per token per layer: elements at their width, plus the scales (f16 per group of 64: 16 B; e4m3: one UE8M0 byte per group: 8 B), plus the pooled index key (64 B); f16 is 1024 + 64"
    );
    println!("| spec | bytes/token/layer | answer-step mean KL | p99 | max | top-1 | gate (KL < {KV_GATE_MEAN_KL:.0e}, top-1 >= {KV_GATE_TOP1}) | all-step mean KL | all-step top-1 |");
    println!("|---|---|---|---|---|---|---|---|---|");
    let mut means = Vec::new();
    for ((label, bytes, _, _), (answers, all)) in specs.iter().zip(&totals) {
        let pass = answers.mean() < KV_GATE_MEAN_KL && answers.top1() >= KV_GATE_TOP1;
        println!(
            "| {label} | {bytes} | {:.3e} | {:.3e} | {:.3e} | {}/{} | {} | {:.3e} | {}/{} |",
            answers.mean(),
            answers.percentile(KV_GATE_PERCENTILE),
            answers.max(),
            answers.agree,
            answers.kl.len(),
            if pass { "pass" } else { "fail" },
            all.mean(),
            all.agree,
            all.kl.len()
        );
        means.push((
            label.trim_start_matches("sim ").to_string(),
            *bytes,
            answers.mean(),
        ));
    }
    for (from, to, bits) in [
        ("int8g64", "int9g64", 1.0),
        ("int9g64", "int10g64", 1.0),
        ("int10g64", "int12g64", 2.0),
        ("int8g64", "int10g64", 2.0),
    ] {
        if let Some(slope) = bits_slope(&means, from, to, bits) {
            println!("answer-step KL slope {from} -> {to}: {slope:.2} bits of KL per extra bit (2.0 if KL goes as the squared error)");
        }
    }
    Ok(())
}

#[test]
#[ignore]
fn glm5_next_hf_tp8_kv_bits() -> anyhow::Result<()> {
    if !Path::new(HF_DIR).join(HF_INDEX_FILE).exists() {
        return Ok(());
    }
    let tokenizer = tokenizer()?;
    let Some((_, prompts)) = kv_gate_inputs(&tokenizer)? else {
        return Ok(());
    };
    run_tp8(|r| kv_bits(r, &prompts))
}

fn profiler(on: bool) -> anyhow::Result<()> {
    use candle_core::cuda_backend::cudarc::driver::sys;
    // Safety: called with this rank's context current, while its stream is idle.
    let result = unsafe {
        if on {
            sys::cuProfilerStart()
        } else {
            sys::cuProfilerStop()
        }
    };
    result.result().map_err(candle_core::Error::wrap)?;
    Ok(())
}

// Graph decode windows of 1 and 8 rows at 1K tokens between cuProfilerStart and cuProfilerStop, for
// `nsys profile --capture-range=cudaProfilerApi --cuda-graph-trace=node`; every rank is idle at both calls.
#[test]
#[ignore]
fn glm5_next_hf_tp8_decode_profile() -> anyhow::Result<()> {
    if !Path::new(HF_DIR).join(HF_INDEX_FILE).exists() {
        return Ok(());
    }
    let tokenizer = tokenizer()?;
    let Some(texts) = bench_texts(&tokenizer)? else {
        println!("set {BENCH_PROMPT_DIR_ENV} to a directory of prompt texts");
        return Ok(());
    };
    run_tp8(|r| {
        let mut primed = Vec::with_capacity(PROFILE_BATCHES.len());
        for batch in PROFILE_BATCHES {
            let mut p = prime(r, &texts, batch, PROFILE_CONTEXT, Glm5NextKvFormat::F16)?;
            decode_steps(r, &mut p, PROFILE_WARM_STEPS)?;
            primed.push(p);
        }
        r.dev.synchronize()?;
        r.barrier.wait();
        profiler(true)?;
        r.barrier.wait();
        for p in &mut primed {
            let step_ms = decode_steps(r, p, PROFILE_STEPS)?;
            r.dev.synchronize()?;
            if r.rank == 0 {
                println!(
                    "profile batch {}: median {:.2} ms, steps {:?}",
                    p.batch,
                    median(&step_ms),
                    step_ms
                        .iter()
                        .map(|t| (t * 100.0).round() / 100.0)
                        .collect::<Vec<_>>()
                );
            }
            r.barrier.wait();
            std::thread::sleep(PROFILE_GAP);
        }
        r.dev.synchronize()?;
        r.barrier.wait();
        profiler(false)?;
        r.barrier.wait();
        Ok(())
    })
}
