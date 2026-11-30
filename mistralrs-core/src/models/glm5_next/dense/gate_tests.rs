//! The 8-bit dense gate on the HF NVFP4 checkpoint (TP8 on GPUs 0-7, one process a run). A `reference` run with f16
//! dense weights leaves its greedy answers and a yardstick in a file; `compare` runs, each a cold start under its own
//! `GLM5_TUNING`, are fed the same tokens and judged against it.

use std::{
    path::{Path, PathBuf},
    str::FromStr,
    sync::{Arc, Barrier},
    time::Instant,
};

use candle_core::{DType, Device, Tensor, D};
use mistralrs_quant::{Comm, Id};
use tokenizers::Tokenizer;

use super::gate::{
    answer_steps, gate_limits, gate_verdict, prompt_hash, Divergence, GatePrompt, GateReference,
    Trace, Yardstick,
};
use crate::models::glm5_next::{
    config::Glm5NextHfConfig,
    hf_weights::{Glm5NextHfCheckpoint, HF_INDEX_FILE},
    tuning::{set_glm5_next_tuning, DenseW8, Glm5NextTuning},
    Glm5NextKvFormat, Glm5NextModel,
};

const HF_DIR: &str = "/models/GLM-5.3-Flash-NVFP4-caca4e6a";
const TP_WORLD: usize = 8;
/// The reference file a `reference` run writes and `compare` runs read.
const GATE_FILE_ENV: &str = "GLM5_DENSE_GATE_FILE";
/// `reference` or `compare`.
const GATE_RUN_ENV: &str = "GLM5_DENSE_GATE_RUN";
// A directory of text files for the long prompts, the one the other real-weight tests take.
const PROMPT_DIR_ENV: &str = "GLM5_BENCH_PROMPT_DIR";
const NEW_TOKENS: usize = 64;
const CACHE_ROOM: usize = 64;
const PROMPT: &str = "[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>What is the capital of France? Answer with one word, then name one famous museum there.<|assistant|><think></think>";
const LIST_HEAD: &str =
    "[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>Here is a list of numbers: ";
const LIST_TAIL: &str = ". Ignore the list. What is the capital of France? Answer with one word, then name one famous museum there.<|assistant|><think></think>";
// The shorter list decodes across 2052 tokens, where the MLA layers turn sparse.
const LIST_TOKENS: [usize; 2] = [2036, 8192];
const MAX_LIST_NUMBERS: usize = 16_384;
const TEXT_HEAD: &str = "[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>";
const TEXT_TAIL: &str =
    "\n\nWrite a detailed summary of the text above.<|assistant|><think></think>";
const TEXT_TOKENS: [usize; 2] = [4 << 10, 16 << 10];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GateRun {
    Reference,
    Compare,
}

impl FromStr for GateRun {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim() {
            "reference" => Ok(Self::Reference),
            "compare" => Ok(Self::Compare),
            other => Err(format!(
                "{GATE_RUN_ENV} takes reference or compare, got `{other}`"
            )),
        }
    }
}

struct GateEnv {
    file: PathBuf,
    run: GateRun,
    tuning: Glm5NextTuning,
    prompt_dir: Option<PathBuf>,
}

impl GateEnv {
    fn from_env() -> anyhow::Result<Self> {
        let file = std::env::var_os(GATE_FILE_ENV)
            .map(PathBuf::from)
            .ok_or_else(|| anyhow::anyhow!("set {GATE_FILE_ENV} to the reference file"))?;
        let run: GateRun = std::env::var(GATE_RUN_ENV)
            .map_err(|e| anyhow::anyhow!("{GATE_RUN_ENV}: {e}"))?
            .parse()
            .map_err(anyhow::Error::msg)?;
        let tuning = Glm5NextTuning::from_env().map_err(anyhow::Error::msg)?;
        anyhow::ensure!(
            run == GateRun::Compare || tuning.dense_w8 == DenseW8::Off,
            "the reference run takes f16 dense weights, not dense_w8={}",
            tuning.dense_w8
        );
        Ok(Self {
            file,
            run,
            tuning,
            prompt_dir: std::env::var_os(PROMPT_DIR_ENV).map(PathBuf::from),
        })
    }
}

fn encode(tokenizer: &Tokenizer, text: &str) -> anyhow::Result<Vec<u32>> {
    Ok(tokenizer
        .encode(text, false)
        .map_err(anyhow::Error::msg)?
        .get_ids()
        .to_vec())
}

// The shortest number list that makes the list prompt at least `tokens` tokens.
fn list_prompt(tokenizer: &Tokenizer, tokens: usize) -> anyhow::Result<Vec<u32>> {
    let ids = |n: usize| {
        let list = (1..=n).map(|i| i.to_string()).collect::<Vec<_>>();
        encode(
            tokenizer,
            &format!("{LIST_HEAD}{}{LIST_TAIL}", list.join(", ")),
        )
    };
    let (mut lo, mut hi) = (0, MAX_LIST_NUMBERS);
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

// A chat question, two number lists, and with a prompt directory summaries of its texts cut at 4K and 16K tokens.
fn gate_prompts(
    tokenizer: &Tokenizer,
    prompt_dir: Option<&Path>,
) -> anyhow::Result<Vec<(String, Vec<u32>)>> {
    let mut prompts = vec![("short".to_string(), encode(tokenizer, PROMPT)?)];
    for tokens in LIST_TOKENS {
        prompts.push((
            format!("list{}k", tokens >> 10),
            list_prompt(tokenizer, tokens)?,
        ));
    }
    let Some(dir) = prompt_dir else {
        return Ok(prompts);
    };
    let mut paths: Vec<_> = std::fs::read_dir(dir)?
        .map(|e| e.map(|e| e.path()))
        .collect::<Result<_, _>>()?;
    paths.sort();
    anyhow::ensure!(!paths.is_empty(), "{} holds no prompt text", dir.display());
    let head = encode(tokenizer, TEXT_HEAD)?;
    let tail = encode(tokenizer, TEXT_TAIL)?;
    for (index, target) in TEXT_TOKENS.into_iter().enumerate() {
        let path = &paths[index % paths.len()];
        // The texts are byte-truncated, so the last character may be cut.
        let text = encode(tokenizer, &String::from_utf8_lossy(&std::fs::read(path)?))?;
        anyhow::ensure!(!text.is_empty(), "{} has no tokens", path.display());
        let mut ids = head.clone();
        ids.extend(
            text.iter()
                .cycle()
                .take(target - head.len() - tail.len())
                .copied(),
        );
        ids.extend_from_slice(&tail);
        prompts.push((format!("text{}k", target >> 10), ids));
    }
    Ok(prompts)
}

// One TP rank of the whole checkpoint, loaded and synchronized with the others.
struct Rank<'a> {
    rank: usize,
    dev: Device,
    model: Glm5NextModel,
    barrier: &'a Barrier,
    hf: &'a Glm5NextHfConfig,
}

// Loads the checkpoint at TP8 on GPUs 0-7, one thread per rank, with the embedding table in host memory, and runs
// `work` on every rank.
fn run_tp8<F>(work: F) -> anyhow::Result<()>
where
    F: Fn(&Rank<'_>) -> anyhow::Result<()> + Sync,
{
    mistralrs_quant::v100_set_enabled(true);
    let ckpt = Glm5NextHfCheckpoint::open(Path::new(HF_DIR))?;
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
                                let started = Instant::now();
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
                                    println!("load {:.1} s", started.elapsed().as_secs_f64());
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

fn log_probs(logits: &Tensor) -> candle_core::Result<Tensor> {
    let flat = logits.flatten_all()?.to_dtype(DType::F32)?;
    candle_nn::ops::log_softmax(&flat, D::Minus1)
}

// Prefills `prompt` into a fresh cache of `format`, then takes NEW_TOKENS steps on decode graphs. Each step is fed the
// token `forced` names, or without one its own greedy pick; rank 0 keeps the log-probabilities.
fn trace(
    r: &Rank<'_>,
    prompt: &[u32],
    format: Glm5NextKvFormat,
    forced: Option<&[u32]>,
) -> anyhow::Result<Trace> {
    let capacity = prompt.len() + NEW_TOKENS + CACHE_ROOM;
    let mut cache = r.model.new_cache_with_capacity(capacity, format)?;
    let input = Tensor::new(prompt, &r.dev)?.unsqueeze(0)?;
    let mut logits = r.model.forward(&input, &mut cache)?;
    let mut trace = Trace::default();
    for step in 0..NEW_TOKENS {
        let lp = log_probs(&logits)?;
        let next = match forced {
            Some(ids) => ids[step],
            None => lp.argmax(D::Minus1)?.to_scalar::<u32>()?,
        };
        if r.rank == 0 {
            trace.logprobs.push(lp.to_vec1::<f32>()?);
        }
        trace.ids.push(next);
        if step + 1 < NEW_TOKENS {
            let input = Tensor::new(&[next], &r.dev)?.unsqueeze(0)?;
            logits = r.model.forward_graph(&input, &mut cache)?;
        }
    }
    Ok(trace)
}

// The greedy answers under the shipped int8 KV cache, and as the yardstick the same tokens through the f16 KV cache.
fn reference_run(r: &Rank<'_>, prompts: &[(String, Vec<u32>)], file: &Path) -> anyhow::Result<()> {
    let mut unit = Divergence::default();
    let mut kept = Vec::with_capacity(prompts.len());
    for (name, prompt) in prompts {
        let answer = trace(r, prompt, Glm5NextKvFormat::default(), None)?;
        let f16_kv = trace(r, prompt, Glm5NextKvFormat::F16, Some(&answer.ids))?;
        if r.rank == 0 {
            let steps = answer_steps(&answer.ids, &r.hf.eos_token_ids);
            let d = Divergence::between(&answer, &f16_kv, steps);
            println!(
                "dense gate reference {name} ({} prompt tokens, {steps} answer steps): int8 KV vs f16 KV {}",
                prompt.len(),
                d.summary()
            );
            unit.merge(&d);
            kept.push(GatePrompt {
                name: name.clone(),
                prompt_hash: prompt_hash(prompt),
                answer_steps: steps,
                trace: answer,
            });
        }
        r.barrier.wait();
    }
    if r.rank != 0 {
        return Ok(());
    }
    let yardstick = Yardstick::from(&unit);
    println!(
        "dense gate yardstick over {} answer steps: {}",
        unit.steps(),
        unit.summary()
    );
    GateReference {
        yardstick,
        prompts: kept,
    }
    .write(file)?;
    println!("dense gate reference written to {}", file.display());
    Ok(())
}

// The reference's tokens through this run's dense weights, judged over the answer steps against the yardstick.
fn compare_run(
    r: &Rank<'_>,
    prompts: &[(String, Vec<u32>)],
    reference: &GateReference,
    policy: DenseW8,
) -> anyhow::Result<()> {
    let mut measured = Divergence::default();
    for ((name, prompt), kept) in prompts.iter().zip(&reference.prompts) {
        let run = trace(
            r,
            prompt,
            Glm5NextKvFormat::default(),
            Some(&kept.trace.ids),
        )?;
        if r.rank == 0 {
            let d = Divergence::between(&kept.trace, &run, kept.answer_steps);
            println!(
                "dense gate dense_w8={policy} {name} ({} answer steps): {}",
                kept.answer_steps,
                d.summary()
            );
            measured.merge(&d);
        }
        r.barrier.wait();
    }
    if r.rank != 0 {
        return Ok(());
    }
    let unit = reference.yardstick;
    println!(
        "dense gate dense_w8={policy} over {} answer steps: {}; {:.2} yardsticks (int8 KV vs f16 KV: KL mean {:.3e}, top-1 {:.4}); limits {:?}",
        measured.steps(),
        measured.summary(),
        measured.mean() / unit.mean_kl,
        unit.mean_kl,
        unit.top1,
        gate_limits(policy, unit)
    );
    gate_verdict(policy, &measured, unit).map_err(anyhow::Error::msg)
}

// Run it once with GLM5_DENSE_GATE_RUN=reference (GLM5_TUNING unset or dense_w8=off), then once per arm with
// GLM5_DENSE_GATE_RUN=compare and GLM5_TUNING=dense_w8=head or dense_w8=all; a compare run with dense_w8=off reports
// what a second cold start alone moves and is not gated. Every run names the same GLM5_DENSE_GATE_FILE.
#[test]
#[ignore]
fn glm5_next_dense_w8_gate() -> anyhow::Result<()> {
    if !Path::new(HF_DIR).join(HF_INDEX_FILE).exists() {
        return Ok(());
    }
    let env = GateEnv::from_env()?;
    set_glm5_next_tuning(env.tuning).map_err(|rejected| {
        anyhow::anyhow!("this process already declared another tuning than {rejected}")
    })?;
    let tokenizer = Tokenizer::from_file(Path::new(HF_DIR).join("tokenizer.json"))
        .map_err(anyhow::Error::msg)?;
    let prompts = gate_prompts(&tokenizer, env.prompt_dir.as_deref())?;
    for (name, ids) in &prompts {
        println!("dense gate prompt {name}: {} tokens", ids.len());
    }
    println!("dense gate {:?} run under {}", env.run, env.tuning);
    match env.run {
        GateRun::Reference => run_tp8(|r| reference_run(r, &prompts, &env.file)),
        GateRun::Compare => {
            let reference = GateReference::read(&env.file)?;
            anyhow::ensure!(
                reference.prompts.len() == prompts.len()
                    && reference
                        .prompts
                        .iter()
                        .zip(&prompts)
                        .all(|(kept, (name, ids))| {
                            kept.name == *name && kept.prompt_hash == prompt_hash(ids)
                        }),
                "{} was written for other prompts",
                env.file.display()
            );
            run_tp8(|r| compare_run(r, &prompts, &reference, env.tuning.dense_w8))
        }
    }
}
