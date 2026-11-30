use std::{io::BufWriter, path::Path};

use anyhow::{ensure, Context, Result};
use candle_core::Tensor;
use serde::Deserialize;
use serde_json::{json, Value};

use super::{
    chunk_compare::Cache, flat, load_model, sha, Loaded, RunConfig, SegmentSpec, SeqState,
    CACHE_HEADROOM,
};
use crate::models::deepseek41::{
    fast::{DecodeMode, Observe},
    metrics::logit_metrics,
    model::{Deepseek41Model, LogitRows, SegmentInput},
    prefill_probe,
    rank_run::{argmax, f32_bytes},
};

const ENV: &str = "DSV41_TEST_CED_SERVING_DRIFT";
const REFERENCE: usize = 3072;
const CANDIDATE: usize = 4096;
const PREDICTIONS: usize = 256;
const TRACE_ENV: &str = "DSV41_TEST_CED_SERVING_TRACE";
const EXPECTED: [(&str, usize, &str, &str); 3] = [
    (
        "div8k-code",
        6762,
        "d39bb5dd42f8190740121644b87c859c32e1455df93de71763eca7508819be14",
        "9a059152dd3fa38878e7e16899c95e0ab35c314c8f5796e06e7f17dbb98d6db2",
    ),
    (
        "div8k-mixed",
        8570,
        "95569e1afdcea9242d9cdbcc7187ce4f19b24b093ebd6001de7f1f95925d30ed",
        "049d6cb9bfc0f26b16e16f10a1b02d2addb38346e1ea646f69a757a2ea402fea",
    ),
    (
        "div16k-code",
        17427,
        "ec2d1696afa290fef437c2bf8c9cf25719ed117ece148b658dfdfbcdb49470a8",
        "04b0d2647c03edd2a113b8d175305ed6d7ad3b8bcfbcec4e9bbf5cfaeac40600",
    ),
];

#[derive(Deserialize)]
struct Prompts {
    cases: Vec<Prompt>,
}

#[derive(Deserialize)]
struct Prompt {
    label: String,
    request_sha256: String,
    tokens: Vec<u32>,
}

impl Prompt {
    fn hash(&self) -> String {
        sha(&self
            .tokens
            .iter()
            .flat_map(|id| id.to_le_bytes())
            .collect::<Vec<_>>())
    }
}

struct Case<'a> {
    model: &'a Deepseek41Model,
    prompt: &'a Prompt,
    directory: &'a Path,
    rank: usize,
    world: usize,
    predictions: usize,
    trace: bool,
}

struct Reference {
    rows: Vec<Vec<f32>>,
    tokens: Vec<u32>,
    cache: Cache,
}

pub(super) fn enabled() -> bool {
    std::env::var_os(super::ENV).is_some() && std::env::var(ENV).as_deref() == Ok("1")
}

impl Case<'_> {
    fn prefill(&self, leg: &str, chunk: usize, state: &mut SeqState) -> Result<Tensor> {
        state.reset();
        let mut run = || {
            self.model
                .prefill_head_only(&self.prompt.tokens, chunk, 1, state)
        };
        let output = if self.trace {
            let (output, records) = prefill_probe::capture_serving_drift(run)?;
            ensure!(!records.is_empty(), "no serving drift operator records");
            serde_json::to_writer(
                BufWriter::new(std::fs::File::create(
                    self.directory.join(format!("row-probe-{leg}.json")),
                )?),
                &json!({
                    "rank": self.rank, "world": self.world, "leg": leg, "chunk": chunk,
                    "prompt_rows": self.prompt.tokens.len(), "prompt_sha256": self.prompt.hash(),
                    "label": self.prompt.label, "records": records,
                }),
            )?;
            output
        } else {
            run()?
        };
        ensure!(output.positions == (self.prompt.tokens.len() - 1..self.prompt.tokens.len()));
        ensure!(output.diagnostics.source20_rows == self.prompt.tokens.len());
        Ok(output.logits)
    }

    fn next(&self, step: usize, token: u32, state: &mut SeqState) -> Result<Tensor> {
        self.model
            .forward(
                SegmentInput {
                    start: self.prompt.tokens.len() + step,
                    tokens: Some(std::slice::from_ref(&token)),
                    stream: None,
                },
                LogitRows::Last,
                state,
            )?
            .logits
            .context("no continuation logits")
    }

    fn reference(&self, state: &mut SeqState) -> Result<Reference> {
        let mut logits = self.prefill("a", REFERENCE, state)?;
        let cache = Cache::read(state)?;
        let mut rows = Vec::with_capacity(self.predictions);
        let mut tokens = Vec::with_capacity(self.predictions);
        for step in 0..self.predictions {
            let row = finite_row(&logits)?;
            let token = argmax(&row);
            tokens.push(token);
            rows.push(row);
            if step + 1 < self.predictions {
                logits = self.next(step, token, state)?;
            }
        }
        Ok(Reference {
            rows,
            tokens,
            cache,
        })
    }

    fn replay(
        &self,
        leg: &str,
        chunk: usize,
        state: &mut SeqState,
        reference: &Reference,
        hashes: &mut Vec<String>,
    ) -> Result<Value> {
        let mut logits = self.prefill(leg, chunk, state)?;
        let cache = Cache::read(state)?.compare(&reference.cache)?;
        let mut metrics = Vec::with_capacity(self.predictions);
        let mut first = None;
        let mut first_logit_drift = None;
        for (step, want) in reference.rows.iter().enumerate() {
            let got = finite_row(&logits)?;
            ensure!(got.len() == want.len(), "logit width differs");
            let actual = argmax(&got);
            let expected = reference.tokens[step];
            let digest = sha(&f32_bytes(&got));
            let reference_digest = sha(&f32_bytes(want));
            let exact = digest == reference_digest;
            if !exact && first_logit_drift.is_none() {
                first_logit_drift = Some(step);
            }
            hashes.push(digest.clone());
            hashes.push(reference_digest.clone());
            let diff = logit_metrics(&got, want, want.len());
            let entry = json!({
                "step": step, "reference_token": expected, "candidate_token": actual,
                "bit_exact": exact, "kl": diff.mean_kl, "relative_l2": diff.rel_l2,
                "reference_margin": margin(want, expected), "candidate_margin": margin(&got, actual),
            });
            if actual != expected && first.is_none() {
                first = Some(entry.clone());
            }
            metrics.push(entry);
            if step + 1 < self.predictions {
                logits = self.next(step, expected, state)?;
            }
        }
        Ok(json!({
            "chunk": chunk, "first_generated_divergence": first,
            "first_logit_drift_step": first_logit_drift, "metrics": metrics,
            "cache_at_prefill": cache,
        }))
    }
}

fn finite_row(logits: &Tensor) -> Result<Vec<f32>> {
    ensure!(
        logits.dim(0)? == 1,
        "serving fixture expected last-row logits"
    );
    let row = flat(logits)?;
    ensure!(
        row.iter().all(|v| v.is_finite()),
        "nonfinite serving drift logits"
    );
    Ok(row)
}

fn margin(row: &[f32], winner: u32) -> f32 {
    let winner = winner as usize;
    row[winner]
        - row
            .iter()
            .enumerate()
            .filter_map(|(id, &value)| (id != winner).then_some(value))
            .fold(f32::NEG_INFINITY, f32::max)
}

pub(super) fn run(rank: usize, run: &RunConfig, id: mistralrs_quant::Id) -> Result<()> {
    ensure!(run.world == 4 && run.decode_mode == DecodeMode::Eager && run.observe == Observe::Off);
    let predictions = run.decode_steps.saturating_add(1);
    ensure!(
        [1, PREDICTIONS].contains(&predictions),
        "invalid serving drift length"
    );
    let trace = match std::env::var(TRACE_ENV).as_deref() {
        Ok("0") => false,
        Ok("1") | Err(std::env::VarError::NotPresent) => true,
        _ => anyhow::bail!("invalid {TRACE_ENV}"),
    };
    let prompts: Prompts = serde_json::from_reader(std::fs::File::open(
        run.tokens
            .as_ref()
            .context("serving drift fixture needs frozen JSON token arrays")?,
    )?)?;
    ensure!(prompts.cases.len() == EXPECTED.len());
    for (prompt, (label, rows, request_hash, ids_hash)) in prompts.cases.iter().zip(EXPECTED) {
        ensure!(
            prompt.label == label
                && prompt.tokens.len() == rows
                && prompt.request_sha256 == request_hash
                && prompt.hash() == ids_hash,
            "served prompt identity differs for {label}"
        );
    }
    let Loaded { model, config, .. } = load_model(rank, run, id, |cfg| {
        SegmentSpec::whole(cfg.num_hidden_layers)
    })?;
    ensure!(model.prefill_row_plan(0, REFERENCE)?.is_some());
    let mut checks = Vec::with_capacity(prompts.cases.len());
    let mut hashes = Vec::new();
    for prompt in &prompts.cases {
        ensure!(prompt
            .tokens
            .iter()
            .all(|&token| (token as usize) < config.vocab_size));
        let directory = run.output.join(&prompt.label).join(format!("rank{rank}"));
        std::fs::create_dir_all(&directory)?;
        let case = Case {
            model: &model,
            prompt,
            directory: &directory,
            rank,
            world: run.world,
            predictions,
            trace,
        };
        let mut state = model.new_state(prompt.tokens.len() + predictions + CACHE_HEADROOM)?;
        let reference = case.reference(&mut state)?;
        let aa = case.replay("a_repeat", REFERENCE, &mut state, &reference, &mut hashes)?;
        let ab = case.replay("b", CANDIDATE, &mut state, &reference, &mut hashes)?;
        checks.push(json!({
            "label": prompt.label, "prompt_rows": prompt.tokens.len(), "prompt_sha256": prompt.hash(),
            "request_sha256": prompt.request_sha256, "reference_tokens": reference.tokens,
            "reference_is_greedy": true, "replays_use_reference_tokens": true, "aa": aa, "ab": ab,
        }));
    }
    let dir = run.output.join(format!("rank{rank}"));
    std::fs::create_dir_all(&dir)?;
    serde_json::to_writer(
        BufWriter::new(std::fs::File::create(dir.join("report.json"))?),
        &json!({"rank": rank, "world": run.world, "layers": model.spec.layers().len(),
                "predictions": predictions, "trace": trace, "checks": checks, "hashes": hashes}),
    )?;
    Ok(())
}
