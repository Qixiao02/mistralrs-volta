use anyhow::{ensure, Context, Result};
use candle_core::Tensor;
use serde_json::{json, Value};

use super::{f32_bytes, flat, load_model, sha, Loaded, RunConfig, CACHE_HEADROOM, TOKEN_STRIDE};
use crate::models::deepseek41::{
    config::SegmentSpec,
    metrics::{logit_metrics, vector_metrics},
    model::{LogitRows, SegmentInput},
    state::SeqState,
};

mod chunk_compare;
mod interleave;
mod prefix_probe;
mod serving_drift;

pub(super) const ENV: &str = "DSV41_TEST_CED_CHECK";
const CHUNK_COMPARE_ENV: &str = "DSV41_TEST_CED_CHUNK_COMPARE";
const CONTINUATION: usize = 64;
const TAIL_ROWS: usize = 128;
const CHUNK: usize = 513;

pub(super) fn chunk_compare_enabled() -> bool {
    std::env::var_os(ENV).is_some() && std::env::var(CHUNK_COMPARE_ENV).as_deref() == Ok("1")
}

pub(super) fn prefix_probe_enabled() -> bool {
    prefix_probe::enabled()
}

pub(super) fn serving_drift_enabled() -> bool {
    serving_drift::enabled()
}

fn compare(actual: &Tensor, reference: &Tensor, hashes: &mut Vec<String>) -> Result<Value> {
    let vocab = actual.dim(1)?;
    let actual = flat(actual)?;
    let reference = flat(reference)?;
    ensure!(
        actual
            .iter()
            .chain(&reference)
            .all(|value| value.is_finite()),
        "nonfinite CED comparison logits"
    );
    hashes.push(sha(&f32_bytes(&actual)));
    hashes.push(sha(&f32_bytes(&reference)));
    let metrics = logit_metrics(&actual, &reference, vocab);
    let max_kl = actual
        .chunks_exact(vocab)
        .zip(reference.chunks_exact(vocab))
        .map(|(a, b)| logit_metrics(a, b, vocab).mean_kl)
        .fold(0.0, f64::max);
    Ok(json!({
        "rows": actual.len() / vocab,
        "mean_kl": metrics.mean_kl,
        "max_kl": max_kl,
        "top1_agreement": metrics.top1_agreement,
        "relative_l2": metrics.rel_l2,
        "legacy_g2_pass": metrics.passes_g2()
    }))
}

fn cache_metrics(cone: &SeqState, full: &SeqState) -> Result<Value> {
    ensure!(
        cone.position == full.position && cone.ngram_history == full.ngram_history,
        "CED host sequence state differs"
    );
    let mut windows = Vec::new();
    for (layer, want) in &full.windows {
        let got = &cone.windows[layer];
        ensure!(
            (got.seen(), got.valid()) == (want.seen(), want.valid()),
            "CED window position differs at layer {layer}"
        );
        let actual = flat(got.buffer())?;
        let reference = flat(want.buffer())?;
        let error = vector_metrics(&actual, &reference);
        let bit_exact = actual
            .iter()
            .zip(&reference)
            .all(|(a, b)| a.to_bits() == b.to_bits());
        windows.push(json!({"layer":layer,"relative_l2":error.rel_l2,"bit_exact":bit_exact}));
    }
    let mut sources = Vec::new();
    for (layer, want) in &full.sources {
        let got = &cone.sources[layer];
        ensure!(
            (got.pushed, got.pending(), got.kv.len(), got.index_k.len())
                == (
                    want.pushed,
                    want.pending(),
                    want.kv.len(),
                    want.index_k.len()
                ),
            "CED compressed position differs at layer {layer}"
        );
        let compare = |actual: &Tensor, reference: &Tensor| -> Result<(f64, bool)> {
            let actual = flat(actual)?;
            let reference = flat(reference)?;
            let l2 = vector_metrics(&actual, &reference).rel_l2;
            let exact = actual
                .iter()
                .zip(&reference)
                .all(|(a, b)| a.to_bits() == b.to_bits());
            Ok((l2, exact))
        };
        let (kv, kv_exact) = compare(&got.kv.view()?, &want.kv.view()?)?;
        let (keys, keys_exact) = compare(&got.index_k.view()?, &want.index_k.view()?)?;
        sources.push(
            json!({"layer":layer,"kv_relative_l2":kv,"keys_relative_l2":keys,
            "kv_bit_exact":kv_exact,"keys_bit_exact":keys_exact}),
        );
    }
    Ok(json!({"position":cone.position,"windows":windows,"sources":sources}))
}

pub(super) fn run(rank: usize, run: &RunConfig, id: mistralrs_quant::Id) -> Result<()> {
    if interleave::enabled() {
        return interleave::run(rank, run, id);
    }
    if serving_drift_enabled() {
        return serving_drift::run(rank, run, id);
    }
    if prefix_probe_enabled() {
        return prefix_probe::run(rank, run, id);
    }
    if chunk_compare_enabled() {
        return chunk_compare::run(rank, run, id);
    }
    let Loaded { model, config, .. } = load_model(rank, run, id, |cfg| {
        SegmentSpec::whole(cfg.num_hidden_layers)
    })?;
    let prompt = run.prompt(config.vocab_size)?;
    ensure!(
        prompt.len() >= TAIL_ROWS,
        "CED diagnostic needs a long prompt"
    );
    let capacity = prompt.len() + CONTINUATION + CACHE_HEADROOM;
    let (mut full, mut cone) = (model.new_state(capacity)?, model.new_state(capacity)?);
    let mut hashes = Vec::new();
    let mut checks = Vec::new();
    for tail in [TAIL_ROWS, 1] {
        full.reset();
        cone.reset();
        let mut parts = Vec::new();
        for (index, ids) in prompt.chunks(CHUNK).enumerate() {
            let start = index * CHUNK;
            let end = start + ids.len();
            let retained = start.max(prompt.len() - tail);
            let output = model.forward_prefill(
                SegmentInput {
                    start,
                    tokens: Some(ids),
                    stream: None,
                },
                None,
                if retained < end && tail == 1 {
                    LogitRows::Last
                } else if retained < end {
                    LogitRows::All
                } else {
                    LogitRows::None
                },
                &mut full,
            )?;
            if retained < end {
                let logits = output.logits.context("FULL logits missing")?;
                parts.push(if tail == 1 {
                    logits
                } else {
                    logits.narrow(0, retained - start, end - retained)?
                });
            }
        }
        let got = model.prefill_head_only(&prompt, CHUNK, tail, &mut cone)?;
        ensure!(got.positions == (prompt.len() - tail..prompt.len()));
        let prefill = compare(&got.logits, &Tensor::cat(&parts, 0)?, &mut hashes)?;
        let state_at_prefill = cache_metrics(&cone, &full)?;
        let mut continuation = Vec::new();
        for step in 0..CONTINUATION {
            let start = prompt.len() + step;
            let ids = [((start * TOKEN_STRIDE) % config.vocab_size) as u32];
            let input = || SegmentInput {
                start,
                tokens: Some(&ids),
                stream: None,
            };
            let got = model.forward(input(), LogitRows::Last, &mut cone)?;
            let want = model.forward(input(), LogitRows::Last, &mut full)?;
            continuation.push(compare(
                &got.logits.context("CED continuation logits missing")?,
                &want.logits.context("FULL continuation logits missing")?,
                &mut hashes,
            )?);
        }
        checks.push(json!({
            "tail":tail,"prefill":prefill,"teacher_forced":continuation,
            "state_at_prefill":state_at_prefill,"state_at_end":cache_metrics(&cone,&full)?,
            "source20_rows":got.diagnostics.source20_rows,
            "source20_query_rows":got.diagnostics.source20_query_rows,
            "decoder_query_rows":got.diagnostics.source20_query_rows + got.diagnostics.decoder.iter().map(|span|span.queries.len()).sum::<usize>(),
            "graph_executed":cone.decode.executed_graph(),
            "quality_accepted":false
        }));
    }
    let dir = run.output.join(format!("rank{rank}"));
    std::fs::create_dir_all(&dir)?;
    serde_json::to_writer_pretty(
        std::fs::File::create(dir.join("report.json"))?,
        &json!({"rank":rank,"world":run.world,"layers":model.spec.layers().len(),"checks":checks,"hashes":hashes}),
    )?;
    Ok(())
}
