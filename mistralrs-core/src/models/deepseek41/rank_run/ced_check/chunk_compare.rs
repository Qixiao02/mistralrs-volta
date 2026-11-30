use std::collections::BTreeMap;

use anyhow::{ensure, Context, Result};
use candle_core::{Device, Tensor};
use serde_json::{json, Value};

use super::{
    compare, flat, load_model, Loaded, RunConfig, SegmentSpec, SeqState, CACHE_HEADROOM,
    CONTINUATION, TAIL_ROWS, TOKEN_STRIDE,
};
use crate::models::deepseek41::{
    fast::DecodeMode,
    metrics::vector_metrics,
    model::{Deepseek41Model, LogitRows, SegmentInput},
};

const REFERENCE_CHUNK: usize = 2048;
const CANDIDATE_CHUNK: usize = 3072;

struct Window {
    seen: usize,
    valid: usize,
    kv: Tensor,
}

struct Source {
    pushed: usize,
    pending: usize,
    kv: Tensor,
    keys: Tensor,
}

pub(super) struct Cache {
    position: usize,
    history: Vec<u32>,
    windows: BTreeMap<usize, Window>,
    sources: BTreeMap<usize, Source>,
}

impl Cache {
    pub(super) fn read(state: &SeqState) -> Result<Self> {
        let windows = state
            .windows
            .iter()
            .map(|(&layer, ring)| {
                Ok((
                    layer,
                    Window {
                        seen: ring.seen(),
                        valid: ring.valid(),
                        kv: ring.buffer().to_device(&Device::Cpu)?,
                    },
                ))
            })
            .collect::<Result<_>>()?;
        let sources = state
            .sources
            .iter()
            .map(|(&layer, source)| {
                Ok((
                    layer,
                    Source {
                        pushed: source.pushed,
                        pending: source.pending(),
                        kv: source.kv.view()?.to_device(&Device::Cpu)?,
                        keys: source.index_k.view()?.to_device(&Device::Cpu)?,
                    },
                ))
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            position: state.position,
            history: state.ngram_history.clone(),
            windows,
            sources,
        })
    }

    pub(super) fn compare(&self, reference: &Self) -> Result<Value> {
        ensure!(
            self.position == reference.position
                && self.history == reference.history
                && self.windows.keys().eq(reference.windows.keys())
                && self.sources.keys().eq(reference.sources.keys()),
            "CED chunk comparison cache metadata differs"
        );
        let mut windows = Vec::new();
        let mut sources = Vec::new();
        let mut first_window_drift = None;
        let mut first_source_drift = None;
        for (&layer, got) in &self.windows {
            let want = &reference.windows[&layer];
            ensure!(
                (got.seen, got.valid) == (want.seen, want.valid),
                "CED window coverage differs at layer {layer}"
            );
            let (relative_l2, exact) = tensor_metrics(&got.kv, &want.kv)?;
            if !exact {
                first_window_drift.get_or_insert(layer);
            }
            windows.push(json!({
                "layer":layer,"relative_l2":relative_l2,"bit_exact":exact,
            }));
        }
        for (&layer, got) in &self.sources {
            let want = &reference.sources[&layer];
            ensure!(
                (got.pushed, got.pending) == (want.pushed, want.pending),
                "CED source coverage differs at layer {layer}"
            );
            let (kv_l2, kv_exact) = tensor_metrics(&got.kv, &want.kv)?;
            let (keys_l2, keys_exact) = tensor_metrics(&got.keys, &want.keys)?;
            if !(kv_exact && keys_exact) {
                first_source_drift.get_or_insert(layer);
            }
            sources.push(json!({
                "layer":layer,"kv_relative_l2":kv_l2,"keys_relative_l2":keys_l2,
                "kv_bit_exact":kv_exact,"keys_bit_exact":keys_exact,
            }));
        }
        Ok(json!({
            "position":self.position,"windows":windows,"sources":sources,
            "first_window_drift_layer":first_window_drift,
            "first_source_drift_layer":first_source_drift,
            "first_cache_drift_layer":first_window_drift.into_iter().chain(first_source_drift).min(),
        }))
    }
}

fn tensor_metrics(actual: &Tensor, reference: &Tensor) -> Result<(f64, bool)> {
    ensure!(
        actual.shape() == reference.shape(),
        "CED cache shape differs"
    );
    let actual = flat(actual)?;
    let reference = flat(reference)?;
    ensure!(
        actual
            .iter()
            .chain(&reference)
            .all(|value| value.is_finite()),
        "nonfinite CED comparison cache"
    );
    let exact = actual
        .iter()
        .zip(&reference)
        .all(|(a, b)| a.to_bits() == b.to_bits());
    Ok((vector_metrics(&actual, &reference).rel_l2, exact))
}

struct Replay {
    prefill: Tensor,
    teacher_forced: Vec<Tensor>,
    cache_at_prefill: Cache,
    cache_at_end: Cache,
    source20_query_rows: usize,
}

fn replay(
    model: &Deepseek41Model,
    state: &mut SeqState,
    prompt: &[u32],
    teacher: &[u32],
    chunk: usize,
    tail: usize,
) -> Result<Replay> {
    state.reset();
    let got = model.prefill_head_only(prompt, chunk, tail, state)?;
    ensure!(got.positions == (prompt.len() - tail..prompt.len()));
    ensure!(got.diagnostics.source20_rows == prompt.len());
    let prefill = got.logits.to_device(&Device::Cpu)?;
    let source20_query_rows = got.diagnostics.source20_query_rows;
    drop(got);
    let cache_at_prefill = Cache::read(state)?;
    let mut teacher_forced = Vec::with_capacity(teacher.len());
    for (step, token) in teacher.iter().enumerate() {
        let output = model.forward(
            SegmentInput {
                start: prompt.len() + step,
                tokens: Some(std::slice::from_ref(token)),
                stream: None,
            },
            LogitRows::Last,
            state,
        )?;
        teacher_forced.push(
            output
                .logits
                .context("CED continuation logits missing")?
                .to_device(&Device::Cpu)?,
        );
    }
    Ok(Replay {
        prefill,
        teacher_forced,
        cache_at_prefill,
        cache_at_end: Cache::read(state)?,
        source20_query_rows,
    })
}

pub(super) fn run(rank: usize, run: &RunConfig, id: mistralrs_quant::Id) -> Result<()> {
    ensure!(
        run.decode_mode == DecodeMode::Eager,
        "CED chunk comparison requires eager decode"
    );
    let Loaded { model, config, .. } = load_model(rank, run, id, |cfg| {
        SegmentSpec::whole(cfg.num_hidden_layers)
    })?;
    let prompt = run.prompt(config.vocab_size)?;
    run_loaded(rank, run, &model, &prompt, config.vocab_size)
}

pub(super) fn run_loaded(
    rank: usize,
    run: &RunConfig,
    model: &Deepseek41Model,
    prompt: &[u32],
    vocab_size: usize,
) -> Result<()> {
    ensure!(
        prompt.len() > CANDIDATE_CHUNK && prompt.iter().all(|&token| (token as usize) < vocab_size),
        "CED chunk comparison requires a prompt crossing both chunk boundaries"
    );
    let teacher: Vec<u32> = (prompt.len()..prompt.len() + CONTINUATION)
        .map(|pos| ((pos * TOKEN_STRIDE) % vocab_size) as u32)
        .collect();
    let mut state = model.new_state(prompt.len() + CONTINUATION + CACHE_HEADROOM)?;
    let mut hashes = Vec::new();
    let mut checks = Vec::new();
    for tail in [1, TAIL_ROWS] {
        let reference = replay(model, &mut state, prompt, &teacher, REFERENCE_CHUNK, tail)?;
        let candidate = replay(model, &mut state, prompt, &teacher, CANDIDATE_CHUNK, tail)?;
        let prefill = compare(&candidate.prefill, &reference.prefill, &mut hashes)?;
        let continuation = candidate
            .teacher_forced
            .iter()
            .zip(&reference.teacher_forced)
            .map(|(actual, want)| compare(actual, want, &mut hashes))
            .collect::<Result<Vec<_>>>()?;
        checks.push(json!({
            "tail":tail,"prefill":prefill,"teacher_forced":continuation,
            "state_at_prefill":candidate.cache_at_prefill.compare(&reference.cache_at_prefill)?,
            "state_at_end":candidate.cache_at_end.compare(&reference.cache_at_end)?,
            "source20_query_rows":[reference.source20_query_rows,candidate.source20_query_rows],
            "quality_accepted":false,
        }));
    }
    let dir = run.output.join(format!("rank{rank}"));
    std::fs::create_dir_all(&dir)?;
    serde_json::to_writer_pretty(
        std::fs::File::create(dir.join("report.json"))?,
        &json!({
            "rank":rank,"world":run.world,"layers":model.spec.layers().len(),
            "prompt_tokens":prompt.len(),"chunks":[REFERENCE_CHUNK,CANDIDATE_CHUNK],
            "dense_kernel":"generic","decode_mode":"eager","shared_expert_cache":true,
            "teacher_tokens":teacher,"checks":checks,"hashes":hashes,
        }),
    )?;
    Ok(())
}
