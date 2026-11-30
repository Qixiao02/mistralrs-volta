use anyhow::{ensure, Context, Result};
use serde_json::json;

use super::{
    f32_bytes, flat, load_model, sha, Loaded, RunConfig, CACHE_HEADROOM, CONTINUATION, TOKEN_STRIDE,
};
use crate::models::deepseek41::{
    config::SegmentSpec,
    model::{Deepseek41Model, LogitRows, SegmentInput},
    model_ced::CedPrefillStep,
    state::SeqState,
};

const ENV: &str = "DSV41_TEST_CED_INTERLEAVE";
const CHUNK: usize = 4096;
const PROMPT_ROWS: usize = CHUNK + 1;
const OTHER_PROMPT_ROWS: usize = 64;

pub(super) fn enabled() -> bool {
    std::env::var(ENV).as_deref() == Ok("1")
}

pub(super) fn run(rank: usize, run: &RunConfig, id: mistralrs_quant::Id) -> Result<()> {
    let Loaded { model, config, .. } = load_model(rank, run, id, |cfg| {
        SegmentSpec::whole(cfg.num_hidden_layers)
    })?;
    let prompt = run.prompt(config.vocab_size)?;
    ensure!(
        prompt.len() >= PROMPT_ROWS,
        "CED interleave needs at least {PROMPT_ROWS} prompt tokens"
    );
    let a_prompt = &prompt[..PROMPT_ROWS];
    let b_prompt = &a_prompt[PROMPT_ROWS - OTHER_PROMPT_ROWS..];
    let a_capacity = a_prompt.len() + CONTINUATION + CACHE_HEADROOM;
    let b_capacity = b_prompt.len() + 1 + CACHE_HEADROOM;
    let reference = {
        let mut a = model.new_state(a_capacity)?;
        let mut b = model.new_state(b_capacity)?;
        model.prefill_head_only(b_prompt, CHUNK, 1, &mut b)?;
        let first = model.prefill_head_only(a_prompt, CHUNK, 1, &mut a)?;
        ensure!(a.position == PROMPT_ROWS && first.positions == (CHUNK..PROMPT_ROWS));
        let first = sha(&f32_bytes(&flat(&first.logits)?));
        let other = decode(&model, &mut b, config.vocab_size)?;
        let next = (0..CONTINUATION)
            .map(|_| decode(&model, &mut a, config.vocab_size))
            .collect::<Result<Vec<_>>>()?;
        (first, other, next)
    };

    let mut a = model.new_state(a_capacity)?;
    let mut b = model.new_state(b_capacity)?;
    model.prefill_head_only(b_prompt, CHUNK, 1, &mut b)?;
    let cursor = model.begin_ced_prefill(a_prompt.len(), CHUNK, 1, &a)?;
    let CedPrefillStep::Pending(cursor) =
        model.advance_ced_prefill(cursor, 0, &a_prompt[..CHUNK], &mut a)?
    else {
        anyhow::bail!("CED finished before the final encoder chunk");
    };
    ensure!(a.position == 0 && b.position == b_prompt.len());
    let other = decode(&model, &mut b, config.vocab_size)?;
    ensure!(b.position == b_prompt.len() + 1 && a.position == 0);
    let CedPrefillStep::Complete(first) =
        model.advance_ced_prefill(cursor, CHUNK, &a_prompt[CHUNK..], &mut a)?
    else {
        anyhow::bail!("CED did not finish after the final encoder chunk");
    };
    ensure!(a.position == PROMPT_ROWS && first.positions == (CHUNK..PROMPT_ROWS));
    ensure!(
        first.diagnostics.encoder_chunks == [0..CHUNK, CHUNK..PROMPT_ROWS]
            && first.diagnostics.encoder_tail_rows > 1
    );
    let first = sha(&f32_bytes(&flat(&first.logits)?));
    ensure!(
        first == reference.0 && other == reference.1,
        "interleaving changed prompt or independent decode logits"
    );
    for (step, expected) in reference.2.iter().enumerate() {
        ensure!(
            decode(&model, &mut a, config.vocab_size)? == *expected,
            "interleaving changed continuation logits at step {}",
            step + 1
        );
    }
    ensure!(a.position == PROMPT_ROWS + CONTINUATION);
    let hashes = [&first, &other]
        .into_iter()
        .chain(&reference.2)
        .collect::<Vec<_>>();
    let dir = run.output.join(format!("rank{rank}"));
    std::fs::create_dir_all(&dir)?;
    serde_json::to_writer_pretty(
        std::fs::File::create(dir.join("report.json"))?,
        &json!({"rank": rank, "world": run.world, "layers": model.spec.layers().len(),
                "hashes": hashes, "prompt_rows": PROMPT_ROWS,
                "other_prompt_rows": OTHER_PROMPT_ROWS, "continuation": CONTINUATION,
                "prompt_logits_sha256": first, "other_decode_sha256": other,
                "continuation_sha256": reference.2, "bit_exact": true}),
    )?;
    Ok(())
}

fn decode(model: &Deepseek41Model, state: &mut SeqState, vocab_size: usize) -> Result<String> {
    let start = state.position;
    let ids = [((start * TOKEN_STRIDE) % vocab_size) as u32];
    let output = model.forward(
        SegmentInput {
            start,
            tokens: Some(&ids),
            stream: None,
        },
        LogitRows::Last,
        state,
    )?;
    let logits = output
        .logits
        .context("CED interleave continuation logits missing")?;
    Ok(sha(&f32_bytes(&flat(&logits)?)))
}
