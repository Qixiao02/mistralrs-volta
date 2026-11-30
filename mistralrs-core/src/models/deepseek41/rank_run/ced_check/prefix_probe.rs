use anyhow::{ensure, Result};
use serde_json::json;

use super::{load_model, sha, Loaded, RunConfig, SegmentSpec, CACHE_HEADROOM};
use crate::models::deepseek41::{
    fast::{DecodeMode, Observe},
    prefill_probe,
};

const ENV: &str = "DSV41_TEST_CED_PREFIX_PROBE";
const PROMPT_ROWS: usize = 8192;
const REFERENCE_CHUNK: usize = 2048;
const CANDIDATE_CHUNK: usize = 3072;
const REPLAYS: [(&str, usize); 3] = [
    ("a", REFERENCE_CHUNK),
    ("a_repeat", REFERENCE_CHUNK),
    ("b", CANDIDATE_CHUNK),
];

pub(super) fn enabled() -> bool {
    std::env::var_os(super::ENV).is_some() && std::env::var(ENV).as_deref() == Ok("1")
}

pub(super) fn run(rank: usize, run: &RunConfig, id: mistralrs_quant::Id) -> Result<()> {
    ensure!(
        run.decode_mode == DecodeMode::Eager && run.world == 4 && run.observe == Observe::Off,
        "CED prefill row probe requires eager TP4 with normal observations off"
    );
    let Loaded { model, config, .. } = load_model(rank, run, id, |cfg| {
        SegmentSpec::whole(cfg.num_hidden_layers)
    })?;
    let prompt = run.prompt(config.vocab_size)?;
    ensure!(
        prompt.len() == PROMPT_ROWS
            && prompt
                .iter()
                .all(|&token| (token as usize) < config.vocab_size),
        "CED prefill row probe requires a valid {PROMPT_ROWS}-token prompt"
    );
    let prompt_bytes: Vec<u8> = prompt
        .iter()
        .flat_map(|token| token.to_le_bytes())
        .collect();
    let prompt_sha256 = sha(&prompt_bytes);
    let mut state = model.new_state(PROMPT_ROWS + CACHE_HEADROOM)?;
    ensure!(
        model.prefill_row_plan(0, REFERENCE_CHUNK)?.is_some(),
        "CED prefill row probe requires sequence parallel"
    );
    let dir = run.output.join(format!("rank{rank}"));
    std::fs::create_dir_all(&dir)?;
    for (leg, chunk) in REPLAYS {
        state.reset();
        let (_, records) = prefill_probe::capture(|| {
            model.prefill_head_only(&prompt, chunk, super::TAIL_ROWS, &mut state)
        })?;
        ensure!(!records.is_empty(), "no CED prefill rows captured");
        serde_json::to_writer(
            std::io::BufWriter::new(std::fs::File::create(
                dir.join(format!("row-probe-{leg}.json")),
            )?),
            &json!({
                "rank": rank,
                "world": run.world,
                "leg": leg,
                "chunk": chunk,
                "prompt_rows": PROMPT_ROWS,
                "prompt_sha256": prompt_sha256,
                "layers": prefill_probe::LAYERS,
                "records": records,
            }),
        )?;
    }
    drop(state);
    if super::chunk_compare_enabled() {
        super::chunk_compare::run_loaded(rank, run, &model, &prompt, config.vocab_size)?;
    }
    Ok(())
}
