use std::io::{BufReader, BufWriter, Read, Write};

use serde::Serialize;

use super::{
    load_model, logit_metrics, report, sha, AttnBackend, DecodeMode, Deepseek41Model, Device, File,
    Id, Instant, LogitRows, Observe, Path, Result, RoutingMode, RunConfig, SegmentInput,
    SegmentSpec, Sha256, Tensor,
};
use crate::models::deepseek41::{
    hc::hc_pre,
    metrics::{G2_NOISE_FACTOR, KL_NOISE_FLOOR},
};
use anyhow::{ensure, Context};
use sha2::Digest;

pub(super) const ENV: &str = "DSV41_TEST_CHUNK_CHECK";
const CHUNKS: [usize; 4] = [1, 7, 128, 2048];
const MIN_PROMPT_ROWS: usize = 4097;
const MODEL_LAYERS: usize = 40;
const HEAD_ROWS: usize = 1;
const PROGRESS_ROWS: usize = 256;
const ANCHOR_FILE: &str = "chunk-anchor.f32";

pub(super) fn validate(run: &RunConfig) -> Result<()> {
    ensure!(run.tokens.is_some(), "{ENV} needs DSV41_TEST_TOKENS");
    ensure!(
        run.layers.is_none_or(|layers| layers == MODEL_LAYERS),
        "{ENV} requires all {MODEL_LAYERS} layers"
    );
    ensure!(
        run.routing == RoutingMode::Natural && run.decode_mode == DecodeMode::Eager,
        "{ENV} requires natural routing and eager execution"
    );
    ensure!(
        run.golden.is_none()
            && run.baseline.is_none()
            && run.prompts.is_none()
            && run.segment.is_none()
            && run.handover.is_none()
            && run.bench.is_none()
            && !run.pipeline
            && run.chunks.is_empty()
            && run.timing.is_empty()
            && std::env::var_os(super::GRAPH_CHECK_ENV).is_none(),
        "{ENV} cannot be combined with another run mode"
    );
    ensure!(
        run.observe == Observe::Off
            && !matches!(run.attn, AttnBackend::Fast(options) if options.observe_selection),
        "{ENV} requires observations off"
    );
    Ok(())
}

#[derive(Debug, Serialize)]
struct RowResult {
    position: usize,
    finite: bool,
    kl: Option<f64>,
    top1_agrees: Option<bool>,
    rel_l2: Option<f64>,
    within_g3: bool,
    within_g2: bool,
}

fn compare_row(position: usize, actual: &[f32], reference: &[f32]) -> Result<RowResult> {
    ensure!(
        !actual.is_empty() && actual.len() == reference.len(),
        "position {position}: logit row shapes differ or are empty"
    );
    let finite = actual.iter().chain(reference).all(|v| v.is_finite());
    let metrics = finite.then(|| logit_metrics(actual, reference, actual.len()));
    let kl = metrics.and_then(|m| m.mean_kl.is_finite().then_some(m.mean_kl));
    Ok(RowResult {
        position,
        finite: finite && kl.is_some(),
        kl,
        top1_agrees: metrics.map(|m| m.top1_agreement == 1.0),
        rel_l2: metrics.and_then(|m| m.rel_l2.is_finite().then_some(m.rel_l2)),
        within_g3: kl.is_some_and(|kl| kl <= KL_NOISE_FLOOR),
        within_g2: kl.is_some_and(|kl| kl <= G2_NOISE_FACTOR * KL_NOISE_FLOOR),
    })
}

#[derive(Debug, Default, Serialize)]
struct RowSummary {
    rows: usize,
    nonfinite_rows: usize,
    g3_failed_rows: usize,
    g2_failed_rows: usize,
    first_g3_failure: Option<usize>,
    top1_disagreements: usize,
    compared_rows: usize,
    kl_sum: f64,
    max_kl: Option<f64>,
    worst_position: Option<usize>,
}

impl RowSummary {
    fn push(&mut self, row: &RowResult) {
        self.rows += 1;
        self.nonfinite_rows += usize::from(!row.finite);
        self.g3_failed_rows += usize::from(!row.within_g3);
        self.g2_failed_rows += usize::from(!row.within_g2);
        if !row.within_g3 && self.first_g3_failure.is_none() {
            self.first_g3_failure = Some(row.position);
        }
        self.top1_disagreements += usize::from(row.top1_agrees == Some(false));
        if let Some(kl) = row.kl {
            self.compared_rows += 1;
            self.kl_sum += kl;
            if self.max_kl.is_none_or(|max| kl > max) {
                self.max_kl = Some(kl);
                self.worst_position = Some(row.position);
            }
        }
    }

    fn passes(&self, expected_rows: usize) -> bool {
        self.rows == expected_rows && self.nonfinite_rows == 0 && self.g3_failed_rows == 0
    }
}

fn read_row(reader: &mut impl Read, vocab: usize) -> Result<Vec<f32>> {
    ensure!(vocab > 0, "empty logit row");
    let mut bytes = vec![0u8; vocab * std::mem::size_of::<f32>()];
    reader
        .read_exact(&mut bytes)
        .context("truncated anchor row")?;
    Ok(bytes
        .chunks_exact(std::mem::size_of::<f32>())
        .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("f32 bytes")))
        .collect())
}

fn expect_end(reader: &mut impl Read) -> Result<()> {
    ensure!(reader.read(&mut [0u8; 1])? == 0, "extra anchor logits");
    Ok(())
}

struct LegContext<'a> {
    model: &'a Deepseek41Model,
    device: &'a Device,
    tokens: &'a [u32],
    rank: usize,
    dir: &'a Path,
}

fn run_leg(context: &LegContext<'_>, chunk: Option<usize>) -> Result<serde_json::Value> {
    let LegContext {
        model,
        device,
        tokens,
        rank,
        dir,
    } = *context;
    let label = chunk.map_or_else(|| "one-shot".to_string(), |n| format!("chunk-{n}"));
    let anchor = dir.join(ANCHOR_FILE);
    let mut writer = (rank == 0 && chunk.is_none())
        .then(|| File::create_new(&anchor).map(BufWriter::new))
        .transpose()?;
    let mut reference = (rank == 0 && chunk.is_some())
        .then(|| File::open(&anchor).map(BufReader::new))
        .transpose()?;
    let mut rows_file = (rank == 0)
        .then(|| File::create_new(dir.join(format!("{label}-rows.jsonl"))).map(BufWriter::new))
        .transpose()?;
    let head = model.head.as_ref().context("G3 model has no head")?;
    let mut state = model.new_state(tokens.len())?;
    let mut digest = Sha256::new();
    let mut summary = RowSummary::default();
    let mut calls = 0;
    let mut full_chunks = 0;
    let body_rows = chunk.unwrap_or(tokens.len());
    let started = Instant::now();
    eprintln!("DSV41 G3 rank {rank} begin {label}, {} rows", tokens.len());
    for start in (0..tokens.len()).step_by(body_rows) {
        let len = body_rows.min(tokens.len() - start);
        let output = model.forward(
            SegmentInput {
                start,
                tokens: Some(&tokens[start..start + len]),
                stream: None,
            },
            LogitRows::None,
            &mut state,
        )?;
        calls += 1;
        full_chunks += usize::from(len == body_rows);
        for row in 0..len {
            let position = start + row;
            let collapsed = hc_pre(
                &output.stream.h.narrow(0, row, HEAD_ROWS)?,
                &output.stream.pre_mix.narrow(0, row, HEAD_ROWS)?,
            )?;
            let logits: Tensor = head.forward(&collapsed)?;
            ensure!(
                logits.dims() == [HEAD_ROWS, model.config.vocab_size],
                "position {position}: invalid head row shape {:?}",
                logits.dims()
            );
            let values = logits
                .to_dtype(super::DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let bytes = super::f32_bytes(&values);
            digest.update(&bytes);
            if let Some(writer) = &mut writer {
                writer.write_all(&bytes)?;
            }
            if rank == 0 {
                let compared = match &mut reference {
                    Some(reference) => {
                        let expected = read_row(reference, model.config.vocab_size)?;
                        compare_row(position, &values, &expected)?
                    }
                    None => {
                        let finite = values.iter().all(|v| v.is_finite());
                        RowResult {
                            position,
                            finite,
                            kl: finite.then_some(0.0),
                            top1_agrees: finite.then_some(true),
                            rel_l2: finite.then_some(0.0),
                            within_g3: finite,
                            within_g2: finite,
                        }
                    }
                };
                if !compared.within_g3 && summary.first_g3_failure.is_none() {
                    std::fs::write(dir.join(format!("{label}-first-failure.f32")), &bytes)?;
                }
                let rows_file = rows_file.as_mut().expect("rank0 row writer");
                serde_json::to_writer(&mut *rows_file, &compared)?;
                rows_file.write_all(b"\n")?;
                summary.push(&compared);
            }
        }
        if rank == 0
            && ((start + len) / PROGRESS_ROWS > start / PROGRESS_ROWS
                || start + len == tokens.len())
        {
            eprintln!("DSV41 G3 {label} rows {}/{}", start + len, tokens.len());
        }
    }
    if let Some(writer) = &mut writer {
        writer.flush()?;
    }
    if let Some(rows_file) = &mut rows_file {
        rows_file.flush()?;
    }
    if let Some(reference) = &mut reference {
        expect_end(reference)?;
    }
    device.synchronize()?;
    let seconds = started.elapsed().as_secs_f64();
    eprintln!("DSV41 G3 rank {rank} finished {label} in {seconds:.2}s");
    Ok(serde_json::json!({
        "label": label,
        "chunk_rows": chunk,
        "body_calls": calls,
        "full_chunks": full_chunks,
        "logit_rows": tokens.len(),
        "sha256": format!("{:x}", digest.finalize()),
        "elapsed_seconds_diagnostic": seconds,
        "within_g3": (rank == 0).then(|| summary.passes(tokens.len())),
        "within_g2": (rank == 0).then(|| summary.rows == tokens.len() && summary.g2_failed_rows == 0),
        "mean_kl": (summary.compared_rows > 0).then(|| summary.kl_sum / summary.compared_rows as f64),
        "row_summary": (rank == 0).then_some(summary),
    }))
}

pub(super) fn run(rank: usize, run: &RunConfig, id: Id) -> Result<()> {
    let tokens = run.prompt(0)?;
    ensure!(
        tokens.len() >= MIN_PROMPT_ROWS,
        "G3 needs at least {MIN_PROMPT_ROWS} real prompt tokens"
    );
    let loaded = load_model(rank, run, id, |config| {
        SegmentSpec::whole(config.num_hidden_layers)
    })?;
    ensure!(
        loaded.config.num_hidden_layers == MODEL_LAYERS,
        "G3 requires {MODEL_LAYERS} layers"
    );
    ensure!(
        tokens
            .iter()
            .all(|&id| (id as usize) < loaded.config.vocab_size),
        "G3 token outside vocabulary"
    );
    ensure!(
        !matches!(run.attn, AttnBackend::Fast(options) if options.max_positions < tokens.len()),
        "G3 prompt exceeds fast attention max_positions"
    );
    let dir = run.output.join(format!("rank{rank}"));
    std::fs::create_dir(&dir)?;
    let context = LegContext {
        model: &loaded.model,
        device: &loaded.device,
        tokens: &tokens,
        rank,
        dir: &dir,
    };
    let mut legs = Vec::new();
    legs.push(run_leg(&context, None)?);
    for chunk in CHUNKS {
        legs.push(run_leg(&context, Some(chunk))?);
        serde_json::to_writer_pretty(
            File::create(dir.join("progress.json"))?,
            &serde_json::json!({"rank": rank, "completed_legs": legs}),
        )?;
    }
    let hashes: Vec<_> = legs.iter().map(|leg| leg["sha256"].clone()).collect();
    let tokens_bytes: Vec<_> = tokens.iter().flat_map(|id| id.to_le_bytes()).collect();
    serde_json::to_writer_pretty(
        File::create(dir.join("report.json"))?,
        &serde_json::json!({
            "mode": ENV,
            "rank": rank,
            "world": run.world,
            "layers": loaded.config.num_hidden_layers,
            "prompt_tokens": tokens.len(),
            "token_ids_sha256": sha(&tokens_bytes),
            "vocab": loaded.config.vocab_size,
            "head_rows": HEAD_ROWS,
            "body_one_shot_is_unchunked": true,
            "fresh_state_each_leg": true,
            "routing": "natural",
            "decode": "eager",
            "attention_backend": if matches!(run.attn, AttnBackend::Fast(_)) { "fast" } else { "reference" },
            "ffn_backend": if run.ffn == super::FfnBackend::Fast { "fast" } else { "reference" },
            "memory_mode": run.memory.to_string(),
            "host_cache": run.host_cache_backend.to_string(),
            "host_cache_slots": run.host_cache_slots.map(std::num::NonZeroUsize::get),
            "host_experts_from": match run.host_experts { super::HostExperts::None => None, super::HostExperts::FromLayer(layer) => Some(layer) },
            "g3_kl_limit": KL_NOISE_FLOOR,
            "g2_kl_limit": G2_NOISE_FACTOR * KL_NOISE_FLOOR,
            "load_seconds": loaded.load_seconds,
            "hashes": hashes,
            "legs": legs,
            "scope": "Same per-row collapse and head geometry on all legs; actual BODY shapes vary. Diagnostic I/O and row metrics are not performance measurements. Original golden gates are unchanged.",
        }),
    )?;
    Ok(())
}

pub(super) fn finish(run: &RunConfig) -> Result<()> {
    finish_reports(&run.output, run.world)
}

fn finish_reports(output: &Path, world: usize) -> Result<()> {
    let first = report(output, 0)?;
    let mut ranks_identical = true;
    let mut ranks = vec![first.clone()];
    for rank in 1..world {
        let other = report(output, rank)?;
        ranks_identical &= other["hashes"] == first["hashes"]
            && other["token_ids_sha256"] == first["token_ids_sha256"];
        ranks.push(other);
    }
    let legs = first["legs"].as_array().context("missing G3 legs")?;
    let within_g3 =
        legs.len() == CHUNKS.len() + 1 && legs.iter().all(|leg| leg["within_g3"] == true);
    let within_g2 = legs.iter().all(|leg| leg["within_g2"] == true);
    serde_json::to_writer_pretty(
        File::create(output.join("summary.json"))?,
        &serde_json::json!({
            "mode": ENV,
            "world": world,
            "ranks_identical": ranks_identical,
            "within_g3": within_g3,
            "within_g2": within_g2,
            "passed": within_g3 && ranks_identical,
            "ranks": ranks,
        }),
    )?;
    ensure!(ranks_identical, "G3 rank logit hashes disagree");
    ensure!(
        within_g3,
        "G3 per-position noise-floor failures; all legs and rows preserved"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn a_single_bad_position_fails_despite_a_passing_mean() -> Result<()> {
        const GOOD_ROWS: usize = 64;
        let mut summary = RowSummary::default();
        for position in 0..GOOD_ROWS {
            summary.push(&compare_row(position, &[0.0, 0.0], &[0.0, 0.0])?);
        }
        summary.push(&compare_row(GOOD_ROWS, &[0.4, 0.0], &[0.0, 0.0])?);
        assert!(summary.kl_sum / (summary.compared_rows as f64) < KL_NOISE_FLOOR);
        assert_eq!(summary.first_g3_failure, Some(GOOD_ROWS));
        assert_eq!(summary.g3_failed_rows, 1);
        assert!(!summary.passes(GOOD_ROWS + 1));
        Ok(())
    }

    #[test]
    fn g2_success_does_not_make_a_g3_row_pass() -> Result<()> {
        let row = compare_row(0, &[0.2, 0.0], &[0.0, 0.0])?;
        assert!(row.within_g2);
        assert!(!row.within_g3);
        Ok(())
    }

    #[test]
    fn nonfinite_logits_in_either_stream_fail_both_gates() -> Result<()> {
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for (actual, reference) in [([value, 0.0], [0.0, 0.0]), ([0.0, 0.0], [value, 0.0])] {
                let row = compare_row(0, &actual, &reference)?;
                assert!(!row.finite && !row.within_g3 && !row.within_g2);
                assert!(row.kl.is_none());
                assert!(serde_json::to_string(&row).is_ok());
                let mut summary = RowSummary::default();
                summary.push(&row);
                assert!(!summary.passes(1));
                assert_eq!(summary.nonfinite_rows, 1);
            }
        }
        Ok(())
    }

    #[test]
    fn row_shape_and_anchor_stream_length_are_checked() -> Result<()> {
        assert!(compare_row(0, &[], &[]).is_err());
        assert!(compare_row(0, &[1.0], &[1.0, 2.0]).is_err());
        let bytes = super::super::f32_bytes(&[1.0, 2.0]);
        let mut exact = Cursor::new(bytes.clone());
        assert_eq!(read_row(&mut exact, 2)?, [1.0, 2.0]);
        expect_end(&mut exact)?;
        assert!(read_row(&mut Cursor::new(&bytes), 3).is_err());
        let mut extra = Cursor::new(bytes);
        read_row(&mut extra, 1)?;
        assert!(expect_end(&mut extra).is_err());
        let mut summary = RowSummary::default();
        summary.push(&compare_row(0, &[1.0], &[1.0])?);
        assert!(summary.passes(1));
        assert!(!summary.passes(2));
        Ok(())
    }

    #[test]
    fn failed_rows_propagate_after_all_chunk_reports_are_saved() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let rank_dir = dir.path().join("rank0");
        std::fs::create_dir(&rank_dir)?;
        let mut legs =
            vec![serde_json::json!({"within_g3": true, "within_g2": true}); CHUNKS.len() + 1];
        legs[1]["within_g3"] = false.into();
        serde_json::to_writer(
            File::create(rank_dir.join("report.json"))?,
            &serde_json::json!({"legs": legs, "hashes": [], "token_ids_sha256": "fixed"}),
        )?;
        assert!(finish_reports(dir.path(), 1).is_err());
        let saved: serde_json::Value =
            serde_json::from_reader(File::open(dir.path().join("summary.json"))?)?;
        assert_eq!(saved["passed"], false);
        assert_eq!(saved["within_g2"], true);
        assert_eq!(
            saved["ranks"][0]["legs"].as_array().unwrap().len(),
            CHUNKS.len() + 1
        );
        assert_eq!(saved["ranks"][0]["legs"][CHUNKS.len()]["within_g3"], true);
        Ok(())
    }
}
