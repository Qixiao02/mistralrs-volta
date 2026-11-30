use anyhow::{ensure, Context, Result};
use candle_core::{Device, Tensor};
use serde_json::{json, Value};

use super::{flat, load_model, Loaded, RunConfig, CACHE_HEADROOM, TOKEN_FIRST, TOKEN_STRIDE};
use crate::models::deepseek41::{
    config::SegmentSpec,
    dspark_taps::VERIFY_ROWS,
    model::{Deepseek41Model, LogitRows, SegmentInput},
    state::{SeqState, VerifyTxn, WindowRing},
};

pub(super) const ENV: &str = "DSV41_TEST_DSPARK_VERIFY";
const POSITIONS_ENV: &str = "DSV41_TEST_DSPARK_POSITIONS";
const CHUNK_ENV: &str = "DSV41_TEST_DSPARK_VERIFY_CHUNK";
const DEFAULT_POSITIONS: [usize; 3] = [127, 128, 129];
const DEFAULT_CHUNK: usize = 3072;
const CONTINUATION: usize = 64;
const TARGET_LAYERS: usize = 40;

fn tensor_delta(actual: &Tensor, expected: &Tensor) -> Result<Value> {
    if actual.dims() != expected.dims() {
        return Ok(
            json!({"bit_exact":false,"actual_shape":actual.dims(),"expected_shape":expected.dims()}),
        );
    }
    if actual.elem_count() == 0 {
        return Ok(json!({"bit_exact":true,"elements":0,"different_elements":0,
            "nonfinite_mismatches":0,"max_absolute_error":0.0,"relative_l2":0.0}));
    }
    let (actual, expected) = (
        flat(actual).context("reading actual comparison tensor")?,
        flat(expected).context("reading reference comparison tensor")?,
    );
    let mut different = 0;
    let mut nonfinite = 0;
    let mut max_abs = 0.0f64;
    let mut squared_error = 0.0f64;
    let mut squared_reference = 0.0f64;
    for (&a, &b) in actual.iter().zip(&expected) {
        different += usize::from(a.to_bits() != b.to_bits());
        if a.is_finite() && b.is_finite() {
            let error = f64::from(a) - f64::from(b);
            max_abs = max_abs.max(error.abs());
            squared_error += error * error;
            squared_reference += f64::from(b) * f64::from(b);
        } else if a.to_bits() != b.to_bits() || a.is_nan() || b.is_nan() {
            nonfinite += 1;
        }
    }
    Ok(json!({
        "bit_exact": different == 0 && nonfinite == 0,
        "different_elements": different,
        "nonfinite_mismatches": nonfinite,
        "max_absolute_error": max_abs,
        "relative_l2": (squared_error / squared_reference.max(f64::MIN_POSITIVE)).sqrt()
    }))
}

fn ring_region(ring: &WindowRing, active: bool) -> Result<Tensor> {
    let window = ring.buffer().dim(1)?;
    let (first, count) = if active {
        ((ring.seen() - ring.valid()) % window, ring.valid())
    } else {
        (ring.seen() % window, window - ring.valid())
    };
    let head = count.min(window - first);
    let mut parts = vec![ring.buffer().narrow(1, first, head)?];
    if head < count {
        parts.push(ring.buffer().narrow(1, 0, count - head)?);
    }
    Ok(Tensor::cat(&parts, 1)?)
}

fn state_delta(actual: &SeqState, expected: &SeqState) -> Result<Value> {
    let host_exact =
        actual.position == expected.position && actual.ngram_history == expected.ngram_history;
    let mut bit_exact = host_exact;
    let mut windows = Vec::new();
    let mut layers = expected.windows.keys().copied().collect::<Vec<_>>();
    layers.sort_unstable();
    for layer in layers {
        let a = &actual.windows[&layer];
        let b = &expected.windows[&layer];
        let error = tensor_delta(&ring_region(a, true)?, &ring_region(b, true)?)
            .with_context(|| format!("window layer {layer} active rows"))?;
        let inactive = tensor_delta(&ring_region(a, false)?, &ring_region(b, false)?)
            .with_context(|| format!("window layer {layer} inactive rows"))?;
        let position_exact = (a.seen(), a.valid()) == (b.seen(), b.valid());
        bit_exact &= position_exact && error["bit_exact"] == true;
        windows.push(json!({"layer": layer, "position_exact": position_exact,
            "active_values": error,"inactive_values":inactive}));
    }
    let mut sources = Vec::new();
    let mut layers = expected.sources.keys().copied().collect::<Vec<_>>();
    layers.sort_unstable();
    for layer in layers {
        let a = &actual.sources[&layer];
        let b = &expected.sources[&layer];
        let position_exact = (a.pushed, a.pending(), a.kv.len(), a.index_k.len())
            == (b.pushed, b.pending(), b.kv.len(), b.index_k.len());
        let kv = tensor_delta(
            &a.kv.pool().narrow(1, 0, a.kv.len())?,
            &b.kv.pool().narrow(1, 0, b.kv.len())?,
        )
        .with_context(|| format!("source layer {layer} main KV"))?;
        let index = tensor_delta(
            &a.index_k.pool().narrow(1, 0, a.index_k.len())?,
            &b.index_k.pool().narrow(1, 0, b.index_k.len())?,
        )
        .with_context(|| format!("source layer {layer} index keys"))?;
        let carry_kv = tensor_delta(
            &a.carry_pool().0.narrow(1, 0, a.pending())?,
            &b.carry_pool().0.narrow(1, 0, b.pending())?,
        )
        .with_context(|| format!("source layer {layer} active carried KV"))?;
        let carry_score = tensor_delta(
            &a.carry_pool().1.narrow(1, 0, a.pending())?,
            &b.carry_pool().1.narrow(1, 0, b.pending())?,
        )
        .with_context(|| format!("source layer {layer} active carried scores"))?;
        let inactive_carry_kv = tensor_delta(
            &a.carry_pool()
                .0
                .narrow(1, a.pending(), a.ratio - a.pending())?,
            &b.carry_pool()
                .0
                .narrow(1, b.pending(), b.ratio - b.pending())?,
        )
        .with_context(|| format!("source layer {layer} inactive carried KV"))?;
        let inactive_carry_score = tensor_delta(
            &a.carry_pool()
                .1
                .narrow(1, a.pending(), a.ratio - a.pending())?,
            &b.carry_pool()
                .1
                .narrow(1, b.pending(), b.ratio - b.pending())?,
        )
        .with_context(|| format!("source layer {layer} inactive carried scores"))?;
        bit_exact &= position_exact
            && [&kv, &index, &carry_kv, &carry_score]
                .iter()
                .all(|error| error["bit_exact"] == true);
        sources.push(json!({
            "layer": layer, "position_exact": position_exact, "main_kv": kv,
            "index_k": index, "active_carry_kv": carry_kv, "active_carry_score": carry_score,
            "inactive_carry_kv":inactive_carry_kv,"inactive_carry_score":inactive_carry_score
        }));
    }
    let taps = match (&actual.dspark_taps, &expected.dspark_taps) {
        (Some(actual), Some(expected)) => match (actual.tail()?, expected.tail()?) {
            (Some((a_start, a)), Some((b_start, b))) => {
                let values = tensor_delta(&a, &b).context("target tap values")?;
                json!({"bit_exact": a_start == b_start && values["bit_exact"] == true,
                    "actual_start":a_start,"expected_start":b_start,"values":values})
            }
            _ => json!({"bit_exact":false,"captured":false}),
        },
        _ => json!({"bit_exact":false,"captured":false}),
    };
    bit_exact &= taps["bit_exact"] == true;
    Ok(
        json!({"bit_exact": bit_exact, "host_exact": host_exact, "position": actual.position,
        "windows": windows, "sources": sources,"taps":taps}),
    )
}

fn eager(
    model: &Deepseek41Model,
    state: &mut SeqState,
    tokens: &[u32],
    rows: LogitRows,
) -> Result<Tensor> {
    let start = state.position;
    model
        .forward_observed(
            SegmentInput {
                start,
                tokens: Some(tokens),
                stream: None,
            },
            rows,
            state,
            &mut |_, _| Ok(()),
        )
        .with_context(|| format!("eager forward start={start} rows={}", tokens.len()))?
        .logits
        .context("verification forward produced no logits")
}

fn greedy(model: &Deepseek41Model, logits: &Tensor, device: &Device) -> Result<u32> {
    let token = if model.tp.rank == 0 {
        ensure!(
            logits.dims()[0] == 1,
            "greedy verification needs one logits row"
        );
        ensure!(
            flat(logits)?.iter().all(|value| value.is_finite()),
            "nonfinite greedy verification logits"
        );
        logits.argmax(1)?.to_vec1::<u32>()?[0] as f32
    } else {
        0.0
    };
    Ok(model
        .reduce
        .sum(&Tensor::from_vec(vec![token], 1, device)?)?
        .to_vec1::<f32>()?[0] as u32)
}

pub(super) fn run(rank: usize, run: &RunConfig, id: mistralrs_quant::Id) -> Result<()> {
    let Loaded {
        device,
        model,
        config,
        ..
    } = load_model(rank, run, id, |config| {
        SegmentSpec::whole(run.layers.unwrap_or(config.num_hidden_layers))
    })?;
    ensure!(
        model.spec.layer_start == 0 && model.spec.layer_end == TARGET_LAYERS,
        "DSpark verification requires all 40 target layers"
    );
    ensure!(
        model.fast.is_some(),
        "DSpark verification requires the target fast backend"
    );
    let prompt = run.prompt(config.vocab_size)?;
    let positions = std::env::var(POSITIONS_ENV)
        .ok()
        .map(|value| {
            value
                .split(',')
                .map(|part| {
                    part.trim()
                        .parse::<usize>()
                        .context("DSpark verification position")
                })
                .collect::<Result<Vec<_>>>()
        })
        .transpose()?
        .unwrap_or_else(|| {
            if run.tokens.is_some() {
                vec![prompt.len()]
            } else {
                DEFAULT_POSITIONS.to_vec()
            }
        });
    ensure!(
        !positions.is_empty() && positions.iter().all(|&position| position > 0),
        "verification positions must be nonzero"
    );
    let chunk = std::env::var(CHUNK_ENV)
        .ok()
        .map(|value| value.parse::<usize>())
        .transpose()?
        .unwrap_or(DEFAULT_CHUNK);
    ensure!(chunk > 0, "verification prefill chunk must be nonzero");
    let capacity = positions.iter().max().unwrap() + VERIFY_ROWS + CONTINUATION + CACHE_HEADROOM;
    let (mut actual, mut baseline) = (model.new_state(capacity)?, model.new_state(capacity)?);
    let mut cases = Vec::new();
    let mut all_exact = true;
    for position in positions {
        eprintln!("DSV41 DSpark verify rank {rank}: prefix {position}");
        baseline.reset();
        baseline.dspark_taps = Some(Default::default());
        let mut tokens = prompt.iter().copied().take(position).collect::<Vec<_>>();
        tokens.extend(
            (tokens.len()..position)
                .map(|index| ((TOKEN_FIRST + index * TOKEN_STRIDE) % config.vocab_size) as u32),
        );
        let mut initial_logits = None;
        for start in (0..position).step_by(chunk) {
            let end = (start + chunk).min(position);
            eprintln!(
                "DSV41 DSpark verify rank {rank}: p={position} stage=prefill chunk={start}..{end}"
            );
            let output = model
                .forward_prefill_probed(
                    SegmentInput {
                        start,
                        tokens: Some(&tokens[start..end]),
                        stream: None,
                    },
                    LogitRows::Last,
                    &mut baseline,
                    &mut |_, _| Ok(()),
                    &mut |_, _, _| Ok(()),
                )
                .with_context(|| {
                    format!("DSpark verify p={position} stage=prefill chunk={start}..{end}")
                })?;
            initial_logits = output.logits;
        }
        device
            .synchronize()
            .with_context(|| format!("DSpark verify p={position} stage=prefill-sync"))?;
        eprintln!("DSV41 DSpark verify rank {rank}: p={position} stage=snapshot");
        let snapshot = baseline
            .snapshot_bytes()
            .with_context(|| format!("DSpark verify p={position} stage=snapshot"))?;
        let taps = baseline.dspark_taps.clone();
        let anchor = greedy(
            &model,
            initial_logits
                .as_ref()
                .context("verification prefix has no logits")?,
            &device,
        )
        .with_context(|| format!("DSpark verify p={position} stage=anchor-greedy"))?;
        eprintln!("DSV41 DSpark verify rank {rank}: p={position} stage=greedy-block");
        let mut block = Vec::with_capacity(VERIFY_ROWS);
        let mut next = anchor;
        for row in 0..VERIFY_ROWS {
            block.push(next);
            let logits =
                eager(&model, &mut baseline, &[next], LogitRows::Last).with_context(|| {
                    format!("DSpark verify p={position} stage=greedy-block-forward row={row}")
                })?;
            next = greedy(&model, &logits, &device).with_context(|| {
                format!("DSpark verify p={position} stage=greedy-block-sample row={row}")
            })?;
        }
        for keep in 0..=VERIFY_ROWS {
            eprintln!("DSV41 DSpark verify rank {rank}: p={position} keep={keep} stage=restore");
            actual.reset();
            actual.restore_snapshot(&snapshot).with_context(|| {
                format!("DSpark verify p={position} keep={keep} stage=restore-actual")
            })?;
            actual.dspark_taps = taps.clone();
            baseline.reset();
            baseline.restore_snapshot(&snapshot).with_context(|| {
                format!("DSpark verify p={position} keep={keep} stage=restore-baseline")
            })?;
            baseline.dspark_taps = taps.clone();
            let mut verify_block = block.clone();
            for (index, token) in verify_block.iter_mut().enumerate().skip(keep.max(1)) {
                *token =
                    ((*token as usize + TOKEN_STRIDE * (index + 1)) % config.vocab_size) as u32;
            }
            let mut reference_rows = Vec::with_capacity(VERIFY_ROWS);
            eprintln!(
                "DSV41 DSpark verify rank {rank}: p={position} keep={keep} stage=teacher-forward"
            );
            for (row, token) in verify_block.iter().enumerate() {
                reference_rows.push(eager(&model, &mut baseline, &[*token], LogitRows::Last)
                    .with_context(|| format!("DSpark verify p={position} keep={keep} stage=teacher-forward row={row}"))?);
            }
            let reference_logits = Tensor::cat(&reference_rows, 0).with_context(|| {
                format!("DSpark verify p={position} keep={keep} stage=teacher-logits")
            })?;
            baseline.reset();
            baseline.restore_snapshot(&snapshot).with_context(|| {
                format!("DSpark verify p={position} keep={keep} stage=restore-teacher-prefix")
            })?;
            baseline.dspark_taps = taps.clone();
            eprintln!("DSV41 DSpark verify rank {rank}: p={position} keep={keep} stage=txn-begin");
            let mut txn = VerifyTxn::begin(&mut actual, VERIFY_ROWS).with_context(|| {
                format!("DSpark verify p={position} keep={keep} stage=txn-begin")
            })?;
            eprintln!(
                "DSV41 DSpark verify rank {rank}: p={position} keep={keep} stage=verify-forward"
            );
            let verified =
                eager(&model, txn.state(), &verify_block, LogitRows::All).with_context(|| {
                    format!("DSpark verify p={position} keep={keep} stage=verify-forward")
                })?;
            let verification_logits =
                tensor_delta(&verified, &reference_logits).with_context(|| {
                    format!("DSpark verify p={position} keep={keep} stage=verify-logits")
                })?;
            let mut verification_tokens = Vec::with_capacity(VERIFY_ROWS);
            let mut reference_tokens = Vec::with_capacity(VERIFY_ROWS);
            for row in 0..VERIFY_ROWS {
                verification_tokens.push(
                    greedy(&model, &verified.narrow(0, row, 1)?, &device).with_context(|| {
                        format!(
                            "DSpark verify p={position} keep={keep} stage=verify-sample row={row}"
                        )
                    })?,
                );
                reference_tokens.push(greedy(
                    &model,
                    &reference_logits.narrow(0, row, 1)?,
                    &device,
                ).with_context(|| format!("DSpark verify p={position} keep={keep} stage=teacher-sample row={row}"))?);
            }
            let accepted = verify_block
                .iter()
                .skip(1)
                .zip(&verification_tokens)
                .take_while(|(draft, target)| draft == target)
                .count();
            let reference_accepted = verify_block
                .iter()
                .skip(1)
                .zip(&reference_tokens)
                .take_while(|(draft, target)| draft == target)
                .count();
            if keep == 0 {
                eprintln!(
                    "DSV41 DSpark verify rank {rank}: p={position} keep={keep} stage=rollback"
                );
                txn.rollback().with_context(|| {
                    format!("DSpark verify p={position} keep={keep} stage=rollback")
                })?;
                let state = state_delta(&actual, &baseline).with_context(|| {
                    format!("DSpark verify p={position} keep={keep} stage=rollback-state-delta")
                })?;
                let rollback_exact = state["bit_exact"] == true;
                all_exact &= rollback_exact && verification_logits["bit_exact"] == true;
                cases.push(json!({"position":position,"keep_rows":keep,"verify_block":verify_block,
                    "rollback_bit_exact":rollback_exact,"verification_logits":verification_logits,"state":state,
                    "verification_tokens_equal":verification_tokens == reference_tokens}));
                continue;
            }
            eprintln!("DSV41 DSpark verify rank {rank}: p={position} keep={keep} stage=commit");
            txn.commit(keep)
                .with_context(|| format!("DSpark verify p={position} keep={keep} stage=commit"))?;
            let mut baseline_logits = None;
            for (row, token) in verify_block.iter().take(keep).enumerate() {
                baseline_logits = Some(eager(&model, &mut baseline, &[*token], LogitRows::Last)
                    .with_context(|| format!("DSpark verify p={position} keep={keep} stage=baseline-prefix row={row}"))?);
            }
            let committed_state = state_delta(&actual, &baseline).with_context(|| {
                format!("DSpark verify p={position} keep={keep} stage=commit-state-delta")
            })?;
            let mut actual_next = greedy(&model, &verified.narrow(0, keep - 1, 1)?, &device)
                .with_context(|| {
                    format!("DSpark verify p={position} keep={keep} stage=commit-next-actual")
                })?;
            let mut expected_next = greedy(&model, baseline_logits.as_ref().unwrap(), &device)
                .with_context(|| {
                    format!("DSpark verify p={position} keep={keep} stage=commit-next-baseline")
                })?;
            let mut actual_tokens = Vec::with_capacity(CONTINUATION);
            let mut expected_tokens = Vec::with_capacity(CONTINUATION);
            let mut continuation = Vec::with_capacity(CONTINUATION);
            let mut continuation_exact = true;
            eprintln!(
                "DSV41 DSpark verify rank {rank}: p={position} keep={keep} stage=continuation"
            );
            for step in 0..CONTINUATION {
                actual_tokens.push(actual_next);
                expected_tokens.push(expected_next);
                let a = eager(&model, &mut actual, &[actual_next], LogitRows::Last)
                    .with_context(|| format!("DSpark verify p={position} keep={keep} stage=continue-actual step={step}"))?;
                let b = eager(&model, &mut baseline, &[expected_next], LogitRows::Last)
                    .with_context(|| format!("DSpark verify p={position} keep={keep} stage=continue-baseline step={step}"))?;
                let error = tensor_delta(&a, &b).with_context(|| {
                    format!(
                        "DSpark verify p={position} keep={keep} stage=continue-logits step={step}"
                    )
                })?;
                continuation_exact &= error["bit_exact"] == true;
                continuation.push(json!({"step":step,"input_matches":actual_next == expected_next,"logits":error}));
                actual_next = greedy(&model, &a, &device)
                    .with_context(|| format!("DSpark verify p={position} keep={keep} stage=continue-sample-actual step={step}"))?;
                expected_next = greedy(&model, &b, &device)
                    .with_context(|| format!("DSpark verify p={position} keep={keep} stage=continue-sample-baseline step={step}"))?;
            }
            let final_state = state_delta(&actual, &baseline).with_context(|| {
                format!("DSpark verify p={position} keep={keep} stage=final-state-delta")
            })?;
            let tokens_match = actual_tokens == expected_tokens && actual_next == expected_next;
            let exact = verification_logits["bit_exact"] == true
                && committed_state["bit_exact"] == true
                && final_state["bit_exact"] == true
                && continuation_exact
                && tokens_match
                && accepted + 1 == keep
                && reference_accepted + 1 == keep
                && verification_tokens == reference_tokens;
            all_exact &= exact;
            cases.push(json!({
                "position":position,"keep_rows":keep,"accepted_drafts":accepted,"reference_accepted_drafts":reference_accepted,
                "verify_block":verify_block,"bit_exact":exact,"tokens_match":tokens_match,
                "verification_tokens_equal":verification_tokens == reference_tokens,
                "verification_logits_bit_equal":verification_logits["bit_exact"],
                "continuation_logits_bit_equal":continuation_exact,
                "verification_logits":verification_logits,"verification_tokens":verification_tokens,
                "reference_tokens":reference_tokens,"committed_state":committed_state,
                "continuation":continuation,"actual_tokens":actual_tokens,"expected_tokens":expected_tokens,
                "final_state":final_state
            }));
            eprintln!("DSV41 DSpark verify rank {rank}: prefix {position} keep {keep}, bit exact {exact}, tokens match {tokens_match}");
        }
    }
    let dir = run.output.join(format!("rank{rank}"));
    std::fs::create_dir_all(&dir)?;
    serde_json::to_writer_pretty(
        std::fs::File::create(dir.join("dspark-verify.json"))?,
        &json!({
            "rank":rank,"world":run.world,"layers":model.spec.layers().len(),"verify_rows":VERIFY_ROWS,
            "continuation_steps":CONTINUATION,"bit_exact":all_exact,"cases":cases,
            "scope":"target verification and cache rollback with diagnostic readbacks"
        }),
    )?;
    let vote = Tensor::from_vec(vec![if all_exact { 1.0f32 } else { 0.0 }], 1, &device)?;
    let passed = model.reduce.sum(&vote)?.to_vec1::<f32>()?[0] == run.world as f32;
    ensure!(
        passed,
        "DSpark target verification differs from serial decoding; inspect dspark-verify.json"
    );
    Ok(())
}
