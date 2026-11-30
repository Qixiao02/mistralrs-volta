use anyhow::Result;

use super::RunConfig;

#[cfg(not(feature = "v100"))]
pub(super) fn run(_rank: usize, _run: &RunConfig, _id: mistralrs_quant::Id) -> Result<()> {
    anyhow::bail!("graph checking needs the v100 build")
}

#[cfg(feature = "v100")]
pub(super) fn run(rank: usize, run: &RunConfig, id: mistralrs_quant::Id) -> Result<()> {
    use std::time::Instant;

    use anyhow::{ensure, Context};
    use candle_core::Tensor;

    use super::{
        f32_bytes, flat, load_model, sha, Loaded, CACHE_HEADROOM, TOKEN_FIRST, TOKEN_STRIDE,
    };
    use crate::models::deepseek41::{
        config::SegmentSpec,
        fast::DecodeMode,
        model::{LogitRows, SegmentInput},
        state::SeqState,
    };

    const RESETS: usize = 2;
    const REPEATS: usize = 3;
    const VALID_ROWS: std::ops::RangeInclusive<usize> = 1..=8;
    const ROW_COUNTS: [usize; 15] = [1, 2, 1, 3, 1, 4, 1, 5, 1, 6, 1, 7, 1, 8, 1];
    ensure!(
        run.decode_mode == DecodeMode::Graph,
        "select graph decode for the graph check"
    );
    let Loaded {
        device,
        model,
        config,
        ..
    } = load_model(rank, run, id, |config| {
        SegmentSpec::whole(run.layers.unwrap_or(config.num_hidden_layers))
    })?;
    let prompt = run.prompt(config.vocab_size)?;
    let row_counts = std::env::var("DSV41_TEST_GRAPH_ROWS")
        .ok()
        .map(|value| {
            value
                .split(',')
                .map(|row| row.parse::<usize>().context("graph row count"))
                .collect::<Result<Vec<_>>>()
        })
        .transpose()?
        .unwrap_or_else(|| ROW_COUNTS.to_vec());
    ensure!(
        !row_counts.is_empty() && row_counts.iter().all(|rows| VALID_ROWS.contains(rows)),
        "graph rows must be in 1..=8"
    );
    let capacity = prompt.len() + row_counts.iter().sum::<usize>() * REPEATS + CACHE_HEADROOM;
    let (mut eager, mut captured) = (model.new_state(capacity)?, model.new_state(capacity)?);
    let exact = |a: &Tensor, b: &Tensor, label: &str| -> Result<()> {
        let (a, b) = (flat(a)?, flat(b)?);
        ensure!(a.iter().chain(&b).all(|v| !v.is_nan()), "NaN in {label}");
        ensure!(
            a.iter()
                .map(|v| v.to_bits())
                .eq(b.iter().map(|v| v.to_bits())),
            "graph and eager differ: {label}"
        );
        Ok(())
    };
    let states_agree = |a: &SeqState, b: &SeqState| -> Result<()> {
        ensure!(
            a.position == b.position && a.ngram_history == b.ngram_history,
            "host sequence state differs"
        );
        for (layer, ring) in &a.windows {
            let other = &b.windows[layer];
            ensure!(
                ring.seen() == other.seen() && ring.valid() == other.valid(),
                "window position differs"
            );
            exact(ring.buffer(), other.buffer(), "window ring")?;
        }
        for (layer, source) in &a.sources {
            let other = &b.sources[layer];
            ensure!(source.pushed == other.pushed, "compressor position differs");
            exact(&source.kv.view()?, &other.kv.view()?, "compressed KV")?;
            exact(
                &source.index_k.view()?,
                &other.index_k.view()?,
                "index keys",
            )?;
            exact(source.carry_pool().0, other.carry_pool().0, "carried KV")?;
            exact(
                source.carry_pool().1,
                other.carry_pool().1,
                "carried scores",
            )?;
        }
        Ok(())
    };
    let dir = run.output.join(format!("rank{rank}"));
    std::fs::create_dir_all(&dir)?;
    let mut timings = Vec::new();
    let mut hashes = Vec::new();
    for reset in 0..RESETS {
        eager.reset();
        captured.reset();
        let reset_prompt: Vec<_> = prompt
            .iter()
            .take(if reset == 0 {
                prompt.len()
            } else {
                prompt.len().div_ceil(2)
            })
            .map(|&token| ((token as usize + reset * TOKEN_STRIDE) % config.vocab_size) as u32)
            .collect();
        for (side, state) in [&mut eager, &mut captured].into_iter().enumerate() {
            eprintln!("DSV41 graph check rank {rank}: reset {reset} prefill side {side}");
            model
                .forward_prefill_probed(
                    SegmentInput {
                        start: 0,
                        tokens: Some(&reset_prompt),
                        stream: None,
                    },
                    LogitRows::Last,
                    state,
                    &mut |_, _| Ok(()),
                    &mut |_, _, _| Ok(()),
                )
                .with_context(|| format!("prefill reset {reset} side {side}"))?;
            device
                .synchronize()
                .with_context(|| format!("prefill sync reset {reset} side {side}"))?;
        }
        for &rows in &row_counts {
            for repeat in 0..REPEATS {
                let start = eager.position;
                eprintln!("DSV41 graph check rank {rank}: reset {reset} rows {rows} repeat {repeat} at {start}");
                let tokens: Vec<u32> = (start..start + rows)
                    .map(|p| ((TOKEN_FIRST + p * TOKEN_STRIDE + reset) % config.vocab_size) as u32)
                    .collect();
                device.synchronize()?;
                let clock = Instant::now();
                let expected_graph = rows == 1 && (repeat > 0 || captured.decode.has_graph());
                let got = model
                    .forward(
                        SegmentInput {
                            start,
                            tokens: Some(&tokens),
                            stream: None,
                        },
                        LogitRows::Last,
                        &mut captured,
                    )
                    .with_context(|| format!("graph forward rows {rows} repeat {repeat}"))?;
                let graph_active = captured.decode.executed_graph();
                ensure!(
                    graph_active == expected_graph,
                    "graph execution path differs from the supported row count"
                );
                if graph_active && std::env::var_os("DSV41_TEST_GRAPH_DOT").is_some() {
                    captured.decode.write_debug_dot(
                        &dir.join(format!("graph-{reset}-{rows}-{repeat}-p{start}.dot")),
                    )?;
                }
                device
                    .synchronize()
                    .with_context(|| format!("graph sync rows {rows} repeat {repeat}"))?;
                let graph_ms = clock.elapsed().as_secs_f64() * 1000.0;
                let clock = Instant::now();
                let want = model.forward_observed(
                    SegmentInput {
                        start,
                        tokens: Some(&tokens),
                        stream: None,
                    },
                    LogitRows::Last,
                    &mut eager,
                    &mut |_, _| Ok(()),
                )?;
                device.synchronize()?;
                let eager_ms = clock.elapsed().as_secs_f64() * 1000.0;
                let logits = flat(got.logits.as_ref().context("missing graph logits")?)?;
                ensure!(logits.iter().all(|v| v.is_finite()), "non-finite logits");
                hashes.push(sha(&f32_bytes(&logits)));
                exact(
                    got.logits.as_ref().context("missing graph logits")?,
                    want.logits.as_ref().context("missing eager logits")?,
                    "logits",
                )?;
                exact(&got.stream.h, &want.stream.h, "settled streams")?;
                exact(&got.stream.pre_mix, &want.stream.pre_mix, "settled mix")?;
                states_agree(&captured, &eager)?;
                timings.push(serde_json::json!({"reset":reset,"rows":rows,"repeat":repeat,"start":start,"graph_active":graph_active,"graph_ms":graph_ms,"eager_ms":eager_ms,"bit_exact":true}));
            }
        }
    }
    serde_json::to_writer_pretty(
        std::fs::File::create(dir.join("report.json"))?,
        &serde_json::json!({"rank":rank,"world":run.world,"layers":model.spec.layers().len(),"captured_rows":[1],"eager_fallback_rows":[2,3,4,5,6,7,8],"checks":timings,"hashes":hashes,"scope":"correctness with cache readbacks; timings are not standalone performance acceptance"}),
    )?;
    eprintln!(
        "DSV41 graph check rank {rank}: all {} paired calls are bit exact",
        timings.len()
    );
    Ok(())
}
