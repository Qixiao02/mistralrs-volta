//! The MLA layer on four tensor-parallel ranks (GPUs 0-3, one thread each, random weights): the index shared between the
//! ranks against every rank scoring everything, pass by pass on the same inputs, eager and replayed from a graph.

use std::{
    collections::HashMap,
    sync::{Arc, Barrier},
    time::Instant,
};

use candle_core::{DType, Device, Result, Tensor};
use mistralrs_quant::{Comm, Id, ShardedSafeTensors};

use super::{
    glm_config, max_rel_diff,
    verify::{capture, overwrite, past_tensor, same_bits},
    HIDDEN, OUT_TOL, TP4_HEADS,
};
use crate::{
    models::glm5_next::{
        config::{Glm5NextConfig, Glm5NextKvFormat},
        mla::{index_plan::POOL_SHARD_MIN_STRIDE, Glm5NextMla, Glm5NextMlaCache},
        tuning::{DecodeRows, IndexDecode, IndexShard},
    },
    v100::glm5_mla as kernels,
};

const WORLD: usize = 4;
// A single row past this many tokens (and three more) splits its pools; twice as many tokens start the next bucket.
const SPLIT_TOKENS: usize = POOL_SHARD_MIN_STRIDE / 2 * kernels::KPOOL;
const TIE_PERIOD: usize = 37;
const DECODE_STEPS: usize = 4;
const REPLAYS: usize = 6;
const BENCH_REPLAYS: usize = 200;
const BENCH_PREFILL_ROWS: usize = 4096;
const BENCH_PREFILL_PASSES: usize = 3;

// The whole layer's weights on the host, so that every rank loads its shard of the same values.
fn host_weights(cfg: &Glm5NextConfig) -> Result<HashMap<String, Tensor>> {
    let cpu = Device::Cpu;
    let (h, q, r, dq, v) = (
        cfg.hidden_size,
        cfg.q_lora_rank,
        cfg.kv_lora_rank,
        cfg.qk_nope_head_dim,
        cfg.v_head_dim,
    );
    let (hi, di, heads) = (
        cfg.index_n_heads,
        cfg.index_head_dim,
        cfg.num_attention_heads,
    );
    let mut t = HashMap::new();
    let mut linear = |name: &str, out: usize, inp: usize| -> Result<()> {
        let w = Tensor::randn(0f32, (inp as f32).powf(-0.5), (out, inp), &cpu)?;
        t.insert(format!("{name}.weight"), w.to_dtype(DType::F16)?);
        Ok(())
    };
    linear("q_a_proj", q, h)?;
    linear("q_b_proj", heads * dq, q)?;
    linear("kv_a_proj_with_mqa", r, h)?;
    linear("o_proj", h, heads * v)?;
    linear("indexer.wq_b", hi * di, q)?;
    linear("indexer.wk", di, h)?;
    linear("indexer.weights_proj", hi, h)?;
    linear("indexer.k_pool.gate", di, h)?;
    let near_one = |n: usize| -> Result<Tensor> { Tensor::randn(1f32, 0.1, n, &cpu) };
    t.insert("q_a_layernorm.weight".into(), near_one(q)?);
    t.insert("kv_a_layernorm.weight".into(), near_one(r)?);
    t.insert("indexer.k_norm.weight".into(), near_one(di)?);
    t.insert(
        "indexer.k_norm.bias".into(),
        Tensor::randn(0f32, 0.1, di, &cpu)?,
    );
    t.insert(
        "indexer.k_pool.ape".into(),
        Tensor::randn(0f32, 0.5, (cfg.kpool_size, di), &cpu)?,
    );
    t.insert(
        "attn_k_b.weight".into(),
        Tensor::randn(0f32, (dq as f32).powf(-0.5), (heads, r, dq), &cpu)?.to_dtype(DType::F16)?,
    );
    t.insert(
        "attn_v_b.weight".into(),
        Tensor::randn(0f32, (r as f32).powf(-0.5), (heads, v, r), &cpu)?.to_dtype(DType::F16)?,
    );
    Ok(t)
}

// One rank: the layer with every rank scoring everything (`whole`) and with the index shared (`shared`), same weights.
struct Rank<'a> {
    rank: usize,
    dev: Device,
    whole: Glm5NextMla,
    shared: Glm5NextMla,
    barrier: &'a Barrier,
}

// Runs `work` on every rank's thread; the ranks must make the same collectives in the same order.
fn run_ranks(work: impl Fn(&Rank<'_>) -> Result<()> + Sync) -> Result<()> {
    let cfg = glm_config(WORLD * TP4_HEADS);
    let weights = host_weights(&cfg)?;
    let id = Id::new();
    let barrier = Barrier::new(WORLD);
    std::thread::scope(|s| -> Result<()> {
        let handles: Vec<_> = (0..WORLD)
            .map(|rank| {
                let (cfg, weights, barrier, work) = (&cfg, &weights, &barrier, &work);
                s.spawn(move || -> Result<()> {
                    let dev = Device::new_cuda(rank)?;
                    dev.as_cuda_device()?
                        .cuda_stream()
                        .context()
                        .bind_to_thread()
                        .map_err(candle_core::Error::wrap)?;
                    let comm = Arc::new(Comm::from_device(id, &dev, rank, WORLD)?);
                    barrier.wait();
                    let load = || -> Result<Glm5NextMla> {
                        let on_device = weights
                            .iter()
                            .map(|(name, t)| Ok((name.clone(), t.to_device(&dev)?)))
                            .collect::<Result<HashMap<_, _>>>()?;
                        let vb = ShardedSafeTensors::wrap(on_device, DType::F16, dev.clone());
                        Ok(Glm5NextMla::load(vb, cfg, &comm)?.with_decode_rows(DecodeRows::Exact))
                    };
                    let whole =
                        load()?.with_index_switches(IndexShard::Off, IndexDecode::Replicated);
                    let shared =
                        load()?.with_index_switches(IndexShard::Rows, IndexDecode::Sharded);
                    assert!(whole.latent_kernels && shared.index.world == WORLD);
                    let result = work(&Rank {
                        rank,
                        dev,
                        whole,
                        shared,
                        barrier,
                    });
                    if let Err(err) = &result {
                        eprintln!("rank {rank} failed: {err:?}");
                    }
                    result
                })
            })
            .collect();
        for handle in handles {
            handle.join().expect("rank thread panicked")?;
        }
        Ok(())
    })
}

// Two caches of one device with the same state: `ctx` tokens per sequence, zero latents and the pooled keys `keys`
// (`[pools, 128]` on the host), room for `room` more.
fn keyed_pair(
    dev: &Device,
    batch: usize,
    ctx: usize,
    keys: &Tensor,
    room: usize,
) -> Result<(Glm5NextMlaCache, Glm5NextMlaCache)> {
    let pools = ctx / kernels::KPOOL;
    let keys = keys
        .narrow(0, 0, pools)?
        .to_device(dev)?
        .to_dtype(DType::F16)?
        .unsqueeze(0)?
        .repeat((batch, 1, 1))?;
    let one = || -> Result<Glm5NextMlaCache> {
        let mut cache = Glm5NextMlaCache::with_format(ctx + room, Glm5NextKvFormat::F16);
        let store = cache.latent_store(batch, ctx, dev)?;
        store.kpool().slice_set(&keys, 1, 0)?;
        cache.seqlen = ctx;
        Ok(cache)
    };
    Ok((one()?, one()?))
}

// Pooled keys on the host that repeat every TIE_PERIOD pools, so that many pools score exactly alike.
fn tied_keys(pools: usize) -> Result<Tensor> {
    let base = Tensor::randn(0f32, 1f32, (TIE_PERIOD, kernels::INDEX_DIM), &Device::Cpu)?;
    let ids: Vec<u32> = (0..pools).map(|p| (p % TIE_PERIOD) as u32).collect();
    base.index_select(&Tensor::from_vec(ids, pools, &Device::Cpu)?, 0)
}

fn host_input(batch: usize, tokens: usize) -> Result<Tensor> {
    Tensor::randn(0f32, 1f32, (batch, tokens, HIDDEN), &Device::Cpu)
}

struct Pair<'a> {
    r: &'a Rank<'a>,
    whole: Glm5NextMlaCache,
    shared: Glm5NextMlaCache,
}

// The pools of every row of the selecting steps `steps` of a pass over `batch` sequences, by (sequence, position).
fn selected_rows(
    batch: usize,
    steps: &[(usize, Tensor)],
) -> Result<HashMap<(usize, usize), Vec<i32>>> {
    let mut rows = HashMap::new();
    for (past, sel) in steps {
        let tokens = sel.dim(0)? / batch;
        for (i, pools) in sel.to_vec2::<i32>()?.into_iter().enumerate() {
            rows.insert((i / tokens, past + i % tokens), pools);
        }
    }
    Ok(rows)
}

fn step_cuts(steps: &[(usize, Tensor)]) -> Vec<(usize, usize)> {
    steps
        .iter()
        .map(|(past, sel)| (*past, sel.dims()[0]))
        .collect()
}

impl Pair<'_> {
    // One pass of `x` (on the host) through both layers on this rank: every row selects the same pools. The outputs are
    // the same bits when both layers cut the pass into the same steps; a pass that shares its rows may take wider
    // steps, which plans the attention for more rows and so merges a row's partial sums in another order.
    fn pass(&mut self, x: &Tensor, what: &str) -> Result<()> {
        let batch = x.dim(0)?;
        let x = x.to_device(&self.r.dev)?.to_dtype(DType::F16)?;
        let (want, want_sel) = self.r.whole.forward_with_selection(&x, &mut self.whole)?;
        let (got, got_sel) = self.r.shared.forward_with_selection(&x, &mut self.shared)?;
        let (got_rows, want_rows) = (
            selected_rows(batch, &got_sel)?,
            selected_rows(batch, &want_sel)?,
        );
        let dense_tokens = kernels::TOPK_POOLS * kernels::KPOOL + kernels::KPOOL - 1;
        for (row, pools) in &want_rows {
            match got_rows.get(row) {
                Some(got) => assert_eq!(
                    got, pools,
                    "{what}: rank {} selects other pools for row {row:?}",
                    self.r.rank
                ),
                // Only a row that sees every pool may be in a selecting step of one layer and not of the other.
                None => assert!(
                    row.1 < dense_tokens,
                    "{what}: row {row:?} lost its selection"
                ),
            }
        }
        for row in got_rows.keys().filter(|row| !want_rows.contains_key(*row)) {
            assert!(
                row.1 < dense_tokens,
                "{what}: row {row:?} gained a selection"
            );
        }
        if step_cuts(&got_sel) == step_cuts(&want_sel) {
            assert!(
                same_bits(&got, &want)?,
                "{what}: rank {} output differs",
                self.r.rank
            );
        } else {
            let diff = max_rel_diff(&got, &want)?;
            assert!(
                diff <= OUT_TOL,
                "{what}: rank {} output differs by {diff} with other step cuts",
                self.r.rank
            );
        }
        Ok(())
    }
}

// Prefill passes whose steps share their rows and decode steps below the pool-shard context, on real prefilled caches:
// one and two sequences, a pass cut into several steps of which the ones past 8192 tokens share, a second pass on top
// (an odd number of tokens, so shares end inside a sequence).
#[test]
fn glm5_mla_tp4_shared_rows_match_replicated() -> Result<()> {
    let cases = [(1usize, 9000usize, 600usize), (2, 9000, 255)];
    let inputs = cases
        .iter()
        .map(|&(batch, ctx, more)| host_input(batch, ctx + more + DECODE_STEPS))
        .collect::<Result<Vec<_>>>()?;
    run_ranks(|r| {
        for (&(batch, ctx, more), x) in cases.iter().zip(&inputs) {
            let total = ctx + more + DECODE_STEPS;
            let mut pair = Pair {
                r,
                whole: Glm5NextMlaCache::with_format(total, Glm5NextKvFormat::F16),
                shared: Glm5NextMlaCache::with_format(total, Glm5NextKvFormat::F16),
            };
            pair.pass(&x.narrow(1, 0, ctx)?, "prefill")?;
            pair.pass(&x.narrow(1, ctx, more)?, "second pass")?;
            for i in 0..DECODE_STEPS {
                pair.pass(&x.narrow(1, ctx + more + i, 1)?, "decode")?;
            }
            if r.rank == 0 {
                println!("glm5 mla tp4 shared rows {batch}x{ctx}+{more}: outputs and pools equal on every rank");
            }
        }
        Ok(())
    })
}

// Long contexts on keyed caches whose pools tie: a prefill pass with shared rows, eager single-row steps with split
// pools, then the captured step replayed with the past moving through its bucket.
#[test]
fn glm5_mla_tp4_pool_shards_match_replicated() -> Result<()> {
    let contexts = [SPLIT_TOKENS + 4500, 2 * SPLIT_TOKENS + 8928];
    let prefill = 1024;
    let steps = DECODE_STEPS + 1 + REPLAYS;
    let keys = tied_keys((contexts[1] + prefill + steps) / kernels::KPOOL)?;
    let chunk = host_input(1, prefill)?;
    let singles = host_input(1, steps)?;
    run_ranks(|r| {
        for ctx in contexts {
            let (whole, shared) = keyed_pair(&r.dev, 1, ctx, &keys, prefill + steps)?;
            let mut pair = Pair { r, whole, shared };
            pair.pass(&chunk, "prefill")?;
            for i in 0..DECODE_STEPS {
                pair.pass(&singles.narrow(1, i, 1)?, "decode")?;
            }
            let past = past_tensor(pair.shared.seqlen(), &r.dev)?;
            pair.shared.bind_device_past(Some(past.clone()));
            let x = singles
                .narrow(1, DECODE_STEPS, 1)?
                .to_device(&r.dev)?
                .to_dtype(DType::F16)?;
            let want = r.whole.forward(&x, &mut pair.whole)?;
            r.barrier.wait();
            let (graph, out) = capture(&r.dev, || r.shared.forward(&x, &mut pair.shared))?;
            assert!(same_bits(&out, &want)?, "captured step at {ctx} differs");
            for i in 0..REPLAYS {
                let next = singles
                    .narrow(1, DECODE_STEPS + 1 + i, 1)?
                    .to_device(&r.dev)?
                    .to_dtype(DType::F16)?;
                let want = r.whole.forward(&next, &mut pair.whole)?;
                overwrite(&past, &past_tensor(pair.shared.seqlen(), &r.dev)?)?;
                overwrite(&x, &next)?;
                r.barrier.wait();
                graph.launch()?;
                r.dev.synchronize()?;
                pair.shared.advance(1)?;
                assert!(
                    same_bits(&out, &want)?,
                    "replay {i} at {} tokens differs on rank {}",
                    pair.shared.seqlen(),
                    r.rank
                );
            }
            if r.rank == 0 {
                println!(
                    "glm5 mla tp4 pool shards from {ctx}: prefill, {DECODE_STEPS} eager steps and {REPLAYS} replays equal on every rank"
                );
            }
        }
        Ok(())
    })
}

fn mean_ms(dev: &Device, passes: usize, mut f: impl FnMut() -> Result<()>) -> Result<f64> {
    dev.synchronize()?;
    let started = Instant::now();
    for _ in 0..passes {
        f()?;
    }
    dev.synchronize()?;
    Ok(started.elapsed().as_secs_f64() * 1e3 / passes as f64)
}

// Layer time with the index shared against every rank scoring everything: a 4096-row prefill pass and graph replays of
// a single-row step, per context. Rank 0 reports; the other ranks run the same passes.
#[test]
#[ignore]
fn glm5_mla_tp4_shared_index_bench() -> Result<()> {
    let contexts = [
        8192,
        SPLIT_TOKENS / 2,
        SPLIT_TOKENS + 4500,
        2 * SPLIT_TOKENS - 72,
        2 * SPLIT_TOKENS + 8928,
    ];
    let room = BENCH_PREFILL_PASSES * BENCH_PREFILL_ROWS + 2;
    let keys = Tensor::randn(
        0f32,
        1f32,
        ((contexts[4] + room) / kernels::KPOOL, kernels::INDEX_DIM),
        &Device::Cpu,
    )?;
    let chunk = host_input(1, BENCH_PREFILL_ROWS)?;
    let single = host_input(1, 1)?;
    run_ranks(|r| {
        let chunk = chunk.to_device(&r.dev)?.to_dtype(DType::F16)?;
        let x = single.to_device(&r.dev)?.to_dtype(DType::F16)?;
        for ctx in contexts {
            let mut line = format!("glm5 mla tp4 index bench ctx={ctx}:");
            for (name, layer) in [("replicated", &r.whole), ("shared", &r.shared)] {
                let (mut cache, _) = keyed_pair(&r.dev, 1, ctx, &keys, room)?;
                let past = past_tensor(cache.seqlen(), &r.dev)?;
                cache.bind_device_past(Some(past.clone()));
                layer.forward(&x, &mut cache)?;
                overwrite(&past, &past_tensor(cache.seqlen(), &r.dev)?)?;
                r.barrier.wait();
                let (graph, _) = capture(&r.dev, || layer.forward(&x, &mut cache))?;
                r.barrier.wait();
                let step_ms = mean_ms(&r.dev, BENCH_REPLAYS, || graph.launch())?;
                cache.bind_device_past(None);
                r.barrier.wait();
                let prefill_ms = mean_ms(&r.dev, BENCH_PREFILL_PASSES, || {
                    layer.forward(&chunk, &mut cache).map(drop)
                })?;
                line += &format!(
                    " {name} step {:.1} us, {BENCH_PREFILL_ROWS}-row pass {prefill_ms:.2} ms;",
                    step_ms * 1e3
                );
            }
            if r.rank == 0 {
                println!("{line}");
            }
        }
        Ok(())
    })
}
