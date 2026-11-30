//! The split index paths against the launches every rank made before, on one device: the ranks of a group run one after
//! the other over the same cache, and their collective is a concatenation or a sum on that device. Also the rows of a
//! batched decode step against single-row steps.

use candle_core::{DType, Device, Result, Tensor};

use super::{
    build, filled_cache, random_input, time_us,
    verify::{capture, latent_of, overwrite, past_tensor, replay_us, same_bits},
    FillCase, BENCH_FORMATS, SEED, TP4_HEADS, TP8_HEADS,
};
use crate::{
    models::glm5_next::{
        config::Glm5NextKvFormat,
        mla::{
            index_plan::{IndexSharding, PoolShards, RowShares, POOL_SHARD_MIN_STRIDE},
            Glm5NextMla, Glm5NextMlaCache,
        },
        tuning::{DecodeRows, IndexDecode, IndexShard},
    },
    v100::{glm5_mla as kernels, glm5_mla_index as index_kernels},
};

const WORLDS: [usize; 3] = [2, 4, 8];
const BENCH_WORLD: usize = 4;
// A single row past this many tokens (and three more) splits its pools; twice as many tokens start the next bucket.
const SPLIT_TOKENS: usize = POOL_SHARD_MIN_STRIDE / 2 * kernels::KPOOL;
// Pools between equal pooled keys in the caches that tie: the cut of the top 512 then falls inside a run of equal scores.
const TIE_PERIOD: usize = 37;
const DECODE_STEPS: usize = 3;
// Larger than the 6 MiB L2, so every timed replay starts cold.
const EVICT_HALVES: usize = 16 << 20;

// A step that is finished and projected, ready for its index launches, which read the cache and write nothing to it.
struct Pending {
    store: kernels::LatentCache,
    step: kernels::Step,
    qp: Tensor,
    w_idx: Tensor,
}

// Runs the finish and the q projection of `x [batch, tokens, hidden]` after the cache's tokens and advances the cache.
fn pending(
    mla: &Glm5NextMla,
    cache: &mut Glm5NextMlaCache,
    x: &Tensor,
    past: Option<Tensor>,
) -> Result<Pending> {
    let (b, s, hid) = x.dims3()?;
    let store = cache
        .latent_store(b, s, x.device())?
        .with_device_past(past)?;
    let step = kernels::Step {
        batch: b,
        tokens: s,
        past: cache.seqlen,
    };
    let xp = mla
        .x_proj
        .forward(&x.contiguous()?.reshape((b * s, hid))?)?;
    let fin = kernels::finish(&xp, &mla.finish_weights(), &store, step)?;
    let qp = mla.q_proj.forward(&fin.q_lora)?;
    cache.seqlen += s;
    Ok(Pending {
        store,
        step,
        qp,
        w_idx: fin.w_idx,
    })
}

fn q_col(mla: &Glm5NextMla) -> usize {
    mla.local_heads * mla.qk_nope_head_dim
}

// A cache whose sequences hold `ctx` tokens with zero latents and random pooled index keys, room for `room` more. With a
// `period` the keys repeat every `period` pools, so many pools score exactly alike.
fn keyed_cache(
    dev: &Device,
    batch: usize,
    ctx: usize,
    period: Option<usize>,
    room: usize,
) -> Result<Glm5NextMlaCache> {
    let mut cache = Glm5NextMlaCache::with_format(ctx + room, Glm5NextKvFormat::F16);
    let store = cache.latent_store(batch, ctx, dev)?;
    let pools = ctx / kernels::KPOOL;
    let keys = match period {
        None => Tensor::randn(0f32, 1f32, (pools, kernels::INDEX_DIM), dev)?,
        Some(period) => {
            let base = Tensor::randn(0f32, 1f32, (period, kernels::INDEX_DIM), dev)?;
            let ids: Vec<u32> = (0..pools).map(|p| (p % period) as u32).collect();
            base.index_select(&Tensor::from_vec(ids, pools, dev)?, 0)?
        }
    };
    let keys = keys
        .to_dtype(DType::F16)?
        .unsqueeze(0)?
        .repeat((batch, 1, 1))?;
    store.kpool().slice_set(&keys, 1, 0)?;
    cache.seqlen = ctx;
    Ok(cache)
}

// Every rank's share of the step selected on its own, then laid out as the all-gather lays the shares out. The shares
// are joined on the host: candle has no i32 copy kernel for a device cat.
fn gathered_rows(
    p: &Pending,
    q_col: usize,
    shares: RowShares,
    world: usize,
) -> Result<Vec<Vec<i32>>> {
    let mut gathered = Vec::with_capacity(world * shares.share());
    for rank in 0..world {
        let (front, back) = shares.halves_of_rank(rank);
        let share = kernels::RowShare {
            front,
            back,
            half: shares.half(),
        };
        let selected = kernels::index_select_rows(&p.qp, q_col, &p.w_idx, &p.store, p.step, share)?;
        gathered.extend(selected.to_vec2::<i32>()?);
    }
    Ok((0..shares.rows())
        .map(|row| gathered[shares.unfold_source_row(row)].clone())
        .collect())
}

// One more step of `tokens` tokens per sequence: its rows selected in shares of 2, 4 and 8 ranks against the whole step.
fn rows_match(
    mla: &Glm5NextMla,
    cache: &mut Glm5NextMlaCache,
    tokens: usize,
    dev: &Device,
) -> Result<()> {
    let batch = latent_of(cache)?.batch();
    let x = random_input(dev, batch, tokens)?;
    let p = pending(mla, cache, &x, None)?;
    assert!(p.step.sparse(), "{:?} does not select", p.step);
    let q_col = q_col(mla);
    let whole =
        kernels::index_select(&p.qp, q_col, &p.w_idx, &p.store, p.step)?.to_vec2::<i32>()?;
    for world in WORLDS {
        let shares = RowShares::new(p.step.rows(), tokens, world);
        let shared = gathered_rows(&p, q_col, shares, world)?;
        for (row, (got, want)) in shared.iter().zip(&whole).enumerate() {
            assert_eq!(
                got, want,
                "{:?} over {world} ranks: row {row} selects other pools",
                p.step
            );
        }
        assert_eq!(shared.len(), whole.len());
    }
    Ok(())
}

// Prefill steps with their rows shared: odd and even token counts, a step across the dense-to-sparse switch at 2052
// tokens, several sequences so that shares end inside and between them, a share left empty, and long contexts whose
// pools tie.
#[test]
fn glm5_mla_row_shares_select_like_whole_steps() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    dev.set_seed(SEED)?;
    let (mla, _) = build(TP4_HEADS, &dev)?;
    for (batch, ctx, tokens) in [
        (1, 9000, 1000),
        (1, 8190, 255),
        (3, 5000, 250),
        (1, 2040, 64),
        (2, 2300, 7),
    ] {
        for format in BENCH_FORMATS {
            let case = FillCase {
                batch,
                ctx,
                room: tokens,
                format,
            };
            let mut cache = filled_cache(&mla, &dev, case)?;
            rows_match(&mla, &mut cache, tokens, &dev)?;
            println!("glm5 mla row shares {batch}x{tokens} after {ctx} {format:?}: equal for {WORLDS:?} ranks");
        }
    }
    for (batch, ctx, period, tokens) in [
        (1, 70_000, None, 1024),
        (2, 70_000, Some(TIE_PERIOD), 256),
        (4, 20_000, Some(TIE_PERIOD), 255),
    ] {
        let mut cache = keyed_cache(&dev, batch, ctx, period, 2 * tokens)?;
        rows_match(&mla, &mut cache, tokens, &dev)?;
        rows_match(&mla, &mut cache, tokens, &dev)?;
        println!(
            "glm5 mla row shares {batch}x{tokens} after {ctx} keyed pools (period {period:?}): equal for {WORLDS:?} ranks"
        );
    }
    Ok(())
}

fn pool_shards(step: kernels::Step, world: usize) -> Option<PoolShards> {
    let kernels::DecodeBucket::Sparse { stride } = kernels::DecodeBucket::of(step) else {
        return None;
    };
    IndexSharding::new(0, world, IndexShard::Rows, IndexDecode::Sharded).pool_shards(stride)
}

fn qside<'a>(mla: &'a Glm5NextMla, p: &'a Pending) -> index_kernels::RowQside<'a> {
    index_kernels::RowQside {
        qp: &p.qp,
        q_col: q_col(mla),
        w_idx: &p.w_idx,
        w_k: &mla.attn_k_b,
        cache: &p.store,
        step: p.step,
    }
}

// Every rank's q side run in turn; the candidates summed as the all-reduce sums them, and each rank's absorb.
fn summed_candidates(
    row: &index_kernels::RowQside<'_>,
    shards: PoolShards,
) -> Result<(Tensor, Vec<Tensor>)> {
    let mut sum: Option<Tensor> = None;
    let mut absorbed = Vec::with_capacity(shards.world);
    for rank in 0..shards.world {
        let part = index_kernels::absorb_score_shard(row, shards, rank)?;
        sum = Some(match sum {
            None => part.candidates,
            Some(sum) => (sum + part.candidates)?,
        });
        absorbed.push(part.q_abs);
    }
    Ok((sum.expect("a group has ranks"), absorbed))
}

// Single-row steps long enough to split their pools over 2, 4 and 8 ranks against the whole row: the selection element
// for element and the absorb bit for bit, with the past by value and on the device, at both ends of the first two
// buckets that split, with pools that tie.
#[test]
fn glm5_mla_pool_shards_select_like_the_whole_row() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    dev.set_seed(SEED)?;
    let (mla, _) = build(TP4_HEADS, &dev)?;
    for (ctx, period) in [
        (SPLIT_TOKENS + 4, None),
        (SPLIT_TOKENS + 4500, Some(TIE_PERIOD)),
        (2 * SPLIT_TOKENS - 72, Some(TIE_PERIOD)),
        (2 * SPLIT_TOKENS + 8928, None),
        (4 * SPLIT_TOKENS - 144, Some(TIE_PERIOD)),
    ] {
        for device_past in [false, true] {
            let mut cache = keyed_cache(&dev, 1, ctx, period, DECODE_STEPS)?;
            let mut split = 0;
            for _ in 0..DECODE_STEPS {
                let past = if device_past {
                    Some(past_tensor(cache.seqlen, &dev)?)
                } else {
                    None
                };
                let p = pending(&mla, &mut cache, &random_input(&dev, 1, 1)?, past)?;
                let row = qside(&mla, &p);
                let (q_abs, sel) = kernels::absorb_select(
                    row.qp, row.q_col, row.w_idx, row.w_k, row.cache, row.step,
                )?;
                let want = sel.to_vec2::<i32>()?;
                for world in WORLDS {
                    let Some(shards) = pool_shards(p.step, world) else {
                        continue;
                    };
                    let (sum, absorbed) = summed_candidates(&row, shards)?;
                    let got = index_kernels::merge_candidates(&sum, shards)?.to_vec2::<i32>()?;
                    assert_eq!(
                        got, want,
                        "{:?} over {world} ranks (device past {device_past}): other pools",
                        p.step
                    );
                    for (rank, mine) in absorbed.iter().enumerate() {
                        assert!(
                            same_bits(mine, &q_abs)?,
                            "{:?}: rank {rank} of {world} absorbs differently",
                            p.step
                        );
                    }
                    split += 1;
                }
            }
            assert!(
                split >= DECODE_STEPS,
                "no step at {ctx} tokens split its pools"
            );
            println!(
                "glm5 mla pool shards at {ctx} tokens (period {period:?}, device past {device_past}): {split} splits equal"
            );
        }
    }
    Ok(())
}

// A captured split q side replays like the eager one, and with the past and the query moved inside its bucket like the
// whole row from there: the runs follow the device past, nothing of the capture's past is baked in.
#[test]
fn glm5_mla_pool_shards_replay_in_a_graph() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    dev.set_seed(SEED)?;
    let (mla, _) = build(TP4_HEADS, &dev)?;
    for (ctx, moved) in [
        (SPLIT_TOKENS + 4500, SPLIT_TOKENS + 10_501),
        (2 * SPLIT_TOKENS + 500, 2 * SPLIT_TOKENS + 9003),
    ] {
        for world in WORLDS {
            let mut cache = keyed_cache(&dev, 1, moved + 1, Some(TIE_PERIOD), 1)?;
            cache.seqlen = ctx;
            let past = past_tensor(ctx, &dev)?;
            let p = pending(
                &mla,
                &mut cache,
                &random_input(&dev, 1, 1)?,
                Some(past.clone()),
            )?;
            let moved_step = kernels::Step {
                past: moved,
                ..p.step
            };
            assert_eq!(
                kernels::DecodeBucket::of(p.step),
                kernels::DecodeBucket::of(moved_step),
                "the moved past must stay in its bucket"
            );
            let Some(shards) = pool_shards(p.step, world) else {
                continue;
            };
            let row = qside(&mla, &p);
            let run = || -> Result<Tensor> {
                let (sum, _) = summed_candidates(&row, shards)?;
                index_kernels::merge_candidates(&sum, shards)
            };
            let whole =
                |step: kernels::Step, store: &kernels::LatentCache| -> Result<Vec<Vec<i32>>> {
                    kernels::absorb_select(row.qp, row.q_col, row.w_idx, row.w_k, store, step)?
                        .1
                        .to_vec2::<i32>()
                };
            let want = whole(p.step, &p.store)?;
            assert_eq!(run()?.to_vec2::<i32>()?, want, "eager split at {ctx}");
            let (graph, out) = capture(&dev, &run)?;
            assert_eq!(out.to_vec2::<i32>()?, want, "captured split at {ctx}");

            let qp = Tensor::randn(0f32, 1f32, p.qp.dims(), &dev)?.to_dtype(DType::F16)?;
            let w_idx = Tensor::randn(0f32, 0.1f32, p.w_idx.dims(), &dev)?;
            overwrite(&p.qp, &qp)?;
            overwrite(&p.w_idx, &w_idx)?;
            overwrite(&past, &past_tensor(moved, &dev)?)?;
            graph.launch()?;
            dev.synchronize()?;
            let host = latent_of(&cache)?.clone();
            assert_eq!(
                out.to_vec2::<i32>()?,
                whole(moved_step, &host)?,
                "replayed split at {moved} over {world} ranks"
            );
            println!("glm5 mla pool shards graph {ctx} -> {moved} over {world} ranks: replay == whole row");
        }
    }
    Ok(())
}

// A batched decode step against single-row steps of each of its sequences, from the same projected rows: the finish
// outputs, the cache state and the attention output of every row bit for bit, in exact row mode.
fn batched_rows_match(
    mla: &Glm5NextMla,
    base: &Glm5NextMlaCache,
    dev: &Device,
    device_past: bool,
) -> Result<()> {
    let base_store = latent_of(base)?;
    let (batch, p) = (base_store.batch(), base.seqlen());
    let what = format!("{batch} rows after {p} (device past {device_past})");
    let past = |store: kernels::LatentCache| -> Result<kernels::LatentCache> {
        let past = if device_past {
            Some(past_tensor(p, dev)?)
        } else {
            None
        };
        store.with_device_past(past)
    };
    let w = mla.finish_weights();
    let x = random_input(dev, batch, 1)?.reshape((batch, super::HIDDEN))?;
    let xp = mla.x_proj.forward(&x)?;
    let together = past(base_store.deep_copy()?)?;
    let step = kernels::Step {
        batch,
        tokens: 1,
        past: p,
    };
    let fin = kernels::finish(&xp, &w, &together, step)?;
    let qp = mla.q_proj.forward(&fin.q_lora)?;
    let out = mla.attend_queries(&qp, &fin.w_idx, &together, None, step, None)?;
    let alone = base_store.deep_copy()?;
    let single = kernels::Step {
        batch: 1,
        tokens: 1,
        past: p,
    };
    for i in 0..batch {
        let store = past(alone.sequence(i)?)?;
        let f = kernels::finish(&xp.narrow(0, i, 1)?, &w, &store, single)?;
        assert!(
            same_bits(&f.q_lora, &fin.q_lora.narrow(0, i, 1)?)?,
            "{what}: row {i} q latent differs"
        );
        assert_eq!(
            f.w_idx.flatten_all()?.to_vec1::<f32>()?,
            fin.w_idx.narrow(0, i, 1)?.flatten_all()?.to_vec1::<f32>()?,
            "{what}: row {i} indexer weights differ"
        );
        let one = mla.attend_queries(&qp.narrow(0, i, 1)?, &f.w_idx, &store, None, single, None)?;
        assert!(
            same_bits(&one, &out.narrow(0, i, 1)?)?,
            "{what}: row {i} attention output differs"
        );
    }
    assert!(
        same_bits(
            &together.latent().narrow(1, p, 1)?,
            &alone.latent().narrow(1, p, 1)?
        )?,
        "{what}: cached latents differ"
    );
    let pools = (p + 1) / kernels::KPOOL;
    if pools > 0 {
        assert!(
            same_bits(
                &together.kpool().narrow(1, 0, pools)?,
                &alone.kpool().narrow(1, 0, pools)?
            )?,
            "{what}: pooled keys differ"
        );
    }
    assert!(
        same_bits(together.ring(), alone.ring())?,
        "{what}: incomplete pools differ"
    );
    Ok(())
}

#[test]
fn glm5_mla_batched_decode_rows_bit_exact() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    dev.set_seed(SEED)?;
    for heads in [TP4_HEADS, TP8_HEADS] {
        let mla = build(heads, &dev)?.0.with_decode_rows(DecodeRows::Exact);
        for format in BENCH_FORMATS {
            for ctx in [300, 2047, 2051, 5000, 9000] {
                for batch in [2, 3, 5, 8] {
                    let case = FillCase {
                        batch,
                        ctx,
                        room: 1,
                        format,
                    };
                    let base = filled_cache(&mla, &dev, case)?;
                    batched_rows_match(&mla, &base, &dev, false)?;
                    batched_rows_match(&mla, &base, &dev, true)?;
                }
                println!("glm5 mla batched decode heads={heads} {format:?} ctx={ctx}: rows 2, 3, 5, 8 bit-exact");
            }
        }
    }
    Ok(())
}

// Cold-L2 replay time of the q side of a single-row step: the whole row against one rank's share of four with the merge
// of all four ranks' candidates. The exchange of the candidates between the ranks is not in it.
#[test]
#[ignore]
fn glm5_mla_pool_shard_bench() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    dev.set_seed(SEED)?;
    let (mla, _) = build(TP4_HEADS, &dev)?;
    let evict = Tensor::zeros(EVICT_HALVES, DType::F16, &dev)?;
    let (flush, _) = capture(&dev, || evict.affine(1.0, 1.0))?;
    let flush_us = time_us(&dev, super::BENCH_ITERS, || flush.launch())?;
    println!("glm5 mla pool shard bench: L2 flush {flush_us:.1} us, subtracted");
    for ctx in [
        SPLIT_TOKENS + 4,
        2 * SPLIT_TOKENS - 72,
        2 * SPLIT_TOKENS + 8928,
        4 * SPLIT_TOKENS - 144,
    ] {
        let mut cache = keyed_cache(&dev, 1, ctx, None, 1)?;
        let past = past_tensor(ctx, &dev)?;
        let p = pending(&mla, &mut cache, &random_input(&dev, 1, 1)?, Some(past))?;
        let row = qside(&mla, &p);
        let Some(shards) = pool_shards(p.step, BENCH_WORLD) else {
            continue;
        };
        let (whole_graph, _) = capture(&dev, || {
            kernels::absorb_select(row.qp, row.q_col, row.w_idx, row.w_k, row.cache, row.step)
        })?;
        let whole = replay_us(&dev, &whole_graph, &flush, flush_us)?;
        let (all, _) = summed_candidates(&row, shards)?;
        let (score_graph, _) =
            capture(&dev, || index_kernels::absorb_score_shard(&row, shards, 0))?;
        let score = replay_us(&dev, &score_graph, &flush, flush_us)?;
        let (merge_graph, _) = capture(&dev, || index_kernels::merge_candidates(&all, shards))?;
        let merge = replay_us(&dev, &merge_graph, &flush, flush_us)?;
        println!(
            "glm5 mla pool shard bench ctx={ctx}: whole row {whole:.1} us, rank 0 of {BENCH_WORLD} score + candidates {score:.1} us, merge {merge:.1} us, saves {:.1} us before the exchange",
            whole - score - merge
        );
    }
    Ok(())
}
