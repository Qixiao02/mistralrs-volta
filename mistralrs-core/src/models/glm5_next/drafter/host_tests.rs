//! Drafter tests that need no GPU: the ring bookkeeping under eager appends and fixed-size graph rounds, the candle
//! window mask, the block embeddings and the option parsers.

use std::sync::{Arc, Barrier, Mutex};

use candle_core::{DType, Device, Result, Tensor};

use super::{
    candle_ops::CandleOps,
    config::{CONV_TAPS, HEAD_DIM, INTERMEDIATE, SELECTOR_RANK},
    first_stage_taps_for_split,
    forward::{self, block_embeds, walk, DrafterOps},
    kv::{ring_mask, DrafterState, LayerRing, APPEND_FIRST, BLOCK_FIRST, CTX_LEN, RING_ROWS},
    pad_candidates_for_select,
    weights::{
        DrafterLayer, DrafterLinear, DrafterTp, DrafterWeights, DynConv, TestReduce, CONV_COEFFS,
        KV_WIDTH, Q_WIDTH,
    },
    DrafterExec, DrafterPrecision, HeadCandidates, BLOCK_ROWS, CANDIDATES, DRAFTS, HIDDEN,
    MAX_CONTEXT_ROWS, TAP_LAYERS, TAP_WIDTH, WINDOW,
};

const MASKED: f64 = 1e30;
const SMALL_WINDOW: usize = 16;
// A sequence need not start at position 0: only the last window of a prompt reaches the drafter.
const START_POS: usize = 11;
// Enough rounds to take the ring through several wraps at 4.5 rows a round.
const ROUNDS: usize = 3000;
const EAGER_EVERY: usize = 97;
const EAGER_MAX_ROWS: u64 = 20;
const MASK_EVERY: usize = 331;
const ANCHOR_STEPS: usize = 1024;
const PROMPT_ROWS: [usize; 7] = [0, 1, 37, 2040, WINDOW, WINDOW + 37, 3 * WINDOW];

fn lcg(seed: &mut u64) -> u64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *seed >> 33
}

/// What each ring slot holds: the position last stored there, and whether that row was a real context row.
struct RingModel {
    slots: Vec<Option<(usize, bool)>>,
}

impl RingModel {
    fn new() -> Self {
        Self {
            slots: vec![None; RING_ROWS],
        }
    }

    // qk_norm_rope_kernel's slot rule; rows from `real` on are the padding of a graph round's BLOCK_ROWS store
    fn store(&mut self, first: usize, rows: usize, real: usize) {
        for j in 0..rows {
            self.slots[(first + j) % RING_ROWS] = Some((first + j, j < real));
        }
    }

    // attn_ctx_rows and attn_key_row of glm5_drafter.cu: the positions a block reads; returns how many
    fn block_reads(&self, block_first: usize, ctx_len: usize) -> usize {
        let rows = ctx_len.min(RING_ROWS).min(WINDOW - 1);
        for pos in block_first - rows..block_first {
            assert_eq!(
                self.slots[pos % RING_ROWS],
                Some((pos, true)),
                "the block at {block_first} reads position {pos}"
            );
        }
        rows
    }
}

struct MaskAux {
    slots: Tensor,
    rows_plus_one: Tensor,
}

impl MaskAux {
    fn new(capacity: usize) -> Result<Self> {
        let dev = Device::Cpu;
        Ok(Self {
            slots: Tensor::arange(0f32, capacity as f32, &dev)?.reshape((1, capacity))?,
            rows_plus_one: Tensor::arange(1f32, (BLOCK_ROWS + 1) as f32, &dev)?
                .reshape((BLOCK_ROWS, 1))?,
        })
    }
}

// The candle backend's mask over the state's ring shows row i exactly the real rows inside its window.
fn mask_matches_model(state: &DrafterState, model: &RingModel, aux: &MaskAux) -> Result<()> {
    let mask = ring_mask(
        &aux.slots,
        &aux.rows_plus_one,
        RING_ROWS,
        WINDOW,
        state.filled(),
        state.head_slot(),
        MASKED,
    )?
    .to_vec2::<f32>()?;
    let block_first = state.next_pos();
    for (i, row) in mask.iter().enumerate() {
        let mut visible = 0;
        for (slot, &m) in row.iter().enumerate() {
            if m == 0.0 {
                let (pos, real) = model.slots[slot].expect("a visible slot was never written");
                assert!(
                    real && pos < block_first && block_first + i - pos < WINDOW,
                    "row {i} of the block at {block_first} sees slot {slot} holding {pos} (real {real})"
                );
                visible += 1;
            } else {
                assert_eq!(m, -MASKED as f32);
            }
        }
        assert_eq!(visible, state.filled().min(WINDOW - 1 - i), "row {i}");
    }
    Ok(())
}

struct Sequence {
    state: DrafterState,
    model: RingModel,
    taps: Tensor,
    real_rows: usize,
}

impl Sequence {
    fn new() -> Result<Self> {
        let dev = Device::Cpu;
        Ok(Self {
            state: DrafterState::new(DType::F16, KV_WIDTH, &dev, DrafterExec::Eager)?,
            model: RingModel::new(),
            taps: Tensor::zeros((MAX_CONTEXT_ROWS, TAP_WIDTH), DType::F16, &dev)?,
            real_rows: 0,
        })
    }

    fn next_first(&self) -> usize {
        if self.state.filled() == 0 {
            START_POS
        } else {
            self.state.next_pos()
        }
    }

    fn block_sees_the_window(&self, block_first: usize, ctx_len: usize) {
        let read = self.model.block_reads(block_first, ctx_len);
        assert_eq!(read, self.real_rows.min(WINDOW - 1));
    }

    // forward::append_context, then the block forward::block_hidden would run
    fn eager_append(&mut self, rows: usize) -> Result<()> {
        let first = self.next_first();
        let rows = self
            .state
            .check_append(&self.taps.narrow(0, 0, rows)?, first)?;
        self.model.store(first, rows, rows);
        self.state.commit_append(first, rows);
        self.real_rows += rows;
        self.block_sees_the_window(self.state.next_pos(), self.state.filled());
        Ok(())
    }

    // graph::round: BLOCK_ROWS rows stored at the append scalar, the block at the other two
    fn graph_round(&mut self, rows: usize) -> Result<()> {
        let first = self.next_first();
        let rows = self
            .state
            .check_append(&self.taps.narrow(0, 0, rows)?, first)?;
        let scalars = self.state.round_scalars(first, rows);
        self.model.store(scalars[APPEND_FIRST], BLOCK_ROWS, rows);
        self.real_rows += rows;
        self.block_sees_the_window(scalars[BLOCK_FIRST], scalars[CTX_LEN]);
        self.state.commit_append(first, rows);
        assert_eq!(
            (self.state.next_pos(), self.state.filled()),
            (scalars[BLOCK_FIRST], scalars[CTX_LEN])
        );
        Ok(())
    }
}

#[test]
fn graph_rounds_and_eager_appends_read_only_real_context_rows() -> Result<()> {
    let aux = MaskAux::new(RING_ROWS)?;
    for prompt in PROMPT_ROWS {
        let mut seq = Sequence::new()?;
        let mut seed = prompt as u64 + 1;
        let mut left = prompt;
        while left > 0 {
            let rows = left.min(MAX_CONTEXT_ROWS);
            seq.eager_append(rows)?;
            left -= rows;
        }
        for round in 0..ROUNDS {
            if round % EAGER_EVERY == EAGER_EVERY - 1 {
                seq.eager_append(1 + (lcg(&mut seed) % EAGER_MAX_ROWS) as usize)?;
            } else {
                seq.graph_round(1 + (lcg(&mut seed) % BLOCK_ROWS as u64) as usize)?;
            }
            if round % MASK_EVERY == 0 {
                mask_matches_model(&seq.state, &seq.model, &aux)?;
            }
        }
        assert!(
            seq.state.next_pos() > 3 * RING_ROWS,
            "the rounds must wrap the ring"
        );
        assert_eq!(seq.state.filled(), RING_ROWS);
        mask_matches_model(&seq.state, &seq.model, &aux)?;
    }
    Ok(())
}

#[test]
fn graph_rounds_of_every_size_stay_out_of_the_window() -> Result<()> {
    for rows in 1..=BLOCK_ROWS {
        let mut seq = Sequence::new()?;
        seq.eager_append(WINDOW - 3)?;
        for _ in 0..2 * RING_ROWS / rows {
            seq.graph_round(rows)?;
        }
        assert!(seq.state.next_pos() > 2 * RING_ROWS);
    }
    Ok(())
}

#[test]
fn state_checks_reject_gaps_and_bad_taps() -> Result<()> {
    let dev = Device::Cpu;
    let mut state = DrafterState::new(DType::F16, KV_WIDTH, &dev, DrafterExec::Eager)?;
    let taps = Tensor::zeros((BLOCK_ROWS, TAP_WIDTH), DType::F16, &dev)?;
    assert!(state.check_block(0).is_err());
    assert_eq!(state.check_append(&taps, 40)?, BLOCK_ROWS);
    state.commit_append(40, BLOCK_ROWS);
    assert_eq!((state.next_pos(), state.filled()), (48, BLOCK_ROWS));
    assert_eq!(state.head_slot(), 47);
    assert!(state.check_append(&taps, 47).is_err());
    assert!(state.check_append(&taps, 49).is_err());
    assert!(state.check_append(&taps.narrow(0, 0, 3)?, 48).is_ok());
    assert!(state.check_append(&taps.to_dtype(DType::F32)?, 48).is_err());
    assert!(state.check_append(&taps.narrow(1, 0, HIDDEN)?, 48).is_err());
    assert!(state.check_block(47).is_ok());
    assert!(state.check_block(48).is_err());
    assert_eq!(
        state.round_scalars(48, 3),
        [48, 51, BLOCK_ROWS + 3],
        "append first, block first, context rows"
    );
    assert_eq!(state.filled_after(RING_ROWS), RING_ROWS);
    assert_eq!(state.exec(), DrafterExec::Eager);
    Ok(())
}

#[test]
fn layer_ring_write_wraps_at_the_capacity() -> Result<()> {
    let dev = Device::Cpu;
    let ring = LayerRing {
        k: Tensor::zeros((RING_ROWS, KV_WIDTH), DType::F32, &dev)?,
        v: Tensor::zeros((RING_ROWS, KV_WIDTH), DType::F32, &dev)?,
    };
    let rows = 5;
    let first = 3 * RING_ROWS - 2;
    let row_ids = Tensor::arange(1f32, (rows + 1) as f32, &dev)?.reshape((rows, 1))?;
    let k = row_ids.broadcast_as((rows, KV_WIDTH))?.contiguous()?;
    let v = (&k * 10.0)?;
    ring.write(&k, &v, first)?;
    let k_col = ring.k.narrow(1, KV_WIDTH - 1, 1)?.flatten_all()?;
    let (k_col, v_col) = (
        k_col.to_vec1::<f32>()?,
        ring.v.narrow(1, 0, 1)?.flatten_all()?.to_vec1::<f32>()?,
    );
    for slot in 0..RING_ROWS {
        let want = (0..rows)
            .find(|j| (first + j) % RING_ROWS == slot)
            .map_or(0.0, |j| (j + 1) as f32);
        assert_eq!(k_col[slot], want, "k slot {slot}");
        assert_eq!(v_col[slot], want * 10.0, "v slot {slot}");
    }
    Ok(())
}

#[test]
fn ring_mask_matches_the_window_rule() -> Result<()> {
    for cap in [SMALL_WINDOW, SMALL_WINDOW + BLOCK_ROWS] {
        let aux = MaskAux::new(cap)?;
        for filled in [1usize, 5, 8, 9, 15, 16, 20, 24] {
            if filled > cap {
                continue;
            }
            for head in [0usize, 3, cap - 1] {
                let mask = ring_mask(
                    &aux.slots,
                    &aux.rows_plus_one,
                    cap,
                    SMALL_WINDOW,
                    filled,
                    head,
                    MASKED,
                )?
                .to_vec2::<f32>()?;
                let newest = 10 * cap + head;
                for (i, row) in mask.iter().enumerate() {
                    for (s, &m) in row.iter().enumerate() {
                        let age = (head + cap - s) % cap;
                        let pos = newest - age;
                        let visible = age < filled && newest + 1 + i - pos < SMALL_WINDOW;
                        assert_eq!(
                            m == 0.0,
                            visible,
                            "cap {cap} filled {filled} head {head} row {i} slot {s}: {m}"
                        );
                        assert!(m == 0.0 || m == -MASKED as f32);
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn block_embeds_stack_the_anchor_and_the_mask_rows() -> Result<()> {
    let dev = Device::Cpu;
    // ten significant bits, so the f16 anchor row is exact
    let anchor_row: Vec<f32> = (0..HIDDEN)
        .map(|c| (c % ANCHOR_STEPS) as f32 / 64.0)
        .collect();
    let anchor = Tensor::from_vec(anchor_row.clone(), (1, HIDDEN), &dev)?.to_dtype(DType::F16)?;
    let mask = Tensor::full(1e-5f32, (1, HIDDEN), &dev)?;
    let block = block_embeds(&anchor, &mask)?;
    assert_eq!(block.dims(), [BLOCK_ROWS, HIDDEN]);
    assert_eq!(block.dtype(), DType::F32);
    assert!(block.is_contiguous());
    let rows = block.to_vec2::<f32>()?;
    assert_eq!(rows[0], anchor_row);
    for row in &rows[1..] {
        assert!(row.iter().all(|&v| v == 1e-5));
    }
    Ok(())
}

#[test]
fn walk_takes_the_lowest_index_and_skips_nan() {
    let mut lattice = vec![vec![vec![0f32; CANDIDATES]; CANDIDATES]; DRAFTS];
    let ids: Vec<Vec<u32>> = (0..DRAFTS)
        .map(|s| (0..CANDIDATES).map(|c| (100 * s + c) as u32).collect())
        .collect();
    lattice[0][0][3] = 5.0;
    lattice[0][0][7] = 5.0;
    lattice[1][3][2] = f32::NAN;
    lattice[1][3][9] = 1.0;
    let (path, drafts) = walk(&lattice, &ids);
    assert_eq!(path[0], 3);
    assert_eq!(path[1], 9);
    assert_eq!(drafts[0], 3);
    assert_eq!(drafts[1], 109);
    assert_eq!(path[2], 0);
}

#[test]
fn exec_and_precision_parse() {
    assert_eq!("eager".parse::<DrafterExec>(), Ok(DrafterExec::Eager));
    assert_eq!(" graph\n".parse::<DrafterExec>(), Ok(DrafterExec::Graph));
    assert_eq!(DrafterExec::default(), DrafterExec::Eager);
    assert!("fast".parse::<DrafterExec>().is_err());
    assert!("".parse::<DrafterExec>().is_err());
    assert_eq!(
        "f16".parse::<DrafterPrecision>(),
        Ok(DrafterPrecision::F16Scaled)
    );
    assert_eq!(
        "f16scaled".parse::<DrafterPrecision>(),
        Ok(DrafterPrecision::F16Scaled)
    );
    assert_eq!(
        "f32".parse::<DrafterPrecision>(),
        Ok(DrafterPrecision::F32Reference)
    );
    assert_eq!(DrafterPrecision::default(), DrafterPrecision::F16Scaled);
    assert!("bf16".parse::<DrafterPrecision>().is_err());
}

#[test]
fn first_stage_taps_derived_from_split_boundary() {
    assert_eq!(TAP_LAYERS, [5, 14, 24, 33, 42]);
    assert_eq!(first_stage_taps_for_split(0), 0);
    assert_eq!(first_stage_taps_for_split(5), 0);
    assert_eq!(first_stage_taps_for_split(6), 1);
    assert_eq!(first_stage_taps_for_split(24), 2);
    assert_eq!(first_stage_taps_for_split(25), 3);
    assert_eq!(first_stage_taps_for_split(26), 3);
    assert_eq!(first_stage_taps_for_split(34), 4);
    assert_eq!(first_stage_taps_for_split(43), 5);
}

#[test]
fn pad_candidates_for_select_preserves_prefix_and_zeros_tail() -> Result<()> {
    let dev = Device::Cpu;
    let active_k = 4;
    let vals = Tensor::arange(0f32, (active_k * CANDIDATES) as f32, &dev)?
        .reshape((active_k, CANDIDATES))?;
    let ids = Tensor::arange(100u32, (100 + active_k * CANDIDATES) as u32, &dev)?
        .reshape((active_k, CANDIDATES))?;
    let padded = pad_candidates_for_select(
        &HeadCandidates {
            vals: vals.clone(),
            ids: ids.clone(),
        },
        active_k,
    )?;
    assert_eq!(padded.vals.dims(), [DRAFTS, CANDIDATES]);
    assert_eq!(padded.ids.dims(), [DRAFTS, CANDIDATES]);
    assert_eq!(
        padded.vals.narrow(0, 0, active_k)?.to_vec2::<f32>()?,
        vals.to_vec2::<f32>()?
    );
    assert_eq!(
        padded.ids.narrow(0, 0, active_k)?.to_vec2::<u32>()?,
        ids.to_vec2::<u32>()?
    );
    assert!(padded
        .vals
        .narrow(0, active_k, DRAFTS - active_k)?
        .flatten_all()?
        .to_vec1::<f32>()?
        .iter()
        .all(|&v| v == 0.0));
    assert!(padded
        .ids
        .narrow(0, active_k, DRAFTS - active_k)?
        .flatten_all()?
        .to_vec1::<u32>()?
        .iter()
        .all(|&id| id == 0));
    assert!(pad_candidates_for_select(&padded, 0).is_err());
    assert!(pad_candidates_for_select(&padded, DRAFTS + 1).is_err());
    Ok(())
}

const TEST_VOCAB: usize = 64;
const TEST_CTX_ROWS: usize = 5;
const TP4_WORLD: usize = 4;
const TP8_WORLD: usize = 8;
const TP4_REL_TOL: f32 = 1e-5;

fn seeded_f32(
    rows: usize,
    cols: usize,
    seed_init: u64,
    scale: f32,
    dev: &Device,
) -> Result<Tensor> {
    let mut seed = seed_init;
    let vals: Vec<f32> = (0..rows * cols)
        .map(|_| ((lcg(&mut seed) % 2048) as f32 - 1024.0) * (scale / 1024.0))
        .collect();
    Tensor::from_vec(vals, (rows, cols), dev)
}

fn synthetic_tp1_weights(dev: &Device) -> Result<DrafterWeights> {
    let lin = |out: usize, inp: usize, seed: u64| -> Result<DrafterLinear> {
        DrafterLinear::dense_only(seeded_f32(out, inp, seed, 0.02, dev)?)
    };
    let qkv = lin(Q_WIDTH + 2 * KV_WIDTH, HIDDEN, 11)?;
    let kv = DrafterLinear::shared_rows(&qkv, Q_WIDTH, 2 * KV_WIDTH)?;
    let layer = DrafterLayer {
        input_norm: seeded_f32(1, HIDDEN, 12, 0.2, dev)?
            .flatten_all()?
            .affine(1.0, 1.0)?,
        post_norm: seeded_f32(1, HIDDEN, 13, 0.2, dev)?
            .flatten_all()?
            .affine(1.0, 1.0)?,
        qkv,
        kv,
        o: lin(HIDDEN, Q_WIDTH, 14)?,
        q_norm: seeded_f32(1, HEAD_DIM, 15, 0.2, dev)?
            .flatten_all()?
            .affine(1.0, 1.0)?,
        k_norm: seeded_f32(1, HEAD_DIM, 16, 0.2, dev)?
            .flatten_all()?
            .affine(1.0, 1.0)?,
        attn_conv: DynConv {
            base: seeded_f32(2 * CONV_TAPS, HIDDEN, 17, 0.05, dev)?
                .reshape((2, CONV_TAPS, HIDDEN))?,
            proj: lin(CONV_COEFFS, HIDDEN, 18)?,
        },
        mlp_conv: DynConv {
            base: seeded_f32(2 * CONV_TAPS, HIDDEN, 19, 0.05, dev)?
                .reshape((2, CONV_TAPS, HIDDEN))?,
            proj: lin(CONV_COEFFS, HIDDEN, 20)?,
        },
        gate_up: lin(2 * INTERMEDIATE, HIDDEN, 21)?,
        down: lin(HIDDEN, INTERMEDIATE, 22)?,
    };
    Ok(DrafterWeights {
        tp: DrafterTp::replicated(),
        all_reduce: None,
        test_reduce: None,
        w8: false,
        fc: lin(HIDDEN, TAP_WIDTH, 23)?,
        hidden_norm: seeded_f32(1, HIDDEN, 24, 0.2, dev)?
            .flatten_all()?
            .affine(1.0, 1.0)?,
        norm: seeded_f32(1, HIDDEN, 25, 0.2, dev)?
            .flatten_all()?
            .affine(1.0, 1.0)?,
        layers: vec![layer],
        hidden_projection: lin(SELECTOR_RANK, HIDDEN, 26)?,
        pred_codebook: seeded_f32(TEST_VOCAB, SELECTOR_RANK, 27, 0.1, dev)?,
        succ_codebook: seeded_f32(TEST_VOCAB, SELECTOR_RANK, 28, 0.1, dev)?,
    })
}

fn barrier_sum_reducer(world: usize) -> TestReduce {
    let barrier = Barrier::new(world);
    let parts: Mutex<Vec<Option<Tensor>>> = Mutex::new(vec![None; world]);
    let summed: Mutex<Option<Tensor>> = Mutex::new(None);
    Arc::new(move |rank: usize, xs: &Tensor| -> Result<Tensor> {
        parts.lock().unwrap()[rank] = Some(xs.clone());
        barrier.wait();
        if rank == 0 {
            let mut guard = parts.lock().unwrap();
            let mut acc = guard[0].take().unwrap();
            for item in guard.iter_mut().skip(1) {
                acc = (&acc + item.take().unwrap())?;
            }
            *summed.lock().unwrap() = Some(acc);
        }
        barrier.wait();
        let out = summed.lock().unwrap().as_ref().unwrap().clone();
        barrier.wait();
        Ok(out)
    })
}

#[test]
fn drafter_tp_geometry_and_ring_scaling() -> Result<()> {
    for valid in [2usize, 4, 8] {
        assert!(DrafterTp::can_shard(valid), "world {valid}");
    }
    for invalid in [0usize, 1, 3, 5, 6, 16] {
        assert!(!DrafterTp::can_shard(invalid), "world {invalid}");
    }
    let tp4 = DrafterTp::shard(2, TP4_WORLD)?;
    assert_eq!(
        (
            tp4.q_heads,
            tp4.kv_heads,
            tp4.q_width,
            tp4.kv_width,
            tp4.inter,
            tp4.tap_width
        ),
        (8, 2, 1024, 256, 3072, 5120)
    );
    let tp8 = DrafterTp::shard(7, TP8_WORLD)?;
    assert_eq!(
        (
            tp8.q_heads,
            tp8.kv_heads,
            tp8.q_width,
            tp8.kv_width,
            tp8.inter,
            tp8.tap_width
        ),
        (4, 1, 512, 128, 1536, 2560)
    );
    let dev = Device::Cpu;
    let s1 = DrafterState::new(DType::F16, KV_WIDTH, &dev, DrafterExec::Eager)?;
    let s4 = DrafterState::new(DType::F16, tp4.kv_width, &dev, DrafterExec::Eager)?;
    let s8 = DrafterState::new(DType::F16, tp8.kv_width, &dev, DrafterExec::Eager)?;
    assert_eq!(s4.bytes() * TP4_WORLD, s1.bytes());
    assert_eq!(s8.bytes() * TP8_WORLD, s1.bytes());
    Ok(())
}

#[test]
fn tp4_sharded_forward_matches_replicated_on_cpu() -> Result<()> {
    let dev = Device::Cpu;
    let w1 = synthetic_tp1_weights(&dev)?;
    let taps = seeded_f32(TEST_CTX_ROWS, TAP_WIDTH, 101, 0.5, &dev)?.to_dtype(DType::F16)?;
    let anchor_embed = seeded_f32(1, HIDDEN, 102, 0.5, &dev)?.to_dtype(DType::F16)?;
    let mask_embed = seeded_f32(1, HIDDEN, 103, 1e-4, &dev)?;
    let mut seed = 104u64;
    let cand_ids: Vec<u32> = (0..DRAFTS * CANDIDATES)
        .map(|_| (lcg(&mut seed) % TEST_VOCAB as u64) as u32)
        .collect();
    let cand_vals: Vec<f32> = (0..DRAFTS)
        .flat_map(|_| (0..CANDIDATES).map(|c| 5.0 - c as f32 * 0.25))
        .collect();
    let cands = HeadCandidates {
        vals: Tensor::from_vec(cand_vals, (DRAFTS, CANDIDATES), &dev)?,
        ids: Tensor::from_vec(cand_ids, (DRAFTS, CANDIDATES), &dev)?,
    };

    let ops1 = CandleOps::new(
        DrafterPrecision::F32Reference,
        1e-6,
        10_000.0,
        DrafterTp::replicated(),
        &dev,
    )?;
    let mut state1 = DrafterState::new(DType::F32, KV_WIDTH, &dev, DrafterExec::Eager)?;
    forward::append_context(&ops1, &w1, &mut state1, &taps, START_POS, None)?;
    let last_pos = state1.next_pos() - 1;
    let want_hidden = forward::block_hidden(
        &ops1,
        &w1,
        &state1,
        &anchor_embed,
        &mask_embed,
        last_pos,
        None,
    )?;
    let want_drafts = ops1.select(&w1, &want_hidden, &cands, 3, &mut None)?;

    let reducer = barrier_sum_reducer(TP4_WORLD);
    let shards: Vec<DrafterWeights> = (0..TP4_WORLD)
        .map(|r| w1.slice_for_tp_test(r, TP4_WORLD, Some(Arc::clone(&reducer))))
        .collect::<Result<Vec<_>>>()?;

    let rank_outs = std::thread::scope(|s| {
        let handles: Vec<_> = shards
            .iter()
            .map(|ws| {
                let taps = &taps;
                let anchor_embed = &anchor_embed;
                let mask_embed = &mask_embed;
                let cands = &cands;
                s.spawn(move || -> Result<(Tensor, Tensor, Tensor, Vec<u32>)> {
                    let dev = Device::Cpu;
                    let ops = CandleOps::new(
                        DrafterPrecision::F32Reference,
                        1e-6,
                        10_000.0,
                        ws.tp,
                        &dev,
                    )?;
                    let mut st =
                        DrafterState::new(DType::F32, ws.tp.kv_width, &dev, DrafterExec::Eager)?;
                    forward::append_context(&ops, ws, &mut st, taps, START_POS, None)?;
                    let h = forward::block_hidden(
                        &ops,
                        ws,
                        &st,
                        anchor_embed,
                        mask_embed,
                        last_pos,
                        None,
                    )?;
                    let d = ops.select(ws, &h, cands, 3, &mut None)?;
                    let rk = st.rings()[0]
                        .k
                        .narrow(0, START_POS, TEST_CTX_ROWS)?
                        .contiguous()?;
                    let rv = st.rings()[0]
                        .v
                        .narrow(0, START_POS, TEST_CTX_ROWS)?
                        .contiguous()?;
                    Ok((rk, rv, h, d))
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect::<Result<Vec<_>>>()
    })?;

    let want_vec = want_hidden.flatten_all()?.to_vec1::<f32>()?;
    let max_want = want_vec.iter().fold(0f32, |m, v| m.max(v.abs()));
    let want_rk = state1.rings()[0].k.narrow(0, START_POS, TEST_CTX_ROWS)?;
    let want_rv = state1.rings()[0].v.narrow(0, START_POS, TEST_CTX_ROWS)?;
    let ref_h0 = rank_outs[0].2.flatten_all()?.to_vec1::<f32>()?;

    for (rank, (rk, rv, h, drafts)) in rank_outs.iter().enumerate() {
        let got_vec = h.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(got_vec, ref_h0, "TP4 rank {rank} diverged from rank 0");
        let max_diff = got_vec
            .iter()
            .zip(&want_vec)
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(
            max_diff <= TP4_REL_TOL * max_want,
            "TP4 rank {rank} rel diff {}",
            max_diff / max_want
        );
        assert_eq!(drafts, &want_drafts, "TP4 rank {rank} drafts");

        let wrk = want_rk
            .narrow(1, rank * 256, 256)?
            .contiguous()?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let grk = rk.flatten_all()?.to_vec1::<f32>()?;
        let rk_diff = grk
            .iter()
            .zip(&wrk)
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(rk_diff <= 1e-5, "TP4 rank {rank} ring_k diff {rk_diff}");

        let wrv = want_rv
            .narrow(1, rank * 256, 256)?
            .contiguous()?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let grv = rv.flatten_all()?.to_vec1::<f32>()?;
        let rv_diff = grv
            .iter()
            .zip(&wrv)
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(rv_diff <= 1e-5, "TP4 rank {rank} ring_v diff {rv_diff}");
    }
    Ok(())
}

#[test]
fn tp8_sharded_forward_matches_replicated_on_cpu() -> Result<()> {
    let dev = Device::Cpu;
    let w1 = synthetic_tp1_weights(&dev)?;
    let taps = seeded_f32(TEST_CTX_ROWS, TAP_WIDTH, 201, 0.5, &dev)?.to_dtype(DType::F16)?;
    let anchor_embed = seeded_f32(1, HIDDEN, 202, 0.5, &dev)?.to_dtype(DType::F16)?;
    let mask_embed = seeded_f32(1, HIDDEN, 203, 1e-4, &dev)?;
    let mut seed = 204u64;
    let cand_ids: Vec<u32> = (0..DRAFTS * CANDIDATES)
        .map(|_| (lcg(&mut seed) % TEST_VOCAB as u64) as u32)
        .collect();
    let cand_vals: Vec<f32> = (0..DRAFTS)
        .flat_map(|_| (0..CANDIDATES).map(|c| 5.0 - c as f32 * 0.25))
        .collect();
    let cands = HeadCandidates {
        vals: Tensor::from_vec(cand_vals, (DRAFTS, CANDIDATES), &dev)?,
        ids: Tensor::from_vec(cand_ids, (DRAFTS, CANDIDATES), &dev)?,
    };

    let ops1 = CandleOps::new(
        DrafterPrecision::F32Reference,
        1e-6,
        10_000.0,
        DrafterTp::replicated(),
        &dev,
    )?;
    let mut state1 = DrafterState::new(DType::F32, KV_WIDTH, &dev, DrafterExec::Eager)?;
    forward::append_context(&ops1, &w1, &mut state1, &taps, START_POS, None)?;
    let last_pos = state1.next_pos() - 1;
    let want_hidden = forward::block_hidden(
        &ops1,
        &w1,
        &state1,
        &anchor_embed,
        &mask_embed,
        last_pos,
        None,
    )?;
    let want_drafts = ops1.select(&w1, &want_hidden, &cands, 3, &mut None)?;

    let reducer = barrier_sum_reducer(TP8_WORLD);
    let shards: Vec<DrafterWeights> = (0..TP8_WORLD)
        .map(|r| w1.slice_for_tp_test(r, TP8_WORLD, Some(Arc::clone(&reducer))))
        .collect::<Result<Vec<_>>>()?;

    let rank_outs = std::thread::scope(|s| {
        let handles: Vec<_> = shards
            .iter()
            .map(|ws| {
                let taps = &taps;
                let anchor_embed = &anchor_embed;
                let mask_embed = &mask_embed;
                let cands = &cands;
                s.spawn(move || -> Result<(Tensor, Tensor, Tensor, Vec<u32>)> {
                    let dev = Device::Cpu;
                    let ops = CandleOps::new(
                        DrafterPrecision::F32Reference,
                        1e-6,
                        10_000.0,
                        ws.tp,
                        &dev,
                    )?;
                    let mut st =
                        DrafterState::new(DType::F32, ws.tp.kv_width, &dev, DrafterExec::Eager)?;
                    forward::append_context(&ops, ws, &mut st, taps, START_POS, None)?;
                    let h = forward::block_hidden(
                        &ops,
                        ws,
                        &st,
                        anchor_embed,
                        mask_embed,
                        last_pos,
                        None,
                    )?;
                    let d = ops.select(ws, &h, cands, 3, &mut None)?;
                    let rk = st.rings()[0]
                        .k
                        .narrow(0, START_POS, TEST_CTX_ROWS)?
                        .contiguous()?;
                    let rv = st.rings()[0]
                        .v
                        .narrow(0, START_POS, TEST_CTX_ROWS)?
                        .contiguous()?;
                    Ok((rk, rv, h, d))
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect::<Result<Vec<_>>>()
    })?;

    let want_vec = want_hidden.flatten_all()?.to_vec1::<f32>()?;
    let max_want = want_vec.iter().fold(0f32, |m, v| m.max(v.abs()));
    let want_rk = state1.rings()[0].k.narrow(0, START_POS, TEST_CTX_ROWS)?;
    let want_rv = state1.rings()[0].v.narrow(0, START_POS, TEST_CTX_ROWS)?;
    let ref_h0 = rank_outs[0].2.flatten_all()?.to_vec1::<f32>()?;

    for (rank, (rk, rv, h, drafts)) in rank_outs.iter().enumerate() {
        let got_vec = h.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(got_vec, ref_h0, "TP8 rank {rank} diverged from rank 0");
        let max_diff = got_vec
            .iter()
            .zip(&want_vec)
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(
            max_diff <= TP4_REL_TOL * max_want,
            "TP8 rank {rank} rel diff {}",
            max_diff / max_want
        );
        assert_eq!(drafts, &want_drafts, "TP8 rank {rank} drafts");

        let wrk = want_rk
            .narrow(1, rank * 128, 128)?
            .contiguous()?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let grk = rk.flatten_all()?.to_vec1::<f32>()?;
        let rk_diff = grk
            .iter()
            .zip(&wrk)
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(rk_diff <= 1e-5, "TP8 rank {rank} ring_k diff {rk_diff}");

        let wrv = want_rv
            .narrow(1, rank * 128, 128)?
            .contiguous()?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let grv = rv.flatten_all()?.to_vec1::<f32>()?;
        let rv_diff = grv
            .iter()
            .zip(&wrv)
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(rv_diff <= 1e-5, "TP8 rank {rank} ring_v diff {rv_diff}");
    }
    Ok(())
}

pub(crate) fn synthetic_cpu_drafter(dev: &Device) -> Result<(super::Drafter, usize)> {
    let weights = synthetic_tp1_weights(dev)?;
    let cfg = super::config::DrafterConfig {
        eps: 1e-6,
        rope_theta: 10_000.0,
    };
    let precision = DrafterPrecision::F32Reference;
    let ops = CandleOps::new(precision, cfg.eps, cfg.rope_theta, weights.tp, dev)?;
    let drafter = super::Drafter {
        cfg,
        weights,
        precision,
        backend: super::Backend::Candle(ops),
        device: dev.clone(),
        #[cfg(feature = "v100")]
        multi_graphs: std::sync::Mutex::new(super::graph::MultiDrafterGraphs::default()),
    };
    Ok((drafter, TEST_VOCAB))
}

pub(crate) fn ring_layer0_max_abs_diff(
    a: &DrafterState,
    b: &DrafterState,
    rows: usize,
) -> Result<f32> {
    let count = rows.min(super::kv::RING_ROWS);
    if count == 0 {
        return Ok(0.0);
    }
    let ak = a.rings()[0]
        .k
        .narrow(0, 0, count)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let bk = b.rings()[0]
        .k
        .narrow(0, 0, count)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let av = a.rings()[0]
        .v
        .narrow(0, 0, count)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let bv = b.rings()[0]
        .v
        .narrow(0, 0, count)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let k_diff = ak
        .iter()
        .zip(&bk)
        .fold(0.0f32, |m, (x, y)| m.max((x - y).abs()));
    let v_diff = av
        .iter()
        .zip(&bv)
        .fold(0.0f32, |m, (x, y)| m.max((x - y).abs()));
    Ok(k_diff.max(v_diff))
}

#[test]
fn sample_lattice_walk_filters_probabilities_and_tracks_chosen_row() -> Result<()> {
    let mut lattice = vec![vec![vec![-10.0f32; CANDIDATES]; CANDIDATES]; DRAFTS];
    let ids: Vec<Vec<u32>> = (0..DRAFTS)
        .map(|s| (0..CANDIDATES).map(|c| (100 * s + c) as u32).collect())
        .collect();
    lattice[0][0][2] = 4.0;
    lattice[0][0][5] = 3.5;
    lattice[0][0][9] = 0.0;
    lattice[1][5][4] = 6.0;
    lattice[1][5][7] = 5.0;
    lattice[2][4][1] = f32::NEG_INFINITY;
    lattice[2][4][8] = 2.0;

    let spec = super::SampleDraftSpec {
        inverse_temperature: 1.0,
        top_k: 2,
        top_p: 0.99,
        min_p: 0.05,
    };
    let out = super::sample_lattice_walk(&lattice, &ids, 3, spec, &[0.85, 0.10, 0.50])?;
    assert_eq!(out.width, CANDIDATES);
    assert_eq!(out.drafts, vec![5, 104, 208]);
    assert_eq!(out.cand_ids.len(), 3 * CANDIDATES);
    assert_eq!(out.cand_probs.len(), 3 * CANDIDATES);
    for step in 0..3 {
        let base = step * CANDIDATES;
        let row_probs = &out.cand_probs[base..base + CANDIDATES];
        let row_ids = &out.cand_ids[base..base + CANDIDATES];
        let sum: f32 = row_probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "step {step} sum={sum}");
        let chosen_idx = row_ids
            .iter()
            .position(|&id| id == out.drafts[step])
            .expect("chosen draft present in candidate row");
        assert!(row_probs[chosen_idx] > 0.0);
    }
    assert_eq!(out.cand_probs[9], 0.0);
    Ok(())
}
