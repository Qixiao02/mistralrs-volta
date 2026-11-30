//! Operator checks against reference golden `.npz` data supplied via `DSV41_GOLDEN_OPS`.
//! Tests skip cleanly when `DSV41_GOLDEN_OPS` or the target `.npz` file is absent.

use std::{path::PathBuf, sync::Arc};

use anyhow::{ensure, Result};
use candle_core::{DType, Device, Tensor};
use candle_nn::Linear;
use mistralrs_quant::{QuantMethod, QuantMethodConfig, UnquantLinear};

use super::{
    compress::{select_candidates, select_topk, Compressor, IndexQueries, Indexer},
    config::{tests::flash_config, EngramConfig, ScoreFunc},
    engram::{EngramGate, EngramHasher},
    hc::{hc_coefficients, hc_post, hc_pre, HcSettings},
    metrics::vector_metrics,
    npz::Npz,
    ops::{clamped_swiglu, rms_norm},
    quant::{fp8_roundtrip_slice, index_fp4_roundtrip_slice, kv_fp4_roundtrip_slice, round_e2m1},
    rope::{RopeSpec, Yarn},
    route::{route, RouteSettings},
    sparse::{sparse_attention, SparseInputs},
    state::{CandidateMask, SourceState, TopkRows},
};

const GOLDEN_OPS_ENV: &str = "DSV41_GOLDEN_OPS";
const ROPE_DIM: usize = 64;
const HEAD_DIM: usize = 512;
const NORM_EPS: f64 = 1e-20;
const HC_EPS: f64 = 1e-6;
const REL_TIGHT: f64 = 1e-5;
const REL_LOOSE: f64 = 1e-4;
const FP4_FLIP_BUDGET: usize = 4;

fn golden(name: &str) -> Option<Npz> {
    let dir = match std::env::var_os(GOLDEN_OPS_ENV) {
        Some(v) => PathBuf::from(v),
        None => {
            eprintln!("{GOLDEN_OPS_ENV} is unset, skipping golden op test {name}");
            return None;
        }
    };
    let path = dir.join(format!("{name}.npz"));
    if !path.is_file() {
        eprintln!("golden data {} is absent, skipping", path.display());
        return None;
    }
    Some(Npz::open(&path).unwrap())
}

fn yarn_spec() -> RopeSpec {
    RopeSpec::new(
        ROPE_DIM,
        160_000.0,
        Some(Yarn {
            original_seq_len: 65_536,
            factor: 16.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
        }),
    )
}

fn tensor(npz: &Npz, name: &str) -> Tensor {
    let array = npz.get(name).unwrap();
    Tensor::from_vec(
        array.f32().unwrap().to_vec(),
        array.shape.clone(),
        &Device::Cpu,
    )
    .unwrap()
}

fn flat(t: &Tensor) -> Vec<f32> {
    t.to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap()
}

fn close(label: &str, actual: &[f32], reference: &[f32], tolerance: f64) {
    assert_eq!(actual.len(), reference.len(), "{label}: length");
    let m = vector_metrics(actual, reference);
    assert!(
        m.rel_l2 <= tolerance,
        "{label}: relative error {} (max abs {})",
        m.rel_l2,
        m.max_abs_error
    );
}

fn scalar(npz: &Npz, name: &str) -> i64 {
    npz.get(name).unwrap().i64().unwrap()[0]
}

#[test]
fn quantization_round_trips_match_the_reference_exactly() {
    for (name, block, op) in [
        (
            "fp8_act_quant",
            32usize,
            fp8_roundtrip_slice as fn(&mut [f32]),
        ),
        ("fp4_kv_quant", 16, kv_fp4_roundtrip_slice),
        ("fp4_index_quant", 32, index_fp4_roundtrip_slice),
    ] {
        let Some(npz) = golden(name) else { continue };
        assert_eq!(scalar(&npz, "block") as usize, block);
        let mut x = npz.get("x").unwrap().f32().unwrap().to_vec();
        op(&mut x);
        let y = npz.get("y").unwrap().f32().unwrap();
        let wrong = x.iter().zip(y).filter(|(a, b)| a != b).count();
        assert_eq!(wrong, 0, "{name}: {wrong} of {} values differ", y.len());
    }
    if let Some(npz) = golden("e2m1_round") {
        let (v, y) = (
            npz.get("v").unwrap().f32().unwrap(),
            npz.get("y").unwrap().f32().unwrap(),
        );
        for (a, b) in v.iter().zip(y) {
            assert_eq!(round_e2m1(*a), *b, "e2m1 of {a}");
        }
    }
}

#[test]
fn hyper_connection_operators_match_the_reference() {
    let settings = HcSettings {
        streams: 4,
        sinkhorn_iters: 20,
        norm_eps: NORM_EPS,
        eps: HC_EPS,
    };
    if let Some(npz) = golden("hc_sinkhorn") {
        let scale: [f32; 3] = npz.get("scale").unwrap().f32().unwrap().try_into().unwrap();
        let coeffs = hc_coefficients(
            &tensor(&npz, "mixes"),
            scale,
            &tensor(&npz, "base"),
            settings,
        )
        .unwrap();
        close(
            "pre",
            &flat(&coeffs.pre),
            npz.get("pre").unwrap().f32().unwrap(),
            REL_TIGHT,
        );
        close(
            "post",
            &flat(&coeffs.post),
            npz.get("post").unwrap().f32().unwrap(),
            REL_TIGHT,
        );
        close(
            "comb",
            &flat(&coeffs.comb),
            npz.get("comb").unwrap().f32().unwrap(),
            REL_TIGHT,
        );
    }
    if let Some(npz) = golden("hc_pre_post") {
        let x = hc_pre(&tensor(&npz, "h"), &tensor(&npz, "pre_mix")).unwrap();
        close(
            "hc_pre",
            &flat(&x),
            npz.get("x").unwrap().f32().unwrap(),
            REL_TIGHT,
        );
        let out = hc_post(
            &tensor(&npz, "sublayer_out"),
            &tensor(&npz, "h"),
            &tensor(&npz, "post"),
            &tensor(&npz, "comb"),
        )
        .unwrap();
        close(
            "hc_post",
            &flat(&out),
            npz.get("h_out").unwrap().f32().unwrap(),
            REL_TIGHT,
        );
        let normed = rms_norm(&x, &tensor(&npz, "norm_weight"), NORM_EPS).unwrap();
        close(
            "rms_norm",
            &flat(&normed),
            npz.get("x_normed").unwrap().f32().unwrap(),
            REL_TIGHT,
        );
    }
}

#[test]
fn rotary_tables_and_rotations_match_the_reference() {
    let Some(npz) = golden("rope") else { return };
    let start = scalar(&npz, "start_pos") as usize;
    let positions: Vec<usize> = (0..512).collect();
    for (tag, spec) in [
        ("plain", RopeSpec::new(ROPE_DIM, 10_000.0, None)),
        ("yarn", yarn_spec()),
    ] {
        let (cos, sin) = spec.angles(&positions);
        close(
            &format!("cos {tag}"),
            &cos,
            npz.get(&format!("cos_{tag}")).unwrap().f32().unwrap(),
            1e-5,
        );
        close(
            &format!("sin {tag}"),
            &sin,
            npz.get(&format!("sin_{tag}")).unwrap().f32().unwrap(),
            1e-5,
        );
        let q = tensor(&npz, &format!("q_{tag}"));
        let frame = spec
            .frame(
                &(start..start + q.dim(0).unwrap()).collect::<Vec<_>>(),
                &Device::Cpu,
            )
            .unwrap();
        close(
            &format!("rotation {tag}"),
            &flat(&frame.rotate_tail(&q, false).unwrap()),
            npz.get(&format!("q_rot_{tag}")).unwrap().f32().unwrap(),
            REL_TIGHT,
        );
        close(
            &format!("inverse rotation {tag}"),
            &flat(&frame.rotate_tail(&q, true).unwrap()),
            npz.get(&format!("q_inv_{tag}")).unwrap().f32().unwrap(),
            REL_TIGHT,
        );
    }
}

fn compressor(npz: &Npz, ratio: usize) -> Compressor {
    Compressor {
        wkv: Tensor::zeros((1, 1), DType::F32, &Device::Cpu).unwrap(),
        wgate: None,
        norm: tensor(npz, "norm_weight"),
        ratio,
        eps: NORM_EPS,
    }
}

fn finish_groups(normed: &Tensor, ratio: usize, groups: usize) -> (Vec<f32>, Vec<f32>) {
    let positions: Vec<usize> = (0..groups).map(|g| g * ratio).collect();
    let frame = yarn_spec().frame(&positions, &Device::Cpu).unwrap();
    let roped = frame.rotate_tail(normed, false).unwrap();
    let cache = super::quant::kv_fp4_roundtrip(&roped).unwrap();
    (flat(&roped), flat(&cache))
}

fn fp4_flips(actual: &[f32], reference: &[f32]) -> usize {
    actual.iter().zip(reference).filter(|(a, b)| a != b).count()
}

#[test]
fn the_pooling_compressor_matches_the_reference_through_prefill_and_decode() {
    let Some(npz) = golden("compressor_r2") else {
        return;
    };
    let (kv, score) = (tensor(&npz, "kv"), tensor(&npz, "score"));
    let ratio = scalar(&npz, "ratio") as usize;
    let prefill = scalar(&npz, "prefill_len") as usize;
    let total = kv.dim(0).unwrap();
    let compressor = compressor(&npz, ratio);
    let mut state = SourceState::new(&flash_config(), ratio, 64, &Device::Cpu).unwrap();
    let take = |from: usize, to: usize, state: &mut SourceState| -> Option<Tensor> {
        let latent = compressor
            .pool(
                kv.narrow(0, from, to - from).unwrap(),
                Some(score.narrow(0, from, to - from).unwrap()),
                state,
            )
            .unwrap()?;
        state.kv.append(&latent.values).unwrap();
        Some(latent.values)
    };
    let mut emitted: Vec<Tensor> = take(0, prefill, &mut state).into_iter().collect();
    let mut decode_emits = Vec::new();
    for step in prefill..total {
        if let Some(values) = take(step, step + 1, &mut state) {
            emitted.push(values);
            decode_emits.push(step as i64);
        }
    }
    let expected: Vec<i64> = npz.get("emit_positions").unwrap().i64().unwrap().to_vec();
    assert_eq!(decode_emits, expected);
    let normed = Tensor::cat(&emitted, 0).unwrap();
    close(
        "normed",
        &flat(&normed),
        npz.get("normed").unwrap().f32().unwrap(),
        REL_TIGHT,
    );
    let groups = normed.dim(0).unwrap();
    let (roped, cache) = finish_groups(&normed, ratio, groups);
    close(
        "roped",
        &roped,
        npz.get("roped").unwrap().f32().unwrap(),
        REL_TIGHT,
    );
    let flips = fp4_flips(&cache, npz.get("cache").unwrap().f32().unwrap());
    assert!(flips <= FP4_FLIP_BUDGET, "{flips} cache values differ");
}

#[test]
fn the_ratio_one_compressor_matches_the_reference() {
    let Some(npz) = golden("compressor_r1") else {
        return;
    };
    let compressor = compressor(&npz, 1);
    let mut state = SourceState::new(&flash_config(), 1, 64, &Device::Cpu).unwrap();
    let latent = compressor
        .pool(tensor(&npz, "kv"), None, &mut state)
        .unwrap()
        .unwrap();
    close(
        "normed",
        &flat(&latent.values),
        npz.get("normed").unwrap().f32().unwrap(),
        REL_TIGHT,
    );
    let (roped, cache) = finish_groups(&latent.values, 1, latent.values.dim(0).unwrap());
    close(
        "roped",
        &roped,
        npz.get("roped").unwrap().f32().unwrap(),
        REL_TIGHT,
    );
    assert!(fp4_flips(&cache, npz.get("cache").unwrap().f32().unwrap()) <= FP4_FLIP_BUDGET);
}

fn expected_topk(npz: &Npz, offset: i64) -> Vec<i32> {
    npz.get("topk")
        .unwrap()
        .i32()
        .unwrap()
        .iter()
        .map(|&idx| if idx < 0 { -1 } else { idx - offset as i32 })
        .collect()
}

fn indexer_case(name: &str) {
    let Some(npz) = golden(name) else { return };
    let ratio = scalar(&npz, "ratio") as usize;
    let start = scalar(&npz, "start_pos") as usize;
    let topk = scalar(&npz, "index_topk") as usize;
    let offset = scalar(&npz, "offset");
    let (q_pre, k_pre) = (tensor(&npz, "q_pre"), tensor(&npz, "k_pre"));
    let (tokens, keys) = (q_pre.dim(0).unwrap(), k_pre.dim(0).unwrap());
    let spec = yarn_spec();
    let q_frame = spec
        .frame(&(start..start + tokens).collect::<Vec<_>>(), &Device::Cpu)
        .unwrap();
    let k_frame = spec
        .frame(
            &(0..keys).map(|g| g * ratio).collect::<Vec<_>>(),
            &Device::Cpu,
        )
        .unwrap();
    let q = Indexer::quantize(&q_pre, &q_frame).unwrap();
    let k = Indexer::quantize(&k_pre, &k_frame).unwrap();
    assert!(fp4_flips(&flat(&q), npz.get("q_fp4").unwrap().f32().unwrap()) <= FP4_FLIP_BUDGET);
    assert!(fp4_flips(&flat(&k), npz.get("k_fp4").unwrap().f32().unwrap()) <= FP4_FLIP_BUDGET);
    let queries = IndexQueries {
        q: tensor(&npz, "q_fp4"),
        weights: tensor(&npz, "w"),
    };
    let scores = flat(&queries.scores(0, tokens, &tensor(&npz, "k_fp4")).unwrap());
    let visible: Vec<usize> = (0..tokens)
        .map(|row| super::compress::visible_groups(start + row, ratio))
        .collect();
    let golden_scores = npz.get("score").unwrap().f32().unwrap();
    for (row, &limit) in visible.iter().enumerate() {
        close(
            &format!("{name} scores row {row}"),
            &scores[row * keys..row * keys + limit],
            &golden_scores[row * keys..row * keys + limit],
            REL_LOOSE,
        );
    }
    let picked: TopkRows = select_topk(&scores, keys, &visible, topk, None);
    let expected = expected_topk(&npz, offset);
    assert_eq!(picked.width, expected.len() / tokens, "{name}: width");
    let mismatched = picked
        .idx
        .iter()
        .zip(&expected)
        .filter(|(a, b)| a != b)
        .count();
    assert!(
        mismatched <= 2,
        "{name}: {mismatched} selected positions differ"
    );
}

#[test]
fn indexer_scores_and_selection_match_the_reference() {
    indexer_case("indexer_prefill");
    indexer_case("indexer_decode");
}

#[test]
fn candidate_blocks_match_the_reference() {
    let Some(npz) = golden("candidates") else {
        return;
    };
    let (score, block, blocks) = (
        npz.get("score").unwrap().f32().unwrap(),
        scalar(&npz, "block") as usize,
        scalar(&npz, "topk_blocks") as usize,
    );
    let visible: Vec<usize> = npz
        .get("visible")
        .unwrap()
        .i64()
        .unwrap()
        .iter()
        .map(|&v| v as usize)
        .collect();
    let keys = visible.len();
    let CandidateMask { keep, .. } = select_candidates(score, keys, &visible, blocks, block);
    assert_eq!(keep, npz.get("mask").unwrap().bools().unwrap());
    let decode = npz.get("decode_score").unwrap().f32().unwrap();
    let keys = decode.len();
    let visible = scalar(&npz, "decode_visible") as usize;
    let CandidateMask { keep, .. } = select_candidates(
        decode,
        keys,
        &[visible],
        scalar(&npz, "decode_topk_blocks") as usize,
        block,
    );
    assert_eq!(keep, npz.get("decode_mask").unwrap().bools().unwrap());
}

fn attention_case(name: &str, window_slots: usize) {
    let Some(npz) = golden(name) else { return };
    let q = tensor(&npz, "q");
    let kv = tensor(&npz, "kv");
    let sink = tensor(&npz, "sink");
    let start = scalar(&npz, "start_pos") as usize;
    let tokens = q.dim(0).unwrap();
    let idxs = npz.get("idxs").unwrap().i32().unwrap();
    let width = idxs.len() / tokens;
    let compressed_count = kv.dim(0).unwrap() - window_slots;
    let (window_kv, window_first) = if tokens > 1 {
        (kv.narrow(0, 0, tokens).unwrap(), start)
    } else {
        // decode: the window slots form a ring, slot = position % 128
        let first = (start + 1).saturating_sub(window_slots);
        let slots: Vec<u32> = (first..=start).map(|p| (p % window_slots) as u32).collect();
        let ids = Tensor::from_vec(slots.clone(), slots.len(), &Device::Cpu).unwrap();
        (
            kv.narrow(0, 0, window_slots)
                .unwrap()
                .index_select(&ids, 0)
                .unwrap(),
            first,
        )
    };
    let compressed = kv.narrow(0, window_slots, compressed_count).unwrap();
    let selected: Vec<i32> = (0..tokens)
        .flat_map(|t| {
            idxs[t * width + window_slots..(t + 1) * width]
                .iter()
                .map(|&idx| {
                    if idx < 0 {
                        -1
                    } else {
                        idx - window_slots as i32
                    }
                })
                .collect::<Vec<_>>()
        })
        .collect();
    let out = sparse_attention(&SparseInputs {
        q: &q,
        window_kv: &window_kv,
        window_first,
        compressed: Some(&compressed),
        topk: Some(&TopkRows {
            width: width - window_slots,
            idx: selected,
        }),
        sinks: &sink,
        start,
        window: 128,
        scale: (HEAD_DIM as f64).powf(-0.5),
    })
    .unwrap();
    close(
        &format!("{name} output"),
        &flat(&out),
        npz.get("out").unwrap().f32().unwrap(),
        REL_LOOSE,
    );
    let frame = yarn_spec()
        .frame(&(start..start + tokens).collect::<Vec<_>>(), &Device::Cpu)
        .unwrap();
    close(
        &format!("{name} inverse rotation"),
        &flat(&frame.rotate_tail(&out, true).unwrap()),
        npz.get("out_inv_rope").unwrap().f32().unwrap(),
        REL_LOOSE,
    );
}

#[test]
fn sparse_attention_matches_the_reference() {
    attention_case("sparse_attn_prefill", 6);
    attention_case("sparse_attn_decode", 128);
}

#[test]
fn routing_matches_the_reference() {
    let Some(npz) = golden("route") else { return };
    let logits = npz.get("logits").unwrap().f32().unwrap();
    let routing = route(
        logits,
        npz.get("bias").unwrap().f32().unwrap(),
        RouteSettings {
            experts: 384,
            topk: scalar(&npz, "topk") as usize,
            score_func: ScoreFunc::SqrtSoftplus,
            norm_topk: true,
            scale: 1.5,
        },
    );
    let ids: Vec<i32> = routing.ids.iter().map(|&id| id as i32).collect();
    assert_eq!(ids, npz.get("indices").unwrap().i32().unwrap());
    close(
        "route weights",
        &routing.weights,
        npz.get("weights").unwrap().f32().unwrap(),
        REL_TIGHT,
    );
}

#[test]
fn the_clamped_swiglu_matches_the_reference() {
    let Some(npz) = golden("swiglu") else { return };
    let limit = npz.get("limit").unwrap();
    assert_eq!(limit.len(), 1);
    let act = clamped_swiglu(&tensor(&npz, "gate"), &tensor(&npz, "up"), 10.0).unwrap();
    close(
        "swiglu",
        &flat(&act),
        npz.get("act").unwrap().f32().unwrap(),
        1e-6,
    );
    let weighted = act.broadcast_mul(&tensor(&npz, "route_weight")).unwrap();
    close(
        "weighted swiglu",
        &flat(&weighted),
        npz.get("act_weighted").unwrap().f32().unwrap(),
        1e-6,
    );
}

#[test]
fn the_engram_gate_matches_the_reference() {
    let Some(npz) = golden("engram_gate") else {
        return;
    };
    let (h, key, value) = (
        tensor(&npz, "h"),
        tensor(&npz, "key"),
        tensor(&npz, "value"),
    );
    let tokens = h.dim(0).unwrap();
    let dim = h.dim(2).unwrap();
    let kv = Tensor::cat(&[key.reshape((tokens, 4 * dim)).unwrap(), value], 1).unwrap();
    let gate = EngramGate {
        wkv: Arc::new(
            UnquantLinear::new(QuantMethodConfig::Unquantized(Linear::new(
                Tensor::zeros((1, 1), DType::F32, &Device::Cpu).unwrap(),
                None,
            )))
            .unwrap(),
        ),
        weight: tensor(&npz, "weight"),
        streams: 4,
        dim,
        eps: NORM_EPS,
    };
    let out = gate.apply(&h, &kv, None).unwrap();
    close(
        "engram gate",
        &flat(&out),
        npz.get("out").unwrap().f32().unwrap(),
        REL_TIGHT,
    );
}

#[test]
fn engram_rows_match_the_reference_hash() -> Result<()> {
    let Some(npz) = golden("engram_hash") else {
        return Ok(());
    };
    let primes = npz.get("primes")?.i64()?.to_vec();
    let offsets = npz.get("offsets")?.i64()?.to_vec();
    let multipliers = npz.get("multipliers")?.i64()?.to_vec();
    let layer_sums: Vec<usize> = (0..2)
        .map(|layer| primes[layer * 24..(layer + 1) * 24].iter().sum::<i64>() as usize)
        .collect();
    let compressed = npz.get("compressed_ids")?.i64()?.to_vec();
    let vocab = 99_092;
    let config = EngramConfig {
        layer_ids: vec![1, 14],
        num_embeddings: layer_sums,
        max_ngram_size: 4,
        vocab_size: 16_000_000,
        n_heads: 8,
        head_dim: 256,
        pad_id: scalar(&npz, "pad_id") as u32,
        compressed_vocab_size: vocab,
        file: String::new(),
    };
    let layers = EngramHasher::split_layers(&primes, &offsets, &multipliers, &config)?;
    let hasher = EngramHasher::new((0..vocab as u32).collect(), layers, &config)?;
    let history: Vec<u32> = compressed.iter().map(|&id| id as u32).collect();
    let prefill = scalar(&npz, "prefill_len") as usize;
    let rows_prefill = npz.get("rows_prefill")?.i64()?;
    let rows_decode = npz.get("rows_decode")?.i64()?;
    let decode = history.len() - prefill;
    for slot in 0..2 {
        let ours = hasher.rows(slot, &history, 0, prefill);
        ensure!(
            ours == rows_prefill[slot * prefill * 24..(slot + 1) * prefill * 24],
            "prefill rows of slot {slot}"
        );
        let ours = hasher.rows(slot, &history, prefill, decode);
        ensure!(
            ours == rows_decode[slot * decode * 24..(slot + 1) * decode * 24],
            "decode rows of slot {slot}"
        );
    }
    Ok(())
}
