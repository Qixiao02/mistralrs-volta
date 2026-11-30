//! Passes of two to eight rows against single-row steps, bit for bit.
//!
//! The module tests build one row-wise block with synthetic weights on GPU 0 and compare every row of an R-row pass
//! with the same row run alone. The blocks that hold dense projections (KDA layer, dense MLP) need them row-exact
//! (`rows=exact`). `glm5_next_rowinv_run` is one stage process of the real-weight PP2xTP4 check.

use std::{collections::HashMap, sync::Arc};

use candle_core::{DType, Device, Result, Tensor};
use float8::F8E4M3;
use mistralrs_quant::{Comm, Id, QuantizedConfig, ShardedSafeTensors};

use super::{
    config::{glm53_flash_config, Glm5NextConfig},
    hc::{hc_mean_norm, Glm5NextBoundaryTarget, Glm5NextHc},
    kda::{Glm5NextKda, Glm5NextKdaCache},
    layer::Glm5NextDenseMlp,
    moe_nvfp4::{Glm5NextMoeNvfp4, Glm5NextTpRank},
    rows::KdaStep,
    spec::MAX_VERIFY_ROWS,
    tuning::{with_decode_rows_override, DecodeRows},
};
use crate::v100::{
    glm5_kda::tests::{device as kda_device, input as kda_input, kda_layer, TP4_HEADS, TP8_HEADS},
    glm5_kda_verify::KdaVerifyMode,
};

const SEED: u64 = 0x726f_7769_6e76_3533;
const STREAM_STD: f32 = 1.7;
const SUB_STD: f32 = 0.8;
const HC_FN_STD: f32 = 0.02;
const HC_BASE_STD: f32 = 0.5;
const HC_SCALES: [f32; 3] = [0.7, 1.3, 0.9];
const HC_STATE_FLOATS: usize = 24;
const NORM_W_MIN: f64 = 0.5;

const MODELOPT_NVFP4: &str = r#"{"quant_method": "modelopt", "quant_algo": "NVFP4"}"#;
const NVFP4_GROUP: usize = 16;
const MOE_EXPERTS: usize = 16;
// (hidden, intermediate): a small block, and the TP4 share of the real one, whose gate/up kernel splits k 32 ways.
const MOE_SHAPES: [(usize, usize); 2] = [(256, 128), (4096, 512)];
const MOE_SCALE_STEPS: u32 = 16;
const MOE_SCALE_STEP: f32 = 0.125;
const MOE_GLOBAL_BASE: f32 = 0.05;
const MOE_GLOBAL_STEP: f32 = 0.01;
const MOE_ROUTER_STD: f32 = 0.05;
const MOE_SHARED_STD: f32 = 0.02;
const MOE_REPEATS: usize = 3;
const EXPERT_PROJECTIONS: [&str; 3] = ["gate_proj", "up_proj", "down_proj"];

const DENSE_HIDDEN: usize = 4096;
// The TP4 share of the dense MLP's intermediate size.
const DENSE_INTER: usize = 3072;
const DENSE_STD: f32 = 0.02;

const KDA_PREFILL_TOKENS: usize = 37;
// Batched single-token steps from the zero state before the compared ones.
const KDA_WARM_STEPS: usize = 3;
const KDA_STEPS: usize = 4;
const KDA_BATCHES: [usize; 4] = [2, 4, 5, MAX_VERIFY_ROWS];

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as u32
    }
}

fn sm70() -> Option<Device> {
    mistralrs_quant::v100_set_enabled(true);
    let dev = Device::new_cuda(0).ok()?;
    crate::v100::enabled().then_some(dev)
}

fn bits(t: &Tensor) -> Result<Vec<u32>> {
    let flat = t.flatten_all()?;
    Ok(match t.dtype() {
        DType::F32 => flat
            .to_vec1::<f32>()?
            .into_iter()
            .map(f32::to_bits)
            .collect(),
        DType::F16 => flat
            .to_vec1::<half::f16>()?
            .into_iter()
            .map(|x| u32::from(x.to_bits()))
            .collect(),
        DType::U32 => flat.to_vec1::<u32>()?,
        other => candle_core::bail!("no bit view of {other:?}"),
    })
}

/// Row `row` of `many` along `dim` against `single`, which holds that row alone.
fn assert_row(many: &Tensor, dim: usize, row: usize, single: &Tensor, what: &str) -> Result<()> {
    let (got, want) = (bits(&many.narrow(dim, row, 1)?)?, bits(single)?);
    assert_eq!(got.len(), want.len(), "{what}: sizes differ");
    let differing = got.iter().zip(&want).filter(|(a, b)| a != b).count();
    assert_eq!(
        differing,
        0,
        "{what}: {differing} of {} elements differ from the single-row pass",
        want.len()
    );
    Ok(())
}

fn world_one(dev: &Device) -> Result<Arc<Comm>> {
    Ok(Arc::new(Comm::from_device(Id::new(), dev, 0, 1)?))
}

fn hc_block(cfg: &Glm5NextConfig, dev: &Device) -> Result<Glm5NextHc> {
    let flat = cfg.mhc_expansion_rate * cfg.hidden_size;
    let mut tensors = HashMap::new();
    tensors.insert(
        "fn.weight".to_string(),
        Tensor::randn(0f32, HC_FN_STD, (HC_STATE_FLOATS, flat), dev)?,
    );
    tensors.insert(
        "base.weight".to_string(),
        Tensor::randn(0f32, HC_BASE_STD, (HC_STATE_FLOATS,), dev)?,
    );
    tensors.insert(
        "scale.weight".to_string(),
        Tensor::from_vec(HC_SCALES.to_vec(), (HC_SCALES.len(),), dev)?,
    );
    Glm5NextHc::load(
        ShardedSafeTensors::wrap(tensors, DType::F32, dev.clone()),
        cfg,
    )
}

// The boundary picks its kernel by the row count (one launch with a tile of 1, 2 or 4 rows, two kernels from 5 rows);
// every row must come out as its own one-row launch does.
#[test]
fn rowinv_hc_boundary_rows_match_single() -> Result<()> {
    let Some(dev) = sm70() else {
        return Ok(());
    };
    dev.set_seed(SEED)?;
    let cfg = glm53_flash_config();
    let (n, h) = (cfg.mhc_expansion_rate, cfg.hidden_size);
    let (hc_a, hc_b) = (hc_block(&cfg, &dev)?, hc_block(&cfg, &dev)?);
    let norm_w = (Tensor::rand(0f32, 1.0, (1, 1, h), &dev)? + NORM_W_MIN)?;
    let target = || Glm5NextBoundaryTarget {
        next_hc: &hc_b,
        next_norm_weight: &norm_w,
        out_dtype: DType::F16,
    };
    for rows in 2..=MAX_VERIFY_ROWS {
        let streams = Tensor::randn(0f32, STREAM_STD, (1, rows, n, h), &dev)?;
        let sub = Tensor::randn(0f32, SUB_STD, (1, rows, h), &dev)?.to_dtype(DType::F16)?;
        let (x, state) = hc_a.pre_collapse(&streams, &norm_w, DType::F16)?;
        let (mid, next_x, next_state) =
            hc_a.combine_and_pre_collapse(&streams, &sub, &state, target())?;
        let last = hc_b.combine(&mid, &sub, &next_state)?;
        let head = hc_mean_norm(&last, &norm_w, cfg.rms_norm_eps, DType::F16)?;
        for r in 0..rows {
            let what = format!("mHC rows={rows} row {r}");
            let streams_1 = streams.narrow(1, r, 1)?.contiguous()?;
            let sub_1 = sub.narrow(1, r, 1)?.contiguous()?;
            let (x_1, state_1) = hc_a.pre_collapse(&streams_1, &norm_w, DType::F16)?;
            assert_row(&x, 1, r, &x_1, &format!("{what} entry x"))?;
            assert_row(
                &state.packed_state,
                0,
                r,
                &state_1.packed_state,
                &format!("{what} entry state"),
            )?;
            let (mid_1, next_x_1, next_state_1) =
                hc_a.combine_and_pre_collapse(&streams_1, &sub_1, &state_1, target())?;
            assert_row(&mid, 1, r, &mid_1, &format!("{what} boundary streams"))?;
            assert_row(&next_x, 1, r, &next_x_1, &format!("{what} boundary x"))?;
            assert_row(
                &next_state.packed_state,
                0,
                r,
                &next_state_1.packed_state,
                &format!("{what} boundary state"),
            )?;
            let last_1 = hc_b.combine(&mid_1, &sub_1, &next_state_1)?;
            assert_row(&last, 1, r, &last_1, &format!("{what} combine"))?;
            let head_1 = hc_mean_norm(&last_1, &norm_w, cfg.rms_norm_eps, DType::F16)?;
            assert_row(&head, 1, r, &head_1, &format!("{what} head norm"))?;
        }
    }
    println!("mHC boundary, combine and head norm: rows 2..={MAX_VERIFY_ROWS} bit-equal to one-row launches");
    Ok(())
}

fn moe_config(hidden: usize, inter: usize) -> Glm5NextConfig {
    let mut cfg = glm53_flash_config();
    cfg.hidden_size = hidden;
    cfg.moe_intermediate_size = inter;
    cfg.n_routed_experts = MOE_EXPERTS;
    cfg
}

// Random NVFP4 experts (packed e2m1 nibbles, e4m3 block scales), a bf16-valued router and an f16 shared expert, under
// the `mlp` level's names.
fn moe_tensors(cfg: &Glm5NextConfig) -> Result<HashMap<String, Tensor>> {
    let (h, inter, shared) = (
        cfg.hidden_size,
        cfg.moe_intermediate_size,
        cfg.shared_expert_intermediate_size(),
    );
    let cpu = Device::Cpu;
    let mut rng = Lcg(SEED);
    let mut tensors = HashMap::new();
    for e in 0..cfg.n_routed_experts {
        for (proj, rows, cols) in [
            (EXPERT_PROJECTIONS[0], inter, h),
            (EXPERT_PROJECTIONS[1], inter, h),
            (EXPERT_PROJECTIONS[2], h, inter),
        ] {
            let key = |name: &str| format!("experts.{e}.{proj}.{name}");
            let packed = (0..rows * cols / 2)
                .map(|_| rng.next() as u8)
                .collect::<Vec<_>>();
            let scales = (0..rows * cols / NVFP4_GROUP)
                .map(|_| {
                    F8E4M3::from_f32(MOE_SCALE_STEP * (1 + rng.next() % MOE_SCALE_STEPS) as f32)
                })
                .collect::<Vec<_>>();
            tensors.insert(
                key("weight"),
                Tensor::from_vec(packed, (rows, cols / 2), &cpu)?,
            );
            tensors.insert(
                key("weight_scale"),
                Tensor::from_vec(scales, (rows, cols / NVFP4_GROUP), &cpu)?,
            );
            tensors.insert(
                key("weight_scale_2"),
                Tensor::new(MOE_GLOBAL_BASE + e as f32 * MOE_GLOBAL_STEP, &cpu)?,
            );
            tensors.insert(key("input_scale"), Tensor::new(1f32, &cpu)?);
        }
    }
    tensors.insert(
        "gate.weight".to_string(),
        Tensor::randn(0f32, MOE_ROUTER_STD, (cfg.n_routed_experts, h), &cpu)?
            .to_dtype(DType::BF16)?
            .to_dtype(DType::F32)?,
    );
    tensors.insert(
        "gate.e_score_correction_bias".to_string(),
        Tensor::randn(0f32, MOE_ROUTER_STD, (cfg.n_routed_experts,), &cpu)?,
    );
    for (proj, rows, cols) in [
        (EXPERT_PROJECTIONS[0], shared, h),
        (EXPERT_PROJECTIONS[1], shared, h),
        (EXPERT_PROJECTIONS[2], h, shared),
    ] {
        tensors.insert(
            format!("shared_experts.{proj}.weight"),
            Tensor::randn(0f32, MOE_SHARED_STD, (rows, cols), &cpu)?.to_dtype(DType::F16)?,
        );
    }
    Ok(tensors)
}

// The fused decode block (router with the folded top-k, shared expert, routed gate/up and down): the output, route
// weights and route ids of every row of an R-row call against the row alone.
#[test]
fn rowinv_moe_block_rows_match_single() -> Result<()> {
    with_decode_rows_override(DecodeRows::Exact, || {
        let Some(dev) = sm70() else {
            return Ok(());
        };
        let quant: QuantizedConfig =
            serde_json::from_str(MODELOPT_NVFP4).map_err(candle_core::Error::wrap)?;
        let comm = world_one(&dev)?;
        let tp = Glm5NextTpRank {
            rank: 0,
            world_size: 1,
        };
        for (hidden, inter) in MOE_SHAPES {
            let cfg = moe_config(hidden, inter);
            let vb = ShardedSafeTensors::wrap(moe_tensors(&cfg)?, DType::F16, dev.clone());
            let moe = Glm5NextMoeNvfp4::load_rank(vb, &cfg, &comm, &quant, tp)?;
            for rows in 2..=MAX_VERIFY_ROWS {
                for repeat in 0..MOE_REPEATS {
                    let x = Tensor::randn(0f32, 1.0, (rows, hidden), &Device::Cpu)?
                        .to_dtype(DType::F16)?
                        .to_device(&dev)?;
                    let (out, weights, ids) = moe.forward_routed(&x)?;
                    for r in 0..rows {
                        let what =
                            format!("MoE hidden={hidden} rows={rows} repeat {repeat} row {r}");
                        let (out_1, weights_1, ids_1) =
                            moe.forward_routed(&x.narrow(0, r, 1)?.contiguous()?)?;
                        assert_row(&ids, 0, r, &ids_1, &format!("{what} route ids"))?;
                        assert_row(&weights, 0, r, &weights_1, &format!("{what} route weights"))?;
                        assert_row(&out, 0, r, &out_1, &format!("{what} output"))?;
                    }
                }
            }
            println!("MoE block hidden={hidden} inter={inter}: rows 2..={MAX_VERIFY_ROWS} bit-equal to one-row calls");
        }
        Ok(())
    })
}

// Gate, up and down as dense projections with the clamped SwiGLU between them.
#[test]
fn rowinv_dense_mlp_rows_match_single() -> Result<()> {
    let Some(dev) = sm70() else {
        return Ok(());
    };
    dev.set_seed(SEED)?;
    let mut cfg = glm53_flash_config();
    cfg.hidden_size = DENSE_HIDDEN;
    cfg.intermediate_size = DENSE_INTER;
    let mut tensors = HashMap::new();
    for (proj, rows, cols) in [
        (EXPERT_PROJECTIONS[0], DENSE_INTER, DENSE_HIDDEN),
        (EXPERT_PROJECTIONS[1], DENSE_INTER, DENSE_HIDDEN),
        (EXPERT_PROJECTIONS[2], DENSE_HIDDEN, DENSE_INTER),
    ] {
        tensors.insert(
            format!("{proj}.weight"),
            Tensor::randn(0f32, DENSE_STD, (rows, cols), &dev)?.to_dtype(DType::F16)?,
        );
    }
    let vb = ShardedSafeTensors::wrap(tensors, DType::F16, dev.clone());
    let mlp = with_decode_rows_override(DecodeRows::Exact, || {
        Glm5NextDenseMlp::load(vb, &cfg, &world_one(&dev)?)
    })?;
    for rows in 2..=MAX_VERIFY_ROWS {
        let x = Tensor::randn(0f32, 1.0, (1, rows, DENSE_HIDDEN), &dev)?.to_dtype(DType::F16)?;
        let out = mlp.forward(&x)?;
        for r in 0..rows {
            let out_1 = mlp.forward(&x.narrow(1, r, 1)?.contiguous()?)?;
            assert_row(
                &out,
                1,
                r,
                &out_1,
                &format!("dense MLP rows={rows} row {r}"),
            )?;
        }
    }
    println!("dense MLP: rows 2..={MAX_VERIFY_ROWS} bit-equal to one-row calls");
    Ok(())
}

fn kda_states(c: &Glm5NextKdaCache) -> Result<[&Tensor; 4]> {
    match (&c.conv_q, &c.conv_k, &c.conv_v, &c.recurrent_state) {
        (Some(q), Some(k), Some(v), Some(s)) => Ok([q, k, v, s]),
        _ => candle_core::bail!("the KDA cache holds no state yet"),
    }
}

// The states of sequence `row` of a batched cache (or of the whole cache with `None`) as a cache of their own.
fn kda_cache_copy(c: &Glm5NextKdaCache, row: Option<usize>) -> Result<Glm5NextKdaCache> {
    let take = |t: &Tensor| match row {
        Some(r) => t.narrow(0, r, 1)?.copy(),
        None => t.copy(),
    };
    let [q, k, v, s] = kda_states(c)?;
    let mut copy = Glm5NextKdaCache::default();
    copy.conv_q = Some(take(q)?);
    copy.conv_k = Some(take(k)?);
    copy.conv_v = Some(take(v)?);
    copy.recurrent_state = Some(take(s)?);
    Ok(copy)
}

fn assert_kda_states(
    many: &Glm5NextKdaCache,
    row: usize,
    single: &Glm5NextKdaCache,
    what: &str,
) -> Result<()> {
    let names = ["conv q", "conv k", "conv v", "recurrent"];
    for ((a, b), name) in kda_states(many)?
        .into_iter()
        .zip(kda_states(single)?)
        .zip(names)
    {
        assert_row(a, 0, row, b, &format!("{what} {name} state"))?;
    }
    Ok(())
}

// A KDA layer (merged in-projection, recurrence, o_proj) decoding one token of each of `batch` sequences against the
// sequences decoded alone, with either set of step kernels.
#[test]
fn rowinv_kda_batched_decode_rows_match_single() -> Result<()> {
    let dev = kda_device()?;
    for heads in [TP4_HEADS, TP8_HEADS] {
        for step in [KdaStep::Pinned, KdaStep::Legacy] {
            let kda = with_decode_rows_override(DecodeRows::Exact, || kda_layer(&dev, heads))?
                .with_step(step);
            for batch in KDA_BATCHES {
                let mut many = Glm5NextKdaCache::default();
                for _ in 0..KDA_WARM_STEPS {
                    kda.forward(&kda_input(&dev, batch, 1)?, &mut many)?;
                }
                let mut singles = (0..batch)
                    .map(|r| kda_cache_copy(&many, Some(r)))
                    .collect::<Result<Vec<_>>>()?;
                for token in 0..KDA_STEPS {
                    let x = kda_input(&dev, batch, 1)?;
                    let out = kda.forward(&x, &mut many)?;
                    for (r, single) in singles.iter_mut().enumerate() {
                        let what = format!(
                            "KDA heads={heads} step={step} batch={batch} token {token} row {r}"
                        );
                        let out_1 = kda.forward(&x.narrow(0, r, 1)?.contiguous()?, single)?;
                        assert_row(&out, 0, r, &out_1, &format!("{what} output"))?;
                        assert_kda_states(&many, r, single, &what)?;
                    }
                }
            }
            println!("KDA layer heads={heads} step={step}: batched decode rows bit-equal to single sequences");
        }
    }
    Ok(())
}

// A verify pass of R consecutive tokens on the pinned step kernels against R single-token forwards, in the layer's
// default mode and with per-row launches, and the state after keeping any prefix of the rows.
#[test]
fn rowinv_kda_verify_rows_match_decode() -> Result<()> {
    let dev = kda_device()?;
    for heads in [TP4_HEADS, TP8_HEADS] {
        let kda: Glm5NextKda =
            with_decode_rows_override(DecodeRows::Exact, || kda_layer(&dev, heads))?
                .with_step(KdaStep::Pinned);
        let mut base = Glm5NextKdaCache::default();
        kda.forward(&kda_input(&dev, 1, KDA_PREFILL_TOKENS)?, &mut base)?;
        kda.forward(&kda_input(&dev, 1, 1)?, &mut base)?;
        for rows in 1..=MAX_VERIFY_ROWS {
            let x = kda_input(&dev, 1, rows)?;
            let mut sequential = kda_cache_copy(&base, None)?;
            let mut outs = Vec::with_capacity(rows);
            let mut after = Vec::with_capacity(rows);
            for r in 0..rows {
                outs.push(kda.forward(&x.narrow(1, r, 1)?.contiguous()?, &mut sequential)?);
                after.push(kda_cache_copy(&sequential, None)?);
            }
            for mode in [None, Some(KdaVerifyMode::Sequential)] {
                for kept in 1..=rows {
                    let what = format!("KDA heads={heads} verify {mode:?} rows={rows} kept={kept}");
                    let mut live = kda_cache_copy(&base, None)?;
                    if let Some(mode) = mode {
                        live.set_verify_mode(mode);
                    }
                    let out = kda.forward_verify(&x, &mut live)?;
                    for (r, want) in outs.iter().enumerate() {
                        assert_row(&out, 1, r, want, &format!("{what} row {r}"))?;
                    }
                    live.commit_verified(kept)?;
                    assert_kda_states(&live, 0, &after[kept - 1], &what)?;
                }
            }
        }
        println!("KDA layer heads={heads}: verify rows 1..={MAX_VERIFY_ROWS} and every kept prefix bit-equal to single-token decode");
    }
    Ok(())
}

// One stage process ($GLM5_SPEC_STAGE 0 or 1, the other stage in a second process, $GLM5_TUNING for the switches) of
// the real-weight PP2xTP4 check: batched decode against b1, teacher-forced verify rows of every k against the b1
// stream (logits and ids, eager and graph, logits and greedy head), and row 0 of every layer of a verify pass against
// the decode step.
#[test]
#[ignore]
fn glm5_next_rowinv_run() -> anyhow::Result<()> {
    super::spec_tests::rowinv_run()
}
