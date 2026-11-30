use candle_core::Device;

use super::*;
use crate::models::deepseek41::{
    hc::{hc_mixes, hc_post, hc_pre, identity_pre_mix, HcCoeffs, HcParams, HcSettings},
    ops::rms_norm,
};

const TOKENS: usize = 3;
const HIDDEN: usize = 256;
const FN_SCALE: f32 = 0.15;
const WORKSPACE_TOKENS: usize = 8;
const STATE_TOLERANCE: f64 = 1e-4;
const INPUT_TOLERANCE: f64 = 3e-3;

fn random(shape: &[usize], seed: &mut u64, scale: f32, offset: f32) -> Tensor {
    let count: usize = shape.iter().product();
    let values: Vec<f32> = (0..count)
        .map(|_| {
            *seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((*seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0) * scale + offset
        })
        .collect();
    Tensor::from_vec(values, shape.to_vec(), &Device::Cpu).unwrap()
}

fn flat(t: &Tensor) -> Vec<f32> {
    t.to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap()
}

fn relative(ours: &[f32], reference: &[f32]) -> f64 {
    assert_eq!(ours.len(), reference.len());
    let (mut diff, mut norm) = (0f64, 0f64);
    for (a, b) in ours.iter().zip(reference) {
        diff += (f64::from(*a) - f64::from(*b)).powi(2);
        norm += f64::from(*b).powi(2);
    }
    (diff / norm.max(f64::MIN_POSITIVE)).sqrt()
}

fn params(seed: &mut u64) -> HcParams {
    HcParams::new(
        random(&[24, 4 * HIDDEN], seed, FN_SCALE, 0.0),
        random(&[24], seed, 0.5, 0.0),
        &Tensor::from_vec(vec![0.8f32, 0.7, 0.9], 3, &Device::Cpu).unwrap(),
    )
    .unwrap()
}

fn on(t: &Tensor, device: &Device) -> Tensor {
    t.to_device(device).unwrap().contiguous().unwrap()
}

fn on_device(p: &HcParams, device: &Device) -> HcParams {
    HcParams {
        fn_: on(&p.fn_, device),
        base: on(&p.base, device),
        scale: p.scale,
    }
}

fn mix<'a>(p: &'a HcParams, scale: &'a Tensor) -> HcMixWeights<'a> {
    HcMixWeights {
        hc_fn: &p.fn_,
        scale,
        base: &p.base,
    }
}

fn check_coefficients(fast: &BlockFast, state: &Tensor, reference: &HcCoeffs, what: &str) {
    let coef = flat(&fast.expand(state).unwrap());
    let column = |from: usize, width: usize| -> Vec<f32> {
        coef.chunks_exact(24)
            .flat_map(|row| row[from..from + width].to_vec())
            .collect()
    };
    for (name, ours, theirs) in [
        ("pre", column(0, 4), flat(&reference.pre)),
        ("post", column(4, 4), flat(&reference.post)),
        ("comb", column(8, 16), flat(&reference.comb)),
    ] {
        let error = relative(&ours, &theirs);
        assert!(error < STATE_TOLERANCE, "{what} {name}: {error:e}");
    }
}

#[test]
fn the_fused_chain_matches_the_reference_operators() -> Result<()> {
    let Ok(device) = Device::new_cuda(0) else {
        eprintln!("no CUDA device: skipped");
        return Ok(());
    };
    let mut seed = 42;
    let settings = HcSettings {
        streams: HC_STREAMS,
        sinkhorn_iters: 20,
        norm_eps: 1e-20,
        eps: 1e-6,
    };
    let (attn, ffn) = (params(&mut seed), params(&mut seed));
    let attn_norm = random(&[HIDDEN], &mut seed, 0.3, 1.0);
    let ffn_norm = random(&[HIDDEN], &mut seed, 0.3, 1.0);
    let h0 = random(&[TOKENS, HC_STREAMS, HIDDEN], &mut seed, 2.0, 0.0);
    let out0 = random(&[TOKENS, HIDDEN], &mut seed, 1.0, 0.0);
    let out1 = random(&[TOKENS, HIDDEN], &mut seed, 1.0, 0.0);

    let identity = identity_pre_mix(TOKENS, HC_STREAMS, &Device::Cpu)?;
    let c0 = hc_mixes(&h0, &attn, settings)?;
    let x0 = rms_norm(&hc_pre(&h0, &identity)?, &attn_norm, 1e-20)?;
    let h1 = hc_post(&out0, &h0, &c0.post, &c0.comb)?;
    let c1 = hc_mixes(&h1, &ffn, settings)?;
    let x1 = rms_norm(&hc_pre(&h1, &c0.pre)?, &ffn_norm, 1e-20)?;
    let h2 = hc_post(&out1, &h1, &c1.post, &c1.comb)?;

    let workspace = Arc::new(HcWorkspace::new(WORKSPACE_TOKENS, HIDDEN, &device)?);
    let fast = BlockFast::new(
        [&attn.scale[..], &ffn.scale[..]],
        workspace,
        HcNumerics::default(),
        &device,
    )?;
    let (attn_dev, ffn_dev) = (on_device(&attn, &device), on_device(&ffn, &device));
    let (norm_a, norm_f) = (on(&attn_norm, &device), on(&ffn_norm, &device));
    let (h0_dev, out0_dev, out1_dev) = (on(&h0, &device), on(&out0, &device), on(&out1, &device));
    let state = scratch((TOKENS, HC_STATE_FLOATS), DType::F32, &device)?;

    let x_attn = scratch((TOKENS, HIDDEN), DType::F16, &device)?;
    let boundary = Boundary {
        state: &state,
        x: &x_attn,
        mix: mix(&attn_dev, &fast.attn_scale),
        norm: &norm_a,
    };
    fast.mix_only(&boundary, PreSource::Identity, &h0_dev)?;
    let error = relative(&flat(&x_attn), &flat(&x0));
    assert!(error < INPUT_TOLERANCE, "attention input: {error:e}");
    check_coefficients(&fast, &state, &c0, "first mix");

    let h1_dev = scratch(h0_dev.shape(), DType::F32, &device)?;
    let x_ffn = scratch((TOKENS, HIDDEN), DType::F16, &device)?;
    let boundary = Boundary {
        state: &state,
        x: &x_ffn,
        mix: mix(&ffn_dev, &fast.ffn_scale),
        norm: &norm_f,
    };
    fast.full(&boundary, &h0_dev, &out0_dev, &h1_dev)?;
    let error = relative(&flat(&h1_dev), &flat(&h1));
    assert!(error < STATE_TOLERANCE, "updated streams: {error:e}");
    let error = relative(&flat(&x_ffn), &flat(&x1));
    assert!(error < INPUT_TOLERANCE, "ffn input: {error:e}");
    check_coefficients(&fast, &state, &c1, "second mix");

    let pending = Pending {
        h: h1_dev,
        out: out1_dev,
        state,
    };
    let settled = fast.settle(&pending)?;
    let error = relative(&flat(&settled.h), &flat(&h2));
    assert!(error < STATE_TOLERANCE, "settled streams: {error:e}");
    let error = relative(&flat(&settled.pre_mix), &flat(&c1.pre));
    assert!(error < STATE_TOLERANCE, "settled input mix: {error:e}");
    Ok(())
}

fn bits(t: &Tensor) -> Vec<u32> {
    flat(t).iter().map(|v| v.to_bits()).collect()
}

fn model_params(seed: &mut u64, hidden: usize) -> HcParams {
    HcParams::new(
        random(&[24, 4 * hidden], seed, 0.02, 0.0),
        random(&[24], seed, 0.5, 0.0),
        &Tensor::from_vec(vec![0.8f32, 0.7, 0.9], 3, &Device::Cpu).unwrap(),
    )
    .unwrap()
}

#[test]
fn boundaries_repeat_bit_for_bit_at_model_size() -> Result<()> {
    const MODEL_HIDDEN: usize = 5120;
    const REPEATS: usize = 30;
    let Ok(device) = Device::new_cuda(0) else {
        eprintln!("no CUDA device: skipped");
        return Ok(());
    };
    let mut seed = 5;
    let (attn, ffn) = (
        model_params(&mut seed, MODEL_HIDDEN),
        model_params(&mut seed, MODEL_HIDDEN),
    );
    let workspace = Arc::new(HcWorkspace::new(HC_CHUNK_TOKENS, MODEL_HIDDEN, &device)?);
    let fast = BlockFast::new(
        [&attn.scale[..], &ffn.scale[..]],
        workspace,
        HcNumerics::default(),
        &device,
    )?;
    let (attn_dev, ffn_dev) = (on_device(&attn, &device), on_device(&ffn, &device));
    let norm = on(&random(&[MODEL_HIDDEN], &mut seed, 0.3, 1.0), &device);
    for tokens in [1usize, 4, 8, 12, 40] {
        let h0 = on(
            &random(&[tokens, HC_STREAMS, MODEL_HIDDEN], &mut seed, 2.0, 0.0),
            &device,
        );
        let out = on(
            &random(&[tokens, MODEL_HIDDEN], &mut seed, 1.0, 0.0),
            &device,
        );
        let mut first: Option<Vec<Vec<u32>>> = None;
        for repeat in 0..REPEATS {
            let state = scratch((tokens, HC_STATE_FLOATS), DType::F32, &device)?;
            let x_attn = scratch((tokens, MODEL_HIDDEN), DType::F16, &device)?;
            let boundary = Boundary {
                state: &state,
                x: &x_attn,
                mix: mix(&attn_dev, &fast.attn_scale),
                norm: &norm,
            };
            fast.mix_only(&boundary, PreSource::Identity, &h0)?;
            let after_mix = bits(&state);
            let h1 = scratch(h0.shape(), DType::F32, &device)?;
            let x_ffn = scratch((tokens, MODEL_HIDDEN), DType::F16, &device)?;
            let boundary = Boundary {
                state: &state,
                x: &x_ffn,
                mix: mix(&ffn_dev, &fast.ffn_scale),
                norm: &norm,
            };
            fast.full(&boundary, &h0, &out, &h1)?;
            let run = vec![after_mix, bits(&h1), bits(&x_ffn), bits(&state)];
            match &first {
                None => first = Some(run),
                Some(first) => {
                    for (index, (a, b)) in run.iter().zip(first).enumerate() {
                        let differing: Vec<usize> =
                            (0..a.len()).filter(|&i| a[i] != b[i]).collect();
                        assert!(
                            differing.is_empty(),
                            "tokens {tokens} repeat {repeat} output {index}: {} of {} differ, first {:?} (now {:?}, was {:?})",
                            differing.len(),
                            a.len(),
                            &differing[..differing.len().min(6)],
                            differing
                                .iter()
                                .take(3)
                                .map(|&i| f32::from_bits(a[i]))
                                .collect::<Vec<_>>(),
                            differing
                                .iter()
                                .take(3)
                                .map(|&i| f32::from_bits(b[i]))
                                .collect::<Vec<_>>(),
                        );
                    }
                }
            }
        }
    }
    Ok(())
}
