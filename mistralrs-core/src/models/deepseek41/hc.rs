//! Single-pass manifold-constrained hyper-connections (mHC): every sublayer consumes the input mix
//! its predecessor computed, and computes the one its successor will consume.

use candle_core::{DType, Device, Result, Tensor, D};
use candle_nn::ops::{sigmoid, softmax_last_dim};

const MIX_PARTS: usize = 2;
const SCALE_COUNT: usize = 3;

/// Weights of one mixer (`hc_{attn,ffn}_{fn,base,scale}`), f32.
#[derive(Debug, Clone)]
pub struct HcParams {
    pub fn_: Tensor,
    pub base: Tensor,
    pub scale: [f32; SCALE_COUNT],
}

impl HcParams {
    pub fn new(fn_: Tensor, base: Tensor, scale: &Tensor) -> Result<Self> {
        let values = scale.to_dtype(DType::F32)?.to_vec1::<f32>()?;
        let scale: [f32; SCALE_COUNT] = values
            .try_into()
            .map_err(|_| candle_core::Error::msg("hyper-connection scale must hold 3 values"))?;
        Ok(Self {
            fn_: fn_.to_dtype(DType::F32)?,
            base: base.to_dtype(DType::F32)?,
            scale,
        })
    }
}

#[derive(Debug, Clone, Copy)]
pub struct HcSettings {
    pub streams: usize,
    pub sinkhorn_iters: usize,
    pub norm_eps: f64,
    pub eps: f64,
}

/// Coefficients of one mixer: `pre [T, S]`, `post [T, S]`, `comb [T, S, S]`, f32.
#[derive(Debug, Clone)]
pub struct HcCoeffs {
    pub pre: Tensor,
    pub post: Tensor,
    pub comb: Tensor,
}

pub fn mix_width(streams: usize) -> usize {
    (MIX_PARTS + streams) * streams
}

/// Input mix of the very first sublayer: it reads stream 0 only.
pub fn identity_pre_mix(tokens: usize, streams: usize, device: &Device) -> Result<Tensor> {
    let mut mix = vec![0f32; tokens * streams];
    for token in 0..tokens {
        mix[token * streams] = 1.0;
    }
    Tensor::from_vec(mix, (tokens, streams), device)
}

pub fn hc_mixes(h: &Tensor, params: &HcParams, settings: HcSettings) -> Result<HcCoeffs> {
    let (tokens, streams, dim) = h.dims3()?;
    let flat = h.reshape((tokens, streams * dim))?;
    let mean_sq = flat.sqr()?.mean_keepdim(D::Minus1)?;
    let rsqrt = (mean_sq + settings.norm_eps)?.sqrt()?.recip()?;
    let mixes = flat.matmul(&params.fn_.t()?)?.broadcast_mul(&rsqrt)?;
    hc_coefficients(&mixes, params.scale, &params.base, settings)
}

/// The pre, post and comb coefficients of already projected and normalized mixes `[T, (2 + S) * S]`.
pub fn hc_coefficients(
    mixes: &Tensor,
    scale: [f32; SCALE_COUNT],
    base: &Tensor,
    settings: HcSettings,
) -> Result<HcCoeffs> {
    let s = settings.streams;
    let tokens = mixes.dim(0)?;
    let part = |index: usize, width: usize| -> Result<(Tensor, Tensor)> {
        let offset = index * s;
        Ok((
            mixes.narrow(1, offset, width)?,
            base.narrow(0, offset, width)?,
        ))
    };
    let (pre_mix, pre_base) = part(0, s)?;
    let pre = (sigmoid(
        &pre_mix
            .affine(scale[0] as f64, 0.0)?
            .broadcast_add(&pre_base)?,
    )? + settings.eps)?;
    let (post_mix, post_base) = part(1, s)?;
    let post = (sigmoid(
        &post_mix
            .affine(scale[1] as f64, 0.0)?
            .broadcast_add(&post_base)?,
    )? * 2.0)?;
    let (comb_mix, comb_base) = part(2, s * s)?;
    let comb = comb_mix
        .affine(scale[2] as f64, 0.0)?
        .broadcast_add(&comb_base)?
        .reshape((tokens, s, s))?;
    let comb = sinkhorn(&comb, settings)?;
    Ok(HcCoeffs { pre, post, comb })
}

fn sinkhorn(logits: &Tensor, settings: HcSettings) -> Result<Tensor> {
    let eps = settings.eps;
    let col_normalize =
        |comb: &Tensor| -> Result<Tensor> { comb.broadcast_div(&(comb.sum_keepdim(1)? + eps)?) };
    let row_normalize =
        |comb: &Tensor| -> Result<Tensor> { comb.broadcast_div(&(comb.sum_keepdim(2)? + eps)?) };
    let mut comb = col_normalize(&(softmax_last_dim(logits)? + eps)?)?;
    for _ in 1..settings.sinkhorn_iters {
        comb = col_normalize(&row_normalize(&comb)?)?;
    }
    Ok(comb)
}

/// Collapses the streams into one sublayer input: `[T, S, D] x [T, S] -> [T, D]`.
pub fn hc_pre(h: &Tensor, pre: &Tensor) -> Result<Tensor> {
    let mixed = super::ops::capture_tensor(h.broadcast_mul(&pre.unsqueeze(2)?)?)?;
    super::ops::capture_tensor(mixed.sum(1)?)
}

/// Expands the sublayer output back to the streams and mixes the residual in through `comb`:
/// `out[k] = post[k] * f + sum_j comb[j, k] * residual[j]`.
pub fn hc_post(f: &Tensor, residual: &Tensor, post: &Tensor, comb: &Tensor) -> Result<Tensor> {
    let mixed = comb.transpose(1, 2)?.contiguous()?.matmul(residual)?;
    mixed + post.unsqueeze(2)?.broadcast_mul(&f.unsqueeze(1)?)?
}

#[cfg(test)]
mod tests {
    use super::*;

    const STREAMS: usize = 4;
    const DIM: usize = 16;

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    }

    fn settings(iters: usize) -> HcSettings {
        HcSettings {
            streams: STREAMS,
            sinkhorn_iters: iters,
            norm_eps: 1e-20,
            eps: 1e-6,
        }
    }

    fn random(shape: &[usize], seed: &mut u64, scale: f32) -> Tensor {
        let count: usize = shape.iter().product();
        let values = (0..count).map(|_| lcg(seed) * scale).collect::<Vec<_>>();
        Tensor::from_vec(values, shape.to_vec(), &Device::Cpu).unwrap()
    }

    fn reference_mixes(
        h: &[f32],
        fn_: &[f32],
        base: &[f32],
        scale: [f32; 3],
        iters: usize,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let width = mix_width(STREAMS);
        let n = STREAMS * DIM;
        let mean_sq = h.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / n as f64;
        let r = 1.0 / (mean_sq + 1e-20).sqrt();
        let mixes: Vec<f64> = (0..width)
            .map(|row| {
                (0..n)
                    .map(|i| fn_[row * n + i] as f64 * h[i] as f64)
                    .sum::<f64>()
                    * r
            })
            .collect();
        let sig = |v: f64| 1.0 / (1.0 + (-v).exp());
        let pre = (0..4)
            .map(|j| sig(mixes[j] * scale[0] as f64 + base[j] as f64) + 1e-6)
            .collect();
        let post = (0..4)
            .map(|j| 2.0 * sig(mixes[4 + j] * scale[1] as f64 + base[4 + j] as f64))
            .collect();
        let mut comb = vec![0f64; 16];
        for j in 0..4 {
            let row: Vec<f64> = (0..4)
                .map(|k| mixes[8 + 4 * j + k] * scale[2] as f64 + base[8 + 4 * j + k] as f64)
                .collect();
            let max = row.iter().cloned().fold(f64::MIN, f64::max);
            let sum: f64 = row.iter().map(|v| (v - max).exp()).sum();
            for k in 0..4 {
                comb[4 * j + k] = (row[k] - max).exp() / sum + 1e-6;
            }
        }
        let col = |c: &mut Vec<f64>| {
            for k in 0..4 {
                let s: f64 = (0..4).map(|j| c[4 * j + k]).sum();
                for j in 0..4 {
                    c[4 * j + k] /= s + 1e-6;
                }
            }
        };
        let row = |c: &mut Vec<f64>| {
            for j in 0..4 {
                let s: f64 = (0..4).map(|k| c[4 * j + k]).sum();
                for k in 0..4 {
                    c[4 * j + k] /= s + 1e-6;
                }
            }
        };
        col(&mut comb);
        for _ in 1..iters {
            row(&mut comb);
            col(&mut comb);
        }
        (pre, post, comb)
    }

    #[test]
    fn mixes_match_the_scalar_formulas() -> Result<()> {
        let mut seed = 7;
        let h = random(&[3, STREAMS, DIM], &mut seed, 2.0);
        let fn_ = random(&[mix_width(STREAMS), STREAMS * DIM], &mut seed, 0.2);
        let base = random(&[mix_width(STREAMS)], &mut seed, 0.5);
        let scale = Tensor::from_vec(vec![0.7f32, 0.4, 0.9], 3, &Device::Cpu)?;
        let params = HcParams::new(fn_.clone(), base.clone(), &scale)?;
        let coeffs = hc_mixes(&h, &params, settings(20))?;
        let hv = h.flatten_all()?.to_vec1::<f32>()?;
        let fv = fn_.flatten_all()?.to_vec1::<f32>()?;
        let bv = base.to_vec1::<f32>()?;
        let (pre, post, comb) = (
            coeffs.pre.flatten_all()?.to_vec1::<f32>()?,
            coeffs.post.flatten_all()?.to_vec1::<f32>()?,
            coeffs.comb.flatten_all()?.to_vec1::<f32>()?,
        );
        for t in 0..3 {
            let (rp, rq, rc) =
                reference_mixes(&hv[t * 64..(t + 1) * 64], &fv, &bv, [0.7, 0.4, 0.9], 20);
            for j in 0..4 {
                assert!((pre[t * 4 + j] as f64 - rp[j]).abs() < 1e-5);
                assert!((post[t * 4 + j] as f64 - rq[j]).abs() < 1e-5);
            }
            for i in 0..16 {
                assert!(
                    (comb[t * 16 + i] as f64 - rc[i]).abs() < 1e-5,
                    "t {t} i {i}"
                );
            }
            for k in 0..4 {
                let col: f64 = (0..4).map(|j| comb[t * 16 + 4 * j + k] as f64).sum();
                assert!((col - 1.0).abs() < 1e-4);
            }
        }
        Ok(())
    }

    #[test]
    fn collapse_and_expand_follow_the_definitions() -> Result<()> {
        let mut seed = 11;
        let h = random(&[2, STREAMS, DIM], &mut seed, 1.0);
        let pre = random(&[2, STREAMS], &mut seed, 1.0);
        let f = random(&[2, DIM], &mut seed, 1.0);
        let post = random(&[2, STREAMS], &mut seed, 1.0);
        let comb = random(&[2, STREAMS, STREAMS], &mut seed, 1.0);
        let x = hc_pre(&h, &pre)?.flatten_all()?.to_vec1::<f32>()?;
        let y = hc_post(&f, &h, &post, &comb)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let (hv, pv, fv, qv, cv) = (
            h.flatten_all()?.to_vec1::<f32>()?,
            pre.flatten_all()?.to_vec1::<f32>()?,
            f.flatten_all()?.to_vec1::<f32>()?,
            post.flatten_all()?.to_vec1::<f32>()?,
            comb.flatten_all()?.to_vec1::<f32>()?,
        );
        for t in 0..2 {
            for d in 0..DIM {
                let expected: f32 = (0..STREAMS)
                    .map(|k| pv[t * 4 + k] * hv[(t * 4 + k) * DIM + d])
                    .sum();
                assert!((x[t * DIM + d] - expected).abs() < 1e-5);
                for k in 0..STREAMS {
                    let expected = qv[t * 4 + k] * fv[t * DIM + d]
                        + (0..STREAMS)
                            .map(|j| cv[t * 16 + 4 * j + k] * hv[(t * 4 + j) * DIM + d])
                            .sum::<f32>();
                    assert!((y[(t * 4 + k) * DIM + d] - expected).abs() < 1e-5);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn the_first_sublayer_reads_only_stream_zero() -> Result<()> {
        let mix = identity_pre_mix(3, 4, &Device::Cpu)?;
        assert_eq!(
            mix.flatten_all()?.to_vec1::<f32>()?,
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
        );
        let h = random(&[3, 4, 8], &mut 5, 1.0);
        let x = hc_pre(&h, &mix)?;
        assert_eq!(
            x.flatten_all()?.to_vec1::<f32>()?,
            h.narrow(1, 0, 1)?.flatten_all()?.to_vec1::<f32>()?
        );
        Ok(())
    }
}
