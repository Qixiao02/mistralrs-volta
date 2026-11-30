//! Training-time FP8 and FP4 round trips. Values land on the quantization grid and stay f32; the
//! storage format of the caches is a separate choice.

use candle_core::{DType, Device, Result, Tensor};

pub const FP8_BLOCK: usize = 32;
pub const KV_FP4_BLOCK: usize = 16;
pub const INDEX_FP4_BLOCK: usize = 32;

const E4M3_MAX: f32 = 448.0;
const E4M3_MIN_EXP: i32 = -6;
const E4M3_MANTISSA_BITS: i32 = 3;
const E2M1_MAX: f32 = 6.0;
const FP8_AMAX_FLOOR: f32 = 1e-4;
const KV_FP4_AMAX_FLOOR: f32 = 6.0 / 512.0;
const INDEX_FP4_AMAX_FLOOR: f32 = 6.0 * f32::MIN_POSITIVE;
const F32_EXP_BIAS: i32 = 127;
const F32_MANTISSA_BITS: u32 = 23;

fn ceil_log2(x: f32) -> i32 {
    let bits = x.to_bits();
    let exp = ((bits >> F32_MANTISSA_BITS) & 0xFF) as i32;
    let mantissa = bits & ((1 << F32_MANTISSA_BITS) - 1);
    exp - F32_EXP_BIAS + i32::from(mantissa != 0)
}

fn pow2(exp: i32) -> f32 {
    f32::from_bits(((exp + F32_EXP_BIAS) as u32) << F32_MANTISSA_BITS)
}

fn round_scale(amax: f32, max_inv: f32) -> f32 {
    pow2(ceil_log2(amax * max_inv))
}

fn amax_of(block: &[f32]) -> f32 {
    block.iter().fold(0f32, |acc, v| acc.max(v.abs()))
}

/// Nearest float8 e4m3fn value, ties to the even mantissa; `|v|` must not exceed 448.
pub fn round_e4m3(v: f32) -> f32 {
    let a = v.abs();
    if a == 0.0 {
        return v;
    }
    let exp = (((a.to_bits() >> F32_MANTISSA_BITS) & 0xFF) as i32 - F32_EXP_BIAS).max(E4M3_MIN_EXP);
    let step = pow2(exp - E4M3_MANTISSA_BITS);
    ((a / step).round_ties_even() * step).copysign(v)
}

/// Nearest float4 e2m1 value (0, .5, 1, 1.5, 2, 3, 4, 6), ties to the even code; `|v|` must not exceed 6.
pub fn round_e2m1(v: f32) -> f32 {
    let a = v.abs();
    let q: f32 = if a <= 0.25 {
        0.0
    } else if a < 0.75 {
        0.5
    } else if a <= 1.25 {
        1.0
    } else if a < 1.75 {
        1.5
    } else if a <= 2.5 {
        2.0
    } else if a < 3.5 {
        3.0
    } else if a <= 5.0 {
        4.0
    } else {
        6.0
    };
    q.copysign(v)
}

/// e4m3 values with a power-of-two scale per 32 elements (`act_quant(..., round_scale)`).
pub fn fp8_roundtrip_slice(values: &mut [f32]) {
    for block in values.chunks_exact_mut(FP8_BLOCK) {
        let amax = amax_of(block).max(FP8_AMAX_FLOOR);
        let scale = round_scale(amax, 1.0 / E4M3_MAX);
        for v in block {
            *v = round_e4m3((*v / scale).clamp(-E4M3_MAX, E4M3_MAX)) * scale;
        }
    }
}

/// e2m1 values with an e4m3 scale per 16 elements: the compressed KV cache.
pub fn kv_fp4_roundtrip_slice(values: &mut [f32]) {
    for block in values.chunks_exact_mut(KV_FP4_BLOCK) {
        let amax = amax_of(block).max(KV_FP4_AMAX_FLOOR);
        let scale = round_e4m3((amax / E2M1_MAX).min(E4M3_MAX));
        for v in block {
            *v = round_e2m1((*v / scale).clamp(-E2M1_MAX, E2M1_MAX)) * scale;
        }
    }
}

/// e2m1 values with a power-of-two scale per 32 elements: indexer queries and keys.
pub fn index_fp4_roundtrip_slice(values: &mut [f32]) {
    for block in values.chunks_exact_mut(INDEX_FP4_BLOCK) {
        let amax = amax_of(block).max(INDEX_FP4_AMAX_FLOOR);
        let scale = round_scale(amax, 1.0 / E2M1_MAX);
        for v in block {
            *v = round_e2m1((*v / scale).clamp(-E2M1_MAX, E2M1_MAX)) * scale;
        }
    }
}

fn through_host(x: &Tensor, block: usize, op: fn(&mut [f32])) -> Result<Tensor> {
    let last = x.dim(candle_core::D::Minus1)?;
    if last % block != 0 {
        candle_core::bail!(
            "last dimension {last} is not a multiple of the quantization block {block}"
        );
    }
    let mut values = x
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    op(&mut values);
    Tensor::from_vec(values, x.shape().clone(), &Device::Cpu)?.to_device(x.device())
}

pub fn fp8_roundtrip(x: &Tensor) -> Result<Tensor> {
    through_host(x, FP8_BLOCK, fp8_roundtrip_slice)
}

pub fn kv_fp4_roundtrip(x: &Tensor) -> Result<Tensor> {
    through_host(x, KV_FP4_BLOCK, kv_fp4_roundtrip_slice)
}

pub fn index_fp4_roundtrip(x: &Tensor) -> Result<Tensor> {
    through_host(x, INDEX_FP4_BLOCK, index_fp4_roundtrip_slice)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn e4m3_grid() -> Vec<f64> {
        let mut grid = vec![0.0];
        for code in 1u32..=126 {
            let exp = (code >> 3) as i32;
            let mantissa = (code & 7) as f64;
            grid.push(if exp == 0 {
                mantissa * 2f64.powi(-9)
            } else {
                (1.0 + mantissa / 8.0) * 2f64.powi(exp - 7)
            });
        }
        grid
    }

    fn nearest_even(grid: &[f64], x: f64) -> f64 {
        let (mut best, mut best_code) = (grid[0], 0usize);
        for (code, &g) in grid.iter().enumerate() {
            let (d, bd) = ((x - g).abs(), (x - best).abs());
            if d < bd || (d == bd && code % 2 == 0 && best_code % 2 == 1) {
                best = g;
                best_code = code;
            }
        }
        best
    }

    #[test]
    fn e4m3_rounding_matches_an_exhaustive_grid_search() {
        let grid = e4m3_grid();
        assert_eq!(grid.len(), 127);
        assert_eq!(*grid.last().unwrap(), 448.0);
        let mut points = vec![];
        for pair in grid.windows(2) {
            points.push((pair[0] + pair[1]) / 2.0);
            points.push(pair[0] + (pair[1] - pair[0]) * 0.3);
            points.push(pair[0] + (pair[1] - pair[0]) * 0.7);
        }
        points.extend([
            0.0,
            1e-9,
            2f64.powi(-10),
            2f64.powi(-10) * 1.0000001,
            447.9,
            448.0,
        ]);
        for &x in &points {
            for sign in [1.0f64, -1.0] {
                let x32 = (x * sign) as f32;
                let expected = nearest_even(&grid, x32.abs() as f64) * sign;
                assert_eq!(round_e4m3(x32) as f64, expected, "x = {x32}");
            }
        }
    }

    #[test]
    fn e2m1_rounding_matches_the_code_parity_rule() {
        let grid = [0.0f64, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let mut points = vec![0.0f64, 6.0, 5.9, 0.1];
        for pair in grid.windows(2) {
            points.push((pair[0] + pair[1]) / 2.0);
            points.push(pair[0] + (pair[1] - pair[0]) * 0.4);
            points.push(pair[0] + (pair[1] - pair[0]) * 0.6);
        }
        for &x in &points {
            for sign in [1.0f64, -1.0] {
                let x32 = (x * sign) as f32;
                let expected = nearest_even(&grid, x) * sign;
                assert_eq!(round_e2m1(x32) as f64, expected, "x = {x32}");
            }
        }
    }

    #[test]
    fn fp8_roundtrip_uses_a_power_of_two_scale_per_block() {
        let mut values = vec![0.0f32; 64];
        values[0] = 448.0;
        values[1] = 1.0;
        values[2] = 0.3;
        values[32] = 449.0;
        values[33] = 1.0;
        values[34] = -100.3;
        fp8_roundtrip_slice(&mut values);
        assert_eq!(values[0], 448.0);
        assert_eq!(values[1], 1.0);
        assert_eq!(values[2], 0.3125);
        assert_eq!(values[32], 448.0 + 0.0);
        assert_eq!(values[33], 1.0);
        assert_eq!(values[34], -104.0);
        assert!(values[3..32].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn fp8_roundtrip_floors_tiny_blocks_at_the_documented_amax() {
        let mut values = vec![1e-6f32; 32];
        fp8_roundtrip_slice(&mut values);
        let scale = 2f32.powi(-22);
        assert_eq!(values[0], round_e4m3(1e-6 / scale) * scale);
    }

    #[test]
    fn kv_fp4_roundtrip_uses_e4m3_scales_per_sixteen() {
        let mut values = vec![0.0f32; 32];
        values[0] = 6.0;
        values[1] = 1.0;
        values[2] = 0.2;
        values[16] = 3.0;
        values[17] = 1.0;
        kv_fp4_roundtrip_slice(&mut values);
        assert_eq!(values[0], 6.0);
        assert_eq!(values[1], 1.0);
        assert_eq!(values[2], 0.0);
        let scale = round_e4m3(3.0 / 6.0);
        assert_eq!(scale, 0.5);
        assert_eq!(values[16], 3.0);
        assert_eq!(values[17], 1.0);
        let mut zero = vec![0.0f32; 16];
        kv_fp4_roundtrip_slice(&mut zero);
        assert!(zero.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn index_fp4_roundtrip_uses_power_of_two_scales_per_thirty_two() {
        let mut values = vec![0.0f32; 64];
        values[0] = 5.0;
        values[1] = 2.2;
        values[32] = 1.0;
        values[33] = -0.4;
        index_fp4_roundtrip_slice(&mut values);
        // amax 5 gives scale 1: 5 -> 4, 2.2 -> 2
        assert_eq!(values[0], 4.0);
        assert_eq!(values[1], 2.0);
        // amax 1 gives scale 2^-2: 1 -> 4 * .25, -0.4 -> -1.6 -> -1.5 * .25
        assert_eq!(values[32], 1.0);
        assert_eq!(values[33], -0.375);
    }

    #[test]
    fn tensor_wrappers_keep_shape_and_match_the_slice_functions() -> Result<()> {
        let values: Vec<f32> = (0..2 * 3 * 64)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.07)
            .collect();
        let x = Tensor::from_vec(values.clone(), (2, 3, 64), &Device::Cpu)?;
        for (wrapped, op) in [
            (fp8_roundtrip(&x)?, fp8_roundtrip_slice as fn(&mut [f32])),
            (kv_fp4_roundtrip(&x)?, kv_fp4_roundtrip_slice),
            (index_fp4_roundtrip(&x)?, index_fp4_roundtrip_slice),
        ] {
            let mut expected = values.clone();
            op(&mut expected);
            assert_eq!(wrapped.dims(), &[2, 3, 64]);
            assert_eq!(wrapped.flatten_all()?.to_vec1::<f32>()?, expected);
        }
        assert!(fp8_roundtrip(&Tensor::zeros((2, 33), DType::F32, &Device::Cpu)?).is_err());
        Ok(())
    }
}
