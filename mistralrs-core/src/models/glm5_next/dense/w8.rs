//! The 8-bit dense weight format, and host references of the kernels that read it and of the row-exact f16 kernel. Each
//! reference repeats its kernel's arithmetic step for step, so the two agree bit for bit.

use half::f16;

use super::policy::{F16_VEC, W8_GROUP};

/// The largest magnitude of a stored 8-bit weight.
pub const W8_QMAX: f32 = 127.0;
/// The smallest normal f16, so no stored scale is subnormal.
pub const W8_MIN_SCALE: f32 = 1.0 / 16_384.0;
// int8 values of one 16-byte weight vector.
const W8_VEC: usize = 16;
const MAX_LANES: usize = 32;
const MIN_VECS_PER_LANE: usize = 2;

/// int8 rows `[rows, k]` with one f16 scale per [`W8_GROUP`] columns, `[rows, k / W8_GROUP]`.
#[derive(Clone, Debug, PartialEq)]
pub struct W8Rows {
    pub k: usize,
    pub q: Vec<i8>,
    pub scales: Vec<f16>,
}

/// The 8-bit form of f16 rows `[rows, k]`, `k` a multiple of [`W8_GROUP`]: a group's scale is its largest magnitude
/// over 127, rounded to f16, and each value the nearest multiple of it.
pub fn quantize(w: &[f16], k: usize) -> W8Rows {
    let mut q = Vec::with_capacity(w.len());
    let mut scales = Vec::with_capacity(w.len() / W8_GROUP);
    for group in w.as_chunks::<W8_GROUP>().0 {
        let largest = group.iter().fold(0f32, |m, v| m.max(v.to_f32().abs()));
        let scale = f16::from_f32((largest / W8_QMAX).max(W8_MIN_SCALE));
        let step = scale.to_f32();
        q.extend(group.iter().map(|v| {
            (v.to_f32() / step)
                .round_ties_even()
                .clamp(-W8_QMAX, W8_QMAX) as i8
        }));
        scales.push(scale);
    }
    W8Rows { k, q, scales }
}

/// The values the 8-bit rows stand for, `[rows, k]`.
pub fn dequantize(w8: &W8Rows) -> Vec<f32> {
    w8.q.as_chunks::<W8_GROUP>()
        .0
        .iter()
        .zip(&w8.scales)
        .flat_map(|(group, scale)| group.iter().map(move |&v| f32::from(v) * scale.to_f32()))
        .collect()
}

/// Lanes the kernels split a row of `vecs` 16-byte vectors over: the widest power of two, up to a warp, that leaves
/// every lane two vectors.
pub fn lanes_for(vecs: usize) -> usize {
    let mut lanes = 1;
    while lanes < MAX_LANES && lanes * 2 * MIN_VECS_PER_LANE <= vecs {
        lanes *= 2;
    }
    lanes
}

// The lanes of one output row summed as the kernels' warp shuffles do: partners half the width apart first.
fn lane_sum(mut acc: Vec<f32>) -> f32 {
    let mut offset = acc.len() / 2;
    while offset > 0 {
        acc = (0..acc.len())
            .map(|lane| acc[lane] + acc[lane ^ offset])
            .collect();
        offset /= 2;
    }
    acc[0]
}

fn finish(sum: f32, bias: Option<f16>) -> f16 {
    f16::from_f32(sum + bias.map_or(0.0, f16::to_f32))
}

/// `w @ x + bias` for one activation row `x` `[k]` and f16 rows `w` `[n, k]`, with the arithmetic of the single-row
/// kernel: per lane the vectors in order, each a chain of eight fused multiply-adds from zero.
pub fn gemv_f16(x: &[f16], w: &[f16], bias: Option<&[f16]>) -> Vec<f16> {
    let k = x.len();
    let vecs = k / F16_VEC;
    let lanes = lanes_for(vecs);
    w.chunks_exact(k)
        .enumerate()
        .map(|(row, weights)| {
            let acc = (0..lanes)
                .map(|lane| {
                    let mut acc = 0f32;
                    for vec in (lane..vecs).step_by(lanes) {
                        let at = vec * F16_VEC;
                        let mut dot = 0f32;
                        for e in at..at + F16_VEC {
                            dot = weights[e].to_f32().mul_add(x[e].to_f32(), dot);
                        }
                        acc += dot;
                    }
                    acc
                })
                .collect();
            finish(lane_sum(acc), bias.map(|b| b[row]))
        })
        .collect()
}

/// The same product from 8-bit rows, with the arithmetic of the 8-bit kernel: per lane the 16-value vectors in order,
/// each as two chains of eight fused multiply-adds that the group's scale then folds into the lane.
pub fn gemv_w8(x: &[f16], w8: &W8Rows, bias: Option<&[f16]>) -> Vec<f16> {
    let k = w8.k;
    let vecs = k / W8_VEC;
    let lanes = lanes_for(vecs);
    w8.q.chunks_exact(k)
        .zip(w8.scales.chunks_exact(k / W8_GROUP))
        .enumerate()
        .map(|(row, (q, scales))| {
            let acc = (0..lanes)
                .map(|lane| {
                    let mut acc = 0f32;
                    for vec in (lane..vecs).step_by(lanes) {
                        let scale = scales[vec * W8_VEC / W8_GROUP].to_f32();
                        for at in [vec * W8_VEC, vec * W8_VEC + F16_VEC] {
                            let mut dot = 0f32;
                            for e in at..at + F16_VEC {
                                dot = f32::from(q[e]).mul_add(x[e].to_f32(), dot);
                            }
                            acc = scale.mul_add(dot, acc);
                        }
                    }
                    acc
                })
                .collect();
            finish(lane_sum(acc), bias.map(|b| b[row]))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const SEED: u64 = 0x6c6d_3577_3832_0001;
    const ROWS: usize = 5;
    const WIDE: usize = 4096;
    const NARROW: usize = 192;
    const WEIGHT_SPREAD: f32 = 0.05;
    // A uniform group's rounding error is its largest magnitude over 127 * sqrt(12), 0.39% of its RMS.
    const UNIFORM_REL_RMS: f64 = 5e-3;
    // f32 accumulation and the final f16 rounding against an f64 product of the same operands.
    const PRODUCT_TOL: f64 = 2e-3;
    const STEP_SLACK: f32 = 1.0 + 1e-6;

    struct Lcg(u64);

    impl Lcg {
        fn unit(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((self.0 >> 40) as f32 / (1u64 << 23) as f32) - 1.0
        }

        fn halves(&mut self, count: usize, spread: f32) -> Vec<f16> {
            (0..count)
                .map(|_| f16::from_f32(self.unit() * spread))
                .collect()
        }
    }

    fn exact_product(x: &[f16], w: &[f32], k: usize) -> Vec<f64> {
        w.chunks_exact(k)
            .map(|row| {
                row.iter()
                    .zip(x)
                    .map(|(&a, b)| f64::from(a) * b.to_f64())
                    .sum()
            })
            .collect()
    }

    fn assert_close(got: &[f16], want: &[f64], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}");
        for (row, (g, w)) in got.iter().zip(want).enumerate() {
            let err = (g.to_f64() - w).abs();
            assert!(
                err <= PRODUCT_TOL * w.abs().max(1.0),
                "{what} row {row}: {g} against {w}"
            );
        }
    }

    #[test]
    fn lanes_follow_the_single_row_kernel() {
        for (vecs, lanes) in [
            (512, 32),
            (256, 32),
            (384, 32),
            (192, 32),
            (128, 32),
            (96, 32),
            (64, 32),
            (63, 16),
            (32, 16),
            (16, 8),
            (8, 4),
            (4, 2),
            (3, 1),
            (1, 1),
        ] {
            assert_eq!(lanes_for(vecs), lanes, "{vecs} vectors");
        }
    }

    #[test]
    fn the_lane_sum_pairs_lanes_half_the_width_apart() {
        assert_eq!(lane_sum(vec![1e8, 1.0, -1e8, 1.0]), 2.0);
        assert_eq!(lane_sum(vec![1e8, -1e8, 1.0, 1.0]), 0.0);
        assert_eq!(lane_sum(vec![3.5]), 3.5);
    }

    #[test]
    fn the_host_multiply_add_is_fused() {
        let a = 1.0 + 2f32.powi(-12);
        let c = -(1.0 + 2f32.powi(-11));
        assert_eq!(a.mul_add(a, c), 2f32.powi(-24));
        assert_eq!(a * a + c, 0.0);
    }

    #[test]
    fn quantized_values_stay_within_half_a_step() {
        let mut rng = Lcg(SEED);
        let w = rng.halves(ROWS * NARROW, WEIGHT_SPREAD);
        let w8 = quantize(&w, NARROW);
        assert_eq!(w8.q.len(), ROWS * NARROW);
        assert_eq!(w8.scales.len(), ROWS * NARROW / W8_GROUP);
        let back = dequantize(&w8);
        let (mut err2, mut ref2) = (0f64, 0f64);
        for (i, (v, d)) in w.iter().zip(&back).enumerate() {
            let step = w8.scales[i / W8_GROUP].to_f32();
            assert!(step >= W8_MIN_SCALE);
            assert!(w8.q[i] >= -127);
            let err = (v.to_f32() - d).abs();
            assert!(
                err <= 0.5 * step * STEP_SLACK,
                "value {i}: {v} became {d}, step {step}"
            );
            err2 += f64::from(err).powi(2);
            ref2 += v.to_f64().powi(2);
        }
        assert!((err2 / ref2).sqrt() < UNIFORM_REL_RMS);
    }

    #[test]
    fn a_scale_that_rounds_down_keeps_the_largest_value_at_127() {
        let largest = (1u16..0x7c00)
            .map(f16::from_bits)
            .find(|v| {
                let scale = f16::from_f32(v.to_f32() / W8_QMAX).to_f32();
                scale >= W8_MIN_SCALE && scale * W8_QMAX < v.to_f32()
            })
            .expect("some f16 quotient rounds down");
        let mut group = vec![f16::ZERO; W8_GROUP];
        group[3] = largest;
        group[7] = -largest;
        let w8 = quantize(&group, W8_GROUP);
        assert_eq!(w8.q[3], 127);
        assert_eq!(w8.q[7], -127);
        assert!(w8
            .q
            .iter()
            .enumerate()
            .all(|(i, &v)| i == 3 || i == 7 || v == 0));
    }

    #[test]
    fn zero_and_tiny_groups_take_the_floor_scale() {
        let mut w = vec![f16::ZERO; 2 * W8_GROUP];
        let tiny = W8_MIN_SCALE * 3.0;
        w[W8_GROUP + 5] = f16::from_f32(tiny);
        w[W8_GROUP + 9] = f16::from_f32(-W8_MIN_SCALE * 0.4);
        let w8 = quantize(&w, W8_GROUP);
        assert!(w8.scales.iter().all(|s| s.to_f32() == W8_MIN_SCALE));
        assert!(w8.q[..W8_GROUP].iter().all(|&v| v == 0));
        assert_eq!(w8.q[W8_GROUP + 5], 3);
        assert_eq!(w8.q[W8_GROUP + 9], 0);
        let back = dequantize(&w8);
        assert_eq!(back[W8_GROUP + 5], tiny);
        assert!(back[..W8_GROUP].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn the_f16_product_tracks_the_exact_product() {
        let mut rng = Lcg(SEED ^ 1);
        for k in [WIDE, NARROW, 64, 8] {
            let w = rng.halves(ROWS * k, WEIGHT_SPREAD);
            let x = rng.halves(k, 1.0);
            let wide: Vec<f32> = w.iter().map(|v| v.to_f32()).collect();
            let want = exact_product(&x, &wide, k);
            assert_close(&gemv_f16(&x, &w, None), &want, "f16");
        }
    }

    #[test]
    fn the_8_bit_product_tracks_the_product_of_its_dequantized_rows() {
        let mut rng = Lcg(SEED ^ 2);
        for k in [WIDE, NARROW, 64] {
            let w = rng.halves(ROWS * k, WEIGHT_SPREAD);
            let x = rng.halves(k, 1.0);
            let w8 = quantize(&w, k);
            let want = exact_product(&x, &dequantize(&w8), k);
            assert_close(&gemv_w8(&x, &w8, None), &want, "8-bit");
        }
    }

    #[test]
    fn the_8_bit_product_stays_near_the_f16_product() {
        let mut rng = Lcg(SEED ^ 3);
        let w = rng.halves(ROWS * WIDE, WEIGHT_SPREAD);
        let x = rng.halves(WIDE, 1.0);
        let f16_out = gemv_f16(&x, &w, None);
        let w8_out = gemv_w8(&x, &quantize(&w, WIDE), None);
        let norm = f16_out
            .iter()
            .map(|v| v.to_f64().powi(2))
            .sum::<f64>()
            .sqrt();
        let diff = f16_out
            .iter()
            .zip(&w8_out)
            .map(|(a, b)| (a.to_f64() - b.to_f64()).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(diff / norm < 2.0 * UNIFORM_REL_RMS, "{diff} of {norm}");
    }

    #[test]
    fn the_bias_joins_the_sum_before_the_f16_rounding() {
        let small = f16::from_f32(2f32.powi(-6));
        let mut w = vec![f16::ZERO; F16_VEC];
        let mut x = vec![f16::ZERO; F16_VEC];
        (w[0], x[0]) = (f16::ONE, f16::ONE);
        (w[1], x[1]) = (small, small);
        let bias = [f16::from_f32(2f32.powi(-11))];
        assert_eq!(gemv_f16(&x, &w, None), [f16::ONE]);
        assert_eq!(
            gemv_f16(&x, &w, Some(&bias)),
            [f16::from_f32(1.0 + 2f32.powi(-10))]
        );
    }

    #[test]
    fn the_8_bit_bias_and_scale_are_applied_per_row() {
        let k = W8_GROUP;
        let mut w = vec![f16::ZERO; 2 * k];
        w[0] = f16::from_f32(0.5);
        w[k + 1] = f16::from_f32(-0.25);
        let mut x = vec![f16::ZERO; k];
        (x[0], x[1]) = (f16::from_f32(2.0), f16::from_f32(4.0));
        let w8 = quantize(&w, k);
        let bias = [f16::from_f32(0.125), f16::from_f32(-0.5)];
        let out = gemv_w8(&x, &w8, Some(&bias));
        let step0 = w8.scales[0].to_f32();
        let step1 = w8.scales[1].to_f32();
        assert_eq!(out[0], f16::from_f32(step0 * 127.0 * 2.0 + 0.125));
        assert_eq!(out[1], f16::from_f32(step1 * -127.0 * 4.0 - 0.5));
    }
}
