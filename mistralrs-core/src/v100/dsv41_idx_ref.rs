//! Pure CPU reference of the DeepSeek-V4.1 compressor, indexer and top-k kernels (`src/cuda/v100/dsv41_idx.cu`): the FP8/FP4 round
//! trips, RoPE tables, RMSNorm, softmax pooling, the fixed-order indexer score and the exact top-k, with the summation orders the
//! kernels use so that results can be compared bit for bit.

use half::f16;

pub const KV_DIM: usize = 512;
pub const ROPE_DIM: usize = 64;
pub const ROPE_PAIRS: usize = ROPE_DIM / 2;
pub const WINDOW: usize = 128;
pub const INDEX_HEADS: usize = 32;
pub const INDEX_DIM: usize = 128;
pub const CAND_BLOCK: usize = 8;
pub const CAND_BLOCKS: usize = 2048;
pub const TOPK: usize = 512;

const FP8_MAX: f32 = 448.0;
const FP4_MAX: f32 = 6.0;
const INV_FP8_MAX: f32 = 1.0 / 448.0;
const INV_FP4_MAX: f32 = 1.0 / 6.0;
const FP8_AMAX_FLOOR: f32 = 1e-4;
// 6 * 2^-126 and 6 * 2^-9.
const FP4_E8M0_AMAX_FLOOR: f32 = 6.0 * f32::MIN_POSITIVE;
const FP4_E4M3_AMAX_FLOOR: f32 = 6.0 / 512.0;
const E4M3_MIN_NORMAL_EXP: i32 = -6;
const E4M3_MANTISSA_BITS: i32 = 3;
const F32_EXP_BIAS: i32 = 127;
const F32_MANTISSA_BITS: u32 = 23;
const F32_MANTISSA_MASK: u32 = 0x7f_ffff;
const FIN_THREADS: usize = 128;
const WARP: usize = 32;
const FP8_GROUP: usize = 32;
const FP4_E8M0_GROUP: usize = 32;
const FP4_E4M3_GROUP: usize = 16;
const SIGN_BIT: u32 = 0x8000_0000;
const DOT_GROUP: usize = 32;
const DOT_GROUPS: usize = INDEX_DIM / DOT_GROUP;
const SPLIT_CHUNK: usize = 8192;
const SPLIT_MAX: usize = 36;
pub const SPLIT_MAX_TOKENS: usize = 64;
const SPLIT_MIN_STRIDE: usize = 16_384;
const SPLIT_MAX_WORK_BLOCKS: usize = 2304;
const SPLIT_MERGE_MAX_ENTRIES: usize = SPLIT_MAX * TOPK;

/// Rotary parameters of a layer: `base`, plus YaRN for the layers that compress.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RopeParams {
    pub base: f64,
    pub yarn: Option<Yarn>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Yarn {
    pub factor: f64,
    pub original_seq_len: usize,
    pub beta_fast: f64,
    pub beta_slow: f64,
}

fn pow2f(e: i32) -> f32 {
    f32::from_bits(((e + F32_EXP_BIAS) as u32) << F32_MANTISSA_BITS)
}

fn ceil_log2_bits(t: f32) -> i32 {
    let bits = t.to_bits();
    ((bits >> F32_MANTISSA_BITS) & 0xff) as i32 - F32_EXP_BIAS
        + i32::from(bits & F32_MANTISSA_MASK != 0)
}

/// Rounds a value in `[0, 448]` to the nearest e4m3 value, ties to the even mantissa.
pub fn e4m3_round_abs(a: f32) -> f32 {
    let e = ((a.to_bits() >> F32_MANTISSA_BITS) as i32 - F32_EXP_BIAS).max(E4M3_MIN_NORMAL_EXP);
    let step_exp = e - E4M3_MANTISSA_BITS;
    (a * pow2f(-step_exp)).round_ties_even() * pow2f(step_exp)
}

/// Rounds a value in `[0, 6]` to the nearest of `{0, .5, 1, 1.5, 2, 3, 4, 6}`, ties to the even code.
pub fn e2m1_round_abs(a: f32) -> f32 {
    let (up, step) = if a < 2.0 {
        (2.0, 0.5)
    } else if a < 4.0 {
        (1.0, 1.0)
    } else {
        (0.5, 2.0)
    };
    (a * up).round_ties_even() * step
}

/// FP8 round trip (power-of-two scale per 32 channels) of `x`, whose length is a multiple of 32.
pub fn fp8_roundtrip(x: &mut [f32]) {
    for group in x.chunks_exact_mut(FP8_GROUP) {
        let amax = group
            .iter()
            .fold(0.0f32, |m, v| m.max(v.abs()))
            .max(FP8_AMAX_FLOOR);
        let e = ceil_log2_bits(amax * INV_FP8_MAX);
        let (s, inv_s) = (pow2f(e), pow2f(-e));
        for v in group.iter_mut() {
            let y = (*v * inv_s).clamp(-FP8_MAX, FP8_MAX);
            *v = (e4m3_round_abs(y.abs()) * s).copysign(y);
        }
    }
}

/// FP4 round trip with a power-of-two scale per 32 channels (the indexer's queries and keys).
pub fn fp4_roundtrip_e8m0(x: &mut [f32]) {
    for group in x.chunks_exact_mut(FP4_E8M0_GROUP) {
        let amax = group
            .iter()
            .fold(0.0f32, |m, v| m.max(v.abs()))
            .max(FP4_E8M0_AMAX_FLOOR);
        let e = ceil_log2_bits(amax * INV_FP4_MAX);
        let (s, inv_s) = (pow2f(e), pow2f(-e));
        for v in group.iter_mut() {
            let y = (*v * inv_s).clamp(-FP4_MAX, FP4_MAX);
            *v = (e2m1_round_abs(y.abs()) * s).copysign(y);
        }
    }
}

/// FP4 round trip with an e4m3 scale per 16 channels (the compressed KV).
pub fn fp4_roundtrip_e4m3(x: &mut [f32]) {
    for group in x.chunks_exact_mut(FP4_E4M3_GROUP) {
        let amax = group
            .iter()
            .fold(0.0f32, |m, v| m.max(v.abs()))
            .max(FP4_E4M3_AMAX_FLOOR);
        let s = e4m3_round_abs((amax / FP4_MAX).min(FP8_MAX));
        for v in group.iter_mut() {
            let y = (*v / s).clamp(-FP4_MAX, FP4_MAX);
            *v = (e2m1_round_abs(y.abs()) * s).copysign(y);
        }
    }
}

/// Sum of squares of a 128- or 512-wide row in the kernels' order: a fused chain per thread, a warp butterfly, then
/// `((w0 + w1) + (w2 + w3))`.
pub fn sumsq(x: &[f32]) -> f32 {
    assert!(x.len() % FIN_THREADS == 0);
    let per = x.len() / FIN_THREADS;
    let mut thread = [0f32; FIN_THREADS];
    for (i, t) in thread.iter_mut().enumerate() {
        let c = &x[i * per..(i + 1) * per];
        *t = c[1..].iter().fold(c[0] * c[0], |acc, &v| v.mul_add(v, acc));
    }
    let mut warps = [0f32; FIN_THREADS / WARP];
    for (w, sum) in warps.iter_mut().enumerate() {
        let mut v = [0f32; WARP];
        v.copy_from_slice(&thread[w * WARP..(w + 1) * WARP]);
        let mut o = WARP / 2;
        while o > 0 {
            let mut next = v;
            for l in 0..WARP {
                next[l] = v[l] + v[l ^ o];
            }
            v = next;
            o >>= 1;
        }
        *sum = v[0];
    }
    (warps[0] + warps[1]) + (warps[2] + warps[3])
}

/// `(x * (1 / sqrt(mean(x^2) + eps))) * w` in place.
pub fn rmsnorm(x: &mut [f32], w: &[f32], eps: f32) {
    let mean = sumsq(x) * (1.0 / x.len() as f32);
    let rstd = (1.0 / f64::from(mean + eps).sqrt()) as f32;
    for (v, w) in x.iter_mut().zip(w) {
        *v = (*v * rstd) * w;
    }
}

/// Rotary inverse frequencies of the layer as the reference's `precompute_freqs_cis` forms them in f32.
pub fn inv_freq(p: &RopeParams) -> [f32; ROPE_PAIRS] {
    let dim = ROPE_DIM as f32;
    let mut freqs = [0f32; ROPE_PAIRS];
    for (i, f) in freqs.iter_mut().enumerate() {
        let exponent = (2 * i) as f32 / dim;
        let power = f64::from(p.base as f32).powf(f64::from(exponent)) as f32;
        *f = 1.0 / power;
    }
    let Some(y) = &p.yarn else {
        return freqs;
    };
    let corrected = |rotations: f64| {
        ROPE_DIM as f64
            * (y.original_seq_len as f64 / (rotations * 2.0 * std::f64::consts::PI)).ln()
            / (2.0 * p.base.ln())
    };
    let low = corrected(y.beta_fast).floor().max(0.0);
    let high = corrected(y.beta_slow).ceil().min((ROPE_DIM - 1) as f64);
    let span = (high - low).max(1e-3) as f32;
    let factor = y.factor as f32;
    for (i, f) in freqs.iter_mut().enumerate() {
        let ramp = ((i as f32 - low as f32) / span).clamp(0.0, 1.0);
        let smooth = 1.0 - ramp;
        *f = *f / factor * (1.0 - smooth) + *f * smooth;
    }
    freqs
}

/// `[max_pos][32][2]` (cos, sin) of the angles `pos * inv_freq`, the angle formed in f32 and its cos/sin rounded from f64.
pub fn rope_table(inv_freq: &[f32; ROPE_PAIRS], max_pos: usize) -> Vec<f32> {
    let mut t = Vec::with_capacity(max_pos * ROPE_PAIRS * 2);
    for pos in 0..max_pos {
        for f in inv_freq {
            let angle = f64::from(pos as f32 * f);
            t.push(angle.cos() as f32);
            t.push(angle.sin() as f32);
        }
    }
    t
}

/// Rotates the 32 adjacent pairs of `x` (64 values) by the table row of `pos`, or back.
pub fn rope_apply(x: &mut [f32], table: &[f32], pos: usize, inverse: bool) {
    for i in 0..ROPE_PAIRS {
        let c = table[(pos * ROPE_PAIRS + i) * 2];
        let s = table[(pos * ROPE_PAIRS + i) * 2 + 1];
        let s = if inverse { -s } else { s };
        let (x0, x1) = (x[2 * i], x[2 * i + 1]);
        x[2 * i] = (x0 * c) - (x1 * s);
        x[2 * i + 1] = (x0 * s) + (x1 * c);
    }
}

/// Per-channel softmax pooling of the two tokens of a group.
pub fn pool2(kv0: &[f32], score0: &[f32], kv1: &[f32], score1: &[f32]) -> Vec<f32> {
    (0..kv0.len())
        .map(|c| {
            let m = score0[c].max(score1[c]);
            let e0 = f64::from(score0[c] - m).exp() as f32;
            let e1 = f64::from(score1[c] - m).exp() as f32;
            let sum = e0 + e1;
            (kv0[c] * (e0 / sum)) + (kv1[c] * (e1 / sum))
        })
        .collect()
}

/// Window KV row: RMSNorm, RoPE on the last 64 channels, FP8 round trip.
pub fn window_row(x: &[f32], norm_w: &[f32], eps: f32, table: &[f32], pos: usize) -> Vec<f32> {
    let mut v = x.to_vec();
    rmsnorm(&mut v, norm_w, eps);
    rope_apply(&mut v[KV_DIM - ROPE_DIM..], table, pos, false);
    fp8_roundtrip(&mut v);
    v
}

/// Compressor output of the group a token completes: `(latent before RoPE, cache row)`. `pooled` is the pooled (ratio 2) or
/// raw (ratio 1) row.
pub fn compress_row(
    pooled: &[f32],
    norm_w: &[f32],
    eps: f32,
    table: &[f32],
    group_pos: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut v = pooled.to_vec();
    rmsnorm(&mut v, norm_w, eps);
    let latent = v.clone();
    rope_apply(&mut v[KV_DIM - ROPE_DIM..], table, group_pos, false);
    fp4_roundtrip_e4m3(&mut v);
    (latent, v)
}

/// Indexer key row from the `wk` output of a completing token.
pub fn index_k_row(
    x: &[f32],
    norm_w: &[f32],
    eps: f32,
    table: &[f32],
    group_pos: usize,
) -> Vec<f32> {
    let mut v = x.to_vec();
    rmsnorm(&mut v, norm_w, eps);
    rope_apply(&mut v[INDEX_DIM - ROPE_DIM..], table, group_pos, false);
    fp4_roundtrip_e8m0(&mut v);
    v
}

/// Indexer query heads `[32][128]`: RoPE and FP4 round trip.
pub fn index_q_rows(x: &[f32], table: &[f32], pos: usize) -> Vec<f32> {
    let mut v = x.to_vec();
    for head in v.chunks_exact_mut(INDEX_DIM) {
        rope_apply(&mut head[INDEX_DIM - ROPE_DIM..], table, pos, false);
        fp4_roundtrip_e8m0(head);
    }
    v
}

/// `sum_h relu(q_h . k) * w_h` with exact 32-channel group sums, combined `(g0 + g1) + (g2 + g3)`, then a fused chain over the
/// heads. `q` is `[32][128]`, `w` the 32 weights times the score scale.
pub fn index_score(q: &[f32], key: &[f32], w: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for h in 0..INDEX_HEADS {
        let mut part = [0f32; DOT_GROUPS];
        for (g, p) in part.iter_mut().enumerate() {
            let sum: f64 = (g * DOT_GROUP..(g + 1) * DOT_GROUP)
                .map(|d| f64::from(q[h * INDEX_DIM + d]) * f64::from(key[d]))
                .sum();
            *p = sum as f32;
        }
        let dot = (part[0] + part[1]) + (part[2] + part[3]);
        acc = dot.max(0.0).mul_add(w[h], acc);
    }
    acc
}

/// The kernels' sort key: ascending order of the key is ascending order of the value, and -0 equals +0.
pub fn order_key(v: f32) -> u32 {
    let bits = if v == 0.0 { 0 } else { v.to_bits() };
    if bits & SIGN_BIT != 0 {
        !bits
    } else {
        bits | SIGN_BIT
    }
}

/// The `k` best entries by (score descending, index ascending), as indices in ascending order, `-1` padded to `k`.
pub fn topk(scores: &[f32], k: usize) -> Vec<i32> {
    let mut order = (0..scores.len()).collect::<Vec<_>>();
    order.sort_by(|&a, &b| {
        order_key(scores[b])
            .cmp(&order_key(scores[a]))
            .then(a.cmp(&b))
    });
    order.truncate(k);
    order.sort_unstable();
    let mut out = order.into_iter().map(|i| i as i32).collect::<Vec<_>>();
    out.resize(k, -1);
    out
}

/// Maximum score of every block of 8 positions of a row of `scores`, the block holding the newest position forced to +inf.
pub fn block_scores(scores: &[f32]) -> Vec<f32> {
    let n_blocks = scores.len().div_ceil(CAND_BLOCK);
    (0..n_blocks)
        .map(|b| {
            if b == (scores.len() - 1) / CAND_BLOCK {
                f32::INFINITY
            } else {
                scores[b * CAND_BLOCK..(b + 1) * CAND_BLOCK]
                    .iter()
                    .fold(f32::NEG_INFINITY, |m, &v| m.max(v))
            }
        })
        .collect()
}

/// Candidate blocks of a source layer's row: the best `CAND_BLOCKS` blocks, ascending, `-1` padded.
pub fn candidate_blocks(scores: &[f32]) -> Vec<i32> {
    if scores.is_empty() {
        return vec![-1; CAND_BLOCKS];
    }
    topk(&block_scores(scores), CAND_BLOCKS)
}

/// How the position top-k of a call runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TopkPlan {
    /// One block per row.
    Single,
    /// Every row cut into `splits` chunks that blocks of their own select from, then merged.
    Split { splits: usize },
}

/// A decode batch has few long rows, so cutting them into chunks puts more blocks to work; many rows fill the GPU alone.
pub fn plan_topk_for_k(tokens: usize, stride: usize, k: usize) -> TopkPlan {
    let splits = stride.div_ceil(SPLIT_CHUNK);
    if tokens > 0
        && tokens <= SPLIT_MAX_TOKENS
        && stride >= SPLIT_MIN_STRIDE
        && k > 0
        && splits > 1
        && splits <= SPLIT_MAX
        && splits.saturating_mul(k) <= SPLIT_MERGE_MAX_ENTRIES
        && tokens.saturating_mul(splits) <= SPLIT_MAX_WORK_BLOCKS
    {
        TopkPlan::Split { splits }
    } else {
        TopkPlan::Single
    }
}

pub fn plan_topk(tokens: usize, stride: usize) -> TopkPlan {
    plan_topk_for_k(tokens, stride, TOPK)
}

pub fn f16_round(x: f32) -> f32 {
    f16::from_f32(x).to_f32()
}

#[cfg(test)]
mod tests {
    use super::*;

    const E4M3_CODES: i32 = 127;
    const E2M1_GRID: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

    fn e4m3_value(code: i32) -> f64 {
        let (e, m) = (code >> 3, code & 7);
        if e == 0 {
            f64::from(m) * 2f64.powi(-9)
        } else {
            (1.0 + f64::from(m) / 8.0) * 2f64.powi(e - 7)
        }
    }

    fn nearest_even(values: &[f64], a: f64) -> f64 {
        let mut best = 0;
        let mut best_d = f64::INFINITY;
        for (i, v) in values.iter().enumerate() {
            let d = (v - a).abs();
            if d < best_d || (d == best_d && i % 2 == 0) {
                best = i;
                best_d = d;
            }
        }
        values[best]
    }

    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 11
        }

        fn unit(&mut self) -> f32 {
            (self.next() & 0xff_ffff) as f32 / 16_777_216.0
        }
    }

    #[test]
    fn e4m3_closed_form_matches_the_grid() {
        let values = (0..E4M3_CODES).map(e4m3_value).collect::<Vec<_>>();
        let mut rng = Lcg(1);
        let mut samples = vec![0.0f32, 448.0, 2f32.powi(-10), 2f32.powi(-9), 1e-4];
        for _ in 0..200_000 {
            samples.push(448.0 * rng.unit().powi(4));
        }
        for pair in values.windows(2) {
            samples.push(((pair[0] + pair[1]) / 2.0) as f32);
        }
        for a in samples {
            assert_eq!(
                f64::from(e4m3_round_abs(a)),
                nearest_even(&values, f64::from(a)),
                "{a}"
            );
        }
    }

    #[test]
    fn e2m1_closed_form_matches_the_grid() {
        let mut rng = Lcg(2);
        let mut samples = vec![0.0f32, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0, 2.0, 4.0];
        for _ in 0..200_000 {
            samples.push(6.0 * rng.unit());
        }
        for a in samples {
            assert_eq!(
                f64::from(e2m1_round_abs(a)),
                nearest_even(&E2M1_GRID, f64::from(a)),
                "{a}"
            );
        }
    }

    #[test]
    fn roundtrips_land_on_their_lattices() {
        let mut rng = Lcg(3);
        let mut x = (0..512)
            .map(|_| (rng.unit() - 0.5) * 40.0)
            .collect::<Vec<_>>();
        let mut y = x.clone();
        fp8_roundtrip(&mut x);
        fp4_roundtrip_e4m3(&mut y);
        for group in x.chunks(32) {
            let amax = group.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            assert!(amax <= 448.0 * 2f32.powi(ceil_log2_bits(amax / 448.0 * 1.001) + 1));
        }
        for v in &y {
            assert!(v.abs() <= 448.0 * 6.0);
        }
        let mut zero = [0.0f32; 32];
        fp8_roundtrip(&mut zero);
        assert!(zero.iter().all(|v| *v == 0.0));
    }

    #[test]
    fn topk_orders_ties_by_index() {
        let scores = [1.0, 3.0, 3.0, -0.0, 0.0, 3.0, 2.0];
        assert_eq!(topk(&scores, 3), vec![1, 2, 5]);
        assert_eq!(topk(&scores, 5), vec![0, 1, 2, 5, 6]);
        assert_eq!(topk(&scores, 6), vec![0, 1, 2, 3, 5, 6]);
        assert_eq!(topk(&scores, 9), vec![0, 1, 2, 3, 4, 5, 6, -1, -1]);
    }

    #[test]
    fn candidate_blocks_force_the_newest_block() {
        let mut scores = vec![0.0f32; 8 * 3000 + 3];
        for (i, s) in scores.iter_mut().enumerate() {
            *s = -(i as f32);
        }
        let blocks = candidate_blocks(&scores);
        assert_eq!(blocks.len(), CAND_BLOCKS);
        assert_eq!(blocks[CAND_BLOCKS - 1], 3000);
        assert_eq!(blocks[0], 0);
    }

    #[test]
    fn long_decode_rows_split_and_the_rest_do_not() {
        assert_eq!(plan_topk(0, 65_536), TopkPlan::Single);
        assert_eq!(plan_topk(1, 16_383), TopkPlan::Single);
        assert_eq!(plan_topk(1, 16_384), TopkPlan::Split { splits: 2 });
        assert_eq!(plan_topk(64, 65_536), TopkPlan::Split { splits: 8 });
        assert_eq!(plan_topk(65, 65_536), TopkPlan::Single);
        assert_eq!(plan_topk(1, 3_000), TopkPlan::Single);
        assert_eq!(plan_topk(1, 262_145), TopkPlan::Split { splits: 33 });
        assert_eq!(plan_topk(64, 262_145), TopkPlan::Split { splits: 33 });
        assert_eq!(plan_topk(64, 294_912), TopkPlan::Split { splits: 36 });
        assert_eq!(plan_topk(2, 294_913), TopkPlan::Single);
    }

    #[test]
    fn plan_topk_for_k_handles_candidate_blocks_and_hierarchical_full() {
        assert_eq!(plan_topk_for_k(1, 8_192, CAND_BLOCKS), TopkPlan::Single);
        assert_eq!(
            plan_topk_for_k(1, 16_384, CAND_BLOCKS),
            TopkPlan::Split { splits: 2 }
        );
        assert_eq!(
            plan_topk_for_k(8, 32_768, CAND_BLOCKS),
            TopkPlan::Split { splits: 4 }
        );
        assert_eq!(
            plan_topk_for_k(1, 32_768, TOPK + 1),
            TopkPlan::Split { splits: 4 }
        );
        assert_eq!(
            plan_topk_for_k(64, 73_728, CAND_BLOCKS),
            TopkPlan::Split { splits: 9 }
        );
        assert_eq!(plan_topk_for_k(64, 73_729, CAND_BLOCKS), TopkPlan::Single);
        assert_eq!(plan_topk_for_k(1, 32_768, 0), TopkPlan::Single);
    }

    #[test]
    fn yarn_frequencies_keep_the_fast_dimensions() {
        let plain = inv_freq(&RopeParams {
            base: 10000.0,
            yarn: None,
        });
        assert_eq!(plain[0], 1.0);
        let yarn = inv_freq(&RopeParams {
            base: 160000.0,
            yarn: Some(Yarn {
                factor: 16.0,
                original_seq_len: 65536,
                beta_fast: 32.0,
                beta_slow: 1.0,
            }),
        });
        assert_eq!(yarn[0], 1.0);
        let base = inv_freq(&RopeParams {
            base: 160000.0,
            yarn: None,
        });
        assert!(yarn[ROPE_PAIRS - 1] < base[ROPE_PAIRS - 1]);
        assert!(yarn.windows(2).all(|w| w[1] < w[0]));
    }
}
