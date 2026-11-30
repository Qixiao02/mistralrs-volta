//! The KV compressor and the sparse indexer: what each position contributes to the long-range
//! cache, and which cached entries each query looks at.

use candle_core::{DType, Result, Tensor, D};
use candle_nn::ops::softmax;

use super::{
    ops::{linear_f32, rms_norm},
    quant::index_fp4_roundtrip,
    rope::RopeFrame,
    state::{CandidateMask, SourceState, TopkRows},
};

/// Output of one compression step, before RoPE and quantization.
pub struct Latent {
    /// `[groups, head_dim]` f32, normalized.
    pub values: Tensor,
    /// Index of the first new group in the cache; group `g` stands for position `g * ratio`.
    pub first_group: usize,
}

pub struct Compressor {
    pub wkv: Tensor,
    pub wgate: Option<Tensor>,
    pub norm: Tensor,
    pub ratio: usize,
    pub eps: f64,
}

impl Compressor {
    /// Feeds `x` (`[n, hidden]` f32) of the next `n` positions; returns the groups it completes. A group left
    /// unfinished waits in the state, whatever the chunking.
    pub fn push(&self, x: &Tensor, state: &mut SourceState) -> Result<Option<Latent>> {
        let kv = linear_f32(x, &self.wkv)?;
        let score = self
            .wgate
            .as_ref()
            .map(|wgate| linear_f32(x, wgate))
            .transpose()?;
        self.pool(kv, score, state)
    }

    /// Pools projected `kv` and gate `score` rows (`[n, head_dim]` f32; no score at ratio 1). The open group's rows come
    /// from the carried state and the call's last rows go back to it, the way the compressor kernel keeps them.
    pub fn pool(
        &self,
        kv: Tensor,
        score: Option<Tensor>,
        state: &mut SourceState,
    ) -> Result<Option<Latent>> {
        state.record_verify_raw(&kv, score.as_ref())?;
        let first_position = state.pushed;
        let first_group = first_position / self.ratio;
        let n = kv.dim(0)?;
        if self.ratio == 1 {
            state.pushed += n;
            let values = rms_norm(&kv, &self.norm, self.eps)?;
            return Ok(Some(Latent {
                values,
                first_group,
            }));
        }
        let score = score
            .ok_or_else(|| candle_core::Error::msg("a pooling compressor needs its gate scores"))?;
        // the carried rows are views of the state: join them before the tail overwrites them
        let (all_kv, all_score) = match state.carried()? {
            Some((old_kv, old_score)) => (
                Tensor::cat(&[&old_kv, &kv], 0)?,
                Tensor::cat(&[&old_score, &score], 0)?,
            ),
            None => (kv.clone(), score.clone()),
        };
        state.store_tail(&kv, &score, first_position)?;
        state.pushed += n;
        let groups = all_kv.dim(0)? / self.ratio;
        if groups == 0 {
            return Ok(None);
        }
        let used = groups * self.ratio;
        let dim = all_kv.dim(1)?;
        let kv = all_kv
            .narrow(0, 0, used)?
            .reshape((groups, self.ratio, dim))?;
        let score = all_score
            .narrow(0, 0, used)?
            .reshape((groups, self.ratio, dim))?;
        let pooled = (kv * softmax(&score, 1)?)?.sum(1)?;
        Ok(Some(Latent {
            values: rms_norm(&pooled, &self.norm, self.eps)?,
            first_group,
        }))
    }
}

/// Indexer queries and head weights of one chunk.
pub struct IndexQueries {
    /// `[T, heads, head_dim]` f32 on the e2m1 grid, rotated.
    pub q: Tensor,
    /// `[T, heads]` f32.
    pub weights: Tensor,
}

pub struct Indexer {
    pub wq_b: Tensor,
    pub proj: Tensor,
    pub wk: Option<Tensor>,
    pub k_norm: Option<Tensor>,
    pub heads: usize,
    pub head_dim: usize,
    pub act: DType,
    pub eps: f64,
}

impl Indexer {
    /// Index key of each new group: `k_norm(wk(latent))`, rotated at the group's position, on the e2m1 grid.
    pub fn keys(&self, latent: &Tensor, frame: &RopeFrame) -> Result<Tensor> {
        let (wk, k_norm) = self
            .wk
            .as_ref()
            .zip(self.k_norm.as_ref())
            .ok_or_else(|| candle_core::Error::msg("this layer owns no indexer keys"))?;
        let k = rms_norm(&linear_f32(latent, wk)?, k_norm, self.eps)?;
        Self::quantize(&k, frame)
    }

    /// Rotary at the frame's positions, then the e2m1 grid: the shared tail of index keys and queries.
    pub fn quantize(x: &Tensor, frame: &RopeFrame) -> Result<Tensor> {
        index_fp4_roundtrip(&frame.rotate_tail(x, false)?)
    }

    pub fn queries(&self, qr: &Tensor, x: &Tensor, frame: &RopeFrame) -> Result<IndexQueries> {
        let tokens = qr.dim(0)?;
        let q = qr
            .to_dtype(self.act)?
            .matmul(&self.wq_b.t()?)?
            .to_dtype(DType::F32)?
            .reshape((tokens, self.heads, self.head_dim))?;
        let q = Self::quantize(&q, frame)?;
        let scale = (self.head_dim as f64 * self.heads as f64).powf(-0.5);
        let weights = linear_f32(x, &self.proj)?.affine(scale, 0.0)?;
        Ok(IndexQueries { q, weights })
    }
}

impl IndexQueries {
    /// `sum_h relu(q_h . k_p) * w_h` of queries `rows` against all keys: `[rows, keys]` f32.
    pub fn scores(&self, start: usize, len: usize, keys: &Tensor) -> Result<Tensor> {
        let (heads, dim) = (self.q.dim(1)?, self.q.dim(2)?);
        let q = self.q.narrow(0, start, len)?.reshape((len * heads, dim))?;
        let w = self.weights.narrow(0, start, len)?.unsqueeze(D::Minus1)?;
        q.matmul(&keys.t()?)?
            .relu()?
            .reshape((len, heads, keys.dim(0)?))?
            .broadcast_mul(&w)?
            .sum(1)
    }
}

/// Compressed entries query row `row` may see: a group is visible once its last token has passed.
pub fn visible_groups(position: usize, ratio: usize) -> usize {
    (position + 1) / ratio
}

/// Best `topk` visible (and candidate) positions per row, ascending, `-1` for slots with nothing left.
/// `scores` is `[rows, keys]`; the width is `min(topk, keys)`. Ties go to the lower position.
pub fn select_topk(
    scores: &[f32],
    keys: usize,
    visible: &[usize],
    topk: usize,
    candidates: Option<&CandidateMask>,
) -> TopkRows {
    let width = topk.min(keys);
    let mut idx = vec![-1i32; visible.len() * width];
    let order = |a: &(f32, usize), b: &(f32, usize)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
    for (row, &limit) in visible.iter().enumerate() {
        let row_scores = &scores[row * keys..(row + 1) * keys];
        let mut valid: Vec<(f32, usize)> = (0..limit.min(keys))
            .filter(|&p| candidates.is_none_or(|mask| mask.keep[row * mask.width + p]))
            .map(|p| (row_scores[p], p))
            .collect();
        if valid.len() > width {
            valid.select_nth_unstable_by(width, order);
            valid.truncate(width);
        }
        valid.sort_by_key(|&(_, p)| p);
        for (slot, (_, p)) in valid.into_iter().enumerate() {
            idx[row * width + slot] = p as i32;
        }
    }
    TopkRows { width, idx }
}

/// Level one of the two-level selection: per row the `topk_blocks` best blocks of `block_size` positions,
/// scored by their best position, with the block holding the newest visible position always kept.
pub fn select_candidates(
    scores: &[f32],
    keys: usize,
    visible: &[usize],
    topk_blocks: usize,
    block_size: usize,
) -> CandidateMask {
    let blocks = keys.div_ceil(block_size);
    let mut keep = vec![false; visible.len() * keys];
    for (row, &limit) in visible.iter().enumerate() {
        let row_scores = &scores[row * keys..(row + 1) * keys];
        let mut block_scores = vec![f32::NEG_INFINITY; blocks];
        for p in 0..limit.min(keys) {
            let block = &mut block_scores[p / block_size];
            *block = block.max(row_scores[p]);
        }
        if limit > 0 {
            block_scores[(limit - 1) / block_size] = f32::INFINITY;
        }
        let mut order: Vec<usize> = (0..blocks)
            .filter(|&b| block_scores[b] > f32::NEG_INFINITY)
            .collect();
        order.sort_by(|&a, &b| block_scores[b].total_cmp(&block_scores[a]).then(a.cmp(&b)));
        for &block in order.iter().take(topk_blocks) {
            let start = block * block_size;
            let end = (start + block_size).min(keys);
            keep[row * keys + start..row * keys + end].fill(true);
        }
    }
    CandidateMask { width: keys, keep }
}

#[cfg(test)]
mod tests {
    use candle_core::Device;

    use super::*;
    use crate::models::deepseek41::config::tests::tiny_config;

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    }

    fn random(shape: &[usize], seed: &mut u64) -> Tensor {
        let count: usize = shape.iter().product();
        let values = (0..count).map(|_| lcg(seed)).collect::<Vec<_>>();
        Tensor::from_vec(values, shape.to_vec(), &Device::Cpu).unwrap()
    }

    fn flat(t: &Tensor) -> Vec<f32> {
        t.flatten_all().unwrap().to_vec1().unwrap()
    }

    fn compressor(ratio: usize, hidden: usize, dim: usize, seed: &mut u64) -> Compressor {
        Compressor {
            wkv: random(&[dim, hidden], seed),
            wgate: (ratio > 1).then(|| random(&[dim, hidden], seed)),
            norm: Tensor::from_vec(
                (0..dim).map(|i| 0.5 + i as f32 * 0.1).collect::<Vec<_>>(),
                dim,
                &Device::Cpu,
            )
            .unwrap(),
            ratio,
            eps: 1e-20,
        }
    }

    fn run_chunks(c: &Compressor, x: &Tensor, chunks: &[usize]) -> (Vec<f32>, usize) {
        let config = tiny_config();
        let mut state = SourceState::new(&config, c.ratio, 64, &Device::Cpu).unwrap();
        let mut out = vec![];
        let (mut at, mut next_group) = (0, 0);
        for &len in chunks {
            let chunk = x.narrow(0, at, len).unwrap();
            at += len;
            if let Some(latent) = c.push(&chunk, &mut state).unwrap() {
                assert_eq!(latent.first_group, next_group);
                next_group += latent.values.dim(0).unwrap();
                state.kv.append(&latent.values).unwrap();
                out.extend(flat(&latent.values));
            }
        }
        (out, state.kv.len())
    }

    #[test]
    fn pooled_groups_do_not_depend_on_the_chunking() {
        let mut seed = 3;
        let (hidden, dim) = (12, tiny_config().head_dim);
        let x = random(&[19, hidden], &mut seed);
        for ratio in [2usize, 3, 4] {
            let c = compressor(ratio, hidden, dim, &mut seed);
            let (whole, groups) = run_chunks(&c, &x, &[19]);
            assert_eq!(groups, 19 / ratio);
            for chunks in [vec![1; 19], vec![5, 1, 7, 6], vec![2, 3, 14], vec![18, 1]] {
                let (pieces, count) = run_chunks(&c, &x, &chunks);
                assert_eq!(count, groups, "ratio {ratio} chunks {chunks:?}");
                assert_eq!(pieces.len(), whole.len());
                for (a, b) in pieces.iter().zip(&whole) {
                    assert!(
                        (a - b).abs() < 1e-5,
                        "ratio {ratio} chunks {chunks:?}: {a} vs {b}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_group_is_the_softmax_pooled_pair_followed_by_the_norm() {
        let mut seed = 9;
        let (hidden, dim) = (6, tiny_config().head_dim);
        let c = compressor(2, hidden, dim, &mut seed);
        let x = random(&[2, hidden], &mut seed);
        let (out, groups) = run_chunks(&c, &x, &[2]);
        assert_eq!(groups, 1);
        let kv = flat(&linear_f32(&x, &c.wkv).unwrap());
        let score = flat(&linear_f32(&x, c.wgate.as_ref().unwrap()).unwrap());
        let norm = flat(&c.norm);
        let pooled: Vec<f64> = (0..dim)
            .map(|d| {
                let (s0, s1) = (score[d] as f64, score[dim + d] as f64);
                let (e0, e1) = ((s0 - s0.max(s1)).exp(), (s1 - s0.max(s1)).exp());
                (kv[d] as f64 * e0 + kv[dim + d] as f64 * e1) / (e0 + e1)
            })
            .collect();
        let rms = (pooled.iter().map(|v| v * v).sum::<f64>() / dim as f64 + 1e-20).sqrt();
        for d in 0..dim {
            assert!((out[d] as f64 - pooled[d] / rms * norm[d] as f64).abs() < 1e-5);
        }
    }

    #[test]
    fn ratio_one_is_a_plain_normalized_projection_per_position() {
        let mut seed = 21;
        let c = compressor(1, 6, tiny_config().head_dim, &mut seed);
        let x = random(&[5, 6], &mut seed);
        let (whole, groups) = run_chunks(&c, &x, &[5]);
        assert_eq!(groups, 5);
        let (pieces, _) = run_chunks(&c, &x, &[2, 1, 2]);
        assert_eq!(whole, pieces);
        assert!(c.wgate.is_none());
    }

    #[test]
    fn visibility_counts_groups_whose_last_token_has_passed() {
        assert_eq!(visible_groups(0, 2), 0);
        assert_eq!(visible_groups(1, 2), 1);
        assert_eq!(visible_groups(4, 2), 2);
        assert_eq!(visible_groups(5, 2), 3);
        assert_eq!(visible_groups(7, 1), 8);
    }

    #[test]
    fn topk_takes_visible_best_ascending_and_pads_with_minus_one() {
        let scores = [
            0.1f32, 0.9, 0.5, 0.7, 0.2, // row 0 sees 3
            0.3, 0.3, 0.3, 0.3, 0.3, // row 1 sees 5, all tied
            0.0, 0.0, 0.0, 0.0, 0.0, // row 2 sees none
        ];
        let picked = select_topk(&scores, 5, &[3, 5, 0], 3, None);
        assert_eq!(picked.width, 3);
        assert_eq!(picked.row(0), [0, 1, 2]);
        assert_eq!(picked.row(1), [0, 1, 2]);
        assert_eq!(picked.row(2), [-1, -1, -1]);
        let narrow = select_topk(&scores, 5, &[3, 5, 0], 2, None);
        assert_eq!(narrow.row(0), [1, 2]);
        let wide = select_topk(&scores, 5, &[3], 9, None);
        assert_eq!(wide.width, 5);
        assert_eq!(wide.row(0), [0, 1, 2, -1, -1]);
    }

    #[test]
    fn topk_respects_the_candidate_mask() {
        let scores = [0.1f32, 0.9, 0.5, 0.7, 0.2];
        let mask = CandidateMask {
            width: 5,
            keep: vec![true, false, true, true, false],
        };
        let picked = select_topk(&scores, 5, &[5], 2, Some(&mask));
        assert_eq!(picked.row(0), [2, 3]);
    }

    #[test]
    fn candidate_blocks_keep_the_best_blocks_and_the_newest_one() {
        // 8 positions, blocks of 2: block maxima 0.1, 0.9, 0.2, 0.3; the row sees 7 positions
        let scores = [0.0f32, 0.1, 0.9, 0.5, 0.2, 0.1, 0.3, 0.0];
        let mask = select_candidates(&scores, 8, &[7], 2, 2);
        assert_eq!(
            mask.keep,
            [false, false, true, true, false, false, true, true]
        );
        let all = select_candidates(&scores, 8, &[7], 9, 2);
        assert_eq!(all.keep, [true; 8]);
        let none = select_candidates(&scores, 8, &[0], 2, 2);
        assert!(none.keep.iter().all(|&k| !k));
        let partial = select_candidates(&scores, 8, &[3], 4, 2);
        assert_eq!(
            partial.keep,
            [true, true, true, true, false, false, false, false]
        );
    }

    #[test]
    fn index_scores_match_the_relu_head_sum() -> Result<()> {
        let mut seed = 5;
        let (tokens, heads, dim, keys) = (3, 2, 4, 5);
        let q = random(&[tokens, heads, dim], &mut seed);
        let weights = random(&[tokens, heads], &mut seed);
        let k = random(&[keys, dim], &mut seed);
        let queries = IndexQueries {
            q: q.clone(),
            weights: weights.clone(),
        };
        let out = flat(&queries.scores(1, 2, &k)?);
        let (qv, wv, kv) = (flat(&q), flat(&weights), flat(&k));
        for row in 0..2 {
            let t = row + 1;
            for p in 0..keys {
                let expected: f64 = (0..heads)
                    .map(|h| {
                        let dot: f64 = (0..dim)
                            .map(|d| qv[(t * heads + h) * dim + d] as f64 * kv[p * dim + d] as f64)
                            .sum();
                        dot.max(0.0) * wv[t * heads + h] as f64
                    })
                    .sum();
                assert!((out[row * keys + p] as f64 - expected).abs() < 1e-5);
            }
        }
        Ok(())
    }
}
