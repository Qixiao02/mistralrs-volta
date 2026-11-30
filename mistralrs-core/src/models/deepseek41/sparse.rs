//! Single-KV-head sparse attention: every query reads its window and its selected compressed
//! entries (keys and values are the same vector), with a per-head sink in the softmax denominator.

use candle_core::{DType, Device, Result, Tensor, D};

use super::state::TopkRows;

const QUERY_TILE: usize = 32;

pub struct SparseInputs<'a> {
    /// `[T, H, D]` f32, rotated.
    pub q: &'a Tensor,
    /// `[Nw, D]` window entries in position order, the first at `window_first`; must cover every position up to
    /// the last query.
    pub window_kv: &'a Tensor,
    pub window_first: usize,
    /// `[Nc, D]` compressed cache.
    pub compressed: Option<&'a Tensor>,
    /// Selected compressed positions of each query row.
    pub topk: Option<&'a TopkRows>,
    /// `[H]` f32.
    pub sinks: &'a Tensor,
    /// Position of query row 0.
    pub start: usize,
    pub window: usize,
    pub scale: f64,
}

fn window_mask(first_row: usize, rows: usize, lo: usize, cols: usize, window: usize) -> Vec<f32> {
    let mut mask = vec![f32::NEG_INFINITY; rows * cols];
    for row in 0..rows {
        let position = first_row + row;
        for col in 0..cols {
            let key = lo + col;
            if key <= position && key + window > position {
                mask[row * cols + col] = 0.0;
            }
        }
    }
    mask
}

pub fn sparse_attention(inputs: &SparseInputs) -> Result<Tensor> {
    let SparseInputs {
        q,
        window_kv,
        window_first,
        compressed,
        topk,
        sinks,
        start,
        window,
        scale,
    } = *inputs;
    let (tokens, heads, dim) = q.dims3()?;
    let device = q.device();
    let sink = sinks.reshape((1, heads, 1))?;
    let window_kv = window_kv.to_dtype(DType::F32)?;
    let mut outputs = Vec::with_capacity(tokens.div_ceil(QUERY_TILE));
    for tile in (0..tokens).step_by(QUERY_TILE) {
        let rows = QUERY_TILE.min(tokens - tile);
        let first = start + tile;
        let q_tile = q.narrow(0, tile, rows)?;
        let lo = window_first.max(first.saturating_sub(window - 1));
        let cols = first + rows - lo;
        let keys = window_kv.narrow(0, lo - window_first, cols)?;
        let mask = Tensor::from_vec(
            window_mask(first, rows, lo, cols, window),
            (rows, 1, cols),
            device,
        )?;
        let mut scores = q_tile
            .reshape((rows * heads, dim))?
            .matmul(&keys.t()?)?
            .reshape((rows, heads, cols))?
            .affine(scale, 0.0)?
            .broadcast_add(&mask)?;
        let mut picked = None;
        if let (Some(cache), Some(topk)) = (compressed, topk) {
            if topk.width > 0 {
                let (gathered, mask) = gather_selected(cache, topk, tile, rows, device)?;
                let selected = q_tile
                    .matmul(&gathered.transpose(1, 2)?)?
                    .affine(scale, 0.0)?
                    .broadcast_add(&mask)?;
                scores = Tensor::cat(&[&scores, &selected], D::Minus1)?;
                picked = Some(gathered);
            }
        }
        let max = scores.max_keepdim(D::Minus1)?.broadcast_maximum(&sink)?;
        let weights = scores.broadcast_sub(&max)?.exp()?;
        let denominator = (weights.sum_keepdim(D::Minus1)? + sink.broadcast_sub(&max)?.exp()?)?;
        let mut out = weights
            .narrow(D::Minus1, 0, cols)?
            .reshape((rows * heads, cols))?
            .matmul(&keys)?
            .reshape((rows, heads, dim))?;
        if let Some(gathered) = picked {
            let selected = weights
                .narrow(D::Minus1, cols, gathered.dim(1)?)?
                .contiguous()?;
            out = (out + selected.matmul(&gathered)?)?;
        }
        outputs.push(out.broadcast_div(&denominator)?);
    }
    Tensor::cat(&outputs, 0)
}

fn gather_selected(
    cache: &Tensor,
    topk: &TopkRows,
    tile: usize,
    rows: usize,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let width = topk.width;
    let mut ids = Vec::with_capacity(rows * width);
    let mut mask = Vec::with_capacity(rows * width);
    for row in 0..rows {
        for &idx in topk.row(tile + row) {
            ids.push(idx.max(0) as u32);
            mask.push(if idx < 0 { f32::NEG_INFINITY } else { 0.0 });
        }
    }
    let ids = Tensor::from_vec(ids, rows * width, device)?;
    let gathered = cache
        .to_dtype(DType::F32)?
        .index_select(&ids, 0)?
        .reshape((rows, width, cache.dim(1)?))?;
    Ok((gathered, Tensor::from_vec(mask, (rows, 1, width), device)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEADS: usize = 3;
    const DIM: usize = 8;
    const WINDOW: usize = 4;

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    }

    fn random(shape: &[usize], seed: &mut u64) -> Tensor {
        let count: usize = shape.iter().product();
        Tensor::from_vec(
            (0..count).map(|_| lcg(seed)).collect::<Vec<_>>(),
            shape.to_vec(),
            &Device::Cpu,
        )
        .unwrap()
    }

    fn flat(t: &Tensor) -> Vec<f32> {
        t.flatten_all().unwrap().to_vec1().unwrap()
    }

    #[allow(clippy::too_many_arguments)]
    fn reference(
        q: &[f32],
        kv: &[f32],
        comp: &[f32],
        topk: &TopkRows,
        sinks: &[f32],
        tokens: usize,
        scale: f64,
    ) -> Vec<f64> {
        let mut out = vec![0f64; tokens * HEADS * DIM];
        for t in 0..tokens {
            for h in 0..HEADS {
                let qv = &q[(t * HEADS + h) * DIM..(t * HEADS + h + 1) * DIM];
                let mut keys: Vec<&[f32]> = vec![];
                for p in (t + 1).saturating_sub(WINDOW)..=t {
                    keys.push(&kv[p * DIM..(p + 1) * DIM]);
                }
                for &idx in topk.row(t) {
                    if idx >= 0 {
                        keys.push(&comp[idx as usize * DIM..(idx as usize + 1) * DIM]);
                    }
                }
                let scores: Vec<f64> = keys
                    .iter()
                    .map(|k| {
                        k.iter()
                            .zip(qv)
                            .map(|(a, b)| *a as f64 * *b as f64)
                            .sum::<f64>()
                            * scale
                    })
                    .collect();
                let max = scores.iter().cloned().fold(sinks[h] as f64, f64::max);
                let denom: f64 = scores.iter().map(|s| (s - max).exp()).sum::<f64>()
                    + (sinks[h] as f64 - max).exp();
                for (k, s) in keys.iter().zip(&scores) {
                    let w = (s - max).exp() / denom;
                    for d in 0..DIM {
                        out[(t * HEADS + h) * DIM + d] += w * k[d] as f64;
                    }
                }
            }
        }
        out
    }

    fn topk_rows(tokens: usize, comp: usize) -> TopkRows {
        let width = 3;
        let mut idx = vec![];
        for t in 0..tokens {
            let visible = t.div_ceil(2).min(comp);
            for slot in 0..width {
                idx.push(if slot < visible {
                    ((slot * 2 + t) % visible) as i32
                } else {
                    -1
                });
            }
        }
        TopkRows { width, idx }
    }

    #[test]
    fn matches_a_scalar_softmax_with_the_sink_in_the_denominator() -> Result<()> {
        let mut seed = 17;
        let tokens = 70;
        let q = random(&[tokens, HEADS, DIM], &mut seed);
        let kv = random(&[tokens, DIM], &mut seed);
        let comp = random(&[35, DIM], &mut seed);
        let sinks = random(&[HEADS], &mut seed);
        let topk = topk_rows(tokens, 35);
        let scale = (DIM as f64).powf(-0.5);
        let out = sparse_attention(&SparseInputs {
            q: &q,
            window_kv: &kv,
            window_first: 0,
            compressed: Some(&comp),
            topk: Some(&topk),
            sinks: &sinks,
            start: 0,
            window: WINDOW,
            scale,
        })?;
        assert_eq!(out.dims(), &[tokens, HEADS, DIM]);
        let expected = reference(
            &flat(&q),
            &flat(&kv),
            &flat(&comp),
            &topk,
            &flat(&sinks),
            tokens,
            scale,
        );
        for (a, e) in flat(&out).iter().zip(&expected) {
            assert!((*a as f64 - e).abs() < 1e-5, "{a} vs {e}");
        }
        Ok(())
    }

    #[test]
    fn window_only_layers_and_chunked_queries_give_the_same_rows() -> Result<()> {
        let mut seed = 29;
        let tokens = 45;
        let q = random(&[tokens, HEADS, DIM], &mut seed);
        let kv = random(&[tokens, DIM], &mut seed);
        let sinks = random(&[HEADS], &mut seed);
        let scale = 0.35;
        let run = |start: usize, len: usize| -> Result<Vec<f32>> {
            let first = start.saturating_sub(WINDOW - 1);
            let out = sparse_attention(&SparseInputs {
                q: &q.narrow(0, start, len)?,
                window_kv: &kv.narrow(0, first, start + len - first)?,
                window_first: first,
                compressed: None,
                topk: None,
                sinks: &sinks,
                start,
                window: WINDOW,
                scale,
            })?;
            Ok(flat(&out))
        };
        let whole = run(0, tokens)?;
        let mut pieces = vec![];
        for (start, len) in [(0, 1), (1, 2), (3, 30), (33, 12)] {
            pieces.extend(run(start, len)?);
        }
        assert_eq!(whole.len(), pieces.len());
        for (a, b) in whole.iter().zip(&pieces) {
            assert!((a - b).abs() < 1e-5);
        }
        Ok(())
    }

    #[test]
    fn a_row_attending_to_nothing_else_returns_its_own_value_scaled_by_the_sink() -> Result<()> {
        let q = Tensor::zeros((1, 1, 2), DType::F32, &Device::Cpu)?;
        let kv = Tensor::from_vec(vec![2.0f32, 4.0], (1, 2), &Device::Cpu)?;
        let sinks = Tensor::zeros(1, DType::F32, &Device::Cpu)?;
        let out = sparse_attention(&SparseInputs {
            q: &q,
            window_kv: &kv,
            window_first: 0,
            compressed: None,
            topk: None,
            sinks: &sinks,
            start: 0,
            window: WINDOW,
            scale: 1.0,
        })?;
        // one key with score 0 and a sink of 0: weight 1/2
        assert_eq!(flat(&out), [1.0, 2.0]);
        Ok(())
    }
}
