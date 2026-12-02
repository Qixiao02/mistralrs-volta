// Ported from 1Cat-vLLM (https://github.com/1CatAI/1Cat-vLLM) at 3d56d991, Apache License 2.0; modified.
// See THIRD_PARTY_NOTICES.md.
//! QSA block top-k for long decode rows after 1Cat's persistent top-k: histogram paths on one CTA per row and a radix
//! select over a group of CTAs past a threshold, emitting `qsa_select`'s output contract in ascending order; see
//! `src/cuda/v100/qsa_topk_long.cu`.

use candle_core::{DType, Result, Tensor};

use crate::cuda::qwen4_exp::{dev_ptr, PagedView, Q4Paged, Q4Tokens, QsaShape, TokenLayout};

// 1Cat's RADIX_THRESHOLD, and the longest row its 2048-bin decode histogram takes (HIST2048_THRESHOLD).
const UPSTREAM_RADIX_ROWS: i32 = 32_768;
const DECODE_HISTOGRAM_ROWS: i32 = 8_192;

/// Rows longer than this many blocks are radix-selected by a group of CTAs; shorter ones stay on one CTA.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RadixRows {
    /// 1Cat's split: past 32768 blocks.
    Upstream,
    /// Every row the 2048-bin decode histogram does not take: past 8192 blocks.
    PastDecodeHistogram,
}

impl RadixRows {
    fn threshold(self) -> i32 {
        match self {
            Self::Upstream => UPSTREAM_RADIX_ROWS,
            Self::PastDecodeHistogram => DECODE_HISTOGRAM_ROWS,
        }
    }
}

#[repr(C)]
struct TopkArgs {
    scores: u64,
    selected: u64,
    n_selected: u64,
    tokens: Q4Tokens,
    paged: Q4Paged,
    states: u64,
    stride: i32,
    topk: i32,
    ratio: i32,
    radix_threshold: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TopkPlan {
    groups: i32,
    ctas_per_group: i32,
    chunk: i32,
    workspace_bytes: i64,
}

mod ffi {
    use super::{TopkArgs, TopkPlan};

    extern "C" {
        pub(super) fn mistralrs_v100_qsa_topk_long_max_topk() -> i32;
        pub(super) fn mistralrs_v100_qsa_topk_long_max_stride() -> i32;
        pub(super) fn mistralrs_v100_qsa_topk_long_plan(
            rows: i32,
            stride: i32,
            topk: i32,
            radix_threshold: i32,
            plan: *mut TopkPlan,
        ) -> i32;
        pub(super) fn mistralrs_v100_qsa_topk_long(
            args: TopkArgs,
            plan: TopkPlan,
            stream: i64,
        ) -> i32;
    }
}

pub(crate) fn max_stride() -> usize {
    unsafe { ffi::mistralrs_v100_qsa_topk_long_max_stride() as usize }
}

/// Each token's `topk` best blocks among the first `(pos + 1) / ratio` f32 `scores [tokens, stride]` columns, as
/// i32 `(selected [tokens, topk], n_selected [tokens])`: ascending, `-1` padded, pivot ties to the lower block. `None`
/// past the kernel's top-k or score stride.
pub(crate) fn select(
    scores: &Tensor,
    layout: &TokenLayout,
    paged: &PagedView<'_>,
    shape: &QsaShape,
    radix_rows: RadixRows,
) -> Result<Option<(Tensor, Tensor)>> {
    let (n_tokens, stride) = scores.dims2()?;
    let max_topk = unsafe { ffi::mistralrs_v100_qsa_topk_long_max_topk() } as usize;
    let max_stride = unsafe { ffi::mistralrs_v100_qsa_topk_long_max_stride() } as usize;
    if scores.dtype() != DType::F32
        || !scores.device().is_cuda()
        || n_tokens != layout.n_tokens
        || shape.topk == 0
        || shape.topk > max_topk
        || shape.ratio == 0
        || stride == 0
        || stride > max_stride
    {
        return Ok(None);
    }
    let scores = scores.contiguous()?;
    let mut plan = TopkPlan::default();
    let status = unsafe {
        ffi::mistralrs_v100_qsa_topk_long_plan(
            n_tokens as i32,
            stride as i32,
            shape.topk as i32,
            radix_rows.threshold(),
            &mut plan,
        )
    };
    if status != 0 {
        candle_core::bail!("v100 QSA long-row top-k plan failed with CUDA status {status}");
    }
    let device = scores.device();
    let workspace = usize::try_from(plan.workspace_bytes).map_err(candle_core::Error::wrap)?;
    // Safety: the kernel writes every element of both outputs, and the launcher zeroes the group workspace.
    let (selected, n_selected, states) = unsafe {
        (
            Tensor::empty((n_tokens, shape.topk), DType::I32, device)?,
            Tensor::empty(n_tokens, DType::I32, device)?,
            (workspace > 0)
                .then(|| Tensor::empty(workspace, DType::U8, device))
                .transpose()?,
        )
    };
    mistralrs_quant::v100_retain_capture_tensors(
        [&scores, &selected, &n_selected]
            .into_iter()
            .chain(states.as_ref()),
    )?;
    let args = TopkArgs {
        scores: dev_ptr(&scores)?,
        selected: dev_ptr(&selected)?,
        n_selected: dev_ptr(&n_selected)?,
        tokens: layout.ffi()?,
        paged: paged.ffi()?,
        states: states.as_ref().map_or(Ok(0), dev_ptr)?,
        stride: stride as i32,
        topk: shape.topk as i32,
        ratio: shape.ratio as i32,
        radix_threshold: radix_rows.threshold(),
    };
    let status = unsafe {
        ffi::mistralrs_v100_qsa_topk_long(
            args,
            plan,
            device.as_cuda_device()?.cuda_stream().cu_stream() as i64,
        )
    };
    if status != 0 {
        candle_core::bail!("v100 QSA long-row top-k failed with CUDA status {status}");
    }
    Ok(Some((selected, n_selected)))
}

#[cfg(test)]
mod tests {
    use candle_core::{DType, Device, Result, Tensor};

    use super::{select, RadixRows};
    use crate::cuda::qwen4_exp::{qsa_select, PagedView, QsaShape, TokenLayout};

    const RATIO: usize = 4;
    const TOPK: usize = 512;
    const BLOCK_SIZE: usize = 32;
    const HALF_ROT: usize = 32;
    const HEADS: usize = 4;
    const HEAD_DIM: usize = 128;
    const SEED: u64 = 0x9e37_79b9_7f4a_7c15;
    // Rows under the budget, on the 2048-bin histogram (up to 8192), on the coarse pass (up to 32768), and past it.
    const DECODE_BLOCKS: [usize; 4] = [300, 2000, 8192, 8193];
    const MEDIUM_BLOCKS: [usize; 2] = [20_000, 32_768];
    const GROUP_BLOCKS: usize = 40_000;
    // A zero query ties every block at 0, more than the threshold-bin buffer holds.
    const TIED_DECODE_BLOCKS: usize = 5000;
    const TIED_MEDIUM_BLOCKS: usize = 20_000;

    struct Rng(u64);

    impl Rng {
        fn bits(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: usize) -> usize {
            (self.bits() % n as u64) as usize
        }

        // Small integers keep every score exact on the device and the host, with plenty of ties.
        fn small_int(&mut self) -> f32 {
            self.below(5) as f32 - 2.0
        }
    }

    /// One decode row per sequence: `blocks` complete blocks plus a partial one, on shuffled pages; `None` adds a
    /// padding row.
    struct Batch {
        rows: Vec<Option<(usize, bool)>>,
        kv_lens: Vec<usize>,
        pages: Vec<Vec<usize>>,
        q: Vec<f32>,
        keys: Vec<f32>,
    }

    impl Batch {
        fn new(rows: &[Option<(usize, bool)>], rng: &mut Rng) -> Self {
            let kv_lens = rows
                .iter()
                .flatten()
                .map(|&(blocks, _)| blocks * RATIO + rng.below(RATIO))
                .collect::<Vec<_>>();
            let counts = kv_lens
                .iter()
                .map(|kv| kv.div_ceil(BLOCK_SIZE).max(1))
                .collect::<Vec<_>>();
            let total = counts.iter().sum::<usize>();
            let mut order = (0..total).collect::<Vec<_>>();
            for i in (1..total).rev() {
                order.swap(i, rng.below(i + 1));
            }
            let mut order = order.into_iter();
            let pages = counts
                .iter()
                .map(|&n| order.by_ref().take(n).collect())
                .collect();
            let q = rows
                .iter()
                .flat_map(|row| {
                    let zero = row.is_none_or(|(_, zero)| zero);
                    (0..HEADS * HEAD_DIM)
                        .map(|_| if zero { 0.0 } else { rng.small_int() })
                        .collect::<Vec<_>>()
                })
                .collect();
            let keys = (0..total * BLOCK_SIZE / RATIO * HEAD_DIM)
                .map(|_| rng.small_int())
                .collect();
            Self {
                rows: rows.to_vec(),
                kv_lens,
                pages,
                q,
                keys,
            }
        }

        /// Exact `sum_h relu(q . key)` of every complete block of each token, `None` for padding.
        fn scores(&self) -> Vec<Option<Vec<f32>>> {
            let mut seq = 0;
            self.rows
                .iter()
                .enumerate()
                .map(|(t, row)| {
                    let &(blocks, _) = row.as_ref()?;
                    let q = &self.q[t * HEADS * HEAD_DIM..(t + 1) * HEADS * HEAD_DIM];
                    let pages = &self.pages[seq];
                    seq += 1;
                    Some(
                        (0..blocks)
                            .map(|j| {
                                let pos = j * RATIO;
                                let row = (pages[pos / BLOCK_SIZE] * BLOCK_SIZE + pos % BLOCK_SIZE)
                                    / RATIO;
                                let key = &self.keys[row * HEAD_DIM..(row + 1) * HEAD_DIM];
                                q.chunks_exact(HEAD_DIM)
                                    .map(|qh| {
                                        qh.iter().zip(key).map(|(a, b)| a * b).sum::<f32>().max(0.0)
                                    })
                                    .sum()
                            })
                            .collect(),
                    )
                })
                .collect()
        }
    }

    /// The TOPK best blocks by (score descending, block ascending), in ascending order.
    fn lexicographic_topk(scores: &[f32]) -> Vec<i32> {
        let mut order = (0..scores.len()).collect::<Vec<_>>();
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
        order.truncate(TOPK);
        order.sort_unstable();
        order.into_iter().map(|j| j as i32).collect()
    }

    struct Picks {
        selected: Vec<Vec<i32>>,
        n_selected: Vec<i32>,
    }

    impl Picks {
        fn new((selected, n_selected): (Tensor, Tensor)) -> Result<Self> {
            Ok(Self {
                selected: selected.to_vec2()?,
                n_selected: n_selected.to_vec1()?,
            })
        }
    }

    fn run(batch: &Batch, radix_rows: RadixRows, device: &Device) -> Result<()> {
        let n_tokens = batch.rows.len();
        let seqs = (0..batch.kv_lens.len()).map(|s| (s, 1)).collect::<Vec<_>>();
        let layout = TokenLayout::from_host(&seqs, &batch.kv_lens, n_tokens, device)?;
        let width = batch.pages.iter().map(Vec::len).max().unwrap_or(1);
        let mut tables = vec![0u32; batch.pages.len() * width];
        for (row, pages) in tables.chunks_mut(width).zip(&batch.pages) {
            for (slot, &page) in row.iter_mut().zip(pages) {
                *slot = page as u32;
            }
        }
        let tables = Tensor::from_vec(tables, (batch.pages.len(), width), device)?;
        let kv_lens = layout
            .kv_lens
            .clone()
            .expect("prompt layouts carry kv lengths");
        let paged = PagedView {
            block_tables: &tables,
            kv_lens: &kv_lens,
            block_size: BLOCK_SIZE,
        };
        let shape = QsaShape {
            ratio: RATIO,
            topk: TOPK,
            half_rot: HALF_ROT,
            n_index_heads: HEADS,
        };
        let host = batch.scores();
        let stride = host
            .iter()
            .flatten()
            .map(Vec::len)
            .max()
            .unwrap_or(1)
            .max(1);
        let mut flat = vec![f32::NAN; n_tokens * stride];
        for (row, scores) in flat.chunks_mut(stride).zip(&host) {
            if let Some(scores) = scores {
                row[..scores.len()].copy_from_slice(scores);
            }
        }
        let scores = Tensor::from_vec(flat, (n_tokens, stride), device)?;
        let long = || -> Result<Picks> {
            Picks::new(
                select(&scores, &layout, &paged, &shape, radix_rows)?
                    .expect("the long-row top-k takes these shapes"),
            )
        };
        let (got, again) = (long()?, long()?);
        assert_eq!(
            got.selected, again.selected,
            "{radix_rows:?}: reruns differ"
        );
        assert_eq!(got.n_selected, again.n_selected);

        let q = Tensor::from_vec(batch.q.clone(), (n_tokens, HEADS, HEAD_DIM), device)?
            .to_dtype(DType::F16)?;
        let key_rows = batch.keys.len() / HEAD_DIM;
        let keys = Tensor::from_vec(batch.keys.clone(), (key_rows, HEAD_DIM), device)?
            .to_dtype(DType::F16)?;
        let old = Picks::new(qsa_select(&q, &keys, &layout, &paged, &shape, stride)?)?;

        for (t, scores) in host.iter().enumerate() {
            let blocks = scores.as_ref().map_or(0, Vec::len);
            let n = blocks.min(TOPK);
            assert_eq!(got.n_selected[t] as usize, n, "token {t}");
            assert_eq!(old.n_selected[t] as usize, n, "token {t}");
            assert!(
                got.selected[t][n..].iter().all(|&b| b == -1),
                "token {t}: padding"
            );
            let Some(scores) = scores else {
                continue;
            };
            let want = lexicographic_topk(scores);
            assert_eq!(
                &got.selected[t][..n],
                want.as_slice(),
                "token {t} ({blocks} blocks)"
            );
            // The per-query kernel admits ties in any order but keeps the same blocks above the TOPK-th score.
            let threshold = want
                .iter()
                .map(|&j| scores[j as usize])
                .fold(f32::INFINITY, f32::min);
            let above = |row: &[i32]| {
                let mut v = row
                    .iter()
                    .copied()
                    .filter(|&j| scores[j as usize] > threshold)
                    .collect::<Vec<_>>();
                v.sort_unstable();
                v
            };
            let old_row = &old.selected[t][..n];
            assert_eq!(above(old_row), above(&want), "token {t}");
            assert!(
                old_row.iter().all(|&j| scores[j as usize] >= threshold),
                "token {t}"
            );
        }
        Ok(())
    }

    #[test]
    fn long_rows_match_qsa_select_on_one_cta() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let mut rng = Rng(SEED);
        let mut rows = DECODE_BLOCKS
            .iter()
            .chain(&MEDIUM_BLOCKS)
            .map(|&blocks| Some((blocks, false)))
            .collect::<Vec<_>>();
        rows.push(Some((TIED_DECODE_BLOCKS, true)));
        rows.push(Some((TIED_MEDIUM_BLOCKS, true)));
        rows.push(None);
        run(&Batch::new(&rows, &mut rng), RadixRows::Upstream, &device)
    }

    #[test]
    fn long_rows_match_qsa_select_on_cta_groups() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let mut rng = Rng(SEED.rotate_left(29));
        let past_decode = [
            Some((DECODE_BLOCKS[3], false)),
            Some((MEDIUM_BLOCKS[0], false)),
            Some((MEDIUM_BLOCKS[1], false)),
            Some((TIED_MEDIUM_BLOCKS, true)),
            Some((DECODE_BLOCKS[1], false)),
        ];
        run(
            &Batch::new(&past_decode, &mut rng),
            RadixRows::PastDecodeHistogram,
            &device,
        )?;
        let upstream = [
            Some((GROUP_BLOCKS, false)),
            Some((DECODE_BLOCKS[0], false)),
            Some((GROUP_BLOCKS - 1, true)),
        ];
        run(
            &Batch::new(&upstream, &mut rng),
            RadixRows::Upstream,
            &device,
        )
    }
}
