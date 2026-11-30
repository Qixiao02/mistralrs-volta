// Ported from 1Cat-vLLM (https://github.com/1CatAI/1Cat-vLLM) at 3d56d991, Apache License 2.0; modified.
// See THIRD_PARTY_NOTICES.md.
//! 1Cat's SM70 cuBLAS QSA indexer for prompt chunks: per request, its paged block keys gathered once, f16 x f16 -> f32
//! cuBLAS score tiles reduced by a relu head-sum, and the exact lexicographic top-k, all in bounded workspaces; see
//! `src/cuda/v100/qsa_indexer_gemm.cu`.

use std::{
    ffi::c_void,
    ops::Range,
    sync::{Arc, Once},
};

use candle_core::{
    cuda_backend::{
        cudarc::cublas::{result::gemm_ex, sys, CudaBlas},
        WrapErr,
    },
    DType, Result, Tensor,
};

use crate::cuda::qwen4_exp::{dev_ptr, PagedView, Q4Paged, Q4Tokens, QsaShape, TokenLayout};

const HEADS: usize = 4;
const HEAD_DIM: usize = 128;
const F16_BYTES: usize = std::mem::size_of::<half::f16>();
const F32_BYTES: usize = std::mem::size_of::<f32>();
const I32_BYTES: usize = std::mem::size_of::<i32>();
// Block keys are gathered as 16-byte vectors.
const VEC_BYTES: u64 = 16;
// A score tile is whole 256-column epilogue programs.
const TILE_COLUMNS: usize = 256;
const MIB: usize = 1 << 20;
const ALPHA: f32 = 1.0;
const BETA: f32 = 0.0;

/// 1Cat's measured SM70 defaults (`sm70_qsa_tuning.py`) and its logits bound (`_LOGITS_WORKSPACE_BYTES`).
const SM70_QSA_TUNING: QsaTuning = QsaTuning {
    score_tile_bytes: 64 * MIB,
    cublas_min_rows: 512,
    cublas_min_score_elements: 1 << 20,
    logits_workspace_bytes: 128 * MIB,
};

#[repr(C)]
struct VisibleArgs {
    visible: u64,
    layout: Q4Tokens,
    paged: Q4Paged,
    seq: i32,
    row0: i32,
    rows: i32,
    ratio: i32,
}

#[repr(C)]
struct GatherArgs {
    block_keys: u64,
    keys: u64,
    key_valid: u64,
    paged: Q4Paged,
    key_rows: i64,
    seq: i32,
    columns: i32,
    ratio: i32,
}

#[repr(C)]
struct EpilogueArgs {
    scores: u64,
    visible: u64,
    key_valid: u64,
    logits: u64,
    score_stride: i32,
    logits_stride: i32,
    rows: i32,
    width: i32,
    column_start: i32,
}

#[repr(C)]
struct TopkArgs {
    logits: u64,
    lengths: u64,
    selected: u64,
    n_selected: u64,
    rows: i32,
    columns: i32,
    stride: i32,
    topk: i32,
}

mod ffi {
    use super::{EpilogueArgs, GatherArgs, TopkArgs, VisibleArgs};

    extern "C" {
        pub(super) fn mistralrs_v100_qsa_gemm_visible(args: VisibleArgs, stream: i64) -> i32;
        pub(super) fn mistralrs_v100_qsa_gemm_gather(args: GatherArgs, stream: i64) -> i32;
        pub(super) fn mistralrs_v100_qsa_gemm_epilogue(args: EpilogueArgs, stream: i64) -> i32;
        pub(super) fn mistralrs_v100_qsa_gemm_topk(args: TopkArgs, stream: i64) -> i32;
    }
}

/// Where 1Cat's SM70 indexer takes cuBLAS and how it bounds its workspaces.
struct QsaTuning {
    /// Bytes of one f32 score tile `[rows * heads, columns]`.
    score_tile_bytes: usize,
    /// Fewest rows of a request that 1Cat scores with cuBLAS.
    cublas_min_rows: usize,
    /// Fewest `rows * columns` scores of a request that 1Cat scores with cuBLAS.
    cublas_min_score_elements: usize,
    /// Bytes of one row chunk's f32 logits `[rows, columns]`.
    logits_workspace_bytes: usize,
}

impl QsaTuning {
    /// 1Cat's `_use_sm70_qsa_indexer_cublas` row floor and `_qsa_indexer_cublas_work_supported`.
    fn admits(&self, rows: usize, columns: usize) -> bool {
        rows >= self.cublas_min_rows && rows * columns >= self.cublas_min_score_elements
    }

    /// 1Cat's `rows_per_chunk`: rows whose logits fit the workspace, at least one.
    fn chunk_rows(&self, columns: usize) -> usize {
        (self.logits_workspace_bytes / (columns * F32_BYTES).max(1)).max(1)
    }

    /// 1Cat's `_qsa_mqa_cublas` tile width for a chunk of `rows`: whole epilogue programs within the tile bytes.
    fn tile_columns(&self, rows: usize, columns: usize) -> usize {
        let fit = self.score_tile_bytes / (rows * HEADS * F32_BYTES).max(1);
        fit.min(columns).max(TILE_COLUMNS) / TILE_COLUMNS * TILE_COLUMNS
    }
}

struct Selection<'a> {
    q: &'a Tensor,
    block_keys: &'a Tensor,
    layout: &'a TokenLayout,
    paged: &'a PagedView<'a>,
    shape: &'a QsaShape,
    max_blocks: usize,
}

/// A request's rows, from its first token up to the next request's, and its own token count.
struct Request {
    seq: usize,
    tokens: usize,
    rows: Range<usize>,
}

/// A batch 1Cat scores with cuBLAS: its requests, the block columns each covers, and the rows of a logits chunk.
struct Plan {
    requests: Vec<Request>,
    columns: usize,
    chunk_rows: usize,
}

/// [`crate::cuda::qwen4_exp::qsa_select`] the way 1Cat selects prompt chunks on SM70: each token's `topk` best blocks
/// with ties to the lower block, ascending and `-1` padded, plus `n_selected`. `None` unless 1Cat would score every
/// request with cuBLAS (f16, 4 heads of 128, at least 512 rows and 2^20 scores each).
pub(crate) fn qsa_select(
    q: &Tensor,
    block_keys: &Tensor,
    layout: &TokenLayout,
    paged: &PagedView<'_>,
    shape: &QsaShape,
    max_blocks: usize,
) -> Result<Option<(Tensor, Tensor)>> {
    select(
        &Selection {
            q,
            block_keys,
            layout,
            paged,
            shape,
            max_blocks,
        },
        &SM70_QSA_TUNING,
    )
}

fn select(s: &Selection<'_>, tuning: &QsaTuning) -> Result<Option<(Tensor, Tensor)>> {
    let Some(plan) = Plan::new(s, tuning)? else {
        return Ok(None);
    };
    static LOGGED: Once = Once::new();
    LOGGED.call_once(|| {
        tracing::info!(
            "[v100] QSA indexer takes 1Cat's cuBLAS prefill path ({} rows, {} MiB score tiles)",
            s.layout.n_tokens,
            tuning.score_tile_bytes / MIB
        );
    });
    let q = s.q.contiguous()?;
    let device = q.device();
    let cuda = device.as_cuda_device()?;
    let (n_tokens, topk, columns) = (s.layout.n_tokens, s.shape.topk, plan.columns);
    // Safety: each request writes the visible counts, keys, logits and scores it reads, and its top-k writes every
    // output element of its rows; the requests' rows cover every token.
    let (selected, n_selected, visible, keys, key_valid, logits, scores) = unsafe {
        (
            Tensor::empty((n_tokens, topk), DType::I32, device)?,
            Tensor::empty(n_tokens, DType::I32, device)?,
            Tensor::empty(n_tokens, DType::I32, device)?,
            Tensor::empty((columns, HEAD_DIM), DType::F16, device)?,
            Tensor::empty(columns, DType::U8, device)?,
            Tensor::empty((plan.logits_rows(), columns), DType::F32, device)?,
            Tensor::empty(plan.score_elems(tuning), DType::F32, device)?,
        )
    };
    let launch = Launch {
        tuning,
        layout: s.layout.ffi()?,
        paged: s.paged.ffi()?,
        ratio: s.shape.ratio,
        topk,
        columns,
        chunk_rows: plan.chunk_rows,
        key_rows: s.block_keys.dim(0)?,
        stream: cuda.cuda_stream().cu_stream() as i64,
        blas: cuda.cublas_handle(),
        q: dev_ptr(&q)?,
        block_keys: dev_ptr(s.block_keys)?,
        selected: dev_ptr(&selected)?,
        n_selected: dev_ptr(&n_selected)?,
        visible: dev_ptr(&visible)?,
        keys: dev_ptr(&keys)?,
        key_valid: dev_ptr(&key_valid)?,
        logits: dev_ptr(&logits)?,
        scores: dev_ptr(&scores)?,
    };
    for request in &plan.requests {
        launch.request(request)?;
    }
    Ok(Some((selected, n_selected)))
}

impl Plan {
    /// `None` unless 1Cat would score every request of the batch with cuBLAS.
    fn new(s: &Selection<'_>, tuning: &QsaTuning) -> Result<Option<Self>> {
        if !supported(s)? {
            return Ok(None);
        }
        let columns = score_columns(s)?;
        // Every request needs the row floor, so an average below it rules the batch out before spans are read back.
        if !tuning.admits(s.layout.n_tokens / s.layout.n_seqs.max(1), columns) {
            return Ok(None);
        }
        let requests = requests(s.layout)?;
        if requests.is_empty() || !requests.iter().all(|r| tuning.admits(r.tokens, columns)) {
            return Ok(None);
        }
        Ok(Some(Self {
            requests,
            columns,
            chunk_rows: tuning.chunk_rows(columns),
        }))
    }

    fn chunks(&self) -> impl Iterator<Item = Range<usize>> + '_ {
        self.requests
            .iter()
            .flat_map(|r| row_chunks(r.rows.clone(), self.chunk_rows))
    }

    fn logits_rows(&self) -> usize {
        self.chunks().map(|c| c.len()).max().unwrap_or(0)
    }

    fn score_elems(&self, tuning: &QsaTuning) -> usize {
        self.chunks()
            .map(|c| c.len() * HEADS * tuning.tile_columns(c.len(), self.columns).min(self.columns))
            .max()
            .unwrap_or(0)
    }
}

/// 1Cat's `_qsa_indexer_cublas_shape_supported`, plus the contiguous, 16-byte aligned keys the gather reads.
fn supported(s: &Selection<'_>) -> Result<bool> {
    Ok(s.q.dtype() == DType::F16
        && s.block_keys.dtype() == DType::F16
        && s.q.device().is_cuda()
        && s.block_keys.device().is_cuda()
        && s.shape.n_index_heads == HEADS
        && s.q.dims() == [s.layout.n_tokens, HEADS, HEAD_DIM]
        && matches!(s.block_keys.dims(), [_, HEAD_DIM])
        && s.block_keys.is_contiguous()
        && dev_ptr(s.block_keys)?.is_multiple_of(VEC_BYTES))
}

/// 1Cat's `score_columns`: the widest visible prefix, at least the budget, within the page tables' capacity.
fn score_columns(s: &Selection<'_>) -> Result<usize> {
    let capacity = s.paged.block_tables.dim(1)? * s.paged.block_size / s.shape.ratio;
    Ok(s.max_blocks.max(s.shape.topk).min(capacity))
}

/// The batch's requests in token order, each owning the rows up to the next one's first token so padding rows are
/// written too. 1Cat splits by its host `query_start_loc`; the spans of several sequences are read back here.
fn requests(layout: &TokenLayout) -> Result<Vec<Request>> {
    let n_tokens = layout.n_tokens;
    // (first token, tokens, sequence)
    let mut spans: Vec<(usize, usize, usize)> = match (&layout.seq_start, &layout.seq_len) {
        _ if layout.n_seqs == 1 => vec![(0, n_tokens, 0)],
        (Some(start), Some(len)) => start
            .to_vec1::<i32>()?
            .into_iter()
            .zip(len.to_vec1::<i32>()?)
            .enumerate()
            .map(|(seq, (first, tokens))| (first as usize, tokens as usize, seq))
            .collect(),
        _ => (0..layout.n_seqs)
            .map(|seq| (seq * layout.q_len, layout.q_len, seq))
            .collect(),
    };
    spans.retain(|&(_, tokens, _)| tokens > 0);
    spans.sort_unstable();
    let ends = spans
        .iter()
        .skip(1)
        .map(|&(start, ..)| start)
        .chain([n_tokens]);
    Ok(spans
        .iter()
        .zip(ends)
        .enumerate()
        .map(|(i, (&(start, tokens, seq), end))| Request {
            seq,
            tokens,
            // The first request also owns any padding before it.
            rows: if i == 0 { 0..end } else { start..end },
        })
        .collect())
}

/// 1Cat's `range(start, end, rows_per_chunk)` row chunks.
fn row_chunks(rows: Range<usize>, per_chunk: usize) -> impl Iterator<Item = Range<usize>> {
    let end = rows.end;
    rows.step_by(per_chunk)
        .map(move |start| start..(start + per_chunk).min(end))
}

/// What every launch of one selection shares; the device addresses stay valid until it returns.
struct Launch<'a> {
    tuning: &'a QsaTuning,
    layout: Q4Tokens,
    paged: Q4Paged,
    ratio: usize,
    topk: usize,
    columns: usize,
    chunk_rows: usize,
    key_rows: usize,
    stream: i64,
    blas: Arc<CudaBlas>,
    q: u64,
    block_keys: u64,
    selected: u64,
    n_selected: u64,
    visible: u64,
    keys: u64,
    key_valid: u64,
    logits: u64,
    scores: u64,
}

impl Launch<'_> {
    /// 1Cat's `qsa_select_paged_tokens` cuBLAS branch for one request.
    fn request(&self, r: &Request) -> Result<()> {
        let visible = VisibleArgs {
            visible: self.visible,
            layout: self.layout,
            paged: self.paged,
            seq: c_int(r.seq)?,
            row0: c_int(r.rows.start)?,
            rows: c_int(r.rows.len())?,
            ratio: c_int(self.ratio)?,
        };
        check(
            unsafe { ffi::mistralrs_v100_qsa_gemm_visible(visible, self.stream) },
            "visible blocks",
        )?;
        let gather = GatherArgs {
            block_keys: self.block_keys,
            keys: self.keys,
            key_valid: self.key_valid,
            paged: self.paged,
            key_rows: i64::try_from(self.key_rows).map_err(candle_core::Error::wrap)?,
            seq: c_int(r.seq)?,
            columns: c_int(self.columns)?,
            ratio: c_int(self.ratio)?,
        };
        check(
            unsafe { ffi::mistralrs_v100_qsa_gemm_gather(gather, self.stream) },
            "key gather",
        )?;
        for rows in row_chunks(r.rows.clone(), self.chunk_rows) {
            self.score(&rows)?;
            self.topk(&rows)?;
        }
        Ok(())
    }

    /// 1Cat's `_qsa_mqa_cublas` over one row chunk: cuBLAS score tiles, each reduced into the chunk's logits.
    fn score(&self, rows: &Range<usize>) -> Result<()> {
        let tile = self.tuning.tile_columns(rows.len(), self.columns);
        for start in (0..self.columns).step_by(tile) {
            let width = tile.min(self.columns - start);
            self.gemm(rows, start, width)?;
            let epilogue = EpilogueArgs {
                scores: self.scores,
                visible: offset(self.visible, rows.start, I32_BYTES),
                key_valid: self.key_valid,
                logits: self.logits,
                score_stride: c_int(width)?,
                logits_stride: c_int(self.columns)?,
                rows: c_int(rows.len())?,
                width: c_int(width)?,
                column_start: c_int(start)?,
            };
            check(
                unsafe { ffi::mistralrs_v100_qsa_gemm_epilogue(epilogue, self.stream) },
                "relu head-sum",
            )?;
        }
        Ok(())
    }

    /// Row-major f32 `scores [rows * HEADS, width] = q [rows * HEADS, HEAD_DIM] . keys [start.., HEAD_DIM]^T` from f16
    /// on tensor cores, 1Cat's `torch.mm(q2, keys.t(), out_dtype=torch.float32)`; cuBLAS sees the transpose.
    fn gemm(&self, rows: &Range<usize>, start: usize, width: usize) -> Result<()> {
        let (m, n, k) = (c_int(width)?, c_int(rows.len() * HEADS)?, c_int(HEAD_DIM)?);
        unsafe {
            gemm_ex(
                *self.blas.handle(),
                sys::cublasOperation_t::CUBLAS_OP_T,
                sys::cublasOperation_t::CUBLAS_OP_N,
                m,
                n,
                k,
                std::ptr::from_ref(&ALPHA).cast::<c_void>(),
                offset(self.keys, start * HEAD_DIM, F16_BYTES) as *const c_void,
                sys::cudaDataType_t::CUDA_R_16F,
                k,
                offset(self.q, rows.start * HEADS * HEAD_DIM, F16_BYTES) as *const c_void,
                sys::cudaDataType_t::CUDA_R_16F,
                k,
                std::ptr::from_ref(&BETA).cast::<c_void>(),
                self.scores as *mut c_void,
                sys::cudaDataType_t::CUDA_R_32F,
                m,
                sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            )
        }
        .w()
    }

    /// 1Cat's exact lexicographic top-k over one row chunk's logits, into the chunk's output rows.
    fn topk(&self, rows: &Range<usize>) -> Result<()> {
        let topk = TopkArgs {
            logits: self.logits,
            lengths: offset(self.visible, rows.start, I32_BYTES),
            selected: offset(self.selected, rows.start * self.topk, I32_BYTES),
            n_selected: offset(self.n_selected, rows.start, I32_BYTES),
            rows: c_int(rows.len())?,
            columns: c_int(self.columns)?,
            stride: c_int(self.columns)?,
            topk: c_int(self.topk)?,
        };
        check(
            unsafe { ffi::mistralrs_v100_qsa_gemm_topk(topk, self.stream) },
            "top-k",
        )
    }
}

fn offset(ptr: u64, elems: usize, elem_bytes: usize) -> u64 {
    ptr + (elems * elem_bytes) as u64
}

fn c_int(value: usize) -> Result<i32> {
    i32::try_from(value).map_err(candle_core::Error::wrap)
}

fn check(status: i32, what: &str) -> Result<()> {
    if status != 0 {
        candle_core::bail!("v100 QSA cuBLAS indexer {what} failed with CUDA status {status}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use candle_core::{DType, Device, Result, Tensor};

    use super::{
        qsa_select, select, QsaTuning, Selection, HEADS, HEAD_DIM, SM70_QSA_TUNING, TILE_COLUMNS,
    };
    use crate::cuda::qwen4_exp::{self as kernels, PagedView, QsaShape, TokenLayout};
    use crate::v100::qsa_indexer;

    const RATIO: usize = 4;
    const TOPK: usize = 512;
    const BLOCK_SIZE: usize = 32;
    const HALF_ROT: usize = 32;
    // Admits every request; small enough that long rows run several row chunks and column tiles.
    const TEST_TUNING: QsaTuning = QsaTuning {
        score_tile_bytes: 256 << 10,
        cublas_min_rows: 1,
        cublas_min_score_elements: 1,
        logits_workspace_bytes: 1 << 20,
    };
    // Tags are TAG_LO * hi + lo, both parts exact in f16.
    const TAG_LO: usize = 64;
    // Every fifth token's query is zero: all its blocks tie at 0.
    const ZERO_QUERY_EVERY: usize = 5;
    const SMALL_INTS: [f32; 5] = [-2.0, -1.0, 0.0, 1.0, 2.0];
    const SEED: u64 = 0x5851_f42d_4c95_7f2d;

    struct Rng(u64);

    impl Rng {
        fn bits(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: usize) -> usize {
            usize::try_from(self.bits() % n as u64).expect("below a usize")
        }

        // Small integers keep every dot product exact on every kernel.
        fn small_int(&mut self) -> f32 {
            SMALL_INTS[self.below(SMALL_INTS.len())]
        }

        fn permutation(&mut self, n: usize) -> Vec<usize> {
            let mut p = (0..n).collect::<Vec<_>>();
            for i in (1..n).rev() {
                p.swap(i, self.below(i + 1));
            }
            p
        }
    }

    fn exact(x: usize) -> f32 {
        f32::from(u16::try_from(x).expect("test values fit u16"))
    }

    fn index(x: usize) -> i32 {
        i32::try_from(x).expect("test indices fit i32")
    }

    /// One prompt chunk of `(new tokens, kv length)` per sequence, `gap` padding tokens apart, on shuffled pages.
    struct Batch {
        spans: Vec<(usize, usize)>,
        kv_lens: Vec<usize>,
        pages: Vec<Vec<usize>>,
        n_tokens: usize,
        key_rows: usize,
    }

    impl Batch {
        fn new(chunks: &[(usize, usize)], gap: usize, rng: &mut Rng) -> Self {
            let mut spans = Vec::new();
            let mut start = 0;
            for &(len, _) in chunks {
                spans.push((start, len));
                start += len + gap;
            }
            let counts = chunks
                .iter()
                .map(|&(_, kv)| kv.div_ceil(BLOCK_SIZE))
                .collect::<Vec<_>>();
            let total = counts.iter().sum::<usize>();
            let mut order = rng.permutation(total).into_iter();
            Self {
                spans,
                kv_lens: chunks.iter().map(|&(_, kv)| kv).collect(),
                pages: counts
                    .iter()
                    .map(|&n| order.by_ref().take(n).collect())
                    .collect(),
                n_tokens: start - gap,
                key_rows: total * BLOCK_SIZE / RATIO,
            }
        }

        /// `(sequence, complete blocks)` of every token, `None` for padding.
        fn tokens(&self) -> Vec<Option<(usize, usize)>> {
            let mut out = vec![None; self.n_tokens];
            for (seq, (&(start, len), &kv)) in self.spans.iter().zip(&self.kv_lens).enumerate() {
                for (local, token) in out[start..start + len].iter_mut().enumerate() {
                    *token = Some((seq, (kv - len + local + 1) / RATIO));
                }
            }
            out
        }

        fn key_row(&self, seq: usize, block: usize) -> usize {
            let pos = block * RATIO;
            (self.pages[seq][pos / BLOCK_SIZE] * BLOCK_SIZE + pos % BLOCK_SIZE) / RATIO
        }
    }

    /// Under the budget, straddling it (501..=525 blocks), 8192 blocks, and three padded sequences.
    fn batches(rng: &mut Rng) -> Vec<Batch> {
        vec![
            Batch::new(&[(64, 1000)], 0, rng),
            Batch::new(&[(96, 2100)], 0, rng),
            Batch::new(&[(40, 32_768)], 0, rng),
            Batch::new(&[(40, 2100), (70, 16_384), (18, 300)], 5, rng),
        ]
    }

    /// Scores that are distinct exact integers: two permutations tag every key row in dims 0-1 and 2-3, and even
    /// tokens score by the first, odd tokens by the second.
    fn tagged(batch: &Batch, rng: &mut Rng) -> (Vec<f32>, Vec<f32>) {
        let tags = [
            rng.permutation(batch.key_rows),
            rng.permutation(batch.key_rows),
        ];
        let mut keys = vec![0f32; batch.key_rows * HEAD_DIM];
        for (row, key) in keys.chunks_exact_mut(HEAD_DIM).enumerate() {
            for (i, tag) in tags.iter().enumerate() {
                key[2 * i] = exact(tag[row] / TAG_LO);
                key[2 * i + 1] = exact(tag[row] % TAG_LO);
            }
            for v in &mut key[4..] {
                *v = rng.small_int();
            }
        }
        let mut q = vec![0f32; batch.n_tokens * HEADS * HEAD_DIM];
        for (t, token) in q.chunks_exact_mut(HEADS * HEAD_DIM).enumerate() {
            let (on, off) = if t % 2 == 0 { (0, 2) } else { (2, 0) };
            token[on] = exact(TAG_LO);
            token[on + 1] = 1.0;
            // A second head sees the other tag negated, which relu clips to 0.
            token[HEAD_DIM + off] = -exact(TAG_LO);
            token[HEAD_DIM + off + 1] = -1.0;
        }
        (q, keys)
    }

    /// Small integers over every dim and head, so scores are exact and often tie.
    fn small_ints(batch: &Batch, rng: &mut Rng) -> (Vec<f32>, Vec<f32>) {
        let keys = (0..batch.key_rows * HEAD_DIM)
            .map(|_| rng.small_int())
            .collect();
        let mut q = (0..batch.n_tokens * HEADS * HEAD_DIM)
            .map(|_| rng.small_int())
            .collect::<Vec<_>>();
        for token in q
            .chunks_exact_mut(HEADS * HEAD_DIM)
            .skip(ZERO_QUERY_EVERY - 1)
            .step_by(ZERO_QUERY_EVERY)
        {
            token.fill(0.0);
        }
        (q, keys)
    }

    #[derive(Debug, PartialEq)]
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

        fn row(&self, t: usize) -> &[i32] {
            &self.selected[t][..self.n_selected[t] as usize]
        }
    }

    /// A batch on the device: f16 queries and block keys, its page tables and prompt layout.
    struct Inputs {
        q: Tensor,
        keys: Tensor,
        tables: Tensor,
        kv_lens: Tensor,
        layout: TokenLayout,
        shape: QsaShape,
        max_blocks: usize,
    }

    impl Inputs {
        fn new(batch: &Batch, (q, keys): (Vec<f32>, Vec<f32>), device: &Device) -> Result<Self> {
            let width = batch.pages.iter().map(Vec::len).max().unwrap_or(1);
            let mut tables = vec![0u32; batch.pages.len() * width];
            for (row, pages) in tables.chunks_mut(width).zip(&batch.pages) {
                for (slot, &page) in row.iter_mut().zip(pages) {
                    *slot = u32::try_from(page).expect("page ids fit u32");
                }
            }
            let layout =
                TokenLayout::from_host(&batch.spans, &batch.kv_lens, batch.n_tokens, device)?;
            Ok(Self {
                q: Tensor::from_vec(q, (batch.n_tokens, HEADS, HEAD_DIM), device)?
                    .to_dtype(DType::F16)?,
                keys: Tensor::from_vec(keys, (batch.key_rows, HEAD_DIM), device)?
                    .to_dtype(DType::F16)?,
                tables: Tensor::from_vec(tables, (batch.pages.len(), width), device)?,
                kv_lens: layout
                    .kv_lens
                    .clone()
                    .expect("prompt layouts carry kv lengths"),
                layout,
                shape: QsaShape {
                    ratio: RATIO,
                    topk: TOPK,
                    half_rot: HALF_ROT,
                    n_index_heads: HEADS,
                },
                max_blocks: batch.kv_lens.iter().max().copied().unwrap_or(0) / RATIO,
            })
        }

        fn paged(&self) -> PagedView<'_> {
            PagedView {
                block_tables: &self.tables,
                kv_lens: &self.kv_lens,
                block_size: BLOCK_SIZE,
            }
        }

        fn gemm(&self, tuning: &QsaTuning) -> Result<Option<Picks>> {
            let paged = self.paged();
            let selection = Selection {
                q: &self.q,
                block_keys: &self.keys,
                layout: &self.layout,
                paged: &paged,
                shape: &self.shape,
                max_blocks: self.max_blocks,
            };
            select(&selection, tuning)?.map(Picks::new).transpose()
        }

        fn sm70(&self) -> Result<Option<Picks>> {
            qsa_select(
                &self.q,
                &self.keys,
                &self.layout,
                &self.paged(),
                &self.shape,
                self.max_blocks,
            )?
            .map(Picks::new)
            .transpose()
        }

        fn tc(&self) -> Result<Picks> {
            let picks = qsa_indexer::qsa_select(
                &self.q,
                &self.keys,
                &self.layout,
                &self.paged(),
                &self.shape,
                self.max_blocks,
                None,
            )?;
            Picks::new(picks.expect("the tensor-core kernel takes these shapes"))
        }

        fn per_query(&self) -> Result<Picks> {
            Picks::new(kernels::qsa_select(
                &self.q,
                &self.keys,
                &self.layout,
                &self.paged(),
                &self.shape,
                self.max_blocks,
            )?)
        }

        /// The f16-rounded queries and keys the kernels saw.
        fn host(&self) -> Result<(Vec<f32>, Vec<f32>)> {
            Ok((
                self.q.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?,
                self.keys.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?,
            ))
        }
    }

    /// `sum_h relu(q[t, h] . key[j])` in f64 over the token's complete blocks.
    fn host_scores(
        batch: &Batch,
        (q, keys): &(Vec<f32>, Vec<f32>),
        t: usize,
        seq: usize,
        blocks: usize,
    ) -> Vec<f64> {
        let q = &q[t * HEADS * HEAD_DIM..(t + 1) * HEADS * HEAD_DIM];
        (0..blocks)
            .map(|j| {
                let key = &keys[batch.key_row(seq, j) * HEAD_DIM..][..HEAD_DIM];
                q.chunks_exact(HEAD_DIM)
                    .map(|qh| {
                        qh.iter()
                            .zip(key)
                            .map(|(a, b)| f64::from(*a) * f64::from(*b))
                            .sum::<f64>()
                            .max(0.0)
                    })
                    .sum()
            })
            .collect()
    }

    /// The `TOPK` best blocks by (score descending, block ascending), in ascending order.
    fn lexicographic_topk(scores: &[f64]) -> Vec<i32> {
        let mut order = (0..scores.len()).collect::<Vec<_>>();
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
        order.truncate(TOPK);
        order.sort_unstable();
        order.into_iter().map(index).collect()
    }

    /// Every token keeps the host's lexicographic top-k of its complete blocks, ascending and `-1` padded.
    fn check_exact(batch: &Batch, host: &(Vec<f32>, Vec<f32>), picks: &Picks) {
        for (t, token) in batch.tokens().into_iter().enumerate() {
            let want = token.map_or_else(Vec::new, |(seq, blocks)| {
                lexicographic_topk(&host_scores(batch, host, t, seq, blocks))
            });
            assert_eq!(picks.row(t), want.as_slice(), "token {t}");
            assert!(
                picks.selected[t][want.len()..].iter().all(|&b| b == -1),
                "token {t}"
            );
        }
    }

    #[test]
    fn sm70_tuning_follows_1cat_arithmetic() {
        // 64 MiB over 4096 rows of 4 f32 heads is 1024 columns; 96 rows fit 525 columns, cut to whole programs.
        assert_eq!(SM70_QSA_TUNING.tile_columns(4096, 8192), 1024);
        assert_eq!(SM70_QSA_TUNING.tile_columns(96, 525), 512);
        assert_eq!(SM70_QSA_TUNING.tile_columns(96, 200), TILE_COLUMNS);
        assert_eq!(SM70_QSA_TUNING.chunk_rows(8192), 4096);
        assert!(SM70_QSA_TUNING.admits(512, 2048));
        assert!(!SM70_QSA_TUNING.admits(511, 8192));
        assert!(!SM70_QSA_TUNING.admits(512, 2047));
    }

    #[cfg(feature = "v100")]
    #[test]
    fn gemm_select_matches_qsa_select_without_ties() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let mut rng = Rng(SEED);
        for batch in batches(&mut rng) {
            let data = tagged(&batch, &mut rng);
            let inputs = Inputs::new(&batch, data, &device)?;
            let new = inputs
                .gemm(&TEST_TUNING)?
                .expect("the test tuning admits every request");
            let old = inputs.per_query()?;
            for t in 0..batch.n_tokens {
                let mut want = old.row(t).to_vec();
                want.sort_unstable();
                assert_eq!(new.row(t), want.as_slice(), "token {t}");
            }
            check_exact(&batch, &inputs.host()?, &new);
        }
        Ok(())
    }

    #[cfg(feature = "v100")]
    #[test]
    fn gemm_select_matches_tc_bitwise_with_ties() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let mut rng = Rng(SEED.rotate_left(17));
        for batch in batches(&mut rng) {
            let data = small_ints(&batch, &mut rng);
            let inputs = Inputs::new(&batch, data, &device)?;
            let new = inputs
                .gemm(&TEST_TUNING)?
                .expect("the test tuning admits every request");
            assert_eq!(inputs.gemm(&TEST_TUNING)?.as_ref(), Some(&new), "rerun");
            assert_eq!(inputs.tc()?, new);
            check_exact(&batch, &inputs.host()?, &new);
        }
        Ok(())
    }

    #[cfg(feature = "v100")]
    #[test]
    fn sm70_tuning_takes_only_long_requests() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let mut rng = Rng(SEED.rotate_left(34));
        // Under 512 rows, and a 450-row request beside a long one.
        for chunks in [&[(64, 1000)][..], &[(600, 32_768), (450, 2100)]] {
            let batch = Batch::new(chunks, 3, &mut rng);
            let data = small_ints(&batch, &mut rng);
            let inputs = Inputs::new(&batch, data, &device)?;
            assert!(inputs.sm70()?.is_none(), "{chunks:?}");
        }
        let batch = Batch::new(&[(512, 32_768)], 0, &mut rng);
        let data = small_ints(&batch, &mut rng);
        let inputs = Inputs::new(&batch, data, &device)?;
        let picks = inputs
            .sm70()?
            .expect("512 rows over 8192 blocks take cuBLAS");
        assert_eq!(inputs.tc()?, picks);
        Ok(())
    }
}
