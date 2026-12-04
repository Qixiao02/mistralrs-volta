// Portions adapted from 1Cat-vLLM (https://github.com/1CatAI/1Cat-vLLM), Apache License 2.0; modified.
// See THIRD_PARTY_NOTICES.md.
//! Tensor-core QSA indexer for SM70 prompt chunks: WMMA block scores over query sub-blocks with a bounded workspace and
//! a deterministic top-k; see `src/cuda/v100/qsa_indexer.cu`.

use std::ops::Range;
use std::sync::{Arc, OnceLock};

use candle_core::{DType, Result, Tensor, D};

use super::qsa_backend::SplitFloor;
use crate::cuda::qwen4_exp::{dev_ptr, PagedView, Q4Paged, Q4Tokens, QsaShape, TokenLayout};

// Score rows of one query sub-block, the same bound 1Cat puts on its logits.
const WORKSPACE_BYTES: usize = 128 << 20;
const HEADS: usize = 4;
const HEAD_DIM: usize = 128;
// Per-block symmetric INT8 block_keys: 128 signed i8 + 1 f16 scale + 6B pad (8B aligned, 1.88x smaller than f16).
#[allow(dead_code)]
pub(crate) const BLOCK_KEY_I8_ROW_BYTES: usize = 136;
#[allow(dead_code)]
pub(crate) const BLOCK_KEY_I8_SCALE_OFFSET: usize = HEAD_DIM;
#[allow(dead_code)]
pub(crate) const MAX_INDEX_BLOCKS: usize = 1 << 18;
const INDEX_I8_ENV: &str = "MISTRALRS_V100_QSA_INDEX_I8";
// Score rows are padded to 4-column multiples so every row stays 16B float4-aligned even at odd lengths.
const QUERY_TILE: usize = 32;
const KEY_TILE: usize = 64;
const SCORE_COL_ALIGN: usize = 4;
// Queries and f16 keys are read as 16-byte vectors; packed INT8 keys are read as 8-byte uint2 vectors.
const VEC_BYTES: u64 = 16;
const I8_VEC_BYTES: u64 = 8;
// Long decode rows past 128K blocks hand off scoring to qsa_topk_long for multi-CTA radix top-k.
const TOPK_LONG_MIN_BLOCKS: usize = 32_768;
const TOPK_LONG_MAX_DECODE_ROWS: usize = 16;
// TP4 splits down to 320 rows (80 local rows per rank) once enough key blocks are visible.
const SHARE_MIN_ROWS: usize = 320;
const SHARE_MIN_BLOCKS: usize = 16_384;
const SHARE_MIN_BLOCKS_16K: usize = 4096;
const SHARE_MIN_BLOCKS_8K: usize = 2048;
const SHARE_MIN_BLOCKS_2K: usize = 512;
// Keep RowShare strictly within one NVLink2 island (<= 4 GPUs); cross-island TP=8 AllGather moves 96 MiB/chunk.
const SHARE_MAX_ISLAND_WORLD: usize = 4;

#[allow(dead_code)]
pub(crate) fn index_i8_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var(INDEX_I8_ENV).as_deref() == Ok("1"))
}

/// Every rank scores an equal share of a prompt chunk's rows, whole query tiles each, and NCCL gathers the shares: the
/// indexer inputs are replicated, and each row keeps the tile it has unsplit, so the selection is bit-identical.
#[cfg_attr(not(feature = "nccl"), allow(dead_code))]
pub(crate) struct RowShare {
    gather: mistralrs_quant::distributed::AllGather,
    rank: usize,
    world: usize,
    /// Fewest visible blocks of a chunk that splits.
    min_blocks: usize,
}

impl RowShare {
    /// `None` on one GPU, without NCCL, across >4 GPUs (cross-island), or when [`IndexerSplit`] replicates rows.
    pub(crate) fn for_comm(comm: &Arc<mistralrs_quant::Comm>) -> Option<Self> {
        #[cfg(feature = "nccl")]
        {
            use super::qsa_backend::IndexerSplit;
            (comm.world_size() > 1
                && comm.world_size() <= SHARE_MAX_ISLAND_WORLD
                && IndexerSplit::from_env() == IndexerSplit::Rows)
                .then(|| Self {
                    gather: mistralrs_quant::distributed::AllGather::new(comm, 0),
                    rank: comm.rank(),
                    world: comm.world_size(),
                    min_blocks: floor_blocks(SplitFloor::from_env()),
                })
        }
        #[cfg(not(feature = "nccl"))]
        {
            let _ = comm;
            None
        }
    }

    /// This rank's rows of an `n`-row chunk and the share every rank pads to, a whole number of query tiles.
    fn rows(&self, n: usize) -> (Range<usize>, usize) {
        share_rows(n, self.rank, self.world)
    }
}

fn share_rows(n: usize, rank: usize, world: usize) -> (Range<usize>, usize) {
    let per = n.div_ceil(world).next_multiple_of(QUERY_TILE);
    let begin = (rank * per).min(n);
    (begin..(begin + per).min(n), per)
}

#[cfg_attr(not(feature = "nccl"), allow(dead_code))]
fn floor_blocks(floor: SplitFloor) -> usize {
    match floor {
        SplitFloor::Keys64K => SHARE_MIN_BLOCKS,
        SplitFloor::Keys16K => SHARE_MIN_BLOCKS_16K,
        SplitFloor::Keys8K => SHARE_MIN_BLOCKS_8K,
        SplitFloor::Keys2K => SHARE_MIN_BLOCKS_2K,
    }
}

/// Whether a chunk of `n` rows seeing up to `max_blocks` blocks splits; only what every rank shares goes in.
fn splits(n: usize, max_blocks: usize, min_blocks: usize) -> bool {
    n >= SHARE_MIN_ROWS && max_blocks >= min_blocks
}

/// What decides whether the kernel takes a chunk, pointers aside; every field is the same on every rank.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Fit {
    q: DType,
    keys: DType,
    cuda: bool,
    heads: usize,
    q_dim: usize,
    key_dim: usize,
    stride: usize,
}

impl Fit {
    fn of(s: &Selection<'_>) -> Result<Self> {
        Ok(Self {
            q: s.q.dtype(),
            keys: s.block_keys.dtype(),
            cuda: s.q.device().is_cuda(),
            heads: s.shape.n_index_heads,
            q_dim: s.q.dim(D::Minus1)?,
            key_dim: s.block_keys.dim(D::Minus1)?,
            stride: score_stride(s.max_blocks),
        })
    }

    /// f16 queries on CUDA, 4 heads of 128, f16 [N, 128] or INT8 [N, 136] keys, within kernel block limit.
    fn admits(&self, limit: usize) -> bool {
        let keys_ok = (self.keys == DType::F16 && self.key_dim == HEAD_DIM)
            || (self.keys == DType::U8 && self.key_dim == BLOCK_KEY_I8_ROW_BYTES);
        self.q == DType::F16
            && keys_ok
            && self.cuda
            && self.heads == HEADS
            && self.q_dim == HEAD_DIM
            && self.stride <= limit
    }
}

fn score_stride(max_blocks: usize) -> usize {
    max_blocks.max(1).next_multiple_of(SCORE_COL_ALIGN)
}

#[repr(C)]
struct SelectArgs {
    q: u64,
    keys: u64,
    scores: u64,
    selected: u64,
    n_selected: u64,
    layout: Q4Tokens,
    paged: Q4Paged,
    stride: i32,
    chunk_rows: i32,
    ratio: i32,
    topk: i32,
    out_row0: i32,
    keys_i8: i32,
    shared_prefix_blocks: i32,
}

mod ffi {
    use core::ffi::c_void;

    use super::SelectArgs;

    extern "C" {
        pub(super) fn mistralrs_v100_qsa_tc_max_blocks() -> i32;
        pub(super) fn mistralrs_v100_qsa_tc_select(
            args: SelectArgs,
            row_begin: i32,
            row_end: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_qsa_tc_score_only(
            args: SelectArgs,
            row_begin: i32,
            row_end: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_qsa_pack_block_keys_i8(
            src_f16: *const c_void,
            dst_i8: *mut c_void,
            n_blocks: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_qsa_dequant_block_keys_i8(
            src_i8: *const c_void,
            dst_f16: *mut c_void,
            n_blocks: i32,
            stream: i64,
        ) -> i32;
    }
}

/// Longest leading run of complete 4-token blocks backed by identical physical pages across all sequences.
#[allow(dead_code)]
pub(crate) fn detect_shared_prefix_blocks(
    block_tables: &[Vec<u32>],
    kv_lens: &[usize],
    block_size: usize,
    ratio: usize,
) -> usize {
    if block_tables.len() < 2
        || block_tables.len() != kv_lens.len()
        || block_size == 0
        || ratio == 0
        || !block_size.is_multiple_of(ratio)
    {
        return 0;
    }
    let min_complete_blocks = kv_lens.iter().map(|&len| len / ratio).min().unwrap_or(0);
    let blocks_per_page = block_size / ratio;
    let max_full_pages = min_complete_blocks / blocks_per_page;
    let first = &block_tables[0];
    let mut shared_pages = 0usize;
    while shared_pages < max_full_pages && shared_pages < first.len() {
        let page = first[shared_pages];
        if block_tables[1..]
            .iter()
            .all(|tbl| tbl.get(shared_pages).copied() == Some(page))
        {
            shared_pages += 1;
        } else {
            break;
        }
    }
    shared_pages * blocks_per_page
}

#[allow(dead_code)]
pub(crate) fn pack_block_keys_i8_into(src_f16: &Tensor, dst_i8: &Tensor) -> Result<()> {
    let (n_blocks, dim) = src_f16.dims2()?;
    let (dst_blocks, dst_bytes) = dst_i8.dims2()?;
    if src_f16.dtype() != DType::F16
        || dim != HEAD_DIM
        || dst_i8.dtype() != DType::U8
        || dst_blocks != n_blocks
        || dst_bytes != BLOCK_KEY_I8_ROW_BYTES
        || !src_f16.device().is_cuda()
        || !src_f16.device().same_device(dst_i8.device())
        || !dst_i8.is_contiguous()
    {
        candle_core::bail!(
            "v100 QSA pack_block_keys_i8_into shape/dtype mismatch: src {:?} {:?}, dst {:?} {:?}",
            src_f16.dims(),
            src_f16.dtype(),
            dst_i8.dims(),
            dst_i8.dtype()
        );
    }
    let src = src_f16.contiguous()?;
    let src = if dev_ptr(&src)?.is_multiple_of(I8_VEC_BYTES) {
        src
    } else {
        src.force_contiguous()?
    };
    let dst_ptr = dev_ptr(dst_i8)?;
    if !dst_ptr.is_multiple_of(I8_VEC_BYTES) {
        candle_core::bail!("v100 QSA pack_block_keys_i8_into destination must be 8-byte aligned");
    }
    mistralrs_quant::v100_retain_capture_tensors([&src, dst_i8])?;
    let n_i32 = i32::try_from(n_blocks).map_err(candle_core::Error::wrap)?;
    let stream = src.device().as_cuda_device()?.cuda_stream().cu_stream() as i64;
    let status = unsafe {
        ffi::mistralrs_v100_qsa_pack_block_keys_i8(
            dev_ptr(&src)? as *const _,
            dst_ptr as *mut _,
            n_i32,
            stream,
        )
    };
    if status != 0 {
        candle_core::bail!("v100 QSA pack_block_keys_i8 failed with CUDA status {status}");
    }
    Ok(())
}

#[allow(dead_code)]
pub(crate) fn pack_block_keys_i8(src_f16: &Tensor) -> Result<Tensor> {
    let (n_blocks, _) = src_f16.dims2()?;
    let dst = unsafe {
        Tensor::empty(
            (n_blocks, BLOCK_KEY_I8_ROW_BYTES),
            DType::U8,
            src_f16.device(),
        )?
    };
    pack_block_keys_i8_into(src_f16, &dst)?;
    Ok(dst)
}

#[allow(dead_code)]
pub(crate) fn dequant_block_keys_i8(src_i8: &Tensor) -> Result<Tensor> {
    let (n_blocks, row_bytes) = src_i8.dims2()?;
    if src_i8.dtype() != DType::U8
        || row_bytes != BLOCK_KEY_I8_ROW_BYTES
        || !src_i8.device().is_cuda()
    {
        candle_core::bail!(
            "v100 QSA dequant_block_keys_i8 expects CUDA u8 [N, {BLOCK_KEY_I8_ROW_BYTES}], got {:?} {:?}",
            src_i8.dims(),
            src_i8.dtype()
        );
    }
    let src = src_i8.contiguous()?;
    let src = if dev_ptr(&src)?.is_multiple_of(I8_VEC_BYTES) {
        src
    } else {
        src.force_contiguous()?
    };
    let dst = unsafe { Tensor::empty((n_blocks, HEAD_DIM), DType::F16, src.device())? };
    mistralrs_quant::v100_retain_capture_tensors([&src, &dst])?;
    let n_i32 = i32::try_from(n_blocks).map_err(candle_core::Error::wrap)?;
    let stream = src.device().as_cuda_device()?.cuda_stream().cu_stream() as i64;
    let status = unsafe {
        ffi::mistralrs_v100_qsa_dequant_block_keys_i8(
            dev_ptr(&src)? as *const _,
            dev_ptr(&dst)? as *mut _,
            n_i32,
            stream,
        )
    };
    if status != 0 {
        candle_core::bail!("v100 QSA dequant_block_keys_i8 failed with CUDA status {status}");
    }
    Ok(dst)
}

/// [`crate::cuda::qwen4_exp::qsa_select`] on tensor cores: each token's `topk` best blocks with ties to the lower
/// block, in ascending order and `-1` padded, plus `n_selected`. Accepts f16 `[N, 128]` or INT8 `[N, 136]` block keys
/// up to 1M (`262_144` blocks). With a `share`, a chunk large enough to pay for it is split over the ranks.
pub(crate) fn qsa_select(
    q: &Tensor,
    block_keys: &Tensor,
    layout: &TokenLayout,
    paged: &PagedView<'_>,
    shape: &QsaShape,
    max_blocks: usize,
    share: Option<&RowShare>,
) -> Result<Option<(Tensor, Tensor)>> {
    qsa_select_with_prefix(q, block_keys, layout, paged, shape, max_blocks, 0, share)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn qsa_select_with_prefix(
    q: &Tensor,
    block_keys: &Tensor,
    layout: &TokenLayout,
    paged: &PagedView<'_>,
    shape: &QsaShape,
    max_blocks: usize,
    shared_prefix_blocks: usize,
    share: Option<&RowShare>,
) -> Result<Option<(Tensor, Tensor)>> {
    let s = Selection {
        q,
        block_keys,
        layout,
        paged,
        shape,
        max_blocks,
        shared_prefix_blocks: shared_prefix_blocks.min(max_blocks),
    };
    let limit = unsafe { ffi::mistralrs_v100_qsa_tc_max_blocks() } as usize;
    if !Fit::of(&s)?.admits(limit) {
        fallback_once(&s);
        return Ok(None);
    }
    match share.filter(|share| splits(layout.n_tokens, max_blocks, share.min_blocks)) {
        Some(share) => select_shared(&s, WORKSPACE_BYTES, share).map(Some),
        None => select(&s, WORKSPACE_BYTES),
    }
}

/// This rank's rows of the chunk, then every rank's rows by all-gather, trimmed back to the chunk.
fn select_shared(
    s: &Selection<'_>,
    workspace_bytes: usize,
    share: &RowShare,
) -> Result<(Tensor, Tensor)> {
    let n = s.layout.n_tokens;
    let (rows, per) = share.rows(n);
    let (selected, n_selected) = select_share(s, workspace_bytes, rows, per)?;
    let gather = |t: &Tensor| share.gather.all_gather(t)?.narrow(0, 0, n);
    Ok((gather(&selected)?, gather(&n_selected)?))
}

/// One rank's rows as its own `per`-row buffers (NCCL moves whole buffers, and a narrowed view is not one). It never
/// declines: the other ranks are already on their way into the all-gather.
fn select_share(
    s: &Selection<'_>,
    workspace_bytes: usize,
    rows: Range<usize>,
    per: usize,
) -> Result<(Tensor, Tensor)> {
    let q = s.q.contiguous()?;
    // A misaligned view gets a fresh buffer, which the allocator aligns, so only the keys could still decline.
    let q = if dev_ptr(&q)?.is_multiple_of(VEC_BYTES) {
        q
    } else {
        q.force_contiguous()?
    };
    match select_rows(&Selection { q: &q, ..*s }, workspace_bytes, rows, per)? {
        Some(share) => Ok(share),
        // Naming NCCL makes the engine stop the whole TP group (DEVICE_FAILURE_MARKERS) instead of one request.
        None => candle_core::bail!(
            "v100 QSA indexer: block keys misaligned on this rank while the others wait in the NCCL all-gather"
        ),
    }
}

struct Selection<'a> {
    q: &'a Tensor,
    block_keys: &'a Tensor,
    layout: &'a TokenLayout,
    paged: &'a PagedView<'a>,
    shape: &'a QsaShape,
    max_blocks: usize,
    shared_prefix_blocks: usize,
}

fn select(s: &Selection<'_>, workspace_bytes: usize) -> Result<Option<(Tensor, Tensor)>> {
    let n = s.layout.n_tokens;
    select_rows(s, workspace_bytes, 0..n, n)
}

/// Selections of rows `rows` (starting on a query tile), token `t` at row `t - rows.start` of fresh `[out_rows, topk]` /
/// `[out_rows]` buffers; rows past `rows.len()` are left unwritten. The shapes are [`Fit::admits`]'s; `None` only for
/// misaligned q or keys.
fn select_rows(
    s: &Selection<'_>,
    workspace_bytes: usize,
    rows: Range<usize>,
    out_rows: usize,
) -> Result<Option<(Tensor, Tensor)>> {
    let stride = score_stride(s.max_blocks);
    let q = s.q.contiguous()?;
    let keys_i8 = s.block_keys.dtype() == DType::U8;
    let key_align = if keys_i8 { I8_VEC_BYTES } else { VEC_BYTES };
    let (q_ptr, keys_ptr) = (dev_ptr(&q)?, dev_ptr(s.block_keys)?);
    if !q_ptr.is_multiple_of(VEC_BYTES) || !keys_ptr.is_multiple_of(key_align) {
        fallback_once(s);
        return Ok(None);
    }
    let row_bytes = s.max_blocks.max(1).next_multiple_of(KEY_TILE) * std::mem::size_of::<f32>();
    let chunk_rows =
        ((workspace_bytes / row_bytes / QUERY_TILE).max(1) * QUERY_TILE).min(rows.len().max(1));
    let device = q.device();
    let stream = device.as_cuda_device()?.cuda_stream().cu_stream() as i64;
    let use_topk_long = rows.start == 0
        && out_rows == rows.len()
        && !rows.is_empty()
        && rows.len() <= TOPK_LONG_MAX_DECODE_ROWS
        && chunk_rows >= rows.len()
        && s.max_blocks > TOPK_LONG_MIN_BLOCKS
        && stride <= super::qsa_topk_long::max_stride();
    if use_topk_long {
        // Safety: score_only writes every active block score in `[0..rows.len(), ..nb]`.
        let scores = unsafe { Tensor::empty((rows.len(), stride), DType::F32, device)? };
        mistralrs_quant::v100_retain_capture_tensors([&q, s.block_keys, &scores])?;
        let args = SelectArgs {
            q: q_ptr,
            keys: keys_ptr,
            scores: dev_ptr(&scores)?,
            selected: 0,
            n_selected: 0,
            layout: tokens_ffi(s.layout)?,
            paged: paged_ffi(s.paged)?,
            stride: stride as i32,
            chunk_rows: rows.len() as i32,
            ratio: s.shape.ratio as i32,
            topk: s.shape.topk as i32,
            out_row0: 0,
            keys_i8: i32::from(keys_i8),
            shared_prefix_blocks: s.shared_prefix_blocks as i32,
        };
        let status = unsafe {
            ffi::mistralrs_v100_qsa_tc_score_only(args, rows.start as i32, rows.end as i32, stream)
        };
        if status != 0 {
            candle_core::bail!(
                "v100 QSA tensor-core indexer score_only failed with CUDA status {status}"
            );
        }
        if let Some(picks) = super::qsa_topk_long::select(
            &scores,
            s.layout,
            s.paged,
            s.shape,
            super::qsa_topk_long::RadixRows::Upstream,
        )? {
            return Ok(Some(picks));
        }
    }
    // Safety: the top-k reads only the scores the score kernel wrote and writes every element of `rows`; callers
    // read nothing else.
    let (scores, selected, n_selected) = unsafe {
        (
            Tensor::empty((chunk_rows, stride), DType::F32, device)?,
            Tensor::empty((out_rows, s.shape.topk), DType::I32, device)?,
            Tensor::empty(out_rows, DType::I32, device)?,
        )
    };
    mistralrs_quant::v100_retain_capture_tensors([
        &q,
        s.block_keys,
        &scores,
        &selected,
        &n_selected,
    ])?;
    let args = SelectArgs {
        q: q_ptr,
        keys: keys_ptr,
        scores: dev_ptr(&scores)?,
        selected: dev_ptr(&selected)?,
        n_selected: dev_ptr(&n_selected)?,
        layout: tokens_ffi(s.layout)?,
        paged: paged_ffi(s.paged)?,
        stride: stride as i32,
        chunk_rows: chunk_rows as i32,
        ratio: s.shape.ratio as i32,
        topk: s.shape.topk as i32,
        out_row0: rows.start as i32,
        keys_i8: i32::from(keys_i8),
        shared_prefix_blocks: s.shared_prefix_blocks as i32,
    };
    let status = unsafe {
        ffi::mistralrs_v100_qsa_tc_select(args, rows.start as i32, rows.end as i32, stream)
    };
    if status != 0 {
        candle_core::bail!("v100 QSA tensor-core indexer failed with CUDA status {status}");
    }
    Ok(Some((selected, n_selected)))
}

fn tokens_ffi(layout: &TokenLayout) -> Result<Q4Tokens> {
    let ptr = |t: &Option<Tensor>| t.as_ref().map_or(Ok(0), dev_ptr);
    Ok(Q4Tokens {
        tok_seq: ptr(&layout.tok_seq)?,
        tok_local: ptr(&layout.tok_local)?,
        seq_start: ptr(&layout.seq_start)?,
        seq_len: ptr(&layout.seq_len)?,
        n_tokens: layout.n_tokens as i32,
        n_seqs: layout.n_seqs as i32,
        q_len: layout.q_len as i32,
    })
}

fn paged_ffi(paged: &PagedView<'_>) -> Result<Q4Paged> {
    Ok(Q4Paged {
        block_tables: dev_ptr(paged.block_tables)?,
        kv_lens: dev_ptr(paged.kv_lens)?,
        max_blocks_per_seq: paged.block_tables.dim(1)? as i32,
        block_size: paged.block_size as i32,
    })
}

fn fallback_once(s: &Selection<'_>) {
    mistralrs_quant::v100_warn_fallback_once("QSA tensor-core indexer", s.layout.n_tokens, || {
        format!(
            "per-query kernel instead (q {:?}, keys {:?}, heads {}, max_blocks {})",
            s.q.dtype(),
            s.block_keys.dtype(),
            s.shape.n_index_heads,
            s.max_blocks
        )
    });
}

#[cfg(test)]
mod tests {
    use candle_core::{DType, Device, Result, Tensor};

    use super::{
        detect_shared_prefix_blocks, floor_blocks, score_stride, select, select_share, share_rows,
        splits, Fit, Selection, SplitFloor, BLOCK_KEY_I8_ROW_BYTES, BLOCK_KEY_I8_SCALE_OFFSET,
        HEADS, HEAD_DIM, MAX_INDEX_BLOCKS, QUERY_TILE, SCORE_COL_ALIGN, VEC_BYTES,
    };
    use crate::cuda::qwen4_exp::{self as kernels, dev_ptr, PagedView, QsaShape, TokenLayout};

    const RATIO: usize = 4;
    // Rows of a long prompt's chunks.
    const PROMPT_CHUNK: usize = 8192;
    const TOPK: usize = 512;
    const BLOCK_SIZE: usize = 32;
    const HALF_ROT: usize = 32;
    // Small enough that the larger batches run several query sub-blocks.
    const TEST_WORKSPACE_BYTES: usize = 1 << 20;
    // Tags are TAG_LO * hi + lo, both parts exact in f16.
    const TAG_LO: usize = 64;
    // Every fifth token's query is zero: all its blocks tie at 0.
    const ZERO_QUERY_EVERY: usize = 5;
    const SEED: u64 = 0x9e37_79b9_7f4a_7c15;
    const FLOAT_TOLERANCE: f64 = 1e-3;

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

        // Small integers keep every dot product exact on both kernels.
        fn small_int(&mut self) -> f32 {
            self.below(5) as f32 - 2.0
        }

        fn unit(&mut self) -> f32 {
            (self.bits() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
        }

        fn permutation(&mut self, n: usize) -> Vec<usize> {
            let mut p = (0..n).collect::<Vec<_>>();
            for i in (1..n).rev() {
                p.swap(i, self.below(i + 1));
            }
            p
        }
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

    /// Under the budget, straddling it (501..=525 blocks), 8192 blocks, and three padded sequences sharing tiles.
    fn batches(rng: &mut Rng) -> Vec<Batch> {
        vec![
            Batch::new(&[(64, 1000)], 0, rng),
            Batch::new(&[(96, 2100)], 0, rng),
            Batch::new(&[(40, 32_768)], 0, rng),
            Batch::new(&[(40, 2100), (70, 16_384), (18, 300)], 5, rng),
        ]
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

        fn row(&self, t: usize) -> &[i32] {
            &self.selected[t][..self.n_selected[t] as usize]
        }
    }

    /// The f16-rounded inputs as the kernels saw them, the new selection twice, and the per-query kernel's.
    struct Run {
        q: Vec<f32>,
        keys: Vec<f32>,
        new: Picks,
        again: Picks,
        old: Picks,
    }

    /// A batch's f16 queries and keys on the device, with its page tables and token layout.
    struct Inputs {
        q: Tensor,
        keys: Tensor,
        tables: Tensor,
        layout: TokenLayout,
        kv_lens: Tensor,
        shape: QsaShape,
        max_blocks: usize,
    }

    impl Inputs {
        fn new(batch: &Batch, q: Vec<f32>, keys: Vec<f32>, device: &Device) -> Result<Self> {
            let q = Tensor::from_vec(q, (batch.n_tokens, HEADS, HEAD_DIM), device)?
                .to_dtype(DType::F16)?;
            let keys =
                Tensor::from_vec(keys, (batch.key_rows, HEAD_DIM), device)?.to_dtype(DType::F16)?;
            let width = batch.pages.iter().map(Vec::len).max().unwrap_or(1);
            let mut tables = vec![0u32; batch.pages.len() * width];
            for (row, pages) in tables.chunks_mut(width).zip(&batch.pages) {
                for (slot, &page) in row.iter_mut().zip(pages) {
                    *slot = page as u32;
                }
            }
            let tables = Tensor::from_vec(tables, (batch.pages.len(), width), device)?;
            let layout =
                TokenLayout::from_host(&batch.spans, &batch.kv_lens, batch.n_tokens, device)?;
            let kv_lens = layout
                .kv_lens
                .clone()
                .expect("prompt layouts carry kv lengths");
            Ok(Self {
                q,
                keys,
                tables,
                layout,
                kv_lens,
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

        fn selection<'a>(&'a self, paged: &'a PagedView<'a>) -> Selection<'a> {
            Selection {
                q: &self.q,
                block_keys: &self.keys,
                layout: &self.layout,
                paged,
                shape: &self.shape,
                max_blocks: self.max_blocks,
                shared_prefix_blocks: 0,
            }
        }
    }

    fn run(batch: &Batch, q: Vec<f32>, keys: Vec<f32>, device: &Device) -> Result<Run> {
        let inputs = Inputs::new(batch, q, keys, device)?;
        let paged = inputs.paged();
        let selection = inputs.selection(&paged);
        let tc = || Picks::new(select(&selection, TEST_WORKSPACE_BYTES)?.expect("supported shape"));
        Ok(Run {
            new: tc()?,
            again: tc()?,
            old: Picks::new(kernels::qsa_select(
                &inputs.q,
                &inputs.keys,
                &inputs.layout,
                &paged,
                &inputs.shape,
                inputs.max_blocks,
            )?)?,
            q: inputs.q.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?,
            keys: inputs.keys.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?,
        })
    }

    /// Both kernels keep `min(blocks, topk)` blocks per token; the new one is reproducible, ascending, `-1` padded.
    fn check_common(batch: &Batch, run: &Run) {
        assert_eq!(run.new.selected, run.again.selected);
        assert_eq!(run.new.n_selected, run.again.n_selected);
        for (t, token) in batch.tokens().into_iter().enumerate() {
            let blocks = token.map_or(0, |(_, blocks)| blocks);
            let n = blocks.min(TOPK);
            assert_eq!(run.new.n_selected[t] as usize, n, "token {t}");
            assert_eq!(run.old.n_selected[t] as usize, n, "token {t}");
            let row = run.new.row(t);
            assert!(row.windows(2).all(|w| w[0] < w[1]), "token {t}: {row:?}");
            assert!(
                row.iter().all(|&b| b >= 0 && (b as usize) < blocks),
                "token {t}"
            );
            assert!(
                run.new.selected[t][n..].iter().all(|&b| b == -1),
                "token {t}"
            );
        }
    }

    /// `sum_h relu(q[t, h] . key[j])` in f64 over the token's complete blocks.
    fn host_scores(batch: &Batch, run: &Run, t: usize, seq: usize, blocks: usize) -> Vec<f64> {
        let q = &run.q[t * HEADS * HEAD_DIM..(t + 1) * HEADS * HEAD_DIM];
        (0..blocks)
            .map(|j| {
                let key = &run.keys[batch.key_row(seq, j) * HEAD_DIM..][..HEAD_DIM];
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
        order.into_iter().map(|j| j as i32).collect()
    }

    #[cfg(feature = "v100")]
    #[test]
    fn tc_select_matches_qsa_select_without_ties() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let mut rng = Rng(SEED);
        for batch in batches(&mut rng) {
            // Two permutations tag every key row in dims 0-1 and 2-3; even tokens score by the first, odd by the
            // second, so every row's scores are distinct exact integers.
            let tags = [
                rng.permutation(batch.key_rows),
                rng.permutation(batch.key_rows),
            ];
            let mut keys = vec![0f32; batch.key_rows * HEAD_DIM];
            for (row, key) in keys.chunks_exact_mut(HEAD_DIM).enumerate() {
                for (i, tag) in tags.iter().enumerate() {
                    key[2 * i] = (tag[row] / TAG_LO) as f32;
                    key[2 * i + 1] = (tag[row] % TAG_LO) as f32;
                }
                for v in &mut key[4..] {
                    *v = rng.small_int();
                }
            }
            let mut q = vec![0f32; batch.n_tokens * HEADS * HEAD_DIM];
            for (t, token) in q.chunks_exact_mut(HEADS * HEAD_DIM).enumerate() {
                let (on, off) = if t % 2 == 0 { (0, 2) } else { (2, 0) };
                token[on] = TAG_LO as f32;
                token[on + 1] = 1.0;
                // A second head sees the other tag negated, which relu clips to 0.
                token[HEAD_DIM + off] = -(TAG_LO as f32);
                token[HEAD_DIM + off + 1] = -1.0;
            }
            let run = run(&batch, q, keys, &device)?;
            check_common(&batch, &run);
            for (t, token) in batch.tokens().into_iter().enumerate() {
                let mut old = run.old.row(t).to_vec();
                old.sort_unstable();
                assert_eq!(run.new.row(t), old.as_slice(), "token {t}");
                if let Some((seq, blocks)) = token {
                    let want = lexicographic_topk(&host_scores(&batch, &run, t, seq, blocks));
                    assert_eq!(run.new.row(t), want.as_slice(), "token {t}");
                }
            }
        }
        Ok(())
    }

    #[cfg(feature = "v100")]
    #[test]
    fn tc_select_breaks_ties_toward_lower_blocks() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let mut rng = Rng(SEED.rotate_left(17));
        for batch in batches(&mut rng) {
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
            let run = run(&batch, q, keys, &device)?;
            check_common(&batch, &run);
            for (t, token) in batch.tokens().into_iter().enumerate() {
                let Some((seq, blocks)) = token else {
                    continue;
                };
                let scores = host_scores(&batch, &run, t, seq, blocks);
                let want = lexicographic_topk(&scores);
                assert_eq!(run.new.row(t), want.as_slice(), "token {t}");
                // The per-query kernel breaks ties in any order but keeps the same blocks above the threshold.
                let threshold = want
                    .iter()
                    .map(|&j| scores[j as usize])
                    .fold(f64::INFINITY, f64::min);
                let above = |row: &[i32]| {
                    let mut v = row
                        .iter()
                        .copied()
                        .filter(|&j| scores[j as usize] > threshold)
                        .collect::<Vec<_>>();
                    v.sort_unstable();
                    v
                };
                assert_eq!(above(run.old.row(t)), above(&want), "token {t}");
                assert!(
                    run.old
                        .row(t)
                        .iter()
                        .all(|&j| scores[j as usize] >= threshold),
                    "token {t}"
                );
            }
        }
        Ok(())
    }

    #[cfg(feature = "v100")]
    #[test]
    fn tc_select_tracks_exact_scores_on_random_floats() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let mut rng = Rng(SEED.rotate_left(34));
        for batch in batches(&mut rng) {
            let keys = (0..batch.key_rows * HEAD_DIM).map(|_| rng.unit()).collect();
            let q = (0..batch.n_tokens * HEADS * HEAD_DIM)
                .map(|_| rng.unit())
                .collect();
            let run = run(&batch, q, keys, &device)?;
            check_common(&batch, &run);
            for (t, token) in batch.tokens().into_iter().enumerate() {
                let Some((seq, blocks)) = token else {
                    continue;
                };
                let scores = host_scores(&batch, &run, t, seq, blocks);
                assert_near_topk(&scores, run.new.row(t), t);
                assert_near_topk(&scores, run.old.row(t), t);
            }
        }
        Ok(())
    }

    /// Every pick scores at least, and every other block at most, the `TOPK`-th best score, up to f32 rounding.
    fn assert_near_topk(scores: &[f64], picked: &[i32], t: usize) {
        if scores.len() <= TOPK {
            return;
        }
        let mut sorted = scores.to_vec();
        sorted.sort_by(|a, b| b.total_cmp(a));
        let kth = sorted[TOPK - 1];
        let tol = FLOAT_TOLERANCE * (1.0 + kth.abs());
        let mut chosen = vec![false; scores.len()];
        for &j in picked {
            chosen[j as usize] = true;
        }
        for (j, (&s, &c)) in scores.iter().zip(&chosen).enumerate() {
            let ok = if c { s >= kth - tol } else { s <= kth + tol };
            assert!(ok, "token {t} block {j}: {s} vs {kth}");
        }
    }

    #[test]
    fn shares_cover_the_chunk_in_whole_query_tiles() {
        for (n, world) in [
            (1024, 4),
            (4096, 4),
            (8192, 4),
            (1030, 4),
            (1030, 8),
            (4095, 3),
            (40, 4),
        ] {
            let mut next = 0;
            for rank in 0..world {
                let (rows, per) = share_rows(n, rank, world);
                assert!(per.is_multiple_of(QUERY_TILE) && per * world >= n);
                assert!(rows.is_empty() || rows.start.is_multiple_of(QUERY_TILE));
                assert!(rows.len() <= per);
                assert_eq!(rows.start, next, "n {n} world {world} rank {rank}");
                next = rows.end;
            }
            assert_eq!(next, n);
        }
    }

    #[test]
    fn fit_admits_only_the_kernel_shapes() {
        const LIMIT: usize = 8192;
        let fit = Fit {
            q: DType::F16,
            keys: DType::F16,
            cuda: true,
            heads: HEADS,
            q_dim: HEAD_DIM,
            key_dim: HEAD_DIM,
            stride: score_stride(LIMIT),
        };
        assert!(fit.admits(LIMIT));
        assert_eq!(score_stride(0), SCORE_COL_ALIGN);
        assert_eq!(score_stride(81), 84);
        assert_eq!(score_stride(323), 324);
        assert_eq!(score_stride(LIMIT - SCORE_COL_ALIGN + 1), LIMIT);
        for off in [
            Fit {
                q: DType::BF16,
                ..fit
            },
            Fit {
                keys: DType::F32,
                ..fit
            },
            Fit { cuda: false, ..fit },
            Fit {
                heads: 2 * HEADS,
                ..fit
            },
            Fit {
                q_dim: HEAD_DIM / 2,
                ..fit
            },
            Fit {
                key_dim: 2 * HEAD_DIM,
                ..fit
            },
            Fit {
                stride: score_stride(LIMIT + 1),
                ..fit
            },
        ] {
            assert!(!off.admits(LIMIT), "{off:?}");
        }
    }

    /// How many of a prompt's chunks split, each seeing every key up to its last row.
    fn split_chunks(prompt: usize, min_blocks: usize) -> usize {
        (0..prompt.div_ceil(PROMPT_CHUNK))
            .filter(|&i| {
                let end = ((i + 1) * PROMPT_CHUNK).min(prompt);
                splits(end - i * PROMPT_CHUNK, end / RATIO, min_blocks)
            })
            .count()
    }

    #[test]
    fn chunks_split_only_past_both_floors() {
        let floor = floor_blocks(SplitFloor::Keys64K);
        assert_eq!(split_chunks(32_768, floor_blocks(SplitFloor::Keys8K)), 4);
        assert_eq!(split_chunks(32_768, floor_blocks(SplitFloor::Keys16K)), 3);
        assert_eq!(split_chunks(32_768, floor), 0);
        assert_eq!(split_chunks(65_528, floor), 0);
        assert_eq!(split_chunks(131_072, floor), 9);
        assert_eq!(split_chunks(262_144, floor), 25);
        assert_eq!(split_chunks(131_072 + 500, floor), 10);
        // A tail under SHARE_MIN_ROWS stays whole however many keys it sees.
        assert_eq!(split_chunks(131_072 + 200, floor), 9);
    }

    /// Every rank's share laid end to end as the all-gather lays them, trimmed back to the chunk.
    fn gather_shares(s: &Selection<'_>, world: usize) -> Result<Picks> {
        let n = s.layout.n_tokens;
        let mut gathered = Picks {
            selected: Vec::new(),
            n_selected: Vec::new(),
        };
        for rank in 0..world {
            let (rows, per) = share_rows(n, rank, world);
            let (selected, n_selected) = select_share(s, TEST_WORKSPACE_BYTES, rows, per)?;
            // What NCCL needs from its input: a whole buffer of exactly the share.
            for t in [&selected, &n_selected] {
                assert!(t.is_contiguous() && t.layout().start_offset() == 0);
                assert_eq!(t.dim(0)?, per);
            }
            let share = Picks::new((selected, n_selected))?;
            gathered.selected.extend(share.selected);
            gathered.n_selected.extend(share.n_selected);
        }
        gathered.selected.truncate(n);
        gathered.n_selected.truncate(n);
        Ok(gathered)
    }

    #[cfg(feature = "v100")]
    #[test]
    fn row_shares_select_exactly_what_the_whole_chunk_selects() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let mut rng = Rng(SEED.rotate_left(51));
        let mut all = batches(&mut rng);
        all.push(Batch::new(&[(1024, 16_384)], 0, &mut rng));
        for batch in all {
            // Small integers tie often, unit floats exercise the full-precision ordering.
            for ints in [true, false] {
                let mut value = || if ints { rng.small_int() } else { rng.unit() };
                let keys = (0..batch.key_rows * HEAD_DIM).map(|_| value()).collect();
                let q = (0..batch.n_tokens * HEADS * HEAD_DIM)
                    .map(|_| value())
                    .collect();
                let inputs = Inputs::new(&batch, q, keys, &device)?;
                let paged = inputs.paged();
                let s = inputs.selection(&paged);
                let whole =
                    Picks::new(select(&s, TEST_WORKSPACE_BYTES)?.expect("supported shape"))?;
                for world in [2, 4, 8] {
                    let gathered = gather_shares(&s, world)?;
                    assert_eq!(
                        gathered.selected, whole.selected,
                        "world {world} ints {ints}"
                    );
                    assert_eq!(
                        gathered.n_selected, whole.n_selected,
                        "world {world} ints {ints}"
                    );
                }
            }
        }
        Ok(())
    }

    #[cfg(feature = "v100")]
    #[test]
    fn a_misaligned_q_still_splits_and_selects_what_the_whole_chunk_selects() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let mut rng = Rng(SEED.rotate_left(9));
        let batch = Batch::new(&[(1024, 16_384)], 0, &mut rng);
        let keys = (0..batch.key_rows * HEAD_DIM).map(|_| rng.unit()).collect();
        let q = (0..batch.n_tokens * HEADS * HEAD_DIM)
            .map(|_| rng.unit())
            .collect();
        let inputs = Inputs::new(&batch, q, keys, &device)?;
        let paged = inputs.paged();
        let aligned = inputs.selection(&paged);
        // One f16 in front leaves every query 2 bytes off a 16-byte boundary.
        let flat = inputs.q.flatten_all()?;
        let shifted = Tensor::cat(&[&flat.narrow(0, 0, 1)?, &flat], 0)?
            .narrow(0, 1, flat.dim(0)?)?
            .reshape(inputs.q.shape())?;
        assert!(!dev_ptr(&shifted)?.is_multiple_of(VEC_BYTES));
        let misaligned = Selection {
            q: &shifted,
            ..inputs.selection(&paged)
        };
        // Alignment is not among what the ranks decide on, so a rank whose q is off still splits with the others.
        assert_eq!(Fit::of(&aligned)?, Fit::of(&misaligned)?);
        assert!(select(&misaligned, TEST_WORKSPACE_BYTES)?.is_none());
        let whole = Picks::new(select(&aligned, TEST_WORKSPACE_BYTES)?.expect("supported shape"))?;
        for world in [2, 4] {
            let gathered = gather_shares(&misaligned, world)?;
            assert_eq!(gathered.selected, whole.selected, "world {world}");
            assert_eq!(gathered.n_selected, whole.n_selected, "world {world}");
        }
        Ok(())
    }

    fn quantize_block_key_i8_host(src: &[f32]) -> [u8; BLOCK_KEY_I8_ROW_BYTES] {
        assert_eq!(src.len(), HEAD_DIM);
        let mut amax = 0.0f32;
        for &v in src {
            amax = amax.max(v.abs());
        }
        let raw_scale = (amax / 127.0).min(65504.0);
        let scale_h = half::f16::from_f32(raw_scale);
        let scale_f = scale_h.to_f32();
        let inv_scale = if scale_f > 0.0 { 1.0 / scale_f } else { 0.0 };
        let mut out = [0u8; BLOCK_KEY_I8_ROW_BYTES];
        for (i, &v) in src.iter().enumerate() {
            let q = (v * inv_scale).round_ties_even().clamp(-127.0, 127.0) as i8;
            out[i] = q as u8;
        }
        out[BLOCK_KEY_I8_SCALE_OFFSET..BLOCK_KEY_I8_SCALE_OFFSET + 2]
            .copy_from_slice(&scale_h.to_bits().to_le_bytes());
        out
    }

    fn dequantize_block_key_i8_host(row: &[u8]) -> [f32; HEAD_DIM] {
        assert_eq!(row.len(), BLOCK_KEY_I8_ROW_BYTES);
        let scale_bits = u16::from_le_bytes([
            row[BLOCK_KEY_I8_SCALE_OFFSET],
            row[BLOCK_KEY_I8_SCALE_OFFSET + 1],
        ]);
        let scale_h = half::f16::from_bits(scale_bits);
        let mut out = [0.0f32; HEAD_DIM];
        for (i, dst) in out.iter_mut().enumerate() {
            let q = half::f16::from_f32(f32::from(row[i] as i8));
            *dst = half::f16::from_f32(q.to_f32() * scale_h.to_f32()).to_f32();
        }
        out
    }

    #[test]
    fn fit_admits_int8_block_keys_and_1m_limit() {
        let source = include_str!("../cuda/v100/qsa_indexer.cu");
        assert!(source.contains("constexpr int MAX_BLOCKS = 1 << 18;"));
        assert!(source.contains("constexpr int KEY_I8_ROW_BYTES = 136;"));
        assert_eq!(MAX_INDEX_BLOCKS, 262_144);
        let i8_fit = Fit {
            q: DType::F16,
            keys: DType::U8,
            cuda: true,
            heads: HEADS,
            q_dim: HEAD_DIM,
            key_dim: BLOCK_KEY_I8_ROW_BYTES,
            stride: score_stride(MAX_INDEX_BLOCKS),
        };
        assert!(i8_fit.admits(MAX_INDEX_BLOCKS));
        assert!(!Fit {
            key_dim: HEAD_DIM,
            ..i8_fit
        }
        .admits(MAX_INDEX_BLOCKS));
        assert!(!Fit {
            stride: score_stride(MAX_INDEX_BLOCKS + 1),
            ..i8_fit
        }
        .admits(MAX_INDEX_BLOCKS));
    }

    #[test]
    fn int8_block_keys_host_quant_and_score_parity() {
        let mut rng = Rng(SEED ^ 0x1818);
        let n_blocks = 64usize;
        let q: Vec<f32> = (0..HEADS * HEAD_DIM).map(|_| rng.unit()).collect();
        let mut max_rel_err = 0.0f64;
        for _ in 0..n_blocks {
            let key: Vec<f32> = (0..HEAD_DIM)
                .map(|_| half::f16::from_f32(rng.unit() * 2.0).to_f32())
                .collect();
            let packed = quantize_block_key_i8_host(&key);
            let deq = dequantize_block_key_i8_host(&packed);
            let scale = half::f16::from_bits(u16::from_le_bytes([
                packed[BLOCK_KEY_I8_SCALE_OFFSET],
                packed[BLOCK_KEY_I8_SCALE_OFFSET + 1],
            ]))
            .to_f32();
            let max_elem_err = key
                .iter()
                .zip(&deq)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_elem_err <= 0.6 * scale + 1e-3,
                "INT8 block_key element error {max_elem_err} exceeds half-step of scale {scale}"
            );
            let score = |k: &[f32]| -> f64 {
                q.chunks_exact(HEAD_DIM)
                    .map(|qh| {
                        qh.iter()
                            .zip(k)
                            .map(|(a, b)| f64::from(*a) * f64::from(*b))
                            .sum::<f64>()
                            .max(0.0)
                    })
                    .sum()
            };
            let s_ref = score(&key);
            let s_i8 = score(&deq);
            let err = (s_ref - s_i8).abs() / (1.0 + s_ref.abs());
            max_rel_err = max_rel_err.max(err);
        }
        // 4 heads * 128 dims of symmetric INT8 dot-product noise stays within ~5% relative score error.
        assert!(
            max_rel_err < 0.06,
            "INT8 block_key relative score error {max_rel_err} too large"
        );
    }

    #[test]
    fn detect_shared_prefix_blocks_finds_common_page_prefix() {
        let tables = vec![
            vec![10, 20, 30, 40, 50],
            vec![10, 20, 30, 41, 51],
            vec![10, 20, 30, 42, 52],
        ];
        assert_eq!(
            detect_shared_prefix_blocks(&tables, &[160, 160, 160], BLOCK_SIZE, RATIO),
            3 * (BLOCK_SIZE / RATIO)
        );
        // Short sequence caps shared prefix below the physical page match.
        assert_eq!(
            detect_shared_prefix_blocks(&tables, &[160, 68, 160], BLOCK_SIZE, RATIO),
            2 * (BLOCK_SIZE / RATIO)
        );
        // Single sequence has no cross-sequence dedup.
        assert_eq!(
            detect_shared_prefix_blocks(&tables[..1], &[160], BLOCK_SIZE, RATIO),
            0
        );
    }

    #[cfg(feature = "v100")]
    #[test]
    fn cuda_int8_block_keys_and_shared_prefix_match_fp16_and_unshared() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let mut rng = Rng(SEED ^ 0x5120_1808);
        // 8 sequences sharing 256 pages (2048 blocks = 8192 tokens) + distinct suffixes.
        let n_seqs = 8usize;
        let shared_pages = 256usize;
        let suffix_pages = 32usize;
        let total_pages = shared_pages + n_seqs * suffix_pages;
        let key_rows = total_pages * (BLOCK_SIZE / RATIO);
        let shared_blocks = shared_pages * (BLOCK_SIZE / RATIO);
        let perm = rng.permutation(total_pages);
        let prefix_pages = perm[..shared_pages].to_vec();
        let mut pages = Vec::with_capacity(n_seqs);
        let mut kv_lens = Vec::with_capacity(n_seqs);
        for s in 0..n_seqs {
            let mut p = prefix_pages.clone();
            let off = shared_pages + s * suffix_pages;
            p.extend_from_slice(&perm[off..off + suffix_pages]);
            pages.push(p);
            kv_lens.push((shared_pages + suffix_pages) * BLOCK_SIZE - (s % 7));
        }
        let spans = (0..n_seqs).map(|s| (s, 1usize)).collect::<Vec<_>>();
        let width = shared_pages + suffix_pages;
        let mut flat_tables = vec![0u32; n_seqs * width];
        for (row, p) in flat_tables.chunks_mut(width).zip(&pages) {
            for (dst, &pg) in row.iter_mut().zip(p) {
                *dst = pg as u32;
            }
        }
        let tables = Tensor::from_vec(flat_tables, (n_seqs, width), &device)?;
        let layout = TokenLayout::from_host(&spans, &kv_lens, n_seqs, &device)?;
        let kv_lens_t = layout.kv_lens.clone().expect("kv_lens");
        let paged = PagedView {
            block_tables: &tables,
            kv_lens: &kv_lens_t,
            block_size: BLOCK_SIZE,
        };
        let shape = QsaShape {
            ratio: RATIO,
            topk: TOPK,
            half_rot: HALF_ROT,
            n_index_heads: HEADS,
        };
        let max_blocks = kv_lens.iter().copied().max().unwrap_or(0) / RATIO;
        let q = Tensor::from_vec(
            (0..n_seqs * HEADS * HEAD_DIM)
                .map(|_| rng.unit())
                .collect::<Vec<_>>(),
            (n_seqs, HEADS, HEAD_DIM),
            &device,
        )?
        .to_dtype(DType::F16)?;
        let keys_f16 = Tensor::from_vec(
            (0..key_rows * HEAD_DIM)
                .map(|_| rng.unit() * 2.0)
                .collect::<Vec<_>>(),
            (key_rows, HEAD_DIM),
            &device,
        )?
        .to_dtype(DType::F16)?;

        // FP16 shared-prefix path must be bit-identical to unshared FP16 path.
        let unshared_f16 = Picks::new(
            super::qsa_select_with_prefix(
                &q, &keys_f16, &layout, &paged, &shape, max_blocks, 0, None,
            )?
            .expect("unshared f16"),
        )?;
        let shared_f16 = Picks::new(
            super::qsa_select_with_prefix(
                &q,
                &keys_f16,
                &layout,
                &paged,
                &shape,
                max_blocks,
                shared_blocks,
                None,
            )?
            .expect("shared f16"),
        )?;
        assert_eq!(shared_f16.selected, unshared_f16.selected);
        assert_eq!(shared_f16.n_selected, unshared_f16.n_selected);

        // INT8 pack -> dequant round-trip matches INT8 TC scorer bit-for-bit on both shared & unshared.
        let keys_i8 = super::pack_block_keys_i8(&keys_f16)?;
        let keys_deq = super::dequant_block_keys_i8(&keys_i8)?;
        let from_deq = Picks::new(
            super::qsa_select_with_prefix(
                &q, &keys_deq, &layout, &paged, &shape, max_blocks, 0, None,
            )?
            .expect("deq f16"),
        )?;
        let unshared_i8 = Picks::new(
            super::qsa_select_with_prefix(
                &q, &keys_i8, &layout, &paged, &shape, max_blocks, 0, None,
            )?
            .expect("unshared i8"),
        )?;
        let shared_i8 = Picks::new(
            super::qsa_select_with_prefix(
                &q,
                &keys_i8,
                &layout,
                &paged,
                &shape,
                max_blocks,
                shared_blocks,
                None,
            )?
            .expect("shared i8"),
        )?;
        assert_eq!(unshared_i8.selected, from_deq.selected);
        assert_eq!(unshared_i8.n_selected, from_deq.n_selected);
        assert_eq!(shared_i8.selected, from_deq.selected);
        assert_eq!(shared_i8.n_selected, from_deq.n_selected);
        Ok(())
    }

    #[cfg(feature = "v100")]
    #[test]
    fn cuda_tc_indexer_supports_past_256k_blocks_without_truncation() -> Result<()> {
        let device = Device::new_cuda(0)?;
        // 70_000 logical blocks (> 65_536 = 256K ceiling) backed by recycled physical pages so VRAM stays tiny.
        let n_blocks = 70_000usize;
        let kv_len = n_blocks * RATIO;
        let pages_needed = kv_len.div_ceil(BLOCK_SIZE);
        let phys_pages = 16usize;
        let key_rows = phys_pages * (BLOCK_SIZE / RATIO);
        let mut keys_host = vec![0.0f32; key_rows * HEAD_DIM];
        // Page 15 (blocks 120..127) gets large positive values; put page 15 ONLY at the end (> 65_536 blocks).
        for blk in 0..8 {
            let row = (15 * 8 + blk) * HEAD_DIM;
            keys_host[row] = 8.0;
        }
        let mut tbl = vec![0u32; pages_needed];
        let tail_start_page = pages_needed - 64;
        for slot in &mut tbl[tail_start_page..] {
            *slot = 15;
        }
        let keys =
            Tensor::from_vec(keys_host, (key_rows, HEAD_DIM), &device)?.to_dtype(DType::F16)?;
        let tables = Tensor::from_vec(tbl, (1, pages_needed), &device)?;
        let layout = TokenLayout::from_host(&[(0, 1)], &[kv_len], 1, &device)?;
        let kv_lens_t = layout.kv_lens.clone().expect("kv_lens");
        let paged = PagedView {
            block_tables: &tables,
            kv_lens: &kv_lens_t,
            block_size: BLOCK_SIZE,
        };
        let shape = QsaShape {
            ratio: RATIO,
            topk: TOPK,
            half_rot: HALF_ROT,
            n_index_heads: HEADS,
        };
        let mut q_host = vec![0.0f32; HEADS * HEAD_DIM];
        q_host[0] = 1.0;
        let q = Tensor::from_vec(q_host, (1, HEADS, HEAD_DIM), &device)?.to_dtype(DType::F16)?;
        let picks = Picks::new(
            super::qsa_select(&q, &keys, &layout, &paged, &shape, n_blocks, None)?
                .expect("70K blocks (> 256K) must stay on TC indexer"),
        )?;
        assert_eq!(picks.n_selected[0] as usize, TOPK);
        let first_hot = (tail_start_page * (BLOCK_SIZE / RATIO)) as i32;
        assert!(first_hot > 65_535);
        assert!(
            picks
                .row(0)
                .iter()
                .all(|&b| b >= first_hot && b < n_blocks as i32),
            "expected all topk blocks >= {first_hot}, got first={:?}",
            &picks.row(0)[..8]
        );
        // Also test a 32-token prompt chunk (> TOPK_LONG_MAX_DECODE_ROWS) so qsa_tc_topk_kernel itself runs past 65536.
        let chunk_tokens = 32usize;
        let layout_chunk =
            TokenLayout::from_host(&[(0, chunk_tokens)], &[kv_len], chunk_tokens, &device)?;
        let kv_lens_chunk = layout_chunk.kv_lens.clone().expect("kv_lens");
        let paged_chunk = PagedView {
            block_tables: &tables,
            kv_lens: &kv_lens_chunk,
            block_size: BLOCK_SIZE,
        };
        let q_chunk = q.repeat((chunk_tokens, 1, 1))?.contiguous()?;
        let picks_chunk = Picks::new(
            super::qsa_select(
                &q_chunk,
                &keys,
                &layout_chunk,
                &paged_chunk,
                &shape,
                n_blocks,
                None,
            )?
            .expect("70K prompt chunk must stay on TC indexer"),
        )?;
        assert_eq!(picks_chunk.row(chunk_tokens - 1), picks.row(0));
        Ok(())
    }

    #[cfg(feature = "v100")]
    #[test]
    fn cuda_tc_indexer_supports_1m_blocks_without_truncation() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let n_blocks = MAX_INDEX_BLOCKS;
        let kv_len = n_blocks * RATIO;
        let pages_needed = kv_len.div_ceil(BLOCK_SIZE);
        let phys_pages = 16usize;
        let key_rows = phys_pages * (BLOCK_SIZE / RATIO);
        let mut keys_host = vec![0.0f32; key_rows * HEAD_DIM];
        for blk in 0..8 {
            let row = (15 * 8 + blk) * HEAD_DIM;
            keys_host[row] = 8.0;
        }
        let mut tbl = vec![0u32; pages_needed];
        let tail_start_page = pages_needed - 64;
        for slot in &mut tbl[tail_start_page..] {
            *slot = 15;
        }
        let keys =
            Tensor::from_vec(keys_host, (key_rows, HEAD_DIM), &device)?.to_dtype(DType::F16)?;
        let tables = Tensor::from_vec(tbl, (1, pages_needed), &device)?;
        let layout = TokenLayout::from_host(&[(0, 1)], &[kv_len], 1, &device)?;
        let kv_lens_t = layout.kv_lens.clone().expect("kv_lens");
        let paged = PagedView {
            block_tables: &tables,
            kv_lens: &kv_lens_t,
            block_size: BLOCK_SIZE,
        };
        let shape = QsaShape {
            ratio: RATIO,
            topk: TOPK,
            half_rot: HALF_ROT,
            n_index_heads: HEADS,
        };
        let mut q_host = vec![0.0f32; HEADS * HEAD_DIM];
        q_host[0] = 1.0;
        let q = Tensor::from_vec(q_host, (1, HEADS, HEAD_DIM), &device)?.to_dtype(DType::F16)?;
        let picks = Picks::new(
            super::qsa_select(&q, &keys, &layout, &paged, &shape, n_blocks, None)?
                .expect("1M decode must stay on TC score_only + qsa_topk_long"),
        )?;
        assert_eq!(picks.n_selected[0] as usize, TOPK);
        let first_hot = (tail_start_page * (BLOCK_SIZE / RATIO)) as i32;
        assert!(first_hot > 131_072);
        assert!(picks
            .row(0)
            .iter()
            .all(|&b| b >= first_hot && b < n_blocks as i32));
        let chunk_tokens = 32usize;
        let layout_chunk =
            TokenLayout::from_host(&[(0, chunk_tokens)], &[kv_len], chunk_tokens, &device)?;
        let kv_lens_chunk = layout_chunk.kv_lens.clone().expect("kv_lens");
        let paged_chunk = PagedView {
            block_tables: &tables,
            kv_lens: &kv_lens_chunk,
            block_size: BLOCK_SIZE,
        };
        let q_chunk = q.repeat((chunk_tokens, 1, 1))?.contiguous()?;
        let picks_chunk = Picks::new(
            super::qsa_select(
                &q_chunk,
                &keys,
                &layout_chunk,
                &paged_chunk,
                &shape,
                n_blocks,
                None,
            )?
            .expect("1M prompt chunk must stay on TC opt-in dynamic smem top-k"),
        )?;
        assert_eq!(picks_chunk.row(chunk_tokens - 1), picks.row(0));
        Ok(())
    }
}
