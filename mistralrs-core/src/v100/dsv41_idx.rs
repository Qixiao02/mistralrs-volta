//! DeepSeek-V4.1 compressor, indexer and top-k kernels: the finish kernels (RMSNorm, RoPE, FP8/FP4 round trips, cache writes), the
//! f32 indexer score, the exact top-k and the candidate-pool selection; see `src/cuda/v100/dsv41_idx.cu`.
//! Callers allocate every tensor ahead of graph capture; nothing here allocates.

use candle_core::{DType, Device, Result, Tensor};

use super::dsv41_idx_ref as reference;
use super::dsv41_idx_ref::SPLIT_MAX_TOKENS;
pub use super::dsv41_idx_ref::{
    plan_topk, plan_topk_for_k, RopeParams, TopkPlan, Yarn, CAND_BLOCK, CAND_BLOCKS, INDEX_DIM,
    INDEX_HEADS, KV_DIM, ROPE_DIM, ROPE_PAIRS, TOPK, WINDOW,
};
use crate::cuda::qwen4_exp::dev_ptr;

mod shared;

pub const PACKED_KV_DIM: usize = KV_DIM / 2 + KV_DIM / 16;
pub const PACKED_INDEX_DIM: usize = 80;

const VEC_ALIGN_BYTES: u64 = 16;
const DTYPE_F16: i32 = 0;
const DTYPE_F32: i32 = 1;
/// 128^-0.5 * 32^-0.5, a power of two, so scaling the f32 weights by it is exact.
const INDEX_SCORE_SCALE: f32 = 1.0 / 64.0;
const COMPRESS_STATE_ROWS: usize = 2;
const TILE_POSITIONS: usize = 64;
const HIER_TOPK_MIN_STRIDE: usize = 32_768;
const FULL_BLOCK_TOPK: usize = TOPK + 1;
pub(super) const SPLIT_ENTRY_WORDS: usize = 2;

pub(super) fn split_work_words(max_tokens: usize, stride: usize) -> usize {
    let tokens = max_tokens.min(SPLIT_MAX_TOKENS);
    match plan_topk(tokens, stride) {
        TopkPlan::Single => 0,
        TopkPlan::Split { splits } => tokens * splits * SPLIT_ENTRY_WORDS * TOPK,
    }
}

fn split_work_launch_for_k(
    tokens: usize,
    stride: usize,
    max_visible: Option<usize>,
    k: usize,
    scratch: &IndexScratch,
) -> Result<(u64, i32)> {
    let effective_stride = max_visible.map_or(stride, |v| v.min(stride));
    match (
        plan_topk_for_k(tokens, effective_stride, k),
        &scratch.split_work,
    ) {
        (TopkPlan::Split { splits }, Some(work))
            if work.elem_count() >= tokens * splits * SPLIT_ENTRY_WORDS * k =>
        {
            Ok((ptr(work, "split work")?, splits as i32))
        }
        _ => Ok((0, 0)),
    }
}

fn split_work_launch(
    tokens: usize,
    stride: usize,
    max_visible: Option<usize>,
    scratch: &IndexScratch,
) -> Result<(u64, i32)> {
    split_work_launch_for_k(tokens, stride, max_visible, TOPK, scratch)
}

#[repr(C)]
struct WindowFinishArgs {
    x: u64,
    norm_w: u64,
    rope: u64,
    pos: u64,
    slot: u64,
    ring: u64,
    kv_out: u64,
    tokens: i32,
    x_dtype: i32,
    eps: f32,
}

#[repr(C)]
struct CompressFinishArgs {
    kv: u64,
    score: u64,
    norm_w: u64,
    rope: u64,
    pos: u64,
    slot: u64,
    kv_state: u64,
    score_state: u64,
    cache: u64,
    latent: u64,
    tokens: i32,
    in_dtype: i32,
    ratio: i32,
    cap: i32,
    eps: f32,
    cache_packed: i32,
}

#[repr(C)]
struct IndexKFinishArgs {
    x: u64,
    norm_w: u64,
    rope: u64,
    pos: u64,
    slot: u64,
    kcache: u64,
    tokens: i32,
    in_dtype: i32,
    ratio: i32,
    cap: i32,
    eps: f32,
    cache_packed: i32,
}

#[repr(C)]
struct IndexQFinishArgs {
    x: u64,
    rope: u64,
    pos: u64,
    out: u64,
    tokens: i32,
    in_dtype: i32,
}

#[repr(C)]
struct HeadFinishArgs {
    x: u64,
    rope: u64,
    pos: u64,
    tokens: i32,
    heads: i32,
    inverse: i32,
    fp8: i32,
}

#[repr(C)]
struct Fp8RoundtripArgs {
    x: u64,
    out: u64,
    rows: i32,
    n: i32,
    x_dtype: i32,
}

#[repr(C)]
struct IndexScoreArgs {
    iq: u64,
    w: u64,
    kcache: u64,
    pos: u64,
    slot: u64,
    cand: u64,
    scores: u64,
    lengths: u64,
    block_scores: u64,
    block_lengths: u64,
    w_scale: f32,
    tokens: i32,
    w_dtype: i32,
    ratio: i32,
    cap: i32,
    stride: i32,
    cand_blocks: i32,
    group: i32,
    cache_packed: i32,
    max_visible: i32,
}

#[repr(C)]
struct TopkArgs {
    scores: u64,
    lengths: u64,
    block_map: u64,
    selected: u64,
    work: u64,
    tokens: i32,
    stride: i32,
    k: i32,
    map_stride: i32,
    splits: i32,
}

mod ffi {
    use super::{
        CompressFinishArgs, Fp8RoundtripArgs, HeadFinishArgs, IndexKFinishArgs, IndexQFinishArgs,
        IndexScoreArgs, TopkArgs, WindowFinishArgs,
    };

    extern "C" {
        pub(super) fn mistralrs_v100_dsv41_window_finish(
            a: *const WindowFinishArgs,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_compress_finish(
            a: *const CompressFinishArgs,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_index_k_finish(
            a: *const IndexKFinishArgs,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_index_q_finish(
            a: *const IndexQFinishArgs,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_head_finish(
            a: *const HeadFinishArgs,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_fp8_roundtrip(
            a: *const Fp8RoundtripArgs,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_index_score(
            a: *const IndexScoreArgs,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_topk(a: *const TopkArgs, stream: i64) -> i32;
        pub(super) fn mistralrs_v100_dsv41_compress_finish_dcp(
            a: *const CompressFinishArgs,
            dcp_size: i32,
            dcp_rank: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_index_k_finish_dcp(
            a: *const IndexKFinishArgs,
            dcp_size: i32,
            dcp_rank: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_index_score_dcp(
            a: *const IndexScoreArgs,
            dcp_size: i32,
            dcp_rank: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_topk_with_scores(
            a: *const TopkArgs,
            selected_scores: *mut f32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_topk_from_blocks(
            a: *const TopkArgs,
            max_blocks: i32,
            selected_scores: *mut f32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_dsv41_dcp2_topk_merge(
            idx_local: *const i32,
            scores_local: *const f32,
            idx_remote: *const i32,
            scores_remote: *const f32,
            out_local_filtered: *mut i32,
            tokens: i32,
            k: i32,
            dcp_rank: i32,
            stream: i64,
        ) -> i32;
    }
}

/// How many tokens one compression group holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ratio {
    One,
    Two,
}

impl Ratio {
    fn get(self) -> i32 {
        match self {
            Self::One => 1,
            Self::Two => 2,
        }
    }
}

impl TryFrom<usize> for Ratio {
    type Error = candle_core::Error;

    fn try_from(ratio: usize) -> Result<Self> {
        match ratio {
            1 => Ok(Self::One),
            2 => Ok(Self::Two),
            other => candle_core::bail!("dsv41 compression ratio {other} is not 1 or 2"),
        }
    }
}

/// Which tokens share a K tile in the indexer score: one token per tile for a decode batch (every token has its own cache
/// slot), two for a prefill chunk (consecutive positions of one slot).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileGroup {
    Decode,
    Prefill,
}

impl TileGroup {
    fn tokens(self) -> i32 {
        match self {
            Self::Decode => 1,
            Self::Prefill => 2,
        }
    }
}

/// Where in its sequence and in which cache slot each token sits: i32 `[T]` device tensors.
#[derive(Clone, Copy)]
pub struct TokenMeta<'a> {
    pub pos: &'a Tensor,
    pub slot: &'a Tensor,
}

impl TokenMeta<'_> {
    fn tokens(&self) -> Result<usize> {
        let tokens = expect(self.pos, "pos", &[DType::I32], None)?.elem_count();
        expect(self.pos, "pos", &[DType::I32], Some(&[tokens]))?;
        expect(self.slot, "slot", &[DType::I32], Some(&[tokens]))?;
        Ok(tokens)
    }
}

/// A layer's rotary table `[max_pos, 32, 2]` f32 of (cos, sin).
pub struct RopeTable {
    table: Tensor,
    max_pos: usize,
}

impl RopeTable {
    pub fn new(device: &Device, params: &RopeParams, max_pos: usize) -> Result<Self> {
        Self::from_inv_freq(device, &reference::inv_freq(params), max_pos)
    }

    pub fn from_inv_freq(
        device: &Device,
        inv_freq: &[f32; ROPE_PAIRS],
        max_pos: usize,
    ) -> Result<Self> {
        let table = Tensor::from_vec(
            reference::rope_table(inv_freq, max_pos),
            (max_pos, ROPE_PAIRS, 2),
            device,
        )?;
        Ok(Self { table, max_pos })
    }

    pub fn max_pos(&self) -> usize {
        self.max_pos
    }
}

fn expect<'a>(
    t: &'a Tensor,
    name: &str,
    dtypes: &[DType],
    dims: Option<&[usize]>,
) -> Result<&'a Tensor> {
    if !t.device().is_cuda() || !t.is_contiguous() || !dtypes.contains(&t.dtype()) {
        candle_core::bail!(
            "dsv41 idx: {name} must be a contiguous CUDA tensor of {dtypes:?}, got {:?} on {:?}",
            t.dtype(),
            t.device().location()
        );
    }
    if let Some(dims) = dims {
        if t.dims() != dims {
            candle_core::bail!(
                "dsv41 idx: {name} has shape {:?}, expected {dims:?}",
                t.dims()
            );
        }
    }
    Ok(t)
}

fn ptr(t: &Tensor, name: &str) -> Result<u64> {
    mistralrs_quant::v100_retain_capture_tensors([t])?;
    let p = dev_ptr(t)?;
    if p % VEC_ALIGN_BYTES != 0 {
        candle_core::bail!("dsv41 idx: {name} is not {VEC_ALIGN_BYTES}-byte aligned");
    }
    Ok(p)
}

fn proj_dtype(t: &Tensor, name: &str) -> Result<i32> {
    match t.dtype() {
        DType::F16 => Ok(DTYPE_F16),
        DType::F32 => Ok(DTYPE_F32),
        other => candle_core::bail!("dsv41 idx: {name} must be f16 or f32, got {other:?}"),
    }
}

fn stream(device: &Device) -> Result<i64> {
    Ok(device.as_cuda_device()?.cuda_stream().cu_stream() as i64)
}

fn status(op: &str, code: i32) -> Result<()> {
    if code != 0 {
        candle_core::bail!("dsv41 idx {op} failed with CUDA status {code}");
    }
    Ok(())
}

fn rope_ptr(rope: &RopeTable) -> Result<u64> {
    ptr(&rope.table, "rope table")
}

/// `attn_kv` rows `x [T,512]` (f16 or f32): RMSNorm, RoPE, FP8 round trip, written to ring row `pos % 128` of `slot` in
/// `ring [slots,128,512]` f16 and, when given, to `kv_out [T,512]` f16.
pub fn window_finish(
    x: &Tensor,
    norm_w: &Tensor,
    rope: &RopeTable,
    meta: TokenMeta<'_>,
    ring: &Tensor,
    kv_out: Option<&Tensor>,
    eps: f32,
) -> Result<()> {
    let tokens = meta.tokens()?;
    expect(x, "x", &[DType::F16, DType::F32], Some(&[tokens, KV_DIM]))?;
    expect(norm_w, "norm_w", &[DType::F32], Some(&[KV_DIM]))?;
    let (slots, window, width) = expect(ring, "ring", &[DType::F16], None)?.dims3()?;
    if (window, width) != (WINDOW, KV_DIM) || slots == 0 {
        candle_core::bail!("dsv41 idx: ring must be [slots,{WINDOW},{KV_DIM}]");
    }
    if let Some(kv_out) = kv_out {
        expect(kv_out, "kv_out", &[DType::F16], Some(&[tokens, KV_DIM]))?;
    }
    let args = WindowFinishArgs {
        x: ptr(x, "x")?,
        norm_w: ptr(norm_w, "norm_w")?,
        rope: rope_ptr(rope)?,
        pos: ptr(meta.pos, "pos")?,
        slot: ptr(meta.slot, "slot")?,
        ring: ptr(ring, "ring")?,
        kv_out: kv_out.map_or(Ok(0), |t| ptr(t, "kv_out"))?,
        tokens: tokens as i32,
        x_dtype: proj_dtype(x, "x")?,
        eps,
    };
    status("window_finish", unsafe {
        ffi::mistralrs_v100_dsv41_window_finish(&args, stream(x.device())?)
    })
}

/// Everything `compress_finish` takes.
pub struct CompressFinish<'a> {
    /// `wkv` output `[T,512]`, f32 for ratio 2.
    pub kv: &'a Tensor,
    /// `wgate` output `[T,512]` for ratio 2, `None` for ratio 1.
    pub score: Option<&'a Tensor>,
    pub norm_w: &'a Tensor,
    pub rope: &'a RopeTable,
    pub meta: TokenMeta<'a>,
    /// `(kv_state, score_state)`, each f32 `[slots,2,512]`, for ratio 2.
    pub state: Option<(&'a Tensor, &'a Tensor)>,
    /// `[slots,cap,512]` f16 or `[slots,cap,288]` u8 compressed KV cache.
    pub cache: &'a Tensor,
    /// `[T,512]` f16 latent (RMSNorm output before RoPE) for the indexer key projection.
    pub latent: Option<&'a Tensor>,
    pub ratio: Ratio,
    pub eps: f32,
}

/// Pools (ratio 2) or passes through the compressor rows, normalizes, rotates, round-trips through FP4 and writes the cache
/// entry of every token that completes a group; every token updates the carried state.
pub fn compress_finish(a: &CompressFinish<'_>) -> Result<()> {
    compress_finish_dcp(a, 1, 0)
}

pub fn compress_finish_dcp(a: &CompressFinish<'_>, dcp_size: usize, dcp_rank: usize) -> Result<()> {
    let tokens = a.meta.tokens()?;
    let in_dtype = proj_dtype(
        expect(
            a.kv,
            "kv",
            &[DType::F16, DType::F32],
            Some(&[tokens, KV_DIM]),
        )?,
        "kv",
    )?;
    expect(a.norm_w, "norm_w", &[DType::F32], Some(&[KV_DIM]))?;
    let (slots, cap, width) = expect(a.cache, "cache", &[DType::F16, DType::U8], None)?.dims3()?;
    let cache_packed = a.cache.dtype() == DType::U8;
    let expected_width = if cache_packed { PACKED_KV_DIM } else { KV_DIM };
    if width != expected_width {
        candle_core::bail!("dsv41 idx: cache must be [slots,cap,{expected_width}]");
    }
    let (score, kv_state, score_state) = match (a.ratio, a.score, a.state) {
        (Ratio::Two, Some(score), Some((kv_state, score_state))) => {
            if score.dtype() != a.kv.dtype() {
                candle_core::bail!("dsv41 idx: kv and score must share a dtype");
            }
            expect(
                score,
                "score",
                &[DType::F16, DType::F32],
                Some(&[tokens, KV_DIM]),
            )?;
            let state = [slots, COMPRESS_STATE_ROWS, KV_DIM];
            expect(kv_state, "kv_state", &[DType::F32], Some(&state))?;
            expect(score_state, "score_state", &[DType::F32], Some(&state))?;
            (
                ptr(score, "score")?,
                ptr(kv_state, "kv_state")?,
                ptr(score_state, "score_state")?,
            )
        }
        (Ratio::One, None, None) => (0, 0, 0),
        _ => candle_core::bail!("dsv41 idx: ratio 2 needs score and state, ratio 1 neither"),
    };
    if let Some(latent) = a.latent {
        expect(latent, "latent", &[DType::F16], Some(&[tokens, KV_DIM]))?;
    }
    let args = CompressFinishArgs {
        kv: ptr(a.kv, "kv")?,
        score,
        norm_w: ptr(a.norm_w, "norm_w")?,
        rope: rope_ptr(a.rope)?,
        pos: ptr(a.meta.pos, "pos")?,
        slot: ptr(a.meta.slot, "slot")?,
        kv_state,
        score_state,
        cache: ptr(a.cache, "cache")?,
        latent: a.latent.map_or(Ok(0), |t| ptr(t, "latent"))?,
        tokens: tokens as i32,
        in_dtype,
        ratio: a.ratio.get(),
        cap: cap as i32,
        eps: a.eps,
        cache_packed: i32::from(cache_packed),
    };
    let s = stream(a.kv.device())?;
    if dcp_size <= 1 {
        status("compress_finish", unsafe {
            ffi::mistralrs_v100_dsv41_compress_finish(&args, s)
        })
    } else {
        status("compress_finish_dcp", unsafe {
            ffi::mistralrs_v100_dsv41_compress_finish_dcp(
                &args,
                dcp_size as i32,
                dcp_rank as i32,
                s,
            )
        })
    }
}

fn index_cache_layout(cache: &Tensor) -> Result<(usize, i32)> {
    let (_, cap, width) = expect(cache, "kcache", &[DType::F16, DType::U8], None)?.dims3()?;
    match (cache.dtype(), width) {
        (DType::F16, INDEX_DIM) => Ok((cap, 0)),
        (DType::U8, PACKED_INDEX_DIM) => Ok((cap, 1)),
        _ => candle_core::bail!("dsv41 idx: invalid index key cache layout"),
    }
}

/// RMSNorm, RoPE and FP4 of the indexer key rows for tokens that complete a compressor group.
pub fn index_k_finish(
    x: &Tensor,
    norm_w: &Tensor,
    rope: &RopeTable,
    meta: TokenMeta<'_>,
    kcache: &Tensor,
    ratio: Ratio,
    eps: f32,
) -> Result<()> {
    index_k_finish_dcp(x, norm_w, rope, meta, kcache, ratio, eps, 1, 0)
}

#[allow(clippy::too_many_arguments)]
pub fn index_k_finish_dcp(
    x: &Tensor,
    norm_w: &Tensor,
    rope: &RopeTable,
    meta: TokenMeta<'_>,
    kcache: &Tensor,
    ratio: Ratio,
    eps: f32,
    dcp_size: usize,
    dcp_rank: usize,
) -> Result<()> {
    let tokens = meta.tokens()?;
    let in_dtype = proj_dtype(
        expect(
            x,
            "x",
            &[DType::F16, DType::F32],
            Some(&[tokens, INDEX_DIM]),
        )?,
        "x",
    )?;
    expect(norm_w, "norm_w", &[DType::F32], Some(&[INDEX_DIM]))?;
    let (cap, cache_packed) = index_cache_layout(kcache)?;
    let args = IndexKFinishArgs {
        x: ptr(x, "x")?,
        norm_w: ptr(norm_w, "norm_w")?,
        rope: rope_ptr(rope)?,
        pos: ptr(meta.pos, "pos")?,
        slot: ptr(meta.slot, "slot")?,
        kcache: ptr(kcache, "kcache")?,
        tokens: tokens as i32,
        in_dtype,
        ratio: ratio.get(),
        cap: cap as i32,
        eps,
        cache_packed,
    };
    let s = stream(x.device())?;
    if dcp_size <= 1 {
        status("index_k_finish", unsafe {
            ffi::mistralrs_v100_dsv41_index_k_finish(&args, s)
        })
    } else {
        status("index_k_finish_dcp", unsafe {
            ffi::mistralrs_v100_dsv41_index_k_finish_dcp(&args, dcp_size as i32, dcp_rank as i32, s)
        })
    }
}

/// Indexer queries `x [T,32,128]`: RoPE and FP4 round trip into `out [T,32,128]` f16.
pub fn index_q_finish(x: &Tensor, rope: &RopeTable, pos: &Tensor, out: &Tensor) -> Result<()> {
    let tokens = expect(pos, "pos", &[DType::I32], None)?.elem_count();
    let shape = [tokens, INDEX_HEADS, INDEX_DIM];
    let in_dtype = proj_dtype(
        expect(x, "x", &[DType::F16, DType::F32], Some(&shape))?,
        "x",
    )?;
    expect(out, "out", &[DType::F16], Some(&shape))?;
    let args = IndexQFinishArgs {
        x: ptr(x, "x")?,
        rope: rope_ptr(rope)?,
        pos: ptr(pos, "pos")?,
        out: ptr(out, "out")?,
        tokens: tokens as i32,
        in_dtype,
    };
    status("index_q_finish", unsafe {
        ffi::mistralrs_v100_dsv41_index_q_finish(&args, stream(x.device())?)
    })
}

/// What `head_finish` does to `[T,heads,512]` f16 rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeadMode {
    /// RoPE on the last 64 channels of every query head.
    QueryRope,
    /// Inverse RoPE on the attention output, then the FP8 round trip.
    AttnOut,
}

/// In place on `x [T,heads,512]` f16.
pub fn head_finish(x: &Tensor, rope: &RopeTable, pos: &Tensor, mode: HeadMode) -> Result<()> {
    let tokens = expect(pos, "pos", &[DType::I32], None)?.elem_count();
    let (t, heads, width) = expect(x, "x", &[DType::F16], None)?.dims3()?;
    if t != tokens || width != KV_DIM {
        candle_core::bail!("dsv41 idx: x must be [{tokens},heads,{KV_DIM}]");
    }
    let args = HeadFinishArgs {
        x: ptr(x, "x")?,
        rope: rope_ptr(rope)?,
        pos: ptr(pos, "pos")?,
        tokens: tokens as i32,
        heads: heads as i32,
        inverse: i32::from(mode == HeadMode::AttnOut),
        fp8: i32::from(mode == HeadMode::AttnOut),
    };
    status("head_finish", unsafe {
        ffi::mistralrs_v100_dsv41_head_finish(&args, stream(x.device())?)
    })
}

/// FP8 round trip of `x [rows,n]` (n a multiple of 32) into `out` f16; `out` may be `x` itself when that is f16.
pub fn fp8_roundtrip(x: &Tensor, out: &Tensor) -> Result<()> {
    let (rows, n) = expect(x, "x", &[DType::F16, DType::F32], None)?.dims2()?;
    expect(out, "out", &[DType::F16], Some(&[rows, n]))?;
    if n % 32 != 0 {
        candle_core::bail!("dsv41 idx: fp8_roundtrip needs a row width that is a multiple of 32");
    }
    let args = Fp8RoundtripArgs {
        x: ptr(x, "x")?,
        out: ptr(out, "out")?,
        rows: rows as i32,
        n: n as i32,
        x_dtype: proj_dtype(x, "x")?,
    };
    status("fp8_roundtrip", unsafe {
        ffi::mistralrs_v100_dsv41_fp8_roundtrip(&args, stream(x.device())?)
    })
}

/// Preallocated buffers of `index_select`.
pub struct IndexScratch {
    max_tokens: usize,
    stride: usize,
    scores: Tensor,
    lengths: Tensor,
    block_scores: Tensor,
    block_lengths: Tensor,
    cand: Tensor,
    cand_scores: Tensor,
    cand_lengths: Tensor,
    split_work: Option<Tensor>,
}

impl IndexScratch {
    /// Room for `max_tokens` rows of up to `stride` positions (at least the longest visible row).
    pub fn new(device: &Device, max_tokens: usize, stride: usize) -> Result<Self> {
        Self::with_scores(device, max_tokens, stride, None)
    }

    fn with_scores(
        device: &Device,
        max_tokens: usize,
        stride: usize,
        scores: Option<&Tensor>,
    ) -> Result<Self> {
        if scores.is_some_and(|scores| {
            scores.dtype() != DType::F32
                || !scores.device().same_device(device)
                || scores.rank() != 1
                || !scores.is_contiguous()
                || scores.elem_count() < max_tokens * stride
                || !(scores.layout().start_offset() * size_of::<f32>())
                    .is_multiple_of(VEC_ALIGN_BYTES as usize)
        }) {
            candle_core::bail!(
                "index shared scores need a sufficiently large aligned contiguous F32 backing"
            );
        }
        let cand_stride = CAND_BLOCKS * CAND_BLOCK;
        let split_words = split_work_words(max_tokens, stride);
        let split_work = (split_words > 0)
            .then(|| Tensor::zeros(split_words, DType::U32, device))
            .transpose()?;
        Ok(Self {
            max_tokens,
            stride,
            scores: match scores {
                Some(scores) => scores
                    .narrow(0, 0, max_tokens * stride)?
                    .reshape((max_tokens, stride))?,
                None => Tensor::zeros((max_tokens, stride), DType::F32, device)?,
            },
            lengths: Tensor::zeros(max_tokens, DType::I32, device)?,
            block_scores: Tensor::zeros(
                (max_tokens, stride.div_ceil(CAND_BLOCK)),
                DType::F32,
                device,
            )?,
            block_lengths: Tensor::zeros(max_tokens, DType::I32, device)?,
            cand: Tensor::zeros((max_tokens, CAND_BLOCKS), DType::I32, device)?,
            cand_scores: Tensor::zeros((max_tokens, cand_stride), DType::F32, device)?,
            cand_lengths: Tensor::zeros(max_tokens, DType::I32, device)?,
            split_work,
        })
    }

    /// The candidate blocks `[max_tokens,2048]` i32 that the last `CandidateSource` selection left.
    pub fn candidates(&self) -> &Tensor {
        &self.cand
    }
}

/// What an index layer selects over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndexRole {
    /// Every visible position.
    Full,
    /// Every visible position, and also the candidate blocks the later layers use.
    CandidateSource,
    /// Only the candidate blocks of the source layer.
    Reindex,
}

pub struct IndexInputs<'a> {
    /// `[T,32,128]` f16 after `index_q_finish`.
    pub iq: &'a Tensor,
    /// `[T,32]` f16 or f32 `weights_proj` output.
    pub w: &'a Tensor,
    /// Key cache `[slots,cap,128]` f16 or `[slots,cap,80]` packed (from the source layer for `Reindex`).
    pub kcache: &'a Tensor,
    pub meta: TokenMeta<'a>,
    pub ratio: Ratio,
    pub group: TileGroup,
}

fn launch_topk(args: &TopkArgs, device: &Device) -> Result<()> {
    status("topk", unsafe {
        ffi::mistralrs_v100_dsv41_topk(args, stream(device)?)
    })
}

fn launch_topk_with_scores(
    args: &TopkArgs,
    selected_scores: *mut f32,
    device: &Device,
) -> Result<()> {
    status("topk_with_scores", unsafe {
        ffi::mistralrs_v100_dsv41_topk_with_scores(args, selected_scores, stream(device)?)
    })
}

fn launch_topk_from_blocks(
    args: &TopkArgs,
    max_blocks: i32,
    selected_scores: *mut f32,
    device: &Device,
) -> Result<()> {
    status("topk_from_blocks", unsafe {
        ffi::mistralrs_v100_dsv41_topk_from_blocks(
            args,
            max_blocks,
            selected_scores,
            stream(device)?,
        )
    })
}

/// Writes the top-512 compressed positions of every token to `selected [T,512]` i32 (ascending, `-1` padded); a
/// `CandidateSource` also leaves the candidate blocks in `scratch`.
pub fn index_select(
    role: IndexRole,
    inputs: &IndexInputs<'_>,
    scratch: &IndexScratch,
    selected: &Tensor,
) -> Result<()> {
    index_select_with_candidates(role, inputs, scratch, selected, None)
}

pub(crate) fn index_select_with_candidates(
    role: IndexRole,
    inputs: &IndexInputs<'_>,
    scratch: &IndexScratch,
    selected: &Tensor,
    candidates: Option<&Tensor>,
) -> Result<()> {
    index_select_with_bounds(role, inputs, scratch, selected, candidates, None)
}

#[allow(clippy::too_many_arguments)]
fn index_select_impl(
    role: IndexRole,
    inputs: &IndexInputs<'_>,
    scratch: &IndexScratch,
    selected: &Tensor,
    selected_scores: Option<&Tensor>,
    candidates: Option<&Tensor>,
    max_visible: Option<usize>,
    dcp_size: usize,
    dcp_rank: usize,
) -> Result<()> {
    let tokens = inputs.meta.tokens()?;
    if tokens == 0 || tokens > scratch.max_tokens {
        candle_core::bail!(
            "dsv41 idx: {tokens} tokens do not fit a scratch of {}",
            scratch.max_tokens
        );
    }
    expect(
        inputs.iq,
        "iq",
        &[DType::F16],
        Some(&[tokens, INDEX_HEADS, INDEX_DIM]),
    )?;
    let w_dtype = proj_dtype(
        expect(
            inputs.w,
            "w",
            &[DType::F16, DType::F32],
            Some(&[tokens, INDEX_HEADS]),
        )?,
        "w",
    )?;
    let (cap, cache_packed) = index_cache_layout(inputs.kcache)?;
    expect(selected, "selected", &[DType::I32], Some(&[tokens, TOPK]))?;
    if let Some(selected_scores) = selected_scores {
        expect(
            selected_scores,
            "selected_scores",
            &[DType::F32],
            Some(&[tokens, TOPK]),
        )?;
    }
    if role == IndexRole::Reindex && inputs.group == TileGroup::Prefill {
        candle_core::bail!("dsv41 idx: a Reindex layer scores one token per tile");
    }
    let device = inputs.iq.device();
    let gather = role == IndexRole::Reindex;
    let stride = if gather {
        CAND_BLOCKS * CAND_BLOCK
    } else {
        scratch.stride
    };
    let effective_stride = max_visible.map_or(stride, |v| v.min(stride));
    let hier_cand = role == IndexRole::CandidateSource && effective_stride >= HIER_TOPK_MIN_STRIDE;
    let hier_full = role == IndexRole::Full && effective_stride >= HIER_TOPK_MIN_STRIDE;
    let want_blocks = role == IndexRole::CandidateSource || hier_full;
    let candidates = match candidates.filter(|_| gather || role == IndexRole::CandidateSource) {
        Some(candidates) => expect(
            candidates,
            "cand",
            &[DType::I32],
            Some(&[tokens, CAND_BLOCKS]),
        )?,
        None => scratch.candidates(),
    };
    let score = IndexScoreArgs {
        iq: ptr(inputs.iq, "iq")?,
        w: ptr(inputs.w, "w")?,
        kcache: ptr(inputs.kcache, "kcache")?,
        pos: ptr(inputs.meta.pos, "pos")?,
        slot: ptr(inputs.meta.slot, "slot")?,
        cand: if gather { ptr(candidates, "cand")? } else { 0 },
        scores: ptr(
            if gather {
                &scratch.cand_scores
            } else {
                &scratch.scores
            },
            "scores",
        )?,
        lengths: ptr(
            if gather {
                &scratch.cand_lengths
            } else {
                &scratch.lengths
            },
            "lengths",
        )?,
        block_scores: if want_blocks {
            ptr(&scratch.block_scores, "block_scores")?
        } else {
            0
        },
        block_lengths: if want_blocks {
            ptr(&scratch.block_lengths, "block_lengths")?
        } else {
            0
        },
        w_scale: INDEX_SCORE_SCALE,
        tokens: tokens as i32,
        w_dtype,
        ratio: inputs.ratio.get(),
        cap: cap as i32,
        stride: stride as i32,
        cand_blocks: CAND_BLOCKS as i32,
        group: inputs.group.tokens(),
        cache_packed,
        max_visible: max_visible.map_or(0, |v| v.min(i32::MAX as usize) as i32),
    };
    let tiles = stride.div_ceil(TILE_POSITIONS);
    if tiles > u16::MAX as usize {
        candle_core::bail!("dsv41 idx: a score row of {stride} positions is past the launch grid");
    }
    let s = stream(device)?;
    if selected_scores.is_some() {
        status("index_score_dcp", unsafe {
            ffi::mistralrs_v100_dsv41_index_score_dcp(&score, dcp_size as i32, dcp_rank as i32, s)
        })?;
    } else {
        status("index_score", unsafe {
            ffi::mistralrs_v100_dsv41_index_score(&score, s)
        })?;
    }
    let selected_ptr = ptr(selected, "selected")?;
    let selected_scores_ptr = match selected_scores {
        Some(t) => ptr(t, "selected_scores")? as *mut f32,
        None => std::ptr::null_mut(),
    };
    let block_stride = scratch.stride.div_ceil(CAND_BLOCK);
    let max_block_vis = max_visible.map(|v| v.min(scratch.stride).div_ceil(CAND_BLOCK));
    if hier_cand || hier_full {
        let (k_blocks, block_out_ptr) = if hier_cand {
            (CAND_BLOCKS, ptr(candidates, "cand")?)
        } else {
            (FULL_BLOCK_TOPK, ptr(&scratch.cand_scores, "cand_scores")?)
        };
        let (block_work, block_splits) =
            split_work_launch_for_k(tokens, block_stride, max_block_vis, k_blocks, scratch)?;
        launch_topk(
            &TopkArgs {
                scores: score.block_scores,
                lengths: score.block_lengths,
                block_map: 0,
                selected: block_out_ptr,
                work: block_work,
                tokens: tokens as i32,
                stride: block_stride as i32,
                k: k_blocks as i32,
                map_stride: 0,
                splits: block_splits,
            },
            device,
        )?;
        launch_topk_from_blocks(
            &TopkArgs {
                scores: score.scores,
                lengths: score.lengths,
                block_map: block_out_ptr,
                selected: selected_ptr,
                work: 0,
                tokens: tokens as i32,
                stride: stride as i32,
                k: TOPK as i32,
                map_stride: k_blocks as i32,
                splits: 0,
            },
            k_blocks as i32,
            selected_scores_ptr,
            device,
        )?;
    } else {
        let (work, splits) = split_work_launch(tokens, stride, max_visible, scratch)?;
        let topk_args = TopkArgs {
            scores: score.scores,
            lengths: score.lengths,
            block_map: score.cand,
            selected: selected_ptr,
            work,
            tokens: tokens as i32,
            stride: stride as i32,
            k: TOPK as i32,
            map_stride: if gather { CAND_BLOCKS as i32 } else { 0 },
            splits,
        };
        if selected_scores.is_some() {
            launch_topk_with_scores(&topk_args, selected_scores_ptr, device)?;
        } else {
            launch_topk(&topk_args, device)?;
        }
        if role == IndexRole::CandidateSource {
            let (block_work, block_splits) =
                split_work_launch_for_k(tokens, block_stride, max_block_vis, CAND_BLOCKS, scratch)?;
            launch_topk(
                &TopkArgs {
                    scores: score.block_scores,
                    lengths: score.block_lengths,
                    block_map: 0,
                    selected: ptr(candidates, "cand")?,
                    work: block_work,
                    tokens: tokens as i32,
                    stride: block_stride as i32,
                    k: CAND_BLOCKS as i32,
                    map_stride: 0,
                    splits: block_splits,
                },
                device,
            )?;
        }
    }
    Ok(())
}

pub(crate) fn index_select_with_bounds(
    role: IndexRole,
    inputs: &IndexInputs<'_>,
    scratch: &IndexScratch,
    selected: &Tensor,
    candidates: Option<&Tensor>,
    max_visible: Option<usize>,
) -> Result<()> {
    index_select_impl(
        role,
        inputs,
        scratch,
        selected,
        None,
        candidates,
        max_visible,
        1,
        0,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn index_select_dcp(
    role: IndexRole,
    inputs: &IndexInputs<'_>,
    scratch: &IndexScratch,
    selected: &Tensor,
    selected_scores: &Tensor,
    candidates: Option<&Tensor>,
    max_visible: Option<usize>,
    dcp_size: usize,
    dcp_rank: usize,
) -> Result<()> {
    index_select_impl(
        role,
        inputs,
        scratch,
        selected,
        Some(selected_scores),
        candidates,
        max_visible,
        dcp_size,
        dcp_rank,
    )
}

pub fn dcp2_topk_merge(
    idx_local: &Tensor,
    scores_local: &Tensor,
    idx_remote: &Tensor,
    scores_remote: &Tensor,
    out_local_filtered: &Tensor,
    dcp_rank: usize,
) -> Result<()> {
    let (tokens, k) = expect(idx_local, "idx_local", &[DType::I32], None)?.dims2()?;
    expect(
        scores_local,
        "scores_local",
        &[DType::F32],
        Some(&[tokens, k]),
    )?;
    expect(idx_remote, "idx_remote", &[DType::I32], Some(&[tokens, k]))?;
    expect(
        scores_remote,
        "scores_remote",
        &[DType::F32],
        Some(&[tokens, k]),
    )?;
    expect(
        out_local_filtered,
        "out_local_filtered",
        &[DType::I32],
        Some(&[tokens, k]),
    )?;
    status("dcp2_topk_merge", unsafe {
        ffi::mistralrs_v100_dsv41_dcp2_topk_merge(
            ptr(idx_local, "idx_local")? as *const i32,
            ptr(scores_local, "scores_local")? as *const f32,
            ptr(idx_remote, "idx_remote")? as *const i32,
            ptr(scores_remote, "scores_remote")? as *const f32,
            ptr(out_local_filtered, "out_local_filtered")? as *mut i32,
            tokens as i32,
            k as i32,
            dcp_rank as i32,
            stream(idx_local.device())?,
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const CONTEXT_16K: usize = 16_384;
    const CONTEXT_33K: usize = 33_792;
    const SIX_ROWS: usize = 6;
    const EIGHT_ROWS: usize = 8;
    const SHORT_SOURCE_STRIDE: usize = 4097;

    #[test]
    fn direct_candidate_rows_match_serial_after_interleaving() -> Result<()> {
        const BOUNDARY: usize = 160;
        let device = Device::new_cuda(0)?;
        let positions = [
            Tensor::from_vec(vec![BOUNDARY as i32], 1, &device)?,
            Tensor::from_vec(vec![(BOUNDARY - 1) as i32], 1, &device)?,
        ];
        let slot = Tensor::zeros(1, DType::I32, &device)?;
        let iq = Tensor::zeros((1, INDEX_HEADS, INDEX_DIM), DType::F16, &device)?;
        let w = Tensor::ones((1, INDEX_HEADS), DType::F32, &device)?;
        let keys = Tensor::zeros((1, BOUNDARY + 1, INDEX_DIM), DType::F16, &device)?;
        let scratch = IndexScratch::new(&device, 1, BOUNDARY + 1)?;
        let selected = Tensor::zeros((1, TOPK), DType::I32, &device)?;
        let candidates = [
            Tensor::zeros((1, CAND_BLOCKS), DType::I32, &device)?,
            Tensor::zeros((1, CAND_BLOCKS), DType::I32, &device)?,
        ];
        let inputs = positions.each_ref().map(|pos| IndexInputs {
            iq: &iq,
            w: &w,
            kcache: &keys,
            meta: TokenMeta { pos, slot: &slot },
            ratio: Ratio::One,
            group: TileGroup::Decode,
        });
        let mut serial_candidates = Vec::new();
        let mut serial_selected = Vec::new();
        for input in &inputs {
            index_select(IndexRole::CandidateSource, input, &scratch, &selected)?;
            serial_candidates.push(scratch.candidates().flatten_all()?.to_vec1::<i32>()?);
            index_select(IndexRole::Reindex, input, &scratch, &selected)?;
            serial_selected.push(selected.flatten_all()?.to_vec1::<i32>()?);
        }
        assert!(serial_selected[0].contains(&(BOUNDARY as i32)));
        assert!(!serial_selected[1].contains(&(BOUNDARY as i32)));

        for (input, candidates) in inputs.iter().zip(&candidates) {
            index_select_with_candidates(
                IndexRole::CandidateSource,
                input,
                &scratch,
                &selected,
                Some(candidates),
            )?;
        }
        for (lane, (input, candidates)) in inputs.iter().zip(&candidates).enumerate() {
            assert_eq!(
                candidates.flatten_all()?.to_vec1::<i32>()?,
                serial_candidates[lane]
            );
            index_select_with_candidates(
                IndexRole::Reindex,
                input,
                &scratch,
                &selected,
                Some(candidates),
            )?;
            assert_eq!(
                selected.flatten_all()?.to_vec1::<i32>()?,
                serial_selected[lane]
            );
        }
        assert_eq!(
            scratch.candidates().flatten_all()?.to_vec1::<i32>()?,
            serial_candidates[1]
        );
        Ok(())
    }

    #[test]
    fn packed_index_keys_preserve_half_values_scores_and_selections() -> Result<()> {
        use crate::models::deepseek41::state::unpack_index_k_rows;

        const CONTEXT: usize = 2048;
        const ROWS: usize = 4;
        let device = Device::new_cuda(0)?;
        let ratio = Ratio::Two;
        let cap = CONTEXT / 2;
        let rope = RopeTable::from_inv_freq(&device, &[0.01; ROPE_PAIRS], CONTEXT)?;
        let positions = Tensor::arange(0i32, CONTEXT as i32, &device)?;
        let slots = Tensor::zeros(CONTEXT, DType::I32, &device)?;
        let scales = [2f32.powi(-24), 2f32.powi(-14), 0.25, 2.0];
        let norm = Tensor::from_vec(
            (0..INDEX_DIM).map(|c| scales[c / 32]).collect::<Vec<_>>(),
            INDEX_DIM,
            &device,
        )?;
        let keys = Tensor::from_vec(
            (0..CONTEXT * INDEX_DIM)
                .map(|i| ((71 * i + i / INDEX_DIM) % 53) as f32 - 26.0)
                .collect::<Vec<_>>(),
            (CONTEXT, INDEX_DIM),
            &device,
        )?;
        let half = Tensor::zeros((1, cap, INDEX_DIM), DType::F16, &device)?;
        let packed = Tensor::zeros((1, cap, PACKED_INDEX_DIM), DType::U8, &device)?;
        for cache in [&half, &packed] {
            index_k_finish(
                &keys,
                &norm,
                &rope,
                TokenMeta {
                    pos: &positions,
                    slot: &slots,
                },
                cache,
                ratio,
                1e-20,
            )?;
        }
        let half_bits = |tensor: &Tensor| -> Result<Vec<u16>> {
            Ok(tensor
                .flatten_all()?
                .to_vec1::<half::f16>()?
                .into_iter()
                .map(half::f16::to_bits)
                .collect())
        };
        assert_eq!(
            half_bits(&half)?,
            half_bits(&unpack_index_k_rows(&packed.squeeze(0)?)?)?
        );

        let positions = positions.narrow(0, CONTEXT - ROWS, ROWS)?;
        let slots = slots.narrow(0, CONTEXT - ROWS, ROWS)?;
        let iq = Tensor::from_vec(
            (0..ROWS * INDEX_HEADS * INDEX_DIM)
                .map(|i| half::f16::from_f32((i % 17) as f32 - 8.0))
                .collect::<Vec<_>>(),
            (ROWS, INDEX_HEADS, INDEX_DIM),
            &device,
        )?;
        let w = Tensor::ones((ROWS, INDEX_HEADS), DType::F32, &device)?;
        let scratch = [
            IndexScratch::new(&device, ROWS, cap)?,
            IndexScratch::new(&device, ROWS, cap)?,
        ];
        let selected = [
            Tensor::zeros((ROWS, TOPK), DType::I32, &device)?,
            Tensor::zeros((ROWS, TOPK), DType::I32, &device)?,
        ];
        let score_bits = |tensor: &Tensor| -> Result<Vec<u32>> {
            Ok(tensor
                .flatten_all()?
                .to_vec1::<f32>()?
                .into_iter()
                .map(f32::to_bits)
                .collect())
        };
        for (role, group) in [
            (IndexRole::Full, TileGroup::Decode),
            (IndexRole::CandidateSource, TileGroup::Prefill),
            (IndexRole::Reindex, TileGroup::Decode),
        ] {
            for (layout, cache) in [&half, &packed].into_iter().enumerate() {
                index_select(
                    role,
                    &IndexInputs {
                        iq: &iq,
                        w: &w,
                        kcache: cache,
                        meta: TokenMeta {
                            pos: &positions,
                            slot: &slots,
                        },
                        ratio,
                        group,
                    },
                    &scratch[layout],
                    &selected[layout],
                )?;
            }
            let score = |scratch: &IndexScratch| {
                if role == IndexRole::Reindex {
                    scratch.cand_scores.clone()
                } else {
                    scratch.scores.clone()
                }
            };
            assert_eq!(
                score_bits(&score(&scratch[0]))?,
                score_bits(&score(&scratch[1]))?
            );
            assert_eq!(selected[0].to_vec2::<i32>()?, selected[1].to_vec2::<i32>()?);
            if role == IndexRole::CandidateSource {
                assert_eq!(
                    scratch[0].candidates().to_vec2::<i32>()?,
                    scratch[1].candidates().to_vec2::<i32>()?
                );
            }
        }
        Ok(())
    }

    fn reindex_eager(context: usize, tokens: usize) -> Result<()> {
        let device = Device::new_cuda(0)?;
        let stride = context + 1;
        let mut scratch = IndexScratch::new(&device, SPLIT_MAX_TOKENS, stride)?;
        assert_eq!(
            plan_topk(tokens, CAND_BLOCKS * CAND_BLOCK),
            TopkPlan::Split { splits: 2 }
        );
        assert!(scratch.split_work.is_some());
        let candidate_count = TOPK.div_ceil(CAND_BLOCK);
        let mut candidates = vec![-1i32; tokens * CAND_BLOCKS];
        for row in candidates.chunks_mut(CAND_BLOCKS) {
            for (block, value) in row.iter_mut().take(candidate_count).enumerate() {
                *value = block as i32;
            }
        }
        scratch.cand = Tensor::from_vec(candidates, (tokens, CAND_BLOCKS), &device)?;
        let iq = Tensor::zeros((tokens, INDEX_HEADS, INDEX_DIM), DType::F16, &device)?;
        let weights = Tensor::ones((tokens, INDEX_HEADS), DType::F32, &device)?;
        let keys = Tensor::zeros((1, stride, INDEX_DIM), DType::F16, &device)?;
        let positions = Tensor::from_vec(vec![context as i32; tokens], tokens, &device)?;
        let slots = Tensor::zeros(tokens, DType::I32, &device)?;
        let selected = Tensor::zeros((tokens, TOPK), DType::I32, &device)?;
        index_select(
            IndexRole::Reindex,
            &IndexInputs {
                iq: &iq,
                w: &weights,
                kcache: &keys,
                meta: TokenMeta {
                    pos: &positions,
                    slot: &slots,
                },
                ratio: Ratio::One,
                group: TileGroup::Decode,
            },
            &scratch,
            &selected,
        )?;
        device.synchronize()?;
        let got = selected.flatten_all()?.to_vec1::<i32>()?;
        let expected: Vec<i32> = (0..TOPK as i32).cycle().take(tokens * TOPK).collect();
        assert_eq!(got, expected);
        Ok(())
    }

    #[test]
    fn reindex_short_source_preserves_single_plan() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let scratch = IndexScratch::new(&device, SPLIT_MAX_TOKENS, SHORT_SOURCE_STRIDE)?;
        assert!(scratch.split_work.is_none());
        Ok(())
    }

    #[test]
    fn reindex_six_rows_at_16k() -> Result<()> {
        reindex_eager(CONTEXT_16K, SIX_ROWS)
    }

    #[test]
    fn reindex_eight_rows_at_16k() -> Result<()> {
        reindex_eager(CONTEXT_16K, EIGHT_ROWS)
    }

    #[test]
    fn reindex_six_rows_at_33k() -> Result<()> {
        reindex_eager(CONTEXT_33K, SIX_ROWS)
    }

    #[test]
    fn reindex_eight_rows_at_33k() -> Result<()> {
        reindex_eager(CONTEXT_33K, EIGHT_ROWS)
    }

    #[test]
    fn raw_topk_smem_split_and_from_blocks_handle_signed_zero_and_ties() -> Result<()> {
        const NEG_ZERO_BITS: u32 = 0x8000_0000;
        let device = Device::new_cuda(0)?;
        let s = stream(&device)?;
        for (stride, k, splits) in [
            (8_192usize, TOPK, 0i32),
            (16_384, TOPK, 0),
            (16_384, CAND_BLOCKS, 0),
            (32_768, TOPK, 4),
            (32_768, FULL_BLOCK_TOPK, 4),
            (32_768, CAND_BLOCKS, 4),
        ] {
            let tokens = 4usize;
            let mut host_scores = vec![0.0f32; tokens * stride];
            let mut lengths = vec![0i32; tokens];
            for (t, row) in host_scores.chunks_exact_mut(stride).enumerate() {
                let len = match t {
                    0 => 0,
                    1 => 203.min(stride),
                    2 => stride - 3,
                    _ => stride,
                };
                lengths[t] = len as i32;
                for (i, v) in row.iter_mut().enumerate().take(len) {
                    *v = match t {
                        1 => {
                            if i % 2 == 0 {
                                f32::from_bits(NEG_ZERO_BITS)
                            } else {
                                0.0
                            }
                        }
                        2 => {
                            if i % 257 == 0 {
                                3.5
                            } else if i % 3 == 0 {
                                f32::from_bits(NEG_ZERO_BITS)
                            } else if i % 3 == 1 {
                                0.0
                            } else {
                                -1.25
                            }
                        }
                        _ => {
                            if i >= len - 5 {
                                f32::INFINITY
                            } else if i % 17 == 0 {
                                f32::from_bits(NEG_ZERO_BITS)
                            } else if i % 5 == 0 {
                                -0.5
                            } else {
                                0.0
                            }
                        }
                    };
                }
            }
            let d_scores = Tensor::from_vec(host_scores.clone(), (tokens, stride), &device)?;
            let d_lengths = Tensor::from_vec(lengths.clone(), tokens, &device)?;
            let d_sel = Tensor::zeros((tokens, k), DType::I32, &device)?;
            let d_sel_scores = Tensor::zeros((tokens, k), DType::F32, &device)?;
            let work = (splits > 1)
                .then(|| {
                    Tensor::zeros(
                        tokens * splits as usize * SPLIT_ENTRY_WORDS * k,
                        DType::U32,
                        &device,
                    )
                })
                .transpose()?;
            let args = TopkArgs {
                scores: ptr(&d_scores, "scores")?,
                lengths: ptr(&d_lengths, "lengths")?,
                block_map: 0,
                selected: ptr(&d_sel, "selected")?,
                work: work.as_ref().map_or(Ok(0), |w| ptr(w, "work"))?,
                tokens: tokens as i32,
                stride: stride as i32,
                k: k as i32,
                map_stride: 0,
                splits,
            };
            status("topk", unsafe { ffi::mistralrs_v100_dsv41_topk(&args, s) })?;
            let got = d_sel.to_vec2::<i32>()?;
            for t in 0..tokens {
                let len = lengths[t] as usize;
                let row = &host_scores[t * stride..t * stride + len];
                assert_eq!(
                    got[t],
                    reference::topk(row, k),
                    "stride={stride} k={k} t={t}"
                );
            }
            if k <= TOPK {
                status("topk_with_scores", unsafe {
                    ffi::mistralrs_v100_dsv41_topk_with_scores(
                        &args,
                        ptr(&d_sel_scores, "sel_scores")? as *mut f32,
                        s,
                    )
                })?;
                let got_idx = d_sel.to_vec2::<i32>()?;
                let got_sc = d_sel_scores.to_vec2::<f32>()?;
                for t in 0..tokens {
                    let len = lengths[t] as usize;
                    let row = &host_scores[t * stride..t * stride + len];
                    let want = reference::topk(row, k);
                    assert_eq!(got_idx[t], want);
                    for (slot, &idx) in want.iter().enumerate() {
                        let want_bits = if idx < 0 {
                            f32::NEG_INFINITY.to_bits()
                        } else {
                            row[idx as usize].to_bits()
                        };
                        assert_eq!(
                            got_sc[t][slot].to_bits(),
                            want_bits,
                            "score bits stride={stride} k={k} t={t} slot={slot}"
                        );
                    }
                }
            }
        }

        let stride = 32_768usize;
        let tokens = 4usize;
        let mut host_scores = vec![0.0f32; tokens * stride];
        let mut lengths = vec![0i32; tokens];
        for (t, row) in host_scores.chunks_exact_mut(stride).enumerate() {
            let len = match t {
                0 => 0,
                1 => 203,
                2 => 4_109,
                _ => stride - 5,
            };
            lengths[t] = len as i32;
            for (i, v) in row.iter_mut().enumerate().take(len) {
                *v = if i % 3 == 0 {
                    f32::from_bits(NEG_ZERO_BITS)
                } else if i % 5 == 0 {
                    2.0
                } else {
                    0.0
                };
            }
        }
        let d_scores = Tensor::from_vec(host_scores.clone(), (tokens, stride), &device)?;
        let d_lengths = Tensor::from_vec(lengths.clone(), tokens, &device)?;
        for max_blocks in [FULL_BLOCK_TOPK, CAND_BLOCKS] {
            let mut block_map = vec![-1i32; tokens * max_blocks];
            for t in 0..tokens {
                let len = lengths[t] as usize;
                if len > 0 {
                    let bs = reference::block_scores(&host_scores[t * stride..t * stride + len]);
                    let picks = reference::topk(&bs, max_blocks);
                    block_map[t * max_blocks..(t + 1) * max_blocks].copy_from_slice(&picks);
                }
            }
            let d_map = Tensor::from_vec(block_map, (tokens, max_blocks), &device)?;
            let d_sel = Tensor::zeros((tokens, TOPK), DType::I32, &device)?;
            let d_sel_scores = Tensor::zeros((tokens, TOPK), DType::F32, &device)?;
            let args = TopkArgs {
                scores: ptr(&d_scores, "scores")?,
                lengths: ptr(&d_lengths, "lengths")?,
                block_map: ptr(&d_map, "block_map")?,
                selected: ptr(&d_sel, "selected")?,
                work: 0,
                tokens: tokens as i32,
                stride: stride as i32,
                k: TOPK as i32,
                map_stride: max_blocks as i32,
                splits: 0,
            };
            status("topk_from_blocks", unsafe {
                ffi::mistralrs_v100_dsv41_topk_from_blocks(
                    &args,
                    max_blocks as i32,
                    ptr(&d_sel_scores, "sel_scores")? as *mut f32,
                    s,
                )
            })?;
            let got_idx = d_sel.to_vec2::<i32>()?;
            let got_sc = d_sel_scores.to_vec2::<f32>()?;
            for t in 0..tokens {
                let len = lengths[t] as usize;
                let row = &host_scores[t * stride..t * stride + len];
                let want = reference::topk(row, TOPK);
                assert_eq!(
                    got_idx[t], want,
                    "from_blocks max_blocks={max_blocks} t={t}"
                );
                for (slot, &idx) in want.iter().enumerate() {
                    let want_bits = if idx < 0 {
                        f32::NEG_INFINITY.to_bits()
                    } else {
                        row[idx as usize].to_bits()
                    };
                    assert_eq!(got_sc[t][slot].to_bits(), want_bits);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn dcp2_split_and_hierarchical_topk_merge_match_reference() -> Result<()> {
        let device = Device::new_cuda(0)?;
        for (stride, tokens, role) in [
            (24_576usize, 2usize, IndexRole::Full),
            (32_768, 2, IndexRole::Full),
            (32_768, 2, IndexRole::CandidateSource),
        ] {
            let iq = Tensor::from_vec(
                (0..tokens * INDEX_HEADS * INDEX_DIM)
                    .map(|i| half::f16::from_f32(((i % 13) as f32) - 6.0))
                    .collect::<Vec<_>>(),
                (tokens, INDEX_HEADS, INDEX_DIM),
                &device,
            )?;
            let w = Tensor::ones((tokens, INDEX_HEADS), DType::F32, &device)?;
            let full_keys = Tensor::from_vec(
                (0..stride * INDEX_DIM)
                    .map(|i| half::f16::from_f32((((i / INDEX_DIM + i) % 19) as f32) - 9.0))
                    .collect::<Vec<_>>(),
                (1, stride, INDEX_DIM),
                &device,
            )?;
            let pos = Tensor::from_vec(
                (0..tokens)
                    .map(|t| (stride - 1 - t * 3) as i32)
                    .collect::<Vec<_>>(),
                tokens,
                &device,
            )?;
            let slot = Tensor::zeros(tokens, DType::I32, &device)?;
            let full_scratch = IndexScratch::new(&device, tokens, stride)?;
            let full_sel = Tensor::zeros((tokens, TOPK), DType::I32, &device)?;
            index_select_with_bounds(
                role,
                &IndexInputs {
                    iq: &iq,
                    w: &w,
                    kcache: &full_keys,
                    meta: TokenMeta {
                        pos: &pos,
                        slot: &slot,
                    },
                    ratio: Ratio::One,
                    group: TileGroup::Decode,
                },
                &full_scratch,
                &full_sel,
                None,
                None,
            )?;
            let full_host = full_sel.to_vec2::<i32>()?;

            let mut rank_keys = Vec::new();
            let mut rank_sel = Vec::new();
            let mut rank_sc = Vec::new();
            let half_stride = stride.div_ceil(2) + CAND_BLOCK;
            let keys_host = full_keys.flatten_all()?.to_vec1::<half::f16>()?;
            for dcp_rank in 0..2 {
                let mut local_keys = Vec::new();
                for (blk, chunk) in keys_host.chunks(CAND_BLOCK * INDEX_DIM).enumerate() {
                    if blk % 2 == dcp_rank {
                        local_keys.extend_from_slice(chunk);
                    }
                }
                local_keys.resize(half_stride * INDEX_DIM, half::f16::ZERO);
                let dk = Tensor::from_vec(local_keys, (1, half_stride, INDEX_DIM), &device)?;
                let sc = IndexScratch::new(&device, tokens, half_stride)?;
                let sel = Tensor::zeros((tokens, TOPK), DType::I32, &device)?;
                let scores = Tensor::zeros((tokens, TOPK), DType::F32, &device)?;
                index_select_dcp(
                    role,
                    &IndexInputs {
                        iq: &iq,
                        w: &w,
                        kcache: &dk,
                        meta: TokenMeta {
                            pos: &pos,
                            slot: &slot,
                        },
                        ratio: Ratio::One,
                        group: TileGroup::Decode,
                    },
                    &sc,
                    &sel,
                    &scores,
                    None,
                    None,
                    2,
                    dcp_rank,
                )?;
                rank_keys.push(dk);
                rank_sel.push(sel);
                rank_sc.push(scores);
            }
            let _keep = &rank_keys;
            let mut merged_global = vec![Vec::new(); tokens];
            for dcp_rank in 0..2 {
                let filtered = Tensor::zeros((tokens, TOPK), DType::I32, &device)?;
                dcp2_topk_merge(
                    &rank_sel[dcp_rank],
                    &rank_sc[dcp_rank],
                    &rank_sel[dcp_rank ^ 1],
                    &rank_sc[dcp_rank ^ 1],
                    &filtered,
                    dcp_rank,
                )?;
                let rows = filtered.to_vec2::<i32>()?;
                for t in 0..tokens {
                    for &loc in &rows[t] {
                        if loc >= 0 {
                            let blk = loc as usize / CAND_BLOCK;
                            let g =
                                ((blk << 1) + dcp_rank) * CAND_BLOCK + (loc as usize % CAND_BLOCK);
                            merged_global[t].push(g as i32);
                        }
                    }
                }
            }
            for t in 0..tokens {
                merged_global[t].sort_unstable();
                assert_eq!(
                    merged_global[t], full_host[t],
                    "stride={stride} role={role:?} t={t}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn mma884_packed_prefill_and_reindex_match_half_cache() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let cap = 32_768usize;
        let rope = RopeTable::from_inv_freq(&device, &[0.01; ROPE_PAIRS], cap)?;
        let k_pos = Tensor::arange(0i32, cap as i32, &device)?;
        let k_slots = Tensor::zeros(cap, DType::I32, &device)?;
        let norm = Tensor::ones(INDEX_DIM, DType::F32, &device)?;
        let raw_keys = Tensor::from_vec(
            (0..cap * INDEX_DIM)
                .map(|i| (((37 * i + i / INDEX_DIM) % 41) as f32) - 20.0)
                .collect::<Vec<_>>(),
            (cap, INDEX_DIM),
            &device,
        )?;
        let half = Tensor::zeros((1, cap, INDEX_DIM), DType::F16, &device)?;
        let packed = Tensor::zeros((1, cap, PACKED_INDEX_DIM), DType::U8, &device)?;
        for cache in [&half, &packed] {
            index_k_finish(
                &raw_keys,
                &norm,
                &rope,
                TokenMeta {
                    pos: &k_pos,
                    slot: &k_slots,
                },
                cache,
                Ratio::One,
                1e-20,
            )?;
        }
        for tokens in [1usize, 8, 65] {
            let iq = Tensor::from_vec(
                (0..tokens * INDEX_HEADS * INDEX_DIM)
                    .map(|i| half::f16::from_f32(((i % 15) as f32) - 7.0))
                    .collect::<Vec<_>>(),
                (tokens, INDEX_HEADS, INDEX_DIM),
                &device,
            )?;
            let w = Tensor::ones((tokens, INDEX_HEADS), DType::F32, &device)?;
            let pos = Tensor::from_vec(
                (0..tokens)
                    .map(|t| (cap - 1 - t) as i32)
                    .collect::<Vec<_>>(),
                tokens,
                &device,
            )?;
            let slot = Tensor::zeros(tokens, DType::I32, &device)?;
            let scratch = [
                IndexScratch::new(&device, tokens, cap)?,
                IndexScratch::new(&device, tokens, cap)?,
            ];
            let selected = [
                Tensor::zeros((tokens, TOPK), DType::I32, &device)?,
                Tensor::zeros((tokens, TOPK), DType::I32, &device)?,
            ];
            for role in [IndexRole::CandidateSource, IndexRole::Reindex] {
                for (layout, cache) in [&half, &packed].into_iter().enumerate() {
                    index_select(
                        role,
                        &IndexInputs {
                            iq: &iq,
                            w: &w,
                            kcache: cache,
                            meta: TokenMeta {
                                pos: &pos,
                                slot: &slot,
                            },
                            ratio: Ratio::One,
                            group: TileGroup::Decode,
                        },
                        &scratch[layout],
                        &selected[layout],
                    )?;
                }
                assert_eq!(selected[0].to_vec2::<i32>()?, selected[1].to_vec2::<i32>()?);
            }
        }
        Ok(())
    }
}
