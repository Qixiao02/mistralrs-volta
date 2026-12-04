//! Grouped sparse QSA attention for later prompt chunks on SM70: adjacent queries read the union of their selected
//! 4-key blocks once; see `src/cuda/v100/qsa_grouped.cu`.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

use candle_core::{DType, Device, Result, Tensor};

use crate::cuda::qwen4_exp::dev_ptr;
use crate::paged_attention::QsaPagedChunkRead;

// q, k and v move in 16-byte vectors of 8 f16 lanes.
const F16_PER_VECTOR: usize = 8;
// A query-count cap lets smaller tiles be measured without changing the default geometry.
const SG_QUERIES_ENV: &str = "MISTRALRS_V100_QSA_SG_QUERIES";
const SG_QUERY_LIMITS: [usize; 3] = [2, 4, 8];
const INT8_DIRECT_MAX_QUERY_TOKENS: usize = 1024;
const INT8_DIRECT_MIN_KV_RATIO: usize = 6;

fn sg_query_limit() -> Result<Option<usize>> {
    static QUERIES: OnceLock<std::result::Result<Option<usize>, String>> = OnceLock::new();
    QUERIES
        .get_or_init(|| match std::env::var(SG_QUERIES_ENV) {
            Err(std::env::VarError::NotPresent) => Ok(None),
            Ok(value) => value
                .parse::<usize>()
                .ok()
                .filter(|queries| SG_QUERY_LIMITS.contains(queries))
                .map(Some)
                .ok_or_else(|| format!("{SG_QUERIES_ENV} must be 2, 4 or 8")),
            Err(error) => Err(error.to_string()),
        })
        .clone()
        .map_err(candle_core::Error::msg)
}

/// Keeps each later prompt chunk's k/v in a dense `[kv_len, kv_heads, 256]` f16 pair so the grouped kernel reads
/// it directly and no per-chunk page gather runs. Experimental and off by default: `=1` enables it, anything
/// else gathers every time (kept opt-in because a GPU-side hang was observed under experimental staging).
const SG_STAGING_ENV: &str = "MISTRALRS_V100_QSA_SG_STAGING";

static SG_STAGING: OnceLock<bool> = OnceLock::new();

fn sg_staging_enabled() -> bool {
    *SG_STAGING.get_or_init(|| std::env::var(SG_STAGING_ENV).as_deref() == Ok("1"))
}

/// Whether the dense staging path may be used at all, so the caller never reads the slot mapping for nothing.
pub(crate) fn sg_staging_usable() -> bool {
    sg_staging_enabled()
}

/// Smallest f16 k/v pair the staging buffers start at: one 4Ki-token chunk of 12 layers stays cheap.
const SG_STAGING_MIN_ROWS: usize = 4096;
/// Largest dense pair the staging buffers ever allocate, per layer: 2 * `rows * kv_heads * 256 * 2` bytes.
const SG_STAGING_DEFAULT_MAX_ROWS: usize = 262_144;

/// Read once: an unreadable or absurd bound falls back to the default rather than to no bound at all.
fn sg_staging_max_rows() -> usize {
    static MAX_ROWS: OnceLock<usize> = OnceLock::new();
    *MAX_ROWS.get_or_init(|| {
        std::env::var("MISTRALRS_V100_QSA_SG_STAGING_MAX_ROWS")
            .ok()
            .and_then(|value| value.trim().parse::<usize>().ok())
            .filter(|&rows| rows >= SG_STAGING_MIN_ROWS)
            .unwrap_or(SG_STAGING_DEFAULT_MAX_ROWS)
    })
}

/// Read once: `=1` prints one line whenever the staged-chunk count doubles, so a chain log shows whether a
/// leg staged anything at all (counters tick once per layer and chunk).
const SG_STATS_ENV: &str = "MISTRALRS_V100_QSA_SG_STAGING_STATS";

fn sg_stats_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var(SG_STATS_ENV).as_deref() == Ok("1"))
}

/// Gates that turn a chunk away from staging: the names reach the once-only warning and the counters.
const SG_DECLINE_REASONS: [&str; 4] = ["slots", "pages", "shape", "too-long"];
const SG_DECLINE_SLOTS: usize = 0;
const SG_DECLINE_PAGES: usize = 1;
const SG_DECLINE_SHAPE: usize = 2;
const SG_DECLINE_TOO_LONG: usize = 3;

struct SgStats {
    staged: AtomicU64,
    gathered: AtomicU64,
    dropped: AtomicU64,
    declined: [AtomicU64; SG_DECLINE_REASONS.len()],
}

static SG_STATS: SgStats = SgStats {
    staged: AtomicU64::new(0),
    gathered: AtomicU64::new(0),
    dropped: AtomicU64::new(0),
    declined: [
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
    ],
};

impl SgStats {
    fn note_staged(&self) {
        let staged = self.staged.fetch_add(1, Ordering::Relaxed) + 1;
        if sg_stats_enabled() && staged.is_power_of_two() {
            let declined = SG_DECLINE_REASONS
                .iter()
                .zip(&self.declined)
                .map(|(name, count)| format!("{name}={}", count.load(Ordering::Relaxed)))
                .collect::<Vec<_>>()
                .join(" ");
            eprintln!(
                "v100 qsa sg staging: staged={staged} gathered={} dropped={} declined[{declined}]",
                self.gathered.load(Ordering::Relaxed),
                self.dropped.load(Ordering::Relaxed),
            );
        }
    }

    fn note_gathered(&self) {
        self.gathered.fetch_add(1, Ordering::Relaxed);
    }

    fn note_dropped(&self) {
        self.dropped.fetch_add(1, Ordering::Relaxed);
    }

    /// Once per reason per process: a chain log then says which gate closed, not how often it does.
    fn note_declined(&self, reason: usize, seq_len: usize, kv_len: usize) {
        self.declined[reason].fetch_add(1, Ordering::Relaxed);
        mistralrs_quant::v100_warn_fallback_once("qsa sg staging", kv_len, || {
            format!(
                "staging declined ({}) for a {seq_len}-row chunk over {kv_len} keys",
                SG_DECLINE_REASONS[reason]
            )
        });
    }
}

/// One chunk's claim to rows `[first_pos, first_pos + rows)` of a layer's dense staging buffer, checked
/// against the page table: `slot_mapping[u]` must address position `first_pos + u` through `block_table`,
/// and `blocks` keeps the physical block ids of `[0, first_pos + rows)` so the next chunk can show it
/// continues the same pages rather than a different sequence that happens to reuse the positions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StagingProof {
    pub first_pos: usize,
    pub rows: usize,
    block_size: usize,
    /// Block ids of positions `[0, first_pos + rows)`.
    blocks: Vec<u32>,
}

impl StagingProof {
    /// `None` when the slot mapping or page table cannot be read, when a slot does not address the position
    /// the paged metadata claims, or when the run leaves the row cap.
    pub(crate) fn new(
        slot_mapping: &Tensor,
        block_table: &Tensor,
        block_size: usize,
        first_pos: usize,
        rows: usize,
    ) -> Result<Option<Self>> {
        if rows == 0 || block_size == 0 {
            SG_STATS.note_declined(SG_DECLINE_SLOTS, rows, first_pos.saturating_add(rows));
            return Ok(None);
        }
        let Some(cover) = first_pos.checked_add(rows) else {
            SG_STATS.note_declined(SG_DECLINE_TOO_LONG, rows, first_pos);
            return Ok(None);
        };
        if cover > sg_staging_max_rows() {
            SG_STATS.note_declined(SG_DECLINE_TOO_LONG, rows, cover);
            return Ok(None);
        }
        let Some(slots) = read_slot_run(slot_mapping, rows)? else {
            SG_STATS.note_declined(SG_DECLINE_SLOTS, rows, cover);
            return Ok(None);
        };
        let Some(blocks) = read_block_ids(block_table, cover.div_ceil(block_size))? else {
            SG_STATS.note_declined(SG_DECLINE_PAGES, rows, cover);
            return Ok(None);
        };
        let addressed = slots.iter().enumerate().all(|(u, &slot)| {
            let pos = first_pos + u;
            let page = blocks[pos / block_size] as i64;
            slot == page * block_size as i64 + (pos % block_size) as i64
        });
        if !addressed {
            SG_STATS.note_declined(SG_DECLINE_PAGES, rows, cover);
            return Ok(None);
        }
        Ok(Some(Self {
            first_pos,
            rows,
            block_size,
            blocks,
        }))
    }
}

/// The chunk's `rows` slots as i64, from the packed `[tokens]` or the padded `[1, tokens]` mapping.
fn read_slot_run(slot_mapping: &Tensor, rows: usize) -> Result<Option<Vec<i64>>> {
    if slot_mapping.dtype() != DType::I64 {
        return Ok(None);
    }
    let flat = match slot_mapping.rank() {
        1 => slot_mapping.clone(),
        2 if slot_mapping.dim(0)? == 1 => slot_mapping.flatten_all()?,
        _ => return Ok(None),
    };
    if flat.dim(0)? < rows {
        return Ok(None);
    }
    Ok(Some(
        flat.narrow(0, 0, rows)?.contiguous()?.to_vec1::<i64>()?,
    ))
}

/// `count` physical block ids of the sequence's page table, in position order.
fn read_block_ids(block_table: &Tensor, count: usize) -> Result<Option<Vec<u32>>> {
    if count == 0 {
        return Ok(Some(Vec::new()));
    }
    let flat = block_table.flatten_all()?.contiguous()?;
    if flat.dim(0)? < count {
        return Ok(None);
    }
    let ids = flat.narrow(0, 0, count)?;
    Ok(Some(match ids.dtype() {
        DType::U32 => ids.to_vec1::<u32>()?,
        DType::I32 => ids
            .to_vec1::<i32>()?
            .into_iter()
            .map(|id| id as u32)
            .collect(),
        DType::I64 => ids
            .to_vec1::<i64>()?
            .into_iter()
            .map(|id| id as u32)
            .collect(),
        _ => return Ok(None),
    }))
}

/// Per-layer dense k/v of the sequence currently being prefilled, in position order. Rows are appended once
/// and re-read by every later chunk, and are never reused across sequences.
pub(crate) struct QsaStaging {
    state: Mutex<QsaStagingState>,
}

struct QsaStagingState {
    key: Option<Tensor>,
    value: Option<Tensor>,
    /// Rows `[0, rows)` hold positions `[0, rows)` of the cache they were read from.
    rows: usize,
    /// True only while `rows` is a checked continuation of the rows below it.
    fresh: bool,
    /// Pointers of the caches the rows came from: a re-allocated cache invalidates every staged row.
    key_ptr: u64,
    value_ptr: u64,
    /// Physical block ids of positions `[0, blocks.len())` as of the staging call: the fingerprint that
    /// separates this sequence's rows from another sequence that happens to fill the same positions.
    blocks: Vec<u32>,
    block_size: usize,
    /// Set by a call that staged rows; `finish_call` keeps the rows only when it is still set.
    staged_this_call: bool,
}

impl QsaStaging {
    pub(crate) fn empty() -> Self {
        Self {
            state: Mutex::new(QsaStagingState {
                key: None,
                value: None,
                rows: 0,
                fresh: false,
                key_ptr: 0,
                value_ptr: 0,
                blocks: Vec::new(),
                block_size: 0,
                staged_this_call: false,
            }),
        }
    }

    /// Opens one forward call: rows only survive it if the same call stages a chunk.
    pub(crate) fn begin_call(&self) {
        self.lock().staged_this_call = false;
    }

    /// Closes one forward call. `ok` is whether the call itself succeeded; rows survive only when it also
    /// staged them. Every other outcome (decode, first chunk, another sequence, an error) drops the rows,
    /// which is what keeps a later chunk that fills the same positions from reading another sequence's rows.
    pub(crate) fn finish_call(&self, ok: bool) {
        let mut state = self.lock();
        let staged = std::mem::take(&mut state.staged_this_call);
        if ok && staged {
            return;
        }
        if state.key.is_some() {
            SG_STATS.note_dropped();
        }
        state.reset();
    }

    /// Marks the buffers unusable when this layer served the chunk by another route: the paged cache has moved
    /// on, so the next chunk cannot be assumed to continue what is staged here.
    pub(crate) fn invalidate(&self) {
        self.lock().reset();
    }

    /// `[kv_len, kv_heads, head_dim]` f16 rows `[0, kv_len)` of the current sequence, or `None` when the
    /// buffers do not hold exactly those positions, including when this very call did not stage them.
    pub(crate) fn staged(&self, kv_len: usize) -> Option<(Tensor, Tensor)> {
        let state = self.lock();
        if !state.fresh || !state.staged_this_call || state.rows != kv_len {
            return None;
        }
        Some((state.key.clone()?, state.value.clone()?))
    }

    /// Brings the buffers to exactly `[0, kv_len)`: the chunk's `k`/`v` (`[tokens, kv_heads, head_dim]`) land
    /// at rows `[kv_len - tokens, kv_len)`, and the rows below them are kept only when `proof` shows they are
    /// this cache's rows for the same positions. Otherwise those rows are gathered out of the paged cache.
    /// `Ok(false)` means the buffers must not be trusted for `kv_len`: the caller takes the gather path and
    /// the rows are dropped.
    pub(crate) fn stage_chunk(
        &self,
        k: &Tensor,
        v: &Tensor,
        kv_len: usize,
        key_cache: &Tensor,
        value_cache: &Tensor,
        block_table: &Tensor,
        proof: &StagingProof,
    ) -> Result<bool> {
        let dev = k.device();
        if k.dtype() != DType::F16 || v.dtype() != DType::F16 || k.rank() != 3 || v.rank() != 3 {
            SG_STATS.note_declined(SG_DECLINE_SHAPE, proof.rows, kv_len);
            return Ok(false);
        }
        let (tokens, kv_heads, head_dim) = k.dims3()?;
        if v.dims3()? != (tokens, kv_heads, head_dim) || tokens != proof.rows {
            SG_STATS.note_declined(SG_DECLINE_SHAPE, tokens, kv_len);
            return Ok(false);
        }
        if kv_len != proof.first_pos + tokens || kv_len == 0 {
            SG_STATS.note_declined(SG_DECLINE_SHAPE, tokens, kv_len);
            return Ok(false);
        }
        let capacity = kv_len
            .checked_next_power_of_two()
            .unwrap_or(usize::MAX)
            .max(SG_STAGING_MIN_ROWS)
            .min(sg_staging_max_rows());
        if capacity < kv_len {
            SG_STATS.note_declined(SG_DECLINE_TOO_LONG, tokens, kv_len);
            self.lock().reset();
            return Ok(false);
        }
        let mut state = self.lock();
        // Pages of `[0, first_pos)`: the rows already staged, and the whole extent the fingerprint has to
        // cover; the pages this chunk adds are addressed by the chunk's own slots.
        let staged_pages = proof.first_pos.div_ceil(proof.block_size);
        // Reuse needs all four: the same buffers, the same cache, rows that stop exactly where this chunk
        // starts, and a page table whose blocks for `[0, first_pos)` are the ones already staged.
        let reuse = state.fresh
            && state.block_size == proof.block_size
            && state.key_ptr != 0
            && state.key_ptr == dev_ptr(key_cache).unwrap_or(0)
            && state.value_ptr == dev_ptr(value_cache).unwrap_or(0)
            && state.rows == proof.first_pos
            && state.blocks.len() >= staged_pages
            && state.blocks[..staged_pages] == proof.blocks[..staged_pages];
        if !reuse {
            state.reset();
        }
        if state.capacity() < kv_len {
            state.allocate(capacity, kv_heads, head_dim, dev)?;
        }
        if !reuse && proof.first_pos > 0 {
            let (prefix_k, prefix_v) =
                gather_prefix(key_cache, value_cache, block_table, proof.first_pos)?;
            state.copy_rows(0, proof.first_pos, &prefix_k, &prefix_v)?;
        }
        state.copy_rows(proof.first_pos, kv_len, k, v)?;
        state.rows = kv_len;
        state.fresh = true;
        state.key_ptr = dev_ptr(key_cache).unwrap_or(0);
        state.value_ptr = dev_ptr(value_cache).unwrap_or(0);
        state.blocks = proof.blocks.clone();
        state.block_size = proof.block_size;
        state.staged_this_call = true;
        SG_STATS.note_staged();
        Ok(true)
    }

    fn lock(&self) -> MutexGuard<'_, QsaStagingState> {
        self.state.lock().expect("QSA staging lock poisoned")
    }
}

impl QsaStagingState {
    fn capacity(&self) -> usize {
        match &self.key {
            Some(key) => key.dim(0).unwrap_or(0),
            None => 0,
        }
    }

    fn reset(&mut self) {
        self.key = None;
        self.value = None;
        self.rows = 0;
        self.fresh = false;
        self.key_ptr = 0;
        self.value_ptr = 0;
        self.blocks.clear();
        self.block_size = 0;
        self.staged_this_call = false;
    }

    fn allocate(
        &mut self,
        capacity: usize,
        kv_heads: usize,
        head_dim: usize,
        dev: &Device,
    ) -> Result<()> {
        let key = Tensor::zeros((capacity, kv_heads, head_dim), DType::F16, dev)?;
        let value = Tensor::zeros((capacity, kv_heads, head_dim), DType::F16, dev)?;
        if self.rows > 0 {
            let prefix_key = self.key.as_ref().expect("live QSA prefix requires keys");
            let prefix_value = self
                .value
                .as_ref()
                .expect("live QSA prefix requires values");
            key.slice_set(&prefix_key.narrow(0, 0, self.rows)?.contiguous()?, 0, 0)?;
            value.slice_set(&prefix_value.narrow(0, 0, self.rows)?.contiguous()?, 0, 0)?;
        }
        self.key = Some(key);
        self.value = Some(value);
        Ok(())
    }

    /// Copies `k`/`v` rows `[0, end - at)` into the buffers at `[at, end)`. Both buffers are dense whole
    /// tensors, so this is an in-place row write: `slice_set` over a contiguous source lowers to one
    /// device-to-device copy on the CUDA backend.
    fn copy_rows(&mut self, at: usize, end: usize, k: &Tensor, v: &Tensor) -> Result<()> {
        let rows = end
            .checked_sub(at)
            .ok_or_else(|| candle_core::Error::msg("QSA staging rows are out of order"))?;
        if rows == 0 {
            return Ok(());
        }
        let key = self
            .key
            .as_ref()
            .ok_or_else(|| candle_core::Error::msg("QSA staging key buffer is not allocated"))?;
        let value = self
            .value
            .as_ref()
            .ok_or_else(|| candle_core::Error::msg("QSA staging value buffer is not allocated"))?;
        key.slice_set(&k.narrow(0, 0, rows)?.contiguous()?, 0, at)?;
        value.slice_set(&v.narrow(0, 0, rows)?.contiguous()?, 0, at)?;
        Ok(())
    }
}

/// Paged rows `[0, rows)` of the sequence, as the dense rows the grouped kernel reads. The gather kernel
/// writes output row `token_id` out of the block holding `cu_seq_lens[batch] + token_id`, so its offsets must
/// start at zero: any other start asks the kernel for negative block-table slots for the rows below it.
fn gather_prefix(
    key_cache: &Tensor,
    value_cache: &Tensor,
    block_table: &Tensor,
    rows: usize,
) -> Result<(Tensor, Tensor)> {
    let device = key_cache.device();
    let cu_kv = Tensor::from_vec(
        vec![0u32, u32::try_from(rows).map_err(candle_core::Error::wrap)?],
        2,
        device,
    )?;
    let (k, v) = mistralrs_paged_attn::gather_kv_cache(
        key_cache,
        value_cache,
        None,
        None,
        block_table,
        &cu_kv,
        rows,
        DType::F16,
    )?;
    Ok((k, v))
}

mod ffi {
    use core::ffi::c_void;

    #[repr(C)]
    pub(super) struct GroupedInt8Params {
        pub q: *const c_void,
        pub k: *const c_void,
        pub v: *const c_void,
        pub page_table: *const i32,
        pub plan_block: *const i32,
        pub plan_mask: *const u32,
        pub plan_count: *const i32,
        pub stride: i32,
        pub tokens: i32,
        pub q_heads: i32,
        pub kv_heads: i32,
        pub queries: i32,
        pub scale: f32,
        pub out: *mut c_void,
    }

    #[repr(C)]
    pub(super) struct VerifyTcParams {
        pub q: *const c_void,
        pub k_cache: *const c_void,
        pub v_cache: *const c_void,
        pub selected: *const i32,
        pub n_selected: *const i32,
        pub block_tables: *const i32,
        pub kv_lens: *const u32,
        pub union_desc: *mut c_void,
        pub union_mask: *mut u32,
        pub union_count: *mut i32,
        pub part_acc: *mut f32,
        pub part_ml: *mut f32,
        pub out: *mut c_void,
        pub gate: *const c_void,
        pub gate_row_stride: i64,
        pub gate_head_stride: i64,
        pub n_seqs: i32,
        pub q_len: i32,
        pub topk: i32,
        pub max_pages_per_seq: i32,
        pub block_size: i32,
        pub union_stride: i32,
        pub q_heads: i32,
        pub kv_heads: i32,
        pub splits: i32,
        pub packed_int8: i32,
        pub flashinfer_layout: i32,
        pub q_is_bhtd: i32,
        pub scale: f32,
        pub pad: i32,
    }

    extern "C" {
        pub(super) fn mistralrs_v100_qsa_grouped_max_blocks() -> i32;
        pub(super) fn mistralrs_v100_qsa_verify_max_blocks() -> i32;
        pub(super) fn mistralrs_v100_qsa_verify_splits(
            n_seqs: i32,
            q_len: i32,
            q_heads: i32,
            kv_heads: i32,
            max_blocks: i32,
        ) -> i32;
        pub(super) fn mistralrs_v100_qsa_verify_fused_splits(
            n_seqs: i32,
            q_len: i32,
            q_heads: i32,
            kv_heads: i32,
            max_blocks: i32,
        ) -> i32;
        pub(super) fn mistralrs_v100_qsa_verify_plan_and_attn(
            params: *const VerifyTcParams,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_qsa_verify_fused_prewarm(stream: i64);
        pub(super) fn mistralrs_v100_qsa_verify_fused_gate(
            params: *const VerifyTcParams,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_qsa_grouped_attention_int8(
            params: *const GroupedInt8Params,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_qsa_i8g64_dequant(
            k: *const c_void,
            v: *const c_void,
            page_table: *const i32,
            kv_len: i32,
            kv_heads: i32,
            k_out: *mut c_void,
            v_out: *mut c_void,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_qsa_grouped_queries(group: i32) -> i32;
        pub(super) fn mistralrs_v100_qsa_grouped_supported_with_queries(
            ratio: i32,
            head_dim: i32,
            kv_len: i32,
            group: i32,
            queries: i32,
        ) -> bool;
        pub(super) fn mistralrs_v100_qsa_grouped_plan_stride_with_queries(
            topk: i32,
            queries: i32,
        ) -> i32;
        pub(super) fn mistralrs_v100_qsa_grouped_plan_with_queries(
            selected: *const i32,
            n_selected: *const i32,
            tokens: i32,
            kv_len: i32,
            topk: i32,
            group: i32,
            queries: i32,
            plan_block: *mut i32,
            plan_mask: *mut u32,
            plan_count: *mut i32,
            stride: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_qsa_grouped_attention_with_queries(
            q: *const c_void,
            k: *const c_void,
            v: *const c_void,
            plan_block: *const i32,
            plan_mask: *const u32,
            plan_count: *const i32,
            stride: i32,
            tokens: i32,
            q_heads: i32,
            kv_heads: i32,
            queries: i32,
            scale: f32,
            out: *mut c_void,
            stream: i64,
        ) -> i32;
    }
}

/// Each query group's 4-key blocks in processing order: i32 `blocks` and u32 `masks` (4 token bits per query)
/// `[groups, stride]`, valid up to the i32 `counts [groups]`.
pub(crate) struct GroupedPlan {
    pub blocks: Tensor,
    pub masks: Tensor,
    pub counts: Tensor,
}

#[derive(Clone, Copy)]
pub(crate) struct GroupedQsaArgs<'a> {
    /// f16 `[tokens, q_heads, 256]`, the last `tokens` of `kv_len` positions.
    pub q: &'a Tensor,
    pub key_cache: &'a Tensor,
    pub value_cache: &'a Tensor,
    /// `[1, max_blocks]` page table of the one sequence.
    pub block_table: &'a Tensor,
    pub kv_len: usize,
    /// i32 `[tokens, topk]`, the first `n_selected[t]` valid.
    pub selected: &'a Tensor,
    pub n_selected: &'a Tensor,
    pub ratio: usize,
    pub scale: f32,
    /// Dense `[kv_len, kv_heads, 256]` rows of this layer, or `None` to gather from `key_cache`.
    pub staging: Option<&'a QsaStaging>,
}

fn stream(device: &Device) -> Result<i64> {
    Ok(device.as_cuda_device()?.cuda_stream().cu_stream() as i64)
}

fn c_int(value: usize, name: &str) -> Result<i32> {
    i32::try_from(value)
        .map_err(|_| candle_core::Error::msg(format!("v100 grouped QSA: {name} exceeds i32")))
}

/// Adjacent queries per CTA when each brings `group` q heads, or `None` when 48 rows do not split into them.
pub(crate) fn queries_per_cta(group: usize) -> Option<usize> {
    let group = i32::try_from(group).ok()?;
    let queries = unsafe { ffi::mistralrs_v100_qsa_grouped_queries(group) };
    usize::try_from(queries).ok().filter(|&q| q > 0)
}

/// Lists, per group of adjacent queries, the union of their selected blocks and incomplete tails.
fn plan_with_queries(
    selected: &Tensor,
    n_selected: &Tensor,
    kv_len: usize,
    group: usize,
    queries: usize,
) -> Result<GroupedPlan> {
    let (tokens, topk) = selected.dims2()?;
    let stride = unsafe {
        ffi::mistralrs_v100_qsa_grouped_plan_stride_with_queries(
            c_int(topk, "topk")?,
            c_int(queries, "queries")?,
        )
    };
    let stride = usize::try_from(stride).map_err(candle_core::Error::wrap)?;
    let groups = tokens.div_ceil(queries);
    let device = selected.device();
    let (selected, n_selected) = (selected.contiguous()?, n_selected.contiguous()?);
    // Safety: the planner writes every count and the entries below it, and readers stop at the count.
    let (blocks, masks, counts) = unsafe {
        (
            Tensor::empty((groups, stride), DType::I32, device)?,
            Tensor::empty((groups, stride), DType::U32, device)?,
            Tensor::empty(groups, DType::I32, device)?,
        )
    };
    let status = unsafe {
        ffi::mistralrs_v100_qsa_grouped_plan_with_queries(
            dev_ptr(&selected)? as *const i32,
            dev_ptr(&n_selected)? as *const i32,
            c_int(tokens, "tokens")?,
            c_int(kv_len, "kv_len")?,
            c_int(topk, "topk")?,
            c_int(group, "group")?,
            c_int(queries, "queries")?,
            dev_ptr(&blocks)? as *mut i32,
            dev_ptr(&masks)? as *mut u32,
            dev_ptr(&counts)? as *mut i32,
            c_int(stride, "stride")?,
            stream(device)?,
        )
    };
    if status != 0 {
        candle_core::bail!("v100 grouped QSA plan failed with CUDA status {status}");
    }
    Ok(GroupedPlan {
        blocks,
        masks,
        counts,
    })
}

/// `[tokens, q_heads, 256]` attention of each query over its selected blocks plus its incomplete tail, as the
/// per-query kernel computes it, or `None` where the grouped kernel does not apply.
pub(crate) fn attention(args: &GroupedQsaArgs<'_>) -> Result<Option<Tensor>> {
    attention_with_query_limit(args, sg_query_limit()?, None)
}

pub(crate) fn attention_dense(
    args: &GroupedQsaArgs<'_>,
    dense_k: &Tensor,
    dense_v: &Tensor,
) -> Result<Option<Tensor>> {
    attention_with_query_limit(args, sg_query_limit()?, Some((dense_k, dense_v)))
}

pub(crate) fn attention_int8(args: &GroupedQsaArgs<'_>) -> Result<Option<Tensor>> {
    let mut read = QsaPagedChunkRead::from_env();
    if read == QsaPagedChunkRead::Dequant {
        if let Ok(tokens) = args.q.dim(0) {
            if tokens <= INT8_DIRECT_MAX_QUERY_TOKENS
                && args.kv_len >= tokens.saturating_mul(INT8_DIRECT_MIN_KV_RATIO)
            {
                read = QsaPagedChunkRead::Direct;
            }
        }
    }
    attention_int8_with_query_limit(args, sg_query_limit()?, read)
}

/// `q` contiguous and starting on a whole 16-byte vector.
fn vector_aligned(q: &Tensor) -> Result<Tensor> {
    let q = q.contiguous()?;
    if q.layout().start_offset().is_multiple_of(F16_PER_VECTOR) {
        Ok(q)
    } else {
        q.copy()
    }
}

/// The f16 grouped kernel over dense `[kv_len, kv_heads, 256]` k/v rows.
fn dense_attention(
    q: &Tensor,
    (k, v): (&Tensor, &Tensor),
    plan: &GroupedPlan,
    queries: usize,
    scale: f32,
) -> Result<Tensor> {
    let (tokens, q_heads, head_dim) = q.dims3()?;
    let kv_heads = k.dim(1)?;
    let device = q.device();
    // Safety: the kernel writes every head of every token row.
    let out = unsafe { Tensor::empty((tokens, q_heads, head_dim), DType::F16, device)? };
    let status = unsafe {
        ffi::mistralrs_v100_qsa_grouped_attention_with_queries(
            dev_ptr(q)? as *const _,
            dev_ptr(k)? as *const _,
            dev_ptr(v)? as *const _,
            dev_ptr(&plan.blocks)? as *const i32,
            dev_ptr(&plan.masks)? as *const u32,
            dev_ptr(&plan.counts)? as *const i32,
            c_int(plan.blocks.dim(1)?, "stride")?,
            c_int(tokens, "tokens")?,
            c_int(q_heads, "q_heads")?,
            c_int(kv_heads, "kv_heads")?,
            c_int(queries, "queries")?,
            scale,
            dev_ptr(&out)? as *mut _,
            stream(device)?,
        )
    };
    if status != 0 {
        candle_core::bail!("v100 grouped QSA attention failed with CUDA status {status}");
    }
    Ok(out)
}

/// Dense f16 `[kv_len, heads, 256]` k/v of an I8G64 cache, each vector exactly as the packed grouped kernel decodes
/// it, so the f16 kernel over these rows matches that kernel bit for bit.
fn dequant_pages(
    key_cache: &Tensor,
    value_cache: &Tensor,
    page_table: &Tensor,
    kv_len: usize,
    heads: usize,
) -> Result<(Tensor, Tensor)> {
    use mistralrs_paged_attn::int8_kv::INT8_KV_HEAD_DIM;

    let device = key_cache.device();
    // Safety: the kernel writes every vector of every row.
    let (k, v) = unsafe {
        (
            Tensor::empty((kv_len, heads, INT8_KV_HEAD_DIM), DType::F16, device)?,
            Tensor::empty((kv_len, heads, INT8_KV_HEAD_DIM), DType::F16, device)?,
        )
    };
    let status = unsafe {
        ffi::mistralrs_v100_qsa_i8g64_dequant(
            dev_ptr(key_cache)? as *const _,
            dev_ptr(value_cache)? as *const _,
            dev_ptr(page_table)? as *const i32,
            c_int(kv_len, "kv_len")?,
            c_int(heads, "KV heads")?,
            dev_ptr(&k)? as *mut _,
            dev_ptr(&v)? as *mut _,
            stream(device)?,
        )
    };
    if status != 0 {
        candle_core::bail!("I8G64 grouped QSA dequantize failed with CUDA status {status}");
    }
    Ok((k, v))
}

fn attention_int8_with_query_limit(
    args: &GroupedQsaArgs<'_>,
    query_limit: Option<usize>,
    read: QsaPagedChunkRead,
) -> Result<Option<Tensor>> {
    use candle_core::cuda::cudarc::driver::DevicePtr;
    use candle_core::Storage;
    use half::f16;
    use mistralrs_paged_attn::int8_kv::{PackedInt8KvLayout, INT8_KV_BLOCK_SIZE, INT8_KV_HEAD_DIM};

    let layout = PackedInt8KvLayout::validate(args.key_cache, args.value_cache)?;
    let (tokens, q_heads, head_dim) = args.q.dims3()?;
    let (table_batch, table_width) = args.block_table.dims2()?;
    if tokens == 0
        || head_dim != INT8_KV_HEAD_DIM
        || args.q.dtype() != DType::F16
        || !q_heads.is_multiple_of(layout.heads)
        || args.kv_len < tokens
        || table_batch != 1
        || table_width < args.kv_len.div_ceil(INT8_KV_BLOCK_SIZE)
        || !matches!(args.block_table.dtype(), DType::U32 | DType::I32)
        || args.selected.dtype() != DType::I32
        || args.selected.dim(0)? != tokens
        || args.n_selected.dtype() != DType::I32
        || args.n_selected.dims() != [tokens]
        || !mistralrs_paged_attn::v100_flash_prefill_available(args.q.device())
    {
        candle_core::bail!(
            "I8G64 grouped QSA requires f16 D256 single-sequence causal rows and i32 selections"
        );
    }
    for tensor in [
        args.key_cache,
        args.value_cache,
        args.block_table,
        args.selected,
        args.n_selected,
    ] {
        if !args.q.device().same_device(tensor.device()) {
            candle_core::bail!("I8G64 grouped QSA tensors must share the execution device");
        }
    }
    let group = q_heads / layout.heads;
    let Some(queries) = queries_per_cta(group) else {
        return Ok(None);
    };
    let queries = query_limit.map_or(queries, |limit| limit.min(queries));
    if !unsafe {
        ffi::mistralrs_v100_qsa_grouped_supported_with_queries(
            c_int(args.ratio, "ratio")?,
            c_int(head_dim, "head_dim")?,
            c_int(args.kv_len, "kv_len")?,
            c_int(group, "group")?,
            c_int(queries, "queries")?,
        )
    } {
        return Ok(None);
    }
    let plan = plan_with_queries(args.selected, args.n_selected, args.kv_len, group, queries)?;
    let q = vector_aligned(args.q)?;
    let tables = args.block_table.contiguous()?;
    match read {
        QsaPagedChunkRead::Dequant => {
            let (k, v) = dequant_pages(
                args.key_cache,
                args.value_cache,
                &tables,
                args.kv_len,
                layout.heads,
            )?;
            return dense_attention(&q, (&k, &v), &plan, queries, args.scale).map(Some);
        }
        QsaPagedChunkRead::Direct => {}
    }
    let out = unsafe { Tensor::empty(q.shape(), DType::F16, q.device())? };
    let tensors = [
        &q,
        args.key_cache,
        args.value_cache,
        &tables,
        &plan.blocks,
        &plan.masks,
        &plan.counts,
        &out,
    ];
    let storage = tensors
        .iter()
        .map(|t| t.storage_and_layout())
        .collect::<Vec<_>>();
    let stream = q.device().as_cuda_device()?.cuda_stream();
    let pointers = storage
        .iter()
        .zip(tensors)
        .map(|((s, l), t)| {
            let Storage::Cuda(s) = &**s else {
                candle_core::bail!("I8G64 grouped QSA requires CUDA storage");
            };
            let (ptr, guard) = match t.dtype() {
                DType::F16 => s.as_cuda_slice::<f16>()?.device_ptr(&stream),
                DType::U8 => s.as_cuda_slice::<u8>()?.device_ptr(&stream),
                DType::I32 => s.as_cuda_slice::<i32>()?.device_ptr(&stream),
                DType::U32 => s.as_cuda_slice::<u32>()?.device_ptr(&stream),
                _ => unreachable!(),
            };
            Ok((
                ptr + (l.start_offset() * t.dtype().size_in_bytes()) as u64,
                guard,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    let params = ffi::GroupedInt8Params {
        q: pointers[0].0 as *const _,
        k: pointers[1].0 as *const _,
        v: pointers[2].0 as *const _,
        page_table: pointers[3].0 as *const i32,
        plan_block: pointers[4].0 as *const i32,
        plan_mask: pointers[5].0 as *const u32,
        plan_count: pointers[6].0 as *const i32,
        stride: c_int(plan.blocks.dim(1)?, "stride")?,
        tokens: c_int(tokens, "tokens")?,
        q_heads: c_int(q_heads, "q_heads")?,
        kv_heads: c_int(layout.heads, "KV heads")?,
        queries: c_int(queries, "queries")?,
        scale: args.scale,
        out: pointers[7].0 as *mut _,
    };
    let status = unsafe {
        ffi::mistralrs_v100_qsa_grouped_attention_int8(&params, stream.cu_stream() as i64)
    };
    if status != 0 {
        candle_core::bail!("I8G64 grouped QSA failed with CUDA status {status}");
    }
    Ok(Some(out.clone()))
}

fn attention_with_query_limit(
    args: &GroupedQsaArgs<'_>,
    query_limit: Option<usize>,
    dense_kv: Option<(&Tensor, &Tensor)>,
) -> Result<Option<Tensor>> {
    let (tokens, q_heads, head_dim) = args.q.dims3()?;
    let &[_, kv_heads, chunks, _, lanes] = args.key_cache.dims() else {
        return Ok(None);
    };
    let device = args.q.device();
    if [
        args.q.dtype(),
        args.key_cache.dtype(),
        args.value_cache.dtype(),
    ] != [DType::F16; 3]
        || args.selected.dtype() != DType::I32
        || args.n_selected.dtype() != DType::I32
        || args.selected.dim(0)? != tokens
        || args.n_selected.dim(0)? != tokens
        || tokens == 0
        || args.kv_len < tokens
        || chunks * lanes != head_dim
        || kv_heads == 0
        || q_heads % kv_heads != 0
        || !mistralrs_paged_attn::v100_flash_prefill_available(device)
    {
        return Ok(None);
    }
    let group = q_heads / kv_heads;
    let Some(queries) = queries_per_cta(group) else {
        return Ok(None);
    };
    let queries = query_limit.map_or(queries, |limit| limit.min(queries));
    let supported = unsafe {
        ffi::mistralrs_v100_qsa_grouped_supported_with_queries(
            c_int(args.ratio, "ratio")?,
            c_int(head_dim, "head_dim")?,
            c_int(args.kv_len, "kv_len")?,
            c_int(group, "group")?,
            c_int(queries, "queries")?,
        )
    };
    if !supported {
        return Ok(None);
    }
    let plan = plan_with_queries(args.selected, args.n_selected, args.kv_len, group, queries)?;
    let staged = dense_kv
        .map(|(k, v)| (k.clone(), v.clone()))
        .or_else(|| args.staging.and_then(|staging| staging.staged(args.kv_len)));
    let (k, v) = match staged.filter(|(k, v)| {
        k.dtype() == DType::F16
            && v.dtype() == DType::F16
            && k.dims3().is_ok_and(|(rows, heads, dim)| {
                rows >= args.kv_len && heads == kv_heads && dim == head_dim
            })
            && v.dims3().is_ok_and(|(rows, heads, dim)| {
                rows >= args.kv_len && heads == kv_heads && dim == head_dim
            })
    }) {
        Some((k, v)) => (k, v),
        None => {
            SG_STATS.note_gathered();
            // Paged V keeps each dim's 32 tokens together, 8 bytes per 4-key block; gathered rows read in whole sectors.
            let cu_kv = Tensor::from_vec(
                vec![
                    0u32,
                    u32::try_from(args.kv_len).map_err(candle_core::Error::wrap)?,
                ],
                2,
                device,
            )?;
            mistralrs_paged_attn::gather_kv_cache(
                args.key_cache,
                args.value_cache,
                None,
                None,
                args.block_table,
                &cu_kv,
                args.kv_len,
                DType::F16,
            )?
        }
    };
    let q = vector_aligned(args.q)?;
    let (k, v) = (vector_aligned(&k)?, vector_aligned(&v)?);
    dense_attention(&q, (&k, &v), &plan, queries, args.scale).map(Some)
}

const VERIFY_TC_ENV: &str = "MISTRALRS_V100_QSA_VERIFY_TC";
const VERIFY_FUSED_ENV: &str = "MISTRALRS_V100_QSA_VERIFY_FUSED";
const VERIFY_FUSED_MAX_BLOCKS: usize = 512;
const VERIFY_FUSED_MIN_SCRATCH_ROWS: usize = 2048;
const VERIFY_TC_MIN_QUERIES: usize = 2;
const VERIFY_TC_MAX_QUERIES: usize = 8;
const VERIFY_HEAD_DIM: usize = 256;
const VERIFY_RATIO: usize = 4;
const VERIFY_ALIGN_BYTES: u64 = 16;
#[allow(dead_code)]
const PLAN_MAX_WORDS_EXPECTED: usize = 8192;
#[allow(dead_code)]
const VERIFY_MAX_WORDS_EXPECTED: usize = 8192;
#[allow(dead_code)]
const WORD_BITS: usize = 32;
#[allow(dead_code)]
pub(crate) const QSA_GROUPED_MAX_BLOCKS: usize = PLAN_MAX_WORDS_EXPECTED * WORD_BITS;

#[allow(dead_code)]
pub(crate) fn grouped_max_blocks() -> usize {
    unsafe { ffi::mistralrs_v100_qsa_grouped_max_blocks() as usize }
}

fn verify_tc_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var(VERIFY_TC_ENV).as_deref() != Ok("0"))
}

fn verify_fused_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var(VERIFY_FUSED_ENV).as_deref() == Ok("1"))
}

struct FusedVerifyScratch {
    part_acc: Tensor,
    part_ml: Tensor,
    rows: usize,
}

fn is_capturing(device: &Device) -> bool {
    let Device::Cuda(cuda) = device else {
        return false;
    };
    let status = unsafe {
        candle_core::cuda::cudarc::driver::result::stream::is_capturing(
            cuda.cuda_stream().cu_stream(),
        )
    };
    !matches!(
        status,
        Ok(candle_core::cuda::cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE)
    )
}

// Reusing one L2-resident scratch buffer across all QSA layers avoids DRAM spills.
fn fused_verify_scratch(
    device: &Device,
    stream_key: usize,
    needed_rows: usize,
) -> Result<(Tensor, Tensor)> {
    static POOL: OnceLock<
        Mutex<std::collections::HashMap<(candle_core::DeviceLocation, usize), FusedVerifyScratch>>,
    > = OnceLock::new();
    let mut map = POOL
        .get_or_init(Default::default)
        .lock()
        .expect("verify fused scratch poisoned");
    let key = (device.location(), stream_key);
    if let Some(pair) = map
        .get(&key)
        .filter(|s| s.rows >= needed_rows)
        .map(|s| (s.part_acc.clone(), s.part_ml.clone()))
    {
        return Ok(pair);
    }
    if is_capturing(device) {
        let (part_acc, part_ml) = unsafe {
            (
                Tensor::empty((needed_rows, VERIFY_HEAD_DIM), DType::F32, device)?,
                Tensor::empty((needed_rows, 2), DType::F32, device)?,
            )
        };
        return Ok((part_acc, part_ml));
    }
    let alloc_rows = needed_rows.max(VERIFY_FUSED_MIN_SCRATCH_ROWS);
    let (part_acc, part_ml) = unsafe {
        (
            Tensor::empty((alloc_rows, VERIFY_HEAD_DIM), DType::F32, device)?,
            Tensor::empty((alloc_rows, 2), DType::F32, device)?,
        )
    };
    let pair = (part_acc.clone(), part_ml.clone());
    map.insert(
        key,
        FusedVerifyScratch {
            part_acc,
            part_ml,
            rows: alloc_rows,
        },
    );
    Ok(pair)
}

pub(crate) fn prewarm_verify_fused(device: &Device) -> Result<()> {
    if !verify_fused_enabled() || !device.is_cuda() || is_capturing(device) {
        return Ok(());
    }
    let stream_raw = stream(device)?;
    unsafe { ffi::mistralrs_v100_qsa_verify_fused_prewarm(stream_raw) };
    let _ = fused_verify_scratch(device, stream_raw as usize, VERIFY_FUSED_MIN_SCRATCH_ROWS)?;
    Ok(())
}

pub(crate) struct VerifyQsaTcArgs<'a> {
    pub q: &'a Tensor,
    pub key_cache: &'a Tensor,
    pub value_cache: &'a Tensor,
    pub block_tables: &'a Tensor,
    pub kv_lens: &'a Tensor,
    pub selected: Option<&'a Tensor>,
    pub n_selected: Option<&'a Tensor>,
    pub gate: Option<&'a Tensor>,
    pub n_seqs: usize,
    pub q_len: usize,
    pub n_kv_heads: usize,
    pub block_size: usize,
    pub ratio: usize,
    pub max_blocks: usize,
    pub packed_int8: bool,
    pub scale: f32,
}

fn gate_view_strides(
    gate: &Tensor,
    n_seqs: usize,
    q_len: usize,
    q_heads: usize,
    head_dim: usize,
    device: &Device,
) -> Result<Option<(i64, i64)>> {
    if gate.dtype() != DType::F16 || !gate.device().same_device(device) {
        return Ok(None);
    }
    let Ok((b, s, h, d)) = gate.dims4() else {
        return Ok(None);
    };
    if (b, s, h, d) != (n_seqs, q_len, q_heads, head_dim) {
        return Ok(None);
    }
    let st = gate.stride();
    if st[3] != 1 {
        return Ok(None);
    }
    let row_stride = if b == 1 {
        st[1]
    } else if s == 1 {
        st[0]
    } else if st[0] == s * st[1] {
        st[1]
    } else {
        return Ok(None);
    };
    Ok(Some((row_stride as i64, st[2] as i64)))
}

pub(crate) fn verify_attention_tc(args: &VerifyQsaTcArgs<'_>) -> Result<Option<Tensor>> {
    verify_attention_tc_inner(args, verify_fused_enabled())
}

fn verify_attention_tc_inner(
    args: &VerifyQsaTcArgs<'_>,
    allow_fused: bool,
) -> Result<Option<Tensor>> {
    if !super::enabled() || !verify_tc_enabled() {
        return Ok(None);
    }
    let (q_is_bhtd, tokens, q_heads, head_dim) = match *args.q.dims() {
        [tokens, q_heads, head_dim] => (false, tokens, q_heads, head_dim),
        [b, q_heads, q_len, head_dim] => {
            if b != args.n_seqs || q_len != args.q_len {
                return Ok(None);
            }
            (true, b * q_len, q_heads, head_dim)
        }
        _ => return Ok(None),
    };
    let device = args.q.device();
    let max_verify_blocks = unsafe { ffi::mistralrs_v100_qsa_verify_max_blocks() } as usize;
    let selection = match (args.selected, args.n_selected) {
        (Some(sel), Some(nsel)) => Some((sel, nsel)),
        (None, None) => None,
        _ => return Ok(None),
    };
    if !(VERIFY_TC_MIN_QUERIES..=VERIFY_TC_MAX_QUERIES).contains(&args.q_len)
        || args.n_seqs == 0
        || tokens != args.n_seqs * args.q_len
        || head_dim != VERIFY_HEAD_DIM
        || args.ratio != VERIFY_RATIO
        || args.max_blocks > max_verify_blocks
        || args.block_size == 0
        || !args.block_size.is_multiple_of(VERIFY_RATIO)
        || args.n_kv_heads == 0
        || !q_heads.is_multiple_of(args.n_kv_heads)
        || args.q.dtype() != DType::F16
        || !matches!(args.block_tables.dtype(), DType::U32 | DType::I32)
        || !matches!(args.kv_lens.dtype(), DType::U32 | DType::I32)
        || !mistralrs_paged_attn::v100_flash_prefill_available(device)
    {
        return Ok(None);
    }
    let gate_strides = match args.gate {
        Some(gate) => {
            match gate_view_strides(gate, args.n_seqs, args.q_len, q_heads, head_dim, device)? {
                Some(strides) => Some(strides),
                None => return Ok(None),
            }
        }
        None => None,
    };
    if args.packed_int8 {
        #[cfg(target_family = "unix")]
        {
            let layout = mistralrs_paged_attn::int8_kv::PackedInt8KvLayout::validate(
                args.key_cache,
                args.value_cache,
            )?;
            if layout.heads != args.n_kv_heads
                || args.block_size != mistralrs_paged_attn::int8_kv::INT8_KV_BLOCK_SIZE
            {
                return Ok(None);
            }
        }
        #[cfg(not(target_family = "unix"))]
        {
            return Ok(None);
        }
    } else {
        if args.key_cache.dtype() != DType::F16 || args.value_cache.dtype() != DType::F16 {
            return Ok(None);
        }
        for cache in [args.key_cache, args.value_cache] {
            if !dev_ptr(cache)?.is_multiple_of(VERIFY_ALIGN_BYTES) {
                return Ok(None);
            }
        }
    }
    let (table_seqs, max_pages) = args.block_tables.dims2()?;
    if table_seqs != args.n_seqs || args.kv_lens.dims() != [args.n_seqs] {
        return Ok(None);
    }
    let (selected, n_selected, topk, union_stride) = match selection {
        Some((sel, nsel)) => {
            if sel.dtype() != DType::I32 || nsel.dtype() != DType::I32 {
                return Ok(None);
            }
            let (sel_tokens, topk) = sel.dims2()?;
            if sel_tokens != tokens || nsel.dims() != [tokens] {
                return Ok(None);
            }
            (
                Some(sel.contiguous()?),
                Some(nsel.contiguous()?),
                topk,
                args.q_len * (topk + 1),
            )
        }
        None => (None, None, 0, 0),
    };
    let q = vector_aligned(args.q)?;
    let tables = args.block_tables.contiguous()?;
    let kv_lens = args.kv_lens.contiguous()?;
    let split_blocks = if union_stride > 0 {
        args.max_blocks.min(union_stride)
    } else {
        args.max_blocks
    };
    let short_dense = selected.is_none();
    let stream_raw = stream(device)?;
    let fused_splits = if short_dense && args.max_blocks <= VERIFY_FUSED_MAX_BLOCKS && allow_fused {
        let s = unsafe {
            ffi::mistralrs_v100_qsa_verify_fused_splits(
                c_int(args.n_seqs, "n_seqs")?,
                c_int(args.q_len, "q_len")?,
                c_int(q_heads, "q_heads")?,
                c_int(args.n_kv_heads, "kv_heads")?,
                c_int(split_blocks, "max_blocks")?,
            )
        };
        usize::try_from(s).unwrap_or(0)
    } else {
        0
    };
    let use_fused = fused_splits > 0;
    let splits = if use_fused {
        fused_splits
    } else {
        let s = unsafe {
            ffi::mistralrs_v100_qsa_verify_splits(
                c_int(args.n_seqs, "n_seqs")?,
                c_int(args.q_len, "q_len")?,
                c_int(q_heads, "q_heads")?,
                c_int(args.n_kv_heads, "kv_heads")?,
                c_int(split_blocks, "max_blocks")?,
            )
        };
        usize::try_from(s).map_err(candle_core::Error::wrap)?
    };
    let partial_rows = tokens * q_heads * splits;
    let (out, union_desc, union_mask, union_count) = unsafe {
        (
            Tensor::empty((tokens, q_heads, head_dim), DType::F16, device)?,
            (!short_dense)
                .then(|| Tensor::empty((args.n_seqs, union_stride, 2), DType::U32, device))
                .transpose()?,
            (!short_dense)
                .then(|| Tensor::empty((args.n_seqs, union_stride), DType::U32, device))
                .transpose()?,
            (!short_dense)
                .then(|| Tensor::empty(args.n_seqs, DType::I32, device))
                .transpose()?,
        )
    };
    let (part_acc, part_ml) = if splits > 1 {
        if use_fused {
            let (acc, ml) = fused_verify_scratch(device, stream_raw as usize, partial_rows)?;
            (Some(acc), Some(ml))
        } else {
            unsafe {
                (
                    Some(Tensor::empty(
                        (partial_rows, VERIFY_HEAD_DIM),
                        DType::F32,
                        device,
                    )?),
                    Some(Tensor::empty((partial_rows, 2), DType::F32, device)?),
                )
            }
        }
    } else {
        (None, None)
    };
    mistralrs_quant::v100_retain_capture_tensors(
        [
            &q,
            args.key_cache,
            args.value_cache,
            &tables,
            &kv_lens,
            &out,
        ]
        .into_iter()
        .chain(selected.as_ref())
        .chain(n_selected.as_ref())
        .chain(union_desc.as_ref())
        .chain(union_mask.as_ref())
        .chain(union_count.as_ref())
        .chain(part_acc.as_ref())
        .chain(part_ml.as_ref())
        .chain(args.gate),
    )?;
    let opt_ptr = |t: Option<&Tensor>| t.map_or(Ok(0), dev_ptr);
    let (gate_row_stride, gate_head_stride) = gate_strides.unwrap_or((0, 0));
    let params = ffi::VerifyTcParams {
        q: dev_ptr(&q)? as *const _,
        k_cache: dev_ptr(args.key_cache)? as *const _,
        v_cache: dev_ptr(args.value_cache)? as *const _,
        selected: opt_ptr(selected.as_ref())? as *const i32,
        n_selected: opt_ptr(n_selected.as_ref())? as *const i32,
        block_tables: dev_ptr(&tables)? as *const i32,
        kv_lens: dev_ptr(&kv_lens)? as *const u32,
        union_desc: opt_ptr(union_desc.as_ref())? as *mut _,
        union_mask: opt_ptr(union_mask.as_ref())? as *mut u32,
        union_count: opt_ptr(union_count.as_ref())? as *mut i32,
        part_acc: opt_ptr(part_acc.as_ref())? as *mut f32,
        part_ml: opt_ptr(part_ml.as_ref())? as *mut f32,
        out: dev_ptr(&out)? as *mut _,
        gate: opt_ptr(args.gate)? as *const _,
        gate_row_stride,
        gate_head_stride,
        n_seqs: c_int(args.n_seqs, "n_seqs")?,
        q_len: c_int(args.q_len, "q_len")?,
        topk: c_int(topk, "topk")?,
        max_pages_per_seq: c_int(max_pages, "max_pages")?,
        block_size: c_int(args.block_size, "block_size")?,
        union_stride: c_int(union_stride, "union_stride")?,
        q_heads: c_int(q_heads, "q_heads")?,
        kv_heads: c_int(args.n_kv_heads, "kv_heads")?,
        splits: c_int(splits, "splits")?,
        packed_int8: i32::from(args.packed_int8),
        flashinfer_layout: i32::from(args.key_cache.rank() == 4),
        q_is_bhtd: i32::from(q_is_bhtd),
        scale: args.scale,
        pad: 0,
    };
    let status = unsafe {
        if use_fused {
            ffi::mistralrs_v100_qsa_verify_fused_gate(&params, stream_raw)
        } else {
            ffi::mistralrs_v100_qsa_verify_plan_and_attn(&params, stream_raw)
        }
    };
    if status != 0 {
        candle_core::bail!("v100 QSA verify TC attention failed with CUDA status {status}");
    }
    Ok(Some(out))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use half::f16;

    use super::*;
    use crate::cuda::qwen4_exp::{
        qsa_attention, PagedView, QsaAttentionArgs, QsaShape, TokenLayout,
    };

    const BLOCK_SIZE: usize = 32;
    const RATIO: usize = 4;
    const HEAD_DIM: usize = 256;
    const X: usize = 8;
    const TILE_ROWS: usize = 16;
    const NIBBLE: usize = 4;
    // Only the indexer reads these; the attention kernels compared here ignore them.
    const HALF_ROT: usize = 32;
    const INDEX_HEADS: usize = 4;
    const MAX_ABS_TOLERANCE: f32 = 2e-3;
    const MIN_COSINE: f64 = 0.9999;
    // Blocks a row swaps for fresh ones against the previous row: ~82% adjacent overlap, as 1Cat measured.
    const RESELECT: usize = 92;
    const SPARE_PAGES: usize = 3;
    // Wide enough queries that a few keys dominate a row, so one wrong key shows.
    const Q_RANGE: f32 = 4.0;
    const INT8_PARAMS_BYTES: usize = 88;
    const VERIFY_TC_PARAMS_BYTES: usize = 184;

    #[test]
    fn int8_grouped_launch_context_matches_cuda_abi() {
        let source = include_str!("../cuda/v100/qsa_grouped.cu");
        assert_eq!(size_of::<ffi::GroupedInt8Params>(), INT8_PARAMS_BYTES);
        assert!(source.contains(&format!(
            "constexpr size_t GROUPED_INT8_PARAMS_BYTES = {INT8_PARAMS_BYTES};"
        )));
    }

    #[test]
    fn verify_tc_launch_context_matches_cuda_abi_and_tp2_splits() {
        let source = include_str!("../cuda/v100/qsa_grouped.cu");
        assert_eq!(size_of::<ffi::VerifyTcParams>(), VERIFY_TC_PARAMS_BYTES);
        assert!(source.contains(&format!(
            "constexpr size_t VERIFY_TC_PARAMS_BYTES = {VERIFY_TC_PARAMS_BYTES};"
        )));
        // TP2 (group=8, q_len=8) fits in 1 slice of 64 rows (VERIFY_WARPS_8 = 8), so base_ctas = 1.
        let tp2_splits = unsafe { ffi::mistralrs_v100_qsa_verify_splits(1, 8, 8, 1, 512) };
        let tp4_splits = unsafe { ffi::mistralrs_v100_qsa_verify_splits(1, 8, 4, 1, 512) };
        assert_eq!(tp2_splits, tp4_splits);
        assert_eq!(tp2_splits, 64);
    }

    #[test]
    fn grouped_and_verify_1m_word_limits_match_cuda() {
        let source = include_str!("../cuda/v100/qsa_grouped.cu");
        assert!(source.contains(&format!(
            "constexpr int PLAN_MAX_WORDS = {PLAN_MAX_WORDS_EXPECTED};"
        )));
        assert!(source.contains(&format!(
            "constexpr int VERIFY_MAX_WORDS = {VERIFY_MAX_WORDS_EXPECTED};"
        )));
        assert_eq!(QSA_GROUPED_MAX_BLOCKS, 262_144);
        assert_eq!(grouped_max_blocks(), QSA_GROUPED_MAX_BLOCKS);
        assert_eq!(
            unsafe { ffi::mistralrs_v100_qsa_verify_max_blocks() as usize },
            VERIFY_MAX_WORDS_EXPECTED * WORD_BITS
        );
        // 1M keys map to 8192 words; 1M + 1 crosses into word 8193.
        assert!(unsafe {
            ffi::mistralrs_v100_qsa_grouped_supported_with_queries(
                RATIO as i32,
                HEAD_DIM as i32,
                524_288,
                6,
                8,
            )
        });
        assert!(unsafe {
            ffi::mistralrs_v100_qsa_grouped_supported_with_queries(
                RATIO as i32,
                HEAD_DIM as i32,
                1_048_576,
                6,
                8,
            )
        });
        assert!(unsafe {
            ffi::mistralrs_v100_qsa_grouped_supported_with_queries(
                RATIO as i32,
                HEAD_DIM as i32,
                1_048_576,
                4,
                8,
            )
        });
        assert!(!unsafe {
            ffi::mistralrs_v100_qsa_grouped_supported_with_queries(
                RATIO as i32,
                HEAD_DIM as i32,
                1_048_577,
                6,
                8,
            )
        });
    }

    #[test]
    fn plan_supports_1m_four_tile_without_truncation() -> Result<()> {
        let Some(dev) = sm70_device()? else {
            return Ok(());
        };
        let cases = [
            Case {
                kv_len: 300_003,
                tokens: 19,
                topk: 512,
                q_heads: 6,
                kv_heads: 1,
            },
            Case {
                kv_len: 524_288,
                tokens: 21,
                topk: 512,
                q_heads: 6,
                kv_heads: 1,
            },
            Case {
                kv_len: 1_048_576,
                tokens: 21,
                topk: 512,
                q_heads: 6,
                kv_heads: 1,
            },
            Case {
                kv_len: 1_048_575,
                tokens: 21,
                topk: 512,
                q_heads: 4,
                kv_heads: 1,
            },
        ];
        for case in cases {
            let mut rng = Rng::new(case.kv_len as u64 ^ 0x1000);
            let (mut sel, nsel) = selections(&case, &mut rng);
            // Force boundary blocks across every 2048-word (65536-block) tile seam up to 1M.
            let max_blk = ((case.kv_len - case.tokens + 1) / RATIO).saturating_sub(1) as i32;
            sel[0] = 0;
            sel[1] = 65_535;
            sel[2] = 65_536.min(max_blk);
            sel[3] = 131_071.min(max_blk);
            sel[4] = 131_072.min(max_blk);
            sel[5] = 196_608.min(max_blk);
            sel[6] = max_blk;
            let selected = Tensor::from_vec(sel.clone(), (case.tokens, case.topk), &dev)?;
            let n_selected = Tensor::from_vec(nsel.clone(), case.tokens, &dev)?;
            let group = case.q_heads / case.kv_heads;
            let queries = queries_per_cta(group).unwrap();
            let plan = plan_with_queries(&selected, &n_selected, case.kv_len, group, queries)?;
            let blocks = plan.blocks.to_vec2::<i32>()?;
            let masks = plan.masks.to_vec2::<u32>()?;
            let counts = plan.counts.to_vec1::<i32>()?;
            for (grp, want) in host_plan(&case, &sel, &nsel, queries).iter().enumerate() {
                let n = counts[grp] as usize;
                let got = blocks[grp][..n]
                    .iter()
                    .copied()
                    .zip(masks[grp][..n].iter().copied())
                    .collect::<Vec<_>>();
                assert_eq!(&got, want, "{case:?} queries {queries} group {grp}");
            }
        }
        Ok(())
    }

    #[derive(Clone, Copy, Debug)]
    struct Case {
        kv_len: usize,
        tokens: usize,
        topk: usize,
        q_heads: usize,
        kv_heads: usize,
    }

    struct Rng(u64);

    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
        }

        fn next_u64(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: usize) -> usize {
            (self.next_u64() % n as u64) as usize
        }

        fn uniform(&mut self, range: f32) -> f32 {
            ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * range
        }

        fn shuffle<T>(&mut self, xs: &mut [T]) {
            for i in (1..xs.len()).rev() {
                let j = self.below(i + 1);
                xs.swap(i, j);
            }
        }
    }

    fn sm70_device() -> Result<Option<Device>> {
        let device = Device::new_cuda(0)?;
        if mistralrs_paged_attn::v100_flash_prefill_available(&device) {
            Ok(Some(device))
        } else {
            eprintln!("[v100] grouped QSA tests need an SM70 build and device; skipping");
            Ok(None)
        }
    }

    /// i32 `selected` and `n_selected` shaped like the indexer's: every complete block while they fit, else `topk`
    /// blocks in arbitrary order drifting by `RESELECT` per row.
    fn selections(case: &Case, rng: &mut Rng) -> (Vec<i32>, Vec<i32>) {
        let Case {
            kv_len,
            tokens,
            topk,
            ..
        } = *case;
        let mut selected = vec![-1i32; tokens * topk];
        let mut n_selected = vec![0i32; tokens];
        let mut current: Vec<usize> = Vec::new();
        let mut member = vec![false; kv_len / RATIO + 1];
        for t in 0..tokens {
            let complete = (kv_len - tokens + t + 1) / RATIO;
            let row = &mut selected[t * topk..(t + 1) * topk];
            if complete <= topk {
                for (b, x) in row.iter_mut().take(complete).enumerate() {
                    *x = b as i32;
                }
                n_selected[t] = complete as i32;
                continue;
            }
            for _ in 0..RESELECT.min(current.len()) {
                let i = rng.below(current.len());
                member[current.swap_remove(i)] = false;
            }
            while current.len() < topk {
                let b = rng.below(complete);
                if !member[b] {
                    member[b] = true;
                    current.push(b);
                }
            }
            let mut order = current.clone();
            rng.shuffle(&mut order);
            for (x, &b) in row.iter_mut().zip(&order) {
                *x = b as i32;
            }
            n_selected[t] = topk as i32;
        }
        (selected, n_selected)
    }

    struct PagedKv {
        key_cache: Tensor,
        value_cache: Tensor,
        block_table: Tensor,
    }

    /// Random K/V behind a shuffled page table; slots past `kv_len` and spare pages hold NaN, which must not reach
    /// an output.
    fn paged_kv(case: &Case, rng: &mut Rng, dev: &Device) -> Result<PagedKv> {
        let Case {
            kv_len, kv_heads, ..
        } = *case;
        let used = kv_len.div_ceil(BLOCK_SIZE);
        let pages = used + SPARE_PAGES;
        let mut table: Vec<usize> = (0..pages).collect();
        rng.shuffle(&mut table);
        table.truncate(used);
        let head_elems = HEAD_DIM * BLOCK_SIZE;
        let mut k = vec![f16::NAN; pages * kv_heads * head_elems];
        let mut v = vec![f16::NAN; pages * kv_heads * head_elems];
        for pos in 0..kv_len {
            let (page, off) = (table[pos / BLOCK_SIZE], pos % BLOCK_SIZE);
            for h in 0..kv_heads {
                let head = (page * kv_heads + h) * head_elems;
                for d in 0..HEAD_DIM {
                    k[head + (d / X * BLOCK_SIZE + off) * X + d % X] =
                        f16::from_f32(rng.uniform(1.0));
                    v[head + d * BLOCK_SIZE + off] = f16::from_f32(rng.uniform(1.0));
                }
            }
        }
        let table = table.iter().map(|&p| p as u32).collect::<Vec<_>>();
        Ok(PagedKv {
            key_cache: Tensor::from_vec(k, (pages, kv_heads, HEAD_DIM / X, BLOCK_SIZE, X), dev)?,
            value_cache: Tensor::from_vec(v, (pages, kv_heads, HEAD_DIM, BLOCK_SIZE), dev)?,
            block_table: Tensor::from_vec(table, (1, used), dev)?,
        })
    }

    fn query_tiles(i: usize, group: usize) -> u32 {
        let (first, last) = (i * group / TILE_ROWS, ((i + 1) * group - 1) / TILE_ROWS);
        (first..=last).fold(0u32, |tiles, t| tiles | 1u32 << t)
    }

    /// The planner's contract: per group, the union of selected blocks and tails ordered by the set of row tiles
    /// whose queries see a block, then by block, with each query's token bits.
    fn host_plan(
        case: &Case,
        selected: &[i32],
        n_selected: &[i32],
        queries: usize,
    ) -> Vec<Vec<(i32, u32)>> {
        let group = case.q_heads / case.kv_heads;
        (0..case.tokens.div_ceil(queries))
            .map(|grp| {
                let t0 = grp * queries;
                let n_queries = queries.min(case.tokens - t0);
                let mut blocks = BTreeMap::<usize, u32>::new();
                for i in 0..n_queries {
                    let t = t0 + i;
                    let seen = case.kv_len - case.tokens + t + 1;
                    for &b in &selected[t * case.topk..][..n_selected[t] as usize] {
                        if b >= 0 && (b as usize) < seen / RATIO {
                            *blocks.entry(b as usize).or_default() |= 0xfu32 << (NIBBLE * i);
                        }
                    }
                    if !seen.is_multiple_of(RATIO) {
                        *blocks.entry(seen / RATIO).or_default() |=
                            ((1u32 << (seen % RATIO)) - 1) << (NIBBLE * i);
                    }
                }
                let class = |mask: u32| {
                    (0..n_queries)
                        .filter(|&i| (mask >> (NIBBLE * i)) & 0xf != 0)
                        .fold(0u32, |c, i| c | query_tiles(i, group))
                };
                let mut list = blocks
                    .into_iter()
                    .map(|(b, mask)| (class(mask), b, mask))
                    .collect::<Vec<_>>();
                list.sort_unstable();
                list.into_iter()
                    .map(|(_, b, mask)| (b as i32, mask))
                    .collect()
            })
            .collect()
    }

    fn host_f32(t: &Tensor) -> Result<Vec<f32>> {
        t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()
    }

    fn bits(t: &Tensor) -> Result<Vec<u16>> {
        Ok(t.flatten_all()?
            .to_vec1::<f16>()?
            .iter()
            .map(|x| x.to_bits())
            .collect())
    }

    #[test]
    #[ignore = "requires an SM70 GPU"]
    fn int8_grouped_matches_stored_pages_and_preserves_query_masks() -> Result<()> {
        let Some(dev) = sm70_device()? else {
            candle_core::bail!("I8G64 grouped test requires SM70");
        };
        let cases = [
            Case {
                kv_len: 97,
                tokens: 97,
                topk: 512,
                q_heads: 6,
                kv_heads: 1,
            },
            Case {
                kv_len: 9001,
                tokens: 37,
                topk: 512,
                q_heads: 12,
                kv_heads: 2,
            },
            Case {
                kv_len: 262_144,
                tokens: 19,
                topk: 512,
                q_heads: 6,
                kv_heads: 1,
            },
            // TP8: three q heads on the kv head
            Case {
                kv_len: 9001,
                tokens: 37,
                topk: 512,
                q_heads: 3,
                kv_heads: 1,
            },
            Case {
                kv_len: 32_770,
                tokens: 64,
                topk: 512,
                q_heads: 3,
                kv_heads: 1,
            },
        ];
        for case in cases {
            let mut rng = Rng::new(case.kv_len as u64);
            let paged = paged_kv(&case, &mut rng, &dev)?;
            let pages = paged.key_cache.dim(0)?;
            let keys = paged.key_cache.transpose(2, 3)?.contiguous()?.reshape((
                pages,
                case.kv_heads,
                BLOCK_SIZE,
                HEAD_DIM,
            ))?;
            let values = paged.value_cache.transpose(2, 3)?.contiguous()?;
            let packed = crate::v100::qsa_int8_test::quantize_pages(&keys, &values)?;
            let reference_key = packed
                .reference_key
                .reshape((pages, case.kv_heads, BLOCK_SIZE, HEAD_DIM / X, X))?
                .transpose(2, 3)?
                .contiguous()?;
            let reference_value = packed.reference_value.transpose(2, 3)?.contiguous()?;
            let (selected, n_selected) = selections(&case, &mut rng);
            let selected = Tensor::from_vec(selected, (case.tokens, case.topk), &dev)?;
            let n_selected = Tensor::from_vec(n_selected, case.tokens, &dev)?;
            let query = (0..case.tokens * case.q_heads * HEAD_DIM)
                .map(|_| f16::from_f32(rng.uniform(Q_RANGE)))
                .collect::<Vec<_>>();
            let query = Tensor::from_vec(query, (case.tokens, case.q_heads, HEAD_DIM), &dev)?;
            let before = (selected.to_vec2::<i32>()?, n_selected.to_vec1::<i32>()?);
            for table_dtype in [DType::I32, DType::U32] {
                let tables = paged
                    .block_table
                    .to_device(&Device::Cpu)?
                    .to_dtype(table_dtype)?
                    .to_device(&dev)?;
                let args = GroupedQsaArgs {
                    q: &query,
                    key_cache: &packed.key,
                    value_cache: &packed.value,
                    block_table: &tables,
                    kv_len: case.kv_len,
                    selected: &selected,
                    n_selected: &n_selected,
                    ratio: RATIO,
                    scale: 1.0 / (HEAD_DIM as f32).sqrt(),
                    staging: None,
                };
                let reference = GroupedQsaArgs {
                    key_cache: &reference_key,
                    value_cache: &reference_value,
                    ..args
                };
                for queries in SG_QUERY_LIMITS {
                    let run = |read| {
                        attention_int8_with_query_limit(&args, Some(queries), read)
                            .map(Option::unwrap)
                    };
                    let expected =
                        attention_with_query_limit(&reference, Some(queries), None)?.unwrap();
                    let actual = run(QsaPagedChunkRead::Direct)?;
                    let got = host_f32(&actual)?;
                    let want = host_f32(&expected)?;
                    assert!(got.iter().chain(&want).all(|value| value.is_finite()));
                    let max_abs = got
                        .iter()
                        .zip(&want)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_abs <= MAX_ABS_TOLERANCE,
                        "{case:?} Q{queries}: {max_abs}"
                    );
                    assert_eq!(bits(&actual)?, bits(&run(QsaPagedChunkRead::Direct)?)?);
                    assert_eq!(
                        bits(&run(QsaPagedChunkRead::Dequant)?)?,
                        bits(&actual)?,
                        "{case:?} Q{queries} {table_dtype:?}: dequantized rows must match the packed kernel"
                    );
                }
            }
            assert_eq!(
                before,
                (selected.to_vec2::<i32>()?, n_selected.to_vec1::<i32>()?)
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an SM70 GPU"]
    fn int8_dequant_rows_match_stored_pages() -> Result<()> {
        let Some(dev) = sm70_device()? else {
            candle_core::bail!("I8G64 dequantize test requires SM70");
        };
        let cases = [
            Case {
                kv_len: 97,
                tokens: 97,
                topk: 512,
                q_heads: 6,
                kv_heads: 1,
            },
            Case {
                kv_len: 9001,
                tokens: 37,
                topk: 512,
                q_heads: 12,
                kv_heads: 2,
            },
            Case {
                kv_len: 32_770,
                tokens: 64,
                topk: 512,
                q_heads: 3,
                kv_heads: 1,
            },
        ];
        for case in cases {
            let mut rng = Rng::new(case.kv_len as u64);
            let paged = paged_kv(&case, &mut rng, &dev)?;
            let pages = paged.key_cache.dim(0)?;
            let keys = paged.key_cache.transpose(2, 3)?.contiguous()?.reshape((
                pages,
                case.kv_heads,
                BLOCK_SIZE,
                HEAD_DIM,
            ))?;
            let values = paged.value_cache.transpose(2, 3)?.contiguous()?;
            let packed = crate::v100::qsa_int8_test::quantize_pages(&keys, &values)?;
            let table = paged.block_table.flatten_all()?.to_vec1::<u32>()?;
            // Host-decoded `[pages, heads, 32, 256]` pages walked in position order.
            let rows = |decoded: &Tensor| -> Result<Vec<u16>> {
                let all = bits(decoded)?;
                let mut rows = Vec::with_capacity(case.kv_len * case.kv_heads * HEAD_DIM);
                for pos in 0..case.kv_len {
                    let (page, off) = (table[pos / BLOCK_SIZE] as usize, pos % BLOCK_SIZE);
                    for h in 0..case.kv_heads {
                        let start = ((page * case.kv_heads + h) * BLOCK_SIZE + off) * HEAD_DIM;
                        rows.extend_from_slice(&all[start..start + HEAD_DIM]);
                    }
                }
                Ok(rows)
            };
            let (want_k, want_v) = (rows(&packed.reference_key)?, rows(&packed.reference_value)?);
            for table_dtype in [DType::I32, DType::U32] {
                let tables = paged
                    .block_table
                    .to_device(&Device::Cpu)?
                    .to_dtype(table_dtype)?
                    .to_device(&dev)?;
                let (k, v) = dequant_pages(
                    &packed.key,
                    &packed.value,
                    &tables,
                    case.kv_len,
                    case.kv_heads,
                )?;
                assert_eq!(k.dims(), [case.kv_len, case.kv_heads, HEAD_DIM]);
                assert_eq!(bits(&k)?, want_k, "{case:?} {table_dtype:?} keys");
                assert_eq!(bits(&v)?, want_v, "{case:?} {table_dtype:?} values");
            }
        }
        Ok(())
    }

    #[test]
    fn plan_lists_each_groups_union_by_row_tiles_then_block() -> Result<()> {
        let Some(dev) = sm70_device()? else {
            return Ok(());
        };
        let cases = [
            Case {
                kv_len: 1,
                tokens: 1,
                topk: 16,
                q_heads: 6,
                kv_heads: 1,
            },
            Case {
                kv_len: 700,
                tokens: 37,
                topk: 16,
                q_heads: 6,
                kv_heads: 1,
            },
            // four queries per CTA
            Case {
                kv_len: 300,
                tokens: 64,
                topk: 8,
                q_heads: 12,
                kv_heads: 1,
            },
            // a whole prompt in one chunk: early rows keep every complete block
            Case {
                kv_len: 100,
                tokens: 100,
                topk: 16,
                q_heads: 6,
                kv_heads: 1,
            },
            Case {
                kv_len: 9001,
                tokens: 21,
                topk: 512,
                q_heads: 6,
                kv_heads: 1,
            },
            Case {
                kv_len: 126_912,
                tokens: 21,
                topk: 512,
                q_heads: 6,
                kv_heads: 1,
            },
            // TP8: three q heads per kv head, eight queries share two row tiles
            Case {
                kv_len: 701,
                tokens: 37,
                topk: 16,
                q_heads: 3,
                kv_heads: 1,
            },
            Case {
                kv_len: 9001,
                tokens: 21,
                topk: 512,
                q_heads: 3,
                kv_heads: 1,
            },
        ];
        for case in cases {
            let mut rng = Rng::new(case.kv_len as u64);
            let (mut sel, mut nsel) = selections(&case, &mut rng);
            if case.kv_len == 700 {
                sel[0] = -1;
                sel[1] = ((case.kv_len - case.tokens + 1) / RATIO) as i32;
                sel[2] = sel[3];
                nsel[1] = 0;
            }
            let selected = Tensor::from_vec(sel.clone(), (case.tokens, case.topk), &dev)?;
            let n_selected = Tensor::from_vec(nsel.clone(), case.tokens, &dev)?;
            let group = case.q_heads / case.kv_heads;
            let default_queries = queries_per_cta(group).unwrap();
            for limit in SG_QUERY_LIMITS {
                let queries = limit.min(default_queries);
                let plan = plan_with_queries(&selected, &n_selected, case.kv_len, group, queries)?;
                let blocks = plan.blocks.to_vec2::<i32>()?;
                let masks = plan.masks.to_vec2::<u32>()?;
                let counts = plan.counts.to_vec1::<i32>()?;
                for (grp, want) in host_plan(&case, &sel, &nsel, queries).iter().enumerate() {
                    let n = counts[grp] as usize;
                    let got = blocks[grp][..n]
                        .iter()
                        .copied()
                        .zip(masks[grp][..n].iter().copied())
                        .collect::<Vec<_>>();
                    assert_eq!(&got, want, "{case:?} queries {queries} group {grp}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn grouped_matches_the_per_query_kernel_and_repeats_bitwise() -> Result<()> {
        let Some(dev) = sm70_device()? else {
            return Ok(());
        };
        let tp4 = |kv_len, tokens| Case {
            kv_len,
            tokens,
            topk: 512,
            q_heads: 6,
            kv_heads: 1,
        };
        let cases = [
            tp4(8189, 64),
            tp4(8189, 1003),
            tp4(8189, 4096),
            tp4(32766, 64),
            tp4(32766, 1000),
            tp4(32766, 4096),
            // few keys per row so each one matters, and two kv heads
            Case {
                kv_len: 2003,
                tokens: 333,
                topk: 8,
                q_heads: 12,
                kv_heads: 2,
            },
            // four queries per CTA
            Case {
                kv_len: 5000,
                tokens: 77,
                topk: 16,
                q_heads: 12,
                kv_heads: 1,
            },
            // TP8: three q heads on the kv head, eight queries per CTA in a 32-row tile
            Case {
                kv_len: 8189,
                tokens: 1003,
                topk: 512,
                q_heads: 3,
                kv_heads: 1,
            },
            Case {
                kv_len: 2003,
                tokens: 333,
                topk: 8,
                q_heads: 3,
                kv_heads: 1,
            },
            // groups that do not divide 48 rows: 40 rows for eight queries of five heads, 32 for four heads
            Case {
                kv_len: 3001,
                tokens: 150,
                topk: 16,
                q_heads: 5,
                kv_heads: 1,
            },
            Case {
                kv_len: 3001,
                tokens: 150,
                topk: 16,
                q_heads: 4,
                kv_heads: 1,
            },
        ];
        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        for case in cases {
            let mut rng = Rng::new((case.kv_len * 31 + case.tokens) as u64);
            let paged = paged_kv(&case, &mut rng, &dev)?;
            let (sel, nsel) = selections(&case, &mut rng);
            let selected = Tensor::from_vec(sel, (case.tokens, case.topk), &dev)?;
            let n_selected = Tensor::from_vec(nsel, case.tokens, &dev)?;
            let q = (0..case.tokens * case.q_heads * HEAD_DIM)
                .map(|_| f16::from_f32(rng.uniform(Q_RANGE)))
                .collect::<Vec<_>>();
            let q = Tensor::from_vec(q, (case.tokens, case.q_heads, HEAD_DIM), &dev)?;
            let args = GroupedQsaArgs {
                q: &q,
                key_cache: &paged.key_cache,
                value_cache: &paged.value_cache,
                block_table: &paged.block_table,
                kv_len: case.kv_len,
                selected: &selected,
                n_selected: &n_selected,
                ratio: RATIO,
                scale,
                staging: None,
            };
            let kv_lens = Tensor::from_vec(vec![case.kv_len as u32], 1, &dev)?;
            let layout =
                TokenLayout::from_host(&[(0, case.tokens)], &[case.kv_len], case.tokens, &dev)?;
            let paged_view = PagedView {
                block_tables: &paged.block_table,
                kv_lens: &kv_lens,
                block_size: BLOCK_SIZE,
            };
            let shape = QsaShape {
                ratio: RATIO,
                topk: case.topk,
                half_rot: HALF_ROT,
                n_index_heads: INDEX_HEADS,
            };
            let want = qsa_attention(QsaAttentionArgs {
                q: &q,
                key_cache: &paged.key_cache,
                value_cache: &paged.value_cache,
                layout: &layout,
                paged: &paged_view,
                selected: &selected,
                n_selected: &n_selected,
                shape: &shape,
                n_kv_heads: case.kv_heads,
                scale,
            })?;

            for limit in SG_QUERY_LIMITS {
                let got = attention_with_query_limit(&args, Some(limit), None)?
                    .expect("the grouped kernel takes these shapes");
                let (g, w) = (host_f32(&got)?, host_f32(&want)?);
                assert!(
                    g.iter().all(|x| x.is_finite()),
                    "{case:?} limit={limit}: non-finite output"
                );
                let max_abs = g
                    .iter()
                    .zip(&w)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                let dot = g
                    .iter()
                    .zip(&w)
                    .map(|(a, b)| f64::from(*a) * f64::from(*b))
                    .sum::<f64>();
                let norm = |x: &[f32]| x.iter().map(|a| f64::from(*a).powi(2)).sum::<f64>().sqrt();
                let cosine = dot / (norm(&g) * norm(&w));
                eprintln!("[v100] grouped QSA {case:?} limit={limit}: max_abs={max_abs:.2e} cosine={cosine:.7}");
                assert!(
                    max_abs <= MAX_ABS_TOLERANCE && cosine >= MIN_COSINE,
                    "{case:?} limit={limit}: max_abs={max_abs} cosine={cosine}"
                );

                let again = attention_with_query_limit(&args, Some(limit), None)?
                    .expect("the grouped kernel takes these shapes");
                assert_eq!(
                    bits(&got)?,
                    bits(&again)?,
                    "{case:?} limit={limit}: repeated run differs"
                );
            }
        }
        Ok(())
    }

    /// Page table of the same physical layout as `paged_kv`, but with each sequence position's slot held in
    /// `slot_mapping`: `slot = page * BLOCK_SIZE + position_in_page`, exactly as the cache manager numbers them.
    fn slot_map(table: &[u32], kv_len: usize) -> Vec<i64> {
        (0..kv_len)
            .map(|pos| {
                (table[pos / BLOCK_SIZE] as i64) * BLOCK_SIZE as i64 + (pos % BLOCK_SIZE) as i64
            })
            .collect()
    }

    /// Reads rows `[0, kv_len)` of the sequence through `table`, then narrows out the chunk `[at, kv_len)`:
    /// the gather kernel addresses every output row from `cu_seq_lens`'s offset, so it can only start at zero.
    fn paged_range(
        paged: &PagedKv,
        table: &Tensor,
        at: usize,
        kv_len: usize,
        dev: &Device,
    ) -> Result<(Tensor, Tensor)> {
        let cu = Tensor::from_vec(vec![0u32, kv_len as u32], 2, dev)?;
        let (k, v) = mistralrs_paged_attn::gather_kv_cache(
            &paged.key_cache,
            &paged.value_cache,
            None,
            None,
            table,
            &cu,
            kv_len,
            DType::F16,
        )?;
        let rows = kv_len - at;
        Ok((
            k.narrow(0, at, rows)?.contiguous()?,
            v.narrow(0, at, rows)?.contiguous()?,
        ))
    }

    /// One layer's forward call over rows `[at, end)`: stage the chunk and read back the rows the grouped
    /// kernel would then use, or `None` when this call did not stage anything.
    fn staged_rows(
        staging: &QsaStaging,
        paged: &PagedKv,
        table: &Tensor,
        slots: &[i64],
        at: usize,
        end: usize,
        dev: &Device,
    ) -> Result<Option<(Tensor, Tensor)>> {
        let (k, v) = paged_range(paged, table, at, end, dev)?;
        let chunk = Tensor::from_vec(slots[at..end].to_vec(), end - at, dev)?;
        let proof = StagingProof::new(&chunk, table, BLOCK_SIZE, at, end - at)?;
        staging.begin_call();
        let staged = match proof {
            Some(proof) => staging.stage_chunk(
                &k,
                &v,
                end,
                &paged.key_cache,
                &paged.value_cache,
                table,
                &proof,
            )?,
            None => false,
        };
        let rows = if staged { staging.staged(end) } else { None };
        staging.finish_call(true);
        Ok(rows)
    }

    /// The page table, not the slot numbering, is what admits a chunk: its slots must address the positions
    /// the paged metadata claims, through this sequence's own pages. Runs without a device.
    #[test]
    fn staging_proof_needs_the_page_table_to_address_the_chunk() -> Result<()> {
        let dev = Device::Cpu;
        let bs = BLOCK_SIZE as i64;
        let table = Tensor::from_vec(vec![7u32, 9], (1, 2), &dev)?;
        let slots = Tensor::from_vec(vec![7 * bs, 7 * bs + 1], 2, &dev)?;
        let proof = StagingProof::new(&slots, &table, BLOCK_SIZE, 0, 2)?
            .expect("the table addresses these slots at these positions");
        assert_eq!((proof.first_pos, proof.rows), (0, 2));
        // A padded slot, a slot on a page the table does not put there, and a run one position later: refused.
        let padded = Tensor::from_vec(vec![7 * bs, -1], 2, &dev)?;
        assert_eq!(StagingProof::new(&padded, &table, BLOCK_SIZE, 0, 2)?, None);
        let foreign = Tensor::from_vec(vec![8 * bs, 8 * bs + 1], 2, &dev)?;
        assert_eq!(StagingProof::new(&foreign, &table, BLOCK_SIZE, 0, 2)?, None);
        assert_eq!(StagingProof::new(&slots, &table, BLOCK_SIZE, 1, 2)?, None);
        // A table too short for the run, an empty chunk, and a run past the cap: refused.
        let short = Tensor::from_vec(vec![7u32], (1, 1), &dev)?;
        let run = Tensor::from_vec(
            (0..BLOCK_SIZE as i64 + 8)
                .map(|u| 7 * bs + u)
                .collect::<Vec<_>>(),
            BLOCK_SIZE + 8,
            &dev,
        )?;
        assert_eq!(
            StagingProof::new(&run, &short, BLOCK_SIZE, 0, BLOCK_SIZE + 8)?,
            None
        );
        assert_eq!(StagingProof::new(&slots, &table, BLOCK_SIZE, 0, 0)?, None);
        assert_eq!(
            StagingProof::new(&slots, &table, BLOCK_SIZE, sg_staging_max_rows(), 2)?,
            None
        );
        // The padded `[1, tokens]` mapping reads like the packed one; a mapping of another dtype does not.
        let padded_map = Tensor::from_vec(vec![7 * bs, 7 * bs + 1], (1, 2), &dev)?;
        assert!(StagingProof::new(&padded_map, &table, BLOCK_SIZE, 0, 2)?.is_some());
        let floats = Tensor::from_vec(vec![7.0f32, 8.0], 2, &dev)?;
        assert_eq!(StagingProof::new(&floats, &table, BLOCK_SIZE, 0, 2)?, None);
        Ok(())
    }

    #[test]
    fn staging_reallocation_keeps_live_prefixes_and_zeros_tail() -> Result<()> {
        const OLD_ROWS: usize = 4096;
        const NEW_ROWS: usize = 8192;
        const KV_HEADS: usize = 1;
        let dev = Device::Cpu;
        let staging = QsaStaging::empty();
        let mut state = staging.lock();
        state.allocate(OLD_ROWS, KV_HEADS, HEAD_DIM, &dev)?;
        let prefix_shape = (OLD_ROWS, KV_HEADS, HEAD_DIM);
        let keys = Tensor::full(f16::from_f32(0.25), prefix_shape, &dev)?;
        let values = Tensor::full(f16::from_f32(-0.75), prefix_shape, &dev)?;
        state.copy_rows(0, OLD_ROWS, &keys, &values)?;
        state.rows = OLD_ROWS;
        state.fresh = true;
        state.allocate(NEW_ROWS, KV_HEADS, HEAD_DIM, &dev)?;
        assert_eq!(state.capacity(), NEW_ROWS);
        assert_eq!(state.rows, OLD_ROWS);
        for (buffer, expected) in [
            (state.key.as_ref().unwrap(), &keys),
            (state.value.as_ref().unwrap(), &values),
        ] {
            assert_eq!(bits(&buffer.narrow(0, 0, OLD_ROWS)?)?, bits(expected)?);
            assert!(buffer
                .narrow(0, OLD_ROWS, NEW_ROWS - OLD_ROWS)?
                .flatten_all()?
                .to_vec1::<f16>()?
                .iter()
                .all(|value| *value == f16::ZERO));
        }
        let next_keys = Tensor::full(f16::from_f32(1.25), prefix_shape, &dev)?;
        let next_values = Tensor::full(f16::from_f32(2.75), prefix_shape, &dev)?;
        state.copy_rows(OLD_ROWS, NEW_ROWS, &next_keys, &next_values)?;
        state.rows = NEW_ROWS;
        for (buffer, prefix, next) in [
            (state.key.as_ref().unwrap(), &keys, &next_keys),
            (state.value.as_ref().unwrap(), &values, &next_values),
        ] {
            assert_eq!(bits(&buffer.narrow(0, 0, OLD_ROWS)?)?, bits(prefix)?);
            assert_eq!(bits(&buffer.narrow(0, OLD_ROWS, OLD_ROWS)?)?, bits(next)?);
        }
        state.reset();
        state.allocate(NEW_ROWS, KV_HEADS, HEAD_DIM, &dev)?;
        assert_eq!(state.rows, 0);
        for buffer in [state.key.as_ref().unwrap(), state.value.as_ref().unwrap()] {
            assert!(buffer
                .flatten_all()?
                .to_vec1::<f16>()?
                .iter()
                .all(|value| *value == f16::ZERO));
        }
        Ok(())
    }

    /// One chunk per call, appended to the staging buffers instead of gathered: the rows the kernel reads must
    /// be the paged cache's rows bit for bit, and no gather may be asked for after the first chunk.
    #[test]
    fn staging_holds_every_chunk_of_a_sequence_in_position_order() -> Result<()> {
        let Some(dev) = sm70_device()? else {
            return Ok(());
        };
        let chunk = 1024;
        let case = Case {
            kv_len: 8192,
            tokens: 8192,
            topk: 64,
            q_heads: 6,
            kv_heads: 1,
        };
        let mut rng = Rng::new(0x5eed);
        let paged = paged_kv(&case, &mut rng, &dev)?;
        let table = paged.block_table.clone();
        let slots = slot_map(&table.to_vec2::<u32>()?[0], case.kv_len);
        let staging = QsaStaging::empty();
        let mut at = 0;
        while at < case.kv_len {
            let end = (at + chunk).min(case.kv_len);
            let (sk, sv) = staged_rows(&staging, &paged, &table, &slots, at, end, &dev)?
                .expect("rows [0, end) are staged");
            let (gk, gv) = paged_range(&paged, &table, 0, end, &dev)?;
            assert_eq!(bits(&sk.narrow(0, 0, end)?)?, bits(&gk)?, "keys at {end}");
            assert_eq!(bits(&sv.narrow(0, 0, end)?)?, bits(&gv)?, "values at {end}");
            at = end;
        }
        // A chunk that does not continue the staged rows is staged from scratch, not served from them.
        let restart = StagingProof::new(
            &Tensor::from_vec(slots[..chunk].to_vec(), chunk, &dev)?,
            &table,
            BLOCK_SIZE,
            0,
            chunk,
        )?
        .expect("the first chunk's own run");
        let (k, v) = paged_range(&paged, &table, 0, chunk, &dev)?;
        staging.begin_call();
        assert!(staging.stage_chunk(
            &k,
            &v,
            chunk,
            &paged.key_cache,
            &paged.value_cache,
            &table,
            &restart
        )?);
        let (rk, rv) = staging
            .staged(chunk)
            .expect("rows [0, chunk) are staged again");
        let (gk, gv) = paged_range(&paged, &table, 0, chunk, &dev)?;
        assert_eq!(bits(&rk.narrow(0, 0, chunk)?)?, bits(&gk)?);
        assert_eq!(bits(&rv.narrow(0, 0, chunk)?)?, bits(&gv)?);
        staging.finish_call(true);
        Ok(())
    }

    /// A prefix cache hit leaves rows below the first staged chunk: they are gathered once into the buffers and
    /// the chunk is appended above them, which must match a full gather.
    #[test]
    fn staging_gathers_a_cached_prefix_below_the_first_chunk() -> Result<()> {
        let Some(dev) = sm70_device()? else {
            return Ok(());
        };
        let prefix = 2048;
        let chunk = 1024;
        let kv_len = prefix + chunk;
        let case = Case {
            kv_len,
            tokens: kv_len,
            topk: 64,
            q_heads: 6,
            kv_heads: 1,
        };
        let mut rng = Rng::new(0xc0ffee);
        let paged = paged_kv(&case, &mut rng, &dev)?;
        let table = paged.block_table.clone();
        let slots = slot_map(&table.to_vec2::<u32>()?[0], kv_len);
        let staging = QsaStaging::empty();
        let (sk, sv) = staged_rows(&staging, &paged, &table, &slots, prefix, kv_len, &dev)?
            .expect("the chunk above the cached prefix is staged");
        let (gk, gv) = paged_range(&paged, &table, 0, kv_len, &dev)?;
        assert_eq!(bits(&sk.narrow(0, 0, kv_len)?)?, bits(&gk)?, "keys");
        assert_eq!(bits(&sv.narrow(0, 0, kv_len)?)?, bits(&gv)?, "values");
        Ok(())
    }

    /// Rows staged from one set of pages are never served to a chunk whose page table puts those positions
    /// elsewhere, even in the same cache tensor, where only the block ids give the difference away.
    #[test]
    fn staging_trusts_staged_rows_only_through_the_same_pages() -> Result<()> {
        let Some(dev) = sm70_device()? else {
            return Ok(());
        };
        let half = 4096;
        let case = Case {
            kv_len: 2 * half,
            tokens: 2 * half,
            topk: 64,
            q_heads: 6,
            kv_heads: 1,
        };
        let mut rng = Rng::new(0xfeed);
        let paged = paged_kv(&case, &mut rng, &dev)?;
        let used = case.kv_len.div_ceil(BLOCK_SIZE);
        let first = paged.block_table.to_vec2::<u32>()?[0].clone();
        let table_a = Tensor::from_vec(first.clone(), (1, used), &dev)?;
        let slots_a = slot_map(&first, case.kv_len);
        let staging = QsaStaging::empty();
        let (ak, av) = staged_rows(&staging, &paged, &table_a, &slots_a, 0, half, &dev)?
            .expect("the first half is staged");
        let (half_k, half_v) = paged_range(&paged, &table_a, 0, half, &dev)?;
        assert_eq!(bits(&ak.narrow(0, 0, half)?)?, bits(&half_k)?);
        assert_eq!(bits(&av.narrow(0, 0, half)?)?, bits(&half_v)?);
        // The same cache, but a table that gives the first half the pages the second half held.
        let swapped: Vec<u32> = first[used / 2..]
            .iter()
            .chain(&first[..used / 2])
            .copied()
            .collect();
        let table_b = Tensor::from_vec(swapped.clone(), (1, used), &dev)?;
        let slots_b = slot_map(&swapped, case.kv_len);
        let (bk, bv) = staged_rows(
            &staging,
            &paged,
            &table_b,
            &slots_b,
            half,
            case.kv_len,
            &dev,
        )?
        .expect("the second half is staged");
        let (gk, gv) = paged_range(&paged, &table_b, 0, case.kv_len, &dev)?;
        assert_eq!(bits(&bk.narrow(0, 0, case.kv_len)?)?, bits(&gk)?, "keys");
        assert_eq!(bits(&bv.narrow(0, 0, case.kv_len)?)?, bits(&gv)?, "values");
        // What was staged under the first table is not what this one addresses: it had to be gathered again.
        assert_ne!(bits(&bk.narrow(0, 0, half)?)?, bits(&half_k)?);
        Ok(())
    }

    /// Rows survive only a call that staged them: a call that took another route, failed, or invalidated the
    /// buffers drops them, so a later chunk can never extend rows that belong to an earlier one. Runs without
    /// a device, because a chunk at position zero needs no gather.
    #[test]
    fn staging_drops_rows_a_call_did_not_stage() -> Result<()> {
        let dev = Device::Cpu;
        let case = Case {
            kv_len: 4,
            tokens: 4,
            topk: 4,
            q_heads: 1,
            kv_heads: 1,
        };
        let mut rng = Rng::new(3);
        let paged = paged_kv(&case, &mut rng, &dev)?;
        let table = paged.block_table.clone();
        let slots = slot_map(&table.to_vec2::<u32>()?[0], case.kv_len);
        let proof = StagingProof::new(
            &Tensor::from_vec(slots, case.kv_len, &dev)?,
            &table,
            BLOCK_SIZE,
            0,
            case.kv_len,
        )?
        .expect("the table addresses the chunk");
        let k = Tensor::zeros((case.kv_len, 1, HEAD_DIM), DType::F16, &dev)?;
        let v = k.clone();
        let stage = |staging: &QsaStaging| -> Result<bool> {
            staging.stage_chunk(
                &k,
                &v,
                case.kv_len,
                &paged.key_cache,
                &paged.value_cache,
                &table,
                &proof,
            )
        };
        let staging = QsaStaging::empty();
        staging.begin_call();
        assert!(stage(&staging)?);
        assert!(
            staging.staged(case.kv_len).is_some(),
            "the call that staged the rows reads them"
        );
        staging.finish_call(true);
        // A call that staged nothing may not read what an earlier call left behind.
        staging.begin_call();
        assert!(staging.staged(case.kv_len).is_none());
        staging.finish_call(true);
        // A call that staged rows but failed keeps nothing either.
        staging.begin_call();
        assert!(stage(&staging)?);
        staging.finish_call(false);
        staging.begin_call();
        assert!(staging.staged(case.kv_len).is_none());
        // And an explicit invalidation drops them at once.
        staging.begin_call();
        assert!(stage(&staging)?);
        staging.invalidate();
        assert!(staging.staged(case.kv_len).is_none());
        staging.finish_call(true);
        Ok(())
    }

    #[test]
    fn verify_attention_tc_bhtd_matches_3d_layout() -> Result<()> {
        let Some(dev) = sm70_device()? else {
            return Ok(());
        };
        let n_seqs = 2usize;
        let q_len = 5usize;
        let max_kv = 513usize;
        let topk = 64usize;
        let q_heads = 6usize;
        let kv_heads = 1usize;
        let case = Case {
            kv_len: max_kv,
            tokens: n_seqs * q_len,
            topk,
            q_heads,
            kv_heads,
        };
        let mut rng = Rng::new(0x4d3c);
        let paged = paged_kv(&case, &mut rng, &dev)?;
        let (sel, nsel) = selections(&case, &mut rng);
        let selected = Tensor::from_vec(sel, (n_seqs * q_len, topk), &dev)?;
        let n_selected = Tensor::from_vec(nsel, n_seqs * q_len, &dev)?;
        let block_tables = paged.block_table.repeat((n_seqs, 1))?;
        let kv_lens = Tensor::from_vec(vec![(max_kv - 19) as u32, max_kv as u32], n_seqs, &dev)?;
        let q_data = (0..n_seqs * q_len * q_heads * HEAD_DIM)
            .map(|_| f16::from_f32(rng.uniform(Q_RANGE)))
            .collect::<Vec<_>>();
        let q_4d = Tensor::from_vec(q_data, (n_seqs, q_heads, q_len, HEAD_DIM), &dev)?;
        let q_3d =
            q_4d.transpose(1, 2)?
                .contiguous()?
                .reshape((n_seqs * q_len, q_heads, HEAD_DIM))?;
        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        let make_args = |q| VerifyQsaTcArgs {
            q,
            key_cache: &paged.key_cache,
            value_cache: &paged.value_cache,
            block_tables: &block_tables,
            kv_lens: &kv_lens,
            selected: Some(&selected),
            n_selected: Some(&n_selected),
            gate: None,
            n_seqs,
            q_len,
            n_kv_heads: kv_heads,
            block_size: BLOCK_SIZE,
            ratio: RATIO,
            max_blocks: max_kv.div_ceil(RATIO),
            packed_int8: false,
            scale,
        };
        let want = verify_attention_tc(&make_args(&q_3d))?
            .expect("verify_attention_tc should support 3D layout");
        let got = verify_attention_tc(&make_args(&q_4d))?
            .expect("verify_attention_tc should support 4D [B, H, T, D] layout");
        assert_eq!(got.dims(), want.dims());
        assert_eq!(bits(&got)?, bits(&want)?);
        Ok(())
    }

    #[test]
    fn verify_attention_tc_supports_1m_two_tile_plan() -> Result<()> {
        let Some(dev) = sm70_device()? else {
            return Ok(());
        };
        let kv_len = 1_048_575usize;
        let q_len = 4usize;
        let topk = 16usize;
        let q_heads = 4usize;
        let kv_heads = 1usize;
        let used_pages = kv_len.div_ceil(BLOCK_SIZE);
        let phys_pages = 16usize;
        let mut rng = Rng::new(0x1048_575);
        let head_elems = HEAD_DIM * BLOCK_SIZE;
        let k_vals: Vec<f16> = (0..phys_pages * kv_heads * head_elems)
            .map(|_| f16::from_f32(rng.uniform(1.0)))
            .collect();
        let v_vals: Vec<f16> = (0..phys_pages * kv_heads * head_elems)
            .map(|_| f16::from_f32(rng.uniform(1.0)))
            .collect();
        let key_cache = Tensor::from_vec(
            k_vals,
            (phys_pages, kv_heads, HEAD_DIM / X, BLOCK_SIZE, X),
            &dev,
        )?;
        let value_cache =
            Tensor::from_vec(v_vals, (phys_pages, kv_heads, HEAD_DIM, BLOCK_SIZE), &dev)?;
        let table: Vec<u32> = (0..used_pages).map(|p| (p % phys_pages) as u32).collect();
        let block_tables = Tensor::from_vec(table, (1, used_pages), &dev)?;
        let kv_lens = Tensor::from_vec(vec![kv_len as u32], 1, &dev)?;
        let mut sel = vec![-1i32; q_len * topk];
        let mut nsel = vec![0i32; q_len];
        for qi in 0..q_len {
            let picks: [i32; 8] = [
                qi as i32,
                100 + qi as i32,
                131_070,
                131_071,
                131_072,
                131_073 + qi as i32,
                262_136 + qi as i32,
                262_141,
            ];
            sel[qi * topk..qi * topk + picks.len()].copy_from_slice(&picks);
            nsel[qi] = picks.len() as i32;
        }
        let selected = Tensor::from_vec(sel, (q_len, topk), &dev)?;
        let n_selected = Tensor::from_vec(nsel, q_len, &dev)?;
        let q_data: Vec<f16> = (0..q_len * q_heads * HEAD_DIM)
            .map(|_| f16::from_f32(rng.uniform(Q_RANGE)))
            .collect();
        let q = Tensor::from_vec(q_data, (q_len, q_heads, HEAD_DIM), &dev)?;
        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        let got = verify_attention_tc(&VerifyQsaTcArgs {
            q: &q,
            key_cache: &key_cache,
            value_cache: &value_cache,
            block_tables: &block_tables,
            kv_lens: &kv_lens,
            selected: Some(&selected),
            n_selected: Some(&n_selected),
            gate: None,
            n_seqs: 1,
            q_len,
            n_kv_heads: kv_heads,
            block_size: BLOCK_SIZE,
            ratio: RATIO,
            max_blocks: kv_len.div_ceil(RATIO),
            packed_int8: false,
            scale,
        })?
        .expect("1M verify_attention_tc must not bail past 512K");
        let layout = TokenLayout::from_host(&[(0, q_len)], &[kv_len], q_len, &dev)?;
        let paged = PagedView {
            block_tables: &block_tables,
            kv_lens: &kv_lens,
            block_size: BLOCK_SIZE,
        };
        let shape = QsaShape {
            ratio: RATIO,
            topk,
            half_rot: HALF_ROT,
            n_index_heads: INDEX_HEADS,
        };
        let want = qsa_attention(QsaAttentionArgs {
            q: &q,
            key_cache: &key_cache,
            value_cache: &value_cache,
            layout: &layout,
            paged: &paged,
            selected: &selected,
            n_selected: &n_selected,
            shape: &shape,
            n_kv_heads: kv_heads,
            scale,
        })?;
        let (g, w) = (host_f32(&got)?, host_f32(&want)?);
        assert!(g.iter().all(|v| v.is_finite()));
        let max_abs = g
            .iter()
            .zip(&w)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        let dot = g
            .iter()
            .zip(&w)
            .map(|(a, b)| f64::from(*a) * f64::from(*b))
            .sum::<f64>();
        let norm = |xs: &[f32]| xs.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>().sqrt();
        let cosine = dot / (norm(&g) * norm(&w));
        assert!(
            max_abs <= MAX_ABS_TOLERANCE && cosine >= MIN_COSINE,
            "1M verify_tc mismatch: max_abs={max_abs} cosine={cosine}"
        );
        Ok(())
    }

    fn assert_close(got: &Tensor, want: &Tensor, label: &str) -> Result<()> {
        let (g, w) = (host_f32(got)?, host_f32(want)?);
        assert!(
            g.iter().all(|v| v.is_finite()),
            "{label}: non-finite output"
        );
        let max_abs = g
            .iter()
            .zip(&w)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        let dot = g
            .iter()
            .zip(&w)
            .map(|(a, b)| f64::from(*a) * f64::from(*b))
            .sum::<f64>();
        let norm = |xs: &[f32]| xs.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>().sqrt();
        let cosine = dot / (norm(&g) * norm(&w));
        assert!(
            max_abs <= MAX_ABS_TOLERANCE && cosine >= MIN_COSINE,
            "{label}: max_abs={max_abs} cosine={cosine}"
        );
        Ok(())
    }

    #[test]
    fn verify_attention_tc_short_dense_and_dynamic_splits_parity() -> Result<()> {
        let Some(dev) = sm70_device()? else {
            return Ok(());
        };
        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        let topk = 512usize;
        let q_len = 8usize;
        let q_heads = 4usize;
        let kv_heads = 1usize;
        // Covers short_dense (128, 2048 boundary) and sparse (4097) with dynamic active_splits.
        for kv_len in [128usize, 2048, 4097] {
            let case = Case {
                kv_len,
                tokens: q_len,
                topk,
                q_heads,
                kv_heads,
            };
            let mut rng = Rng::new(kv_len as u64 ^ 0x51a7);
            let paged = paged_kv(&case, &mut rng, &dev)?;
            let (sel, nsel) = selections(&case, &mut rng);
            let selected = Tensor::from_vec(sel, (q_len, topk), &dev)?;
            let n_selected = Tensor::from_vec(nsel, q_len, &dev)?;
            let kv_lens = Tensor::from_vec(vec![kv_len as u32], 1, &dev)?;
            let q_data: Vec<f16> = (0..q_len * q_heads * HEAD_DIM)
                .map(|_| f16::from_f32(rng.uniform(Q_RANGE)))
                .collect();
            let q = Tensor::from_vec(q_data, (q_len, q_heads, HEAD_DIM), &dev)?;
            let layout = TokenLayout::from_host(&[(0, q_len)], &[kv_len], q_len, &dev)?;
            let paged_view = PagedView {
                block_tables: &paged.block_table,
                kv_lens: &kv_lens,
                block_size: BLOCK_SIZE,
            };
            let shape = QsaShape {
                ratio: RATIO,
                topk,
                half_rot: HALF_ROT,
                n_index_heads: INDEX_HEADS,
            };
            let want = qsa_attention(QsaAttentionArgs {
                q: &q,
                key_cache: &paged.key_cache,
                value_cache: &paged.value_cache,
                layout: &layout,
                paged: &paged_view,
                selected: &selected,
                n_selected: &n_selected,
                shape: &shape,
                n_kv_heads: kv_heads,
                scale,
            })?;
            let sparse_out = verify_attention_tc(&VerifyQsaTcArgs {
                q: &q,
                key_cache: &paged.key_cache,
                value_cache: &paged.value_cache,
                block_tables: &paged.block_table,
                kv_lens: &kv_lens,
                selected: Some(&selected),
                n_selected: Some(&n_selected),
                gate: None,
                n_seqs: 1,
                q_len,
                n_kv_heads: kv_heads,
                block_size: BLOCK_SIZE,
                ratio: RATIO,
                max_blocks: kv_len.div_ceil(RATIO).max(topk),
                packed_int8: false,
                scale,
            })?
            .expect("verify_attention_tc sparse");
            assert_close(&sparse_out, &want, &format!("g4 sparse kv_len={kv_len}"))?;

            if kv_len <= topk * RATIO {
                let dense_out = verify_attention_tc(&VerifyQsaTcArgs {
                    q: &q,
                    key_cache: &paged.key_cache,
                    value_cache: &paged.value_cache,
                    block_tables: &paged.block_table,
                    kv_lens: &kv_lens,
                    selected: None,
                    n_selected: None,
                    gate: None,
                    n_seqs: 1,
                    q_len,
                    n_kv_heads: kv_heads,
                    block_size: BLOCK_SIZE,
                    ratio: RATIO,
                    max_blocks: topk,
                    packed_int8: false,
                    scale,
                })?
                .expect("verify_attention_tc short_dense");
                assert_close(
                    &dense_out,
                    &sparse_out,
                    &format!("short_dense vs sparse kv_len={kv_len}"),
                )?;
            }

            #[cfg(target_family = "unix")]
            {
                let pages = paged.key_cache.dim(0)?;
                let keys = paged
                    .key_cache
                    .transpose(2, 3)?
                    .contiguous()?
                    .reshape((pages, kv_heads, BLOCK_SIZE, HEAD_DIM))?;
                let values = paged.value_cache.transpose(2, 3)?.contiguous()?;
                let packed = crate::v100::qsa_int8_test::quantize_pages(&keys, &values)?;
                let ref_k = packed
                    .reference_key
                    .reshape((pages, kv_heads, BLOCK_SIZE, HEAD_DIM / X, X))?
                    .transpose(2, 3)?
                    .contiguous()?;
                let ref_v = packed.reference_value.transpose(2, 3)?.contiguous()?;
                let want_i8 = qsa_attention(QsaAttentionArgs {
                    q: &q,
                    key_cache: &ref_k,
                    value_cache: &ref_v,
                    layout: &layout,
                    paged: &paged_view,
                    selected: &selected,
                    n_selected: &n_selected,
                    shape: &shape,
                    n_kv_heads: kv_heads,
                    scale,
                })?;
                let sparse_i8 = verify_attention_tc(&VerifyQsaTcArgs {
                    q: &q,
                    key_cache: &packed.key,
                    value_cache: &packed.value,
                    block_tables: &paged.block_table,
                    kv_lens: &kv_lens,
                    selected: Some(&selected),
                    n_selected: Some(&n_selected),
                    gate: None,
                    n_seqs: 1,
                    q_len,
                    n_kv_heads: kv_heads,
                    block_size: BLOCK_SIZE,
                    ratio: RATIO,
                    max_blocks: kv_len.div_ceil(RATIO).max(topk),
                    packed_int8: true,
                    scale,
                })?
                .expect("verify_attention_tc i8g64 sparse");
                assert_close(
                    &sparse_i8,
                    &want_i8,
                    &format!("g4 i8 sparse kv_len={kv_len}"),
                )?;
                if kv_len <= topk * RATIO {
                    let dense_i8 = verify_attention_tc(&VerifyQsaTcArgs {
                        q: &q,
                        key_cache: &packed.key,
                        value_cache: &packed.value,
                        block_tables: &paged.block_table,
                        kv_lens: &kv_lens,
                        selected: None,
                        n_selected: None,
                        gate: None,
                        n_seqs: 1,
                        q_len,
                        n_kv_heads: kv_heads,
                        block_size: BLOCK_SIZE,
                        ratio: RATIO,
                        max_blocks: topk,
                        packed_int8: true,
                        scale,
                    })?
                    .expect("verify_attention_tc i8g64 short_dense");
                    assert_close(
                        &dense_i8,
                        &sparse_i8,
                        &format!("i8g64 short_dense vs sparse kv_len={kv_len}"),
                    )?;
                }
            }
        }
        Ok(())
    }

    #[test]
    fn verify_attention_tc_tp2_group8_single_slice_parity() -> Result<()> {
        let Some(dev) = sm70_device()? else {
            return Ok(());
        };
        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        let topk = 512usize;
        let q_len = 8usize;
        let q_heads = 8usize;
        let kv_heads = 1usize;
        for kv_len in [512usize, 2048, 4097] {
            let case = Case {
                kv_len,
                tokens: q_len,
                topk,
                q_heads,
                kv_heads,
            };
            let mut rng = Rng::new(kv_len as u64 ^ 0x8888);
            let paged = paged_kv(&case, &mut rng, &dev)?;
            let (sel, nsel) = selections(&case, &mut rng);
            let selected = Tensor::from_vec(sel, (q_len, topk), &dev)?;
            let n_selected = Tensor::from_vec(nsel, q_len, &dev)?;
            let kv_lens = Tensor::from_vec(vec![kv_len as u32], 1, &dev)?;
            let q_data: Vec<f16> = (0..q_len * q_heads * HEAD_DIM)
                .map(|_| f16::from_f32(rng.uniform(Q_RANGE)))
                .collect();
            let q = Tensor::from_vec(q_data, (q_len, q_heads, HEAD_DIM), &dev)?;
            let layout = TokenLayout::from_host(&[(0, q_len)], &[kv_len], q_len, &dev)?;
            let paged_view = PagedView {
                block_tables: &paged.block_table,
                kv_lens: &kv_lens,
                block_size: BLOCK_SIZE,
            };
            let shape = QsaShape {
                ratio: RATIO,
                topk,
                half_rot: HALF_ROT,
                n_index_heads: INDEX_HEADS,
            };
            let want = qsa_attention(QsaAttentionArgs {
                q: &q,
                key_cache: &paged.key_cache,
                value_cache: &paged.value_cache,
                layout: &layout,
                paged: &paged_view,
                selected: &selected,
                n_selected: &n_selected,
                shape: &shape,
                n_kv_heads: kv_heads,
                scale,
            })?;
            let got = verify_attention_tc(&VerifyQsaTcArgs {
                q: &q,
                key_cache: &paged.key_cache,
                value_cache: &paged.value_cache,
                block_tables: &paged.block_table,
                kv_lens: &kv_lens,
                selected: Some(&selected),
                n_selected: Some(&n_selected),
                gate: None,
                n_seqs: 1,
                q_len,
                n_kv_heads: kv_heads,
                block_size: BLOCK_SIZE,
                ratio: RATIO,
                max_blocks: kv_len.div_ceil(RATIO).max(topk),
                packed_int8: false,
                scale,
            })?
            .expect("verify_attention_tc group=8");
            assert_close(&got, &want, &format!("g8 kv_len={kv_len}"))?;
            if kv_len <= topk * RATIO {
                let dense = verify_attention_tc(&VerifyQsaTcArgs {
                    q: &q,
                    key_cache: &paged.key_cache,
                    value_cache: &paged.value_cache,
                    block_tables: &paged.block_table,
                    kv_lens: &kv_lens,
                    selected: None,
                    n_selected: None,
                    gate: None,
                    n_seqs: 1,
                    q_len,
                    n_kv_heads: kv_heads,
                    block_size: BLOCK_SIZE,
                    ratio: RATIO,
                    max_blocks: topk,
                    packed_int8: false,
                    scale,
                })?
                .expect("verify_attention_tc g8 short_dense");
                assert_close(&dense, &got, &format!("g8 short_dense kv_len={kv_len}"))?;
            }
        }
        Ok(())
    }

    #[test]
    fn verify_attention_tc_fused_gate_mul_matches_unfused() -> Result<()> {
        let Some(dev) = sm70_device()? else {
            return Ok(());
        };
        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        let q_len = 8usize;
        let q_heads = 4usize;
        let kv_heads = 1usize;
        // kv_len=8 exercises splits=1 epilogue; kv_len=512 exercises splits>1 reduce epilogue.
        for (kv_len, max_blocks) in [(8usize, 2usize), (512, 512)] {
            let case = Case {
                kv_len,
                tokens: q_len,
                topk: 512,
                q_heads,
                kv_heads,
            };
            let mut rng = Rng::new(kv_len as u64 ^ 0x6a7e);
            let paged = paged_kv(&case, &mut rng, &dev)?;
            let kv_lens = Tensor::from_vec(vec![kv_len as u32], 1, &dev)?;
            let q_data: Vec<f16> = (0..q_len * q_heads * HEAD_DIM)
                .map(|_| f16::from_f32(rng.uniform(Q_RANGE)))
                .collect();
            let q = Tensor::from_vec(q_data, (q_len, q_heads, HEAD_DIM), &dev)?;
            let merged_data: Vec<f16> = (0..q_len * q_heads * 2 * HEAD_DIM)
                .map(|_| f16::from_f32(rng.uniform(2.0)))
                .collect();
            let merged = Tensor::from_vec(merged_data, (1, q_len, q_heads, 2 * HEAD_DIM), &dev)?;
            let gate = merged.narrow(3, HEAD_DIM, HEAD_DIM)?;
            let ungated = verify_attention_tc(&VerifyQsaTcArgs {
                q: &q,
                key_cache: &paged.key_cache,
                value_cache: &paged.value_cache,
                block_tables: &paged.block_table,
                kv_lens: &kv_lens,
                selected: None,
                n_selected: None,
                gate: None,
                n_seqs: 1,
                q_len,
                n_kv_heads: kv_heads,
                block_size: BLOCK_SIZE,
                ratio: RATIO,
                max_blocks,
                packed_int8: false,
                scale,
            })?
            .expect("ungated verify_attention_tc");
            let want = crate::v100::qsa_gate::gate_mul(
                &ungated.reshape((1, q_len, q_heads * HEAD_DIM))?,
                &gate,
            )?
            .expect("qsa_gate::gate_mul");
            let got = verify_attention_tc(&VerifyQsaTcArgs {
                q: &q,
                key_cache: &paged.key_cache,
                value_cache: &paged.value_cache,
                block_tables: &paged.block_table,
                kv_lens: &kv_lens,
                selected: None,
                n_selected: None,
                gate: Some(&gate),
                n_seqs: 1,
                q_len,
                n_kv_heads: kv_heads,
                block_size: BLOCK_SIZE,
                ratio: RATIO,
                max_blocks,
                packed_int8: false,
                scale,
            })?
            .expect("fused gate verify_attention_tc");
            assert_eq!(
                bits(&got)?,
                bits(&want)?,
                "fused gate mismatch at kv_len={kv_len} max_blocks={max_blocks}"
            );
        }
        Ok(())
    }

    #[test]
    fn verify_fused_splits_bounds_and_coresidency() {
        // TP4 (q=8, kv=2, r=8 -> base_ctas=2) gets splits=16 (32 CTAs <= 80).
        let tp4_s = unsafe { ffi::mistralrs_v100_qsa_verify_fused_splits(1, 8, 8, 2, 512) };
        assert_eq!(tp4_s, 16);
        // b=4 TP4 (base_ctas=8) caps splits at 10 (80 CTAs <= 80).
        let b4_s = unsafe { ffi::mistralrs_v100_qsa_verify_fused_splits(4, 8, 8, 2, 512) };
        assert_eq!(b4_s, 10);
        // kv_len <= 128 (max_blocks <= 32, max_pairs <= 16) uses single split.
        let short_s = unsafe { ffi::mistralrs_v100_qsa_verify_fused_splits(1, 8, 8, 2, 32) };
        assert_eq!(short_s, 1);
        // TP2 (q=16, kv=2, r=8 -> base_ctas=2) gets splits=16 (32 CTAs <= 80).
        let tp2_s = unsafe { ffi::mistralrs_v100_qsa_verify_fused_splits(1, 8, 16, 2, 512) };
        assert_eq!(tp2_s, 16);
    }

    #[test]
    fn verify_attention_tc_fused_coresident_parity_and_dual_epoch_replay() -> Result<()> {
        let Some(dev) = sm70_device()? else {
            return Ok(());
        };
        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        let q_heads = 8usize;
        let kv_heads = 2usize;
        let topk = 512usize;

        for q_len in [2usize, 8] {
            for kv_len in [16usize, 128, 512, 2048] {
                let case = Case {
                    kv_len,
                    tokens: q_len,
                    topk,
                    q_heads,
                    kv_heads,
                };
                let mut rng = Rng::new((kv_len as u64) ^ ((q_len as u64) << 20) ^ 0x51a7);
                let paged = paged_kv(&case, &mut rng, &dev)?;
                let (sel, nsel) = selections(&case, &mut rng);
                let selected = Tensor::from_vec(sel, (q_len, topk), &dev)?;
                let n_selected = Tensor::from_vec(nsel, q_len, &dev)?;
                let kv_lens = Tensor::from_vec(vec![kv_len as u32], 1, &dev)?;
                let q_data: Vec<f16> = (0..q_len * q_heads * HEAD_DIM)
                    .map(|_| f16::from_f32(rng.uniform(Q_RANGE)))
                    .collect();
                let q = Tensor::from_vec(q_data, (q_len, q_heads, HEAD_DIM), &dev)?;
                let gate_wide: Vec<f16> = (0..q_len * q_heads * 2 * HEAD_DIM)
                    .map(|_| f16::from_f32(rng.uniform(2.0)))
                    .collect();
                let gate_buf =
                    Tensor::from_vec(gate_wide, (1, q_len, q_heads, 2 * HEAD_DIM), &dev)?;
                let gate = gate_buf.narrow(3, HEAD_DIM, HEAD_DIM)?;
                let layout = TokenLayout::from_host(&[(0, q_len)], &[kv_len], q_len, &dev)?;
                let paged_view = PagedView {
                    block_tables: &paged.block_table,
                    kv_lens: &kv_lens,
                    block_size: BLOCK_SIZE,
                };
                let shape = QsaShape {
                    ratio: RATIO,
                    topk,
                    half_rot: HALF_ROT,
                    n_index_heads: INDEX_HEADS,
                };
                let want_f16 = qsa_attention(QsaAttentionArgs {
                    q: &q,
                    key_cache: &paged.key_cache,
                    value_cache: &paged.value_cache,
                    layout: &layout,
                    paged: &paged_view,
                    selected: &selected,
                    n_selected: &n_selected,
                    shape: &shape,
                    n_kv_heads: kv_heads,
                    scale,
                })?;
                let want_f16_gated = crate::v100::qsa_gate::gate_mul(
                    &want_f16.reshape((1, q_len, q_heads * HEAD_DIM))?,
                    &gate,
                )?
                .expect("qsa_gate::gate_mul")
                .reshape((q_len, q_heads, HEAD_DIM))?;

                let got_f16 = verify_attention_tc_inner(
                    &VerifyQsaTcArgs {
                        q: &q,
                        key_cache: &paged.key_cache,
                        value_cache: &paged.value_cache,
                        block_tables: &paged.block_table,
                        kv_lens: &kv_lens,
                        selected: None,
                        n_selected: None,
                        gate: Some(&gate),
                        n_seqs: 1,
                        q_len,
                        n_kv_heads: kv_heads,
                        block_size: BLOCK_SIZE,
                        ratio: RATIO,
                        max_blocks: topk,
                        packed_int8: false,
                        scale,
                    },
                    true,
                )?
                .expect("fused verify f16 gated");
                assert_close(
                    &got_f16,
                    &want_f16_gated,
                    &format!("fused f16 gated q_len={q_len} kv_len={kv_len}"),
                )?;

                #[cfg(target_family = "unix")]
                {
                    let pages = paged.key_cache.dim(0)?;
                    let keys = paged
                        .key_cache
                        .transpose(2, 3)?
                        .contiguous()?
                        .reshape((pages, kv_heads, BLOCK_SIZE, HEAD_DIM))?;
                    let values = paged.value_cache.transpose(2, 3)?.contiguous()?;
                    let packed = crate::v100::qsa_int8_test::quantize_pages(&keys, &values)?;
                    let ref_k = packed
                        .reference_key
                        .reshape((pages, kv_heads, BLOCK_SIZE, HEAD_DIM / X, X))?
                        .transpose(2, 3)?
                        .contiguous()?;
                    let ref_v = packed.reference_value.transpose(2, 3)?.contiguous()?;
                    let want_i8 = qsa_attention(QsaAttentionArgs {
                        q: &q,
                        key_cache: &ref_k,
                        value_cache: &ref_v,
                        layout: &layout,
                        paged: &paged_view,
                        selected: &selected,
                        n_selected: &n_selected,
                        shape: &shape,
                        n_kv_heads: kv_heads,
                        scale,
                    })?;
                    let want_i8_gated = crate::v100::qsa_gate::gate_mul(
                        &want_i8.reshape((1, q_len, q_heads * HEAD_DIM))?,
                        &gate,
                    )?
                    .expect("qsa_gate::gate_mul")
                    .reshape((q_len, q_heads, HEAD_DIM))?;
                    let got_i8 = verify_attention_tc_inner(
                        &VerifyQsaTcArgs {
                            q: &q,
                            key_cache: &packed.key,
                            value_cache: &packed.value,
                            block_tables: &paged.block_table,
                            kv_lens: &kv_lens,
                            selected: None,
                            n_selected: None,
                            gate: Some(&gate),
                            n_seqs: 1,
                            q_len,
                            n_kv_heads: kv_heads,
                            block_size: BLOCK_SIZE,
                            ratio: RATIO,
                            max_blocks: topk,
                            packed_int8: true,
                            scale,
                        },
                        true,
                    )?
                    .expect("fused verify i8g64 gated");
                    assert_close(
                        &got_i8,
                        &want_i8_gated,
                        &format!("fused i8g64 gated q_len={q_len} kv_len={kv_len}"),
                    )?;
                }
            }
        }

        // Heterogeneous b=4 multi-seq replay stresses dual-epoch L2 barrier across 6 alternating launches.
        let n_seqs = 4usize;
        let q_len = 8usize;
        let max_kv = 2048usize;
        let pps = max_kv.div_ceil(BLOCK_SIZE);
        let total_pages = n_seqs * pps;
        let mut rng = Rng::new(0x0b4c_2048);
        let k_vals: Vec<f16> = (0..total_pages * kv_heads * HEAD_DIM * BLOCK_SIZE)
            .map(|_| f16::from_f32(rng.uniform(1.0)))
            .collect();
        let v_vals: Vec<f16> = (0..total_pages * kv_heads * HEAD_DIM * BLOCK_SIZE)
            .map(|_| f16::from_f32(rng.uniform(1.0)))
            .collect();
        let k_cache = Tensor::from_vec(
            k_vals,
            (total_pages, kv_heads, HEAD_DIM / X, BLOCK_SIZE, X),
            &dev,
        )?;
        let v_cache =
            Tensor::from_vec(v_vals, (total_pages, kv_heads, HEAD_DIM, BLOCK_SIZE), &dev)?;
        let table: Vec<u32> = (0..total_pages as u32).collect();
        let block_tables = Tensor::from_vec(table, (n_seqs, pps), &dev)?;
        let q_vals: Vec<f16> = (0..n_seqs * q_len * q_heads * HEAD_DIM)
            .map(|_| f16::from_f32(rng.uniform(Q_RANGE)))
            .collect();
        let q = Tensor::from_vec(q_vals, (n_seqs * q_len, q_heads, HEAD_DIM), &dev)?;
        let gate_vals: Vec<f16> = (0..n_seqs * q_len * q_heads * HEAD_DIM)
            .map(|_| f16::from_f32(rng.uniform(2.0)))
            .collect();
        let gate = Tensor::from_vec(gate_vals, (n_seqs, q_len, q_heads, HEAD_DIM), &dev)?;

        let replay_lens: [[u32; 4]; 6] = [
            [16, 128, 512, 2048],
            [2048, 512, 128, 16],
            [512, 512, 512, 512],
            [16, 128, 512, 2048],
            [128, 1024, 256, 2048],
            [16, 128, 512, 2048],
        ];
        let mut first_bits: Option<Vec<u16>> = None;
        for (step, lens) in replay_lens.iter().enumerate() {
            let kv_lens = Tensor::from_vec(lens.to_vec(), n_seqs, &dev)?;
            let got = verify_attention_tc_inner(
                &VerifyQsaTcArgs {
                    q: &q,
                    key_cache: &k_cache,
                    value_cache: &v_cache,
                    block_tables: &block_tables,
                    kv_lens: &kv_lens,
                    selected: None,
                    n_selected: None,
                    gate: Some(&gate),
                    n_seqs,
                    q_len,
                    n_kv_heads: kv_heads,
                    block_size: BLOCK_SIZE,
                    ratio: RATIO,
                    max_blocks: topk,
                    packed_int8: false,
                    scale,
                },
                true,
            )?
            .expect("fused b=4 replay");
            if step == 0 || step == 3 || step == 5 {
                let cur_bits = bits(&got)?;
                if let Some(ref want_bits) = first_bits {
                    assert_eq!(
                        cur_bits, *want_bits,
                        "dual-epoch b=4 replay {step} must be bitwise reproducible"
                    );
                } else {
                    // Check step 0 numerically against unfused sparse reference.
                    let spans: Vec<(usize, usize)> =
                        (0..n_seqs).map(|s| (s * q_len, q_len)).collect();
                    let lens_usize: Vec<usize> = lens.iter().map(|&v| v as usize).collect();
                    let layout = TokenLayout::from_host(&spans, &lens_usize, n_seqs * q_len, &dev)?;
                    let mut sel = vec![-1i32; n_seqs * q_len * topk];
                    let mut nsel = vec![0i32; n_seqs * q_len];
                    for s in 0..n_seqs {
                        let base = lens_usize[s] - q_len;
                        for local in 0..q_len {
                            let pos = base + local;
                            let n_full = (pos + 1) / RATIO;
                            let tok = s * q_len + local;
                            nsel[tok] = n_full as i32;
                            for b in 0..n_full {
                                sel[tok * topk + b] = b as i32;
                            }
                        }
                    }
                    let selected = Tensor::from_vec(sel, (n_seqs * q_len, topk), &dev)?;
                    let n_selected = Tensor::from_vec(nsel, n_seqs * q_len, &dev)?;
                    let paged_view = PagedView {
                        block_tables: &block_tables,
                        kv_lens: &kv_lens,
                        block_size: BLOCK_SIZE,
                    };
                    let shape = QsaShape {
                        ratio: RATIO,
                        topk,
                        half_rot: HALF_ROT,
                        n_index_heads: INDEX_HEADS,
                    };
                    let want = qsa_attention(QsaAttentionArgs {
                        q: &q,
                        key_cache: &k_cache,
                        value_cache: &v_cache,
                        layout: &layout,
                        paged: &paged_view,
                        selected: &selected,
                        n_selected: &n_selected,
                        shape: &shape,
                        n_kv_heads: kv_heads,
                        scale,
                    })?;
                    let want_gated = crate::v100::qsa_gate::gate_mul(
                        &want.reshape((n_seqs, q_len, q_heads * HEAD_DIM))?,
                        &gate,
                    )?
                    .expect("qsa_gate::gate_mul")
                    .reshape((n_seqs * q_len, q_heads, HEAD_DIM))?;
                    assert_close(&got, &want_gated, "fused b=4 heterogeneous replay step 0")?;
                    first_bits = Some(cur_bits);
                }
            }
        }
        Ok(())
    }
}
