//! Per-sequence caches and the values layers hand to each other within one forward call.
//!
//! Every cache is one preallocated device buffer in the pool layout the kernels read (`[slots = 1, rows, dim]`), with a
//! `[rows, dim]` view of the same storage for the reference operators, so both attention backends see one state.

use std::collections::HashMap;

use candle_core::{DType, Device, Result, Tensor};

use super::config::{dcp_local_entries, Deepseek41Config, LayerPlan, DCP_CAND_BLOCK};

#[path = "dspark_verify.rs"]
mod verify;
#[cfg(any(feature = "v100", test))]
pub(crate) use verify::VerifyTxn;
#[cfg(any(feature = "v100", test))]
#[allow(dead_code)]
pub(crate) mod active_snapshot;

/// Cache slot of the only sequence a `SeqState` holds; the kernels index pools by slot.
pub const SEQUENCE_SLOT: usize = 0;
#[cfg(feature = "v100")]
const FP4_LEVELS: [f32; 8] = [0., 0.5, 1., 1.5, 2., 3., 4., 6.];

pub(crate) fn tensor_bytes(tensor: &Tensor) -> usize {
    tensor.elem_count() * tensor.dtype().size_in_bytes()
}

/// Writes `rows` (`[n, dim]`) to consecutive rows of the `[slots, dim]` ring `buf` starting at `first`, wrapping at the end.
fn write_wrapped(buf: &Tensor, first: usize, rows: &Tensor) -> Result<()> {
    let slots = buf.dim(0)?;
    let n = rows.dim(0)?;
    let head = n.min(slots - first);
    buf.slice_set(&rows.narrow(0, 0, head)?, 0, first)?;
    if head < n {
        buf.slice_set(&rows.narrow(0, head, n - head)?, 0, 0)?;
    }
    Ok(())
}

/// Window KV as a ring of `window` slots, slot = position % window.
pub struct WindowRing {
    pool: Tensor,
    rows: Tensor,
    window: usize,
    seen: usize,
    /// Position of the oldest entry the ring really holds.
    base: usize,
}

impl WindowRing {
    pub fn new(window: usize, dim: usize, device: &Device) -> Result<Self> {
        let pool = Tensor::zeros((1, window, dim), DType::F16, device)?;
        let rows = pool.reshape((window, dim))?;
        Ok(Self {
            pool,
            rows,
            window,
            seen: 0,
            base: 0,
        })
    }

    pub fn seen(&self) -> usize {
        self.seen
    }

    /// The ring as `[1, window, dim]` f16, the layout of the attention kernels.
    pub fn buffer(&self) -> &Tensor {
        &self.pool
    }

    /// Entries a call starting now finds in the ring (older ones are overwritten), at most `window`.
    pub fn valid(&self) -> usize {
        (self.seen - self.base).min(self.window)
    }

    pub fn reset(&mut self) {
        self.seen = 0;
        self.base = 0;
    }

    /// Jumps over positions this ring never saw: it holds nothing older than `position`.
    pub fn skip_to(&mut self, position: usize) {
        self.seen = position;
        self.base = position;
    }

    /// Entries of the last `window - 1` positions before `seen`, in position order, with the position of the
    /// first row. These are the only old entries a new token can still see.
    pub fn recent(&self) -> Result<(Option<Tensor>, usize)> {
        let keep = (self.window - 1).min(self.seen - self.base);
        if keep == 0 {
            return Ok((None, self.seen));
        }
        let first = self.seen - keep;
        let slot = first % self.window;
        let head = keep.min(self.window - slot);
        let mut parts = vec![self.rows.narrow(0, slot, head)?];
        if head < keep {
            parts.push(self.rows.narrow(0, 0, keep - head)?);
        }
        Ok((Some(Tensor::cat(&parts, 0)?), first))
    }

    pub fn append(&mut self, kv: &Tensor) -> Result<()> {
        let n = kv.dim(0)?;
        let kept = n.min(self.window);
        let first = self.seen + n - kept;
        let rows = kv.narrow(0, n - kept, kept)?.to_dtype(DType::F16)?;
        write_wrapped(&self.rows, first % self.window, &rows)?;
        self.seen += n;
        Ok(())
    }

    /// Accounts for `n` positions a kernel already wrote to the ring.
    pub fn advance(&mut self, n: usize) {
        self.seen += n;
    }
}

/// Append-only rows with a fixed capacity.
pub struct RowCache {
    pool: Tensor,
    rows: Tensor,
    capacity: usize,
    len: usize,
}

impl RowCache {
    pub fn new(capacity: usize, dim: usize, device: &Device) -> Result<Self> {
        Self::with_storage(capacity, dim, DType::F16, device)
    }

    fn with_storage(capacity: usize, width: usize, dtype: DType, device: &Device) -> Result<Self> {
        let capacity = capacity.max(1);
        let pool = Tensor::zeros((1, capacity, width), dtype, device)?;
        let rows = pool.reshape((capacity, width))?;
        Ok(Self {
            pool,
            rows,
            capacity,
            len: 0,
        })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// The whole buffer as `[1, capacity, row_width]`, in its physical storage format.
    pub fn pool(&self) -> &Tensor {
        &self.pool
    }

    pub fn reset(&mut self) {
        self.len = 0;
    }

    pub fn grow_to(&mut self, new_capacity: usize) -> Result<()> {
        if new_capacity <= self.capacity {
            return Ok(());
        }
        let width = self.pool.dim(2)?;
        let dtype = self.pool.dtype();
        let device = self.pool.device();
        let pool = Tensor::zeros((1, new_capacity, width), dtype, device)?;
        let rows = pool.reshape((new_capacity, width))?;
        if self.len > 0 {
            let live = self.rows.narrow(0, 0, self.len)?;
            rows.slice_set(&live, 0, 0)?;
        }
        self.pool = pool;
        self.rows = rows;
        self.capacity = new_capacity;
        Ok(())
    }

    /// Fails unless `n` more rows fit; call before a kernel writes them.
    pub fn reserve(&self, n: usize) -> Result<()> {
        if self.len + n > self.capacity {
            candle_core::bail!(
                "row cache of {} entries cannot take {} more after {}",
                self.capacity,
                n,
                self.len
            );
        }
        Ok(())
    }

    pub fn append(&mut self, rows: &Tensor) -> Result<()> {
        let n = rows.dim(0)?;
        self.reserve(n)?;
        self.rows
            .slice_set(&rows.to_dtype(DType::F16)?, 0, self.len)?;
        self.len += n;
        Ok(())
    }

    /// Accounts for `n` rows a kernel already wrote.
    pub fn advance(&mut self, n: usize) -> Result<()> {
        self.reserve(n)?;
        self.len += n;
        Ok(())
    }

    pub fn view(&self) -> Result<Tensor> {
        let rows = self.rows.narrow(0, 0, self.len)?;
        #[cfg(feature = "v100")]
        if rows.dtype() == DType::U8 {
            return match rows.dim(1)? {
                crate::v100::dsv41_idx::PACKED_INDEX_DIM => unpack_index_k_rows(&rows),
                crate::v100::dsv41_idx::PACKED_KV_DIM => unpack_main_kv_rows(&rows),
                _ => candle_core::bail!("invalid packed row cache width"),
            };
        }
        Ok(rows)
    }
}

#[cfg(feature = "v100")]
fn unpack_main_kv_rows(rows: &Tensor) -> Result<Tensor> {
    use super::quant::KV_FP4_BLOCK;
    use crate::v100::dsv41_idx::{KV_DIM, PACKED_KV_DIM};

    const CODE_BYTES: usize = KV_DIM / 2;

    let packed = rows
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<u8>()?;
    let scales: [f32; 128] = std::array::from_fn(|code| {
        let fraction = (code & 7) as f32;
        let exponent = (code >> 3) as i32;
        if exponent == 0 {
            fraction * 2_f32.powi(-9)
        } else {
            (1. + fraction / 8.) * 2_f32.powi(exponent - 7)
        }
    });
    let mut values = Vec::with_capacity(rows.dim(0)? * KV_DIM);
    for row in packed.chunks_exact(PACKED_KV_DIM) {
        for (byte, &pair) in row[..CODE_BYTES].iter().enumerate() {
            let scale = scales[usize::from(row[CODE_BYTES + byte / (KV_FP4_BLOCK / 2)])];
            for code in [pair & 15, pair >> 4] {
                let magnitude = FP4_LEVELS[usize::from(code & 7)] * scale;
                values.push(half::f16::from_f32(if code & 8 == 0 {
                    magnitude
                } else {
                    -magnitude
                }));
            }
        }
    }
    Tensor::from_vec(values, (rows.dim(0)?, KV_DIM), rows.device())
}

#[cfg(feature = "v100")]
pub(crate) fn unpack_index_k_rows(rows: &Tensor) -> Result<Tensor> {
    use crate::v100::dsv41_idx::{INDEX_DIM, PACKED_INDEX_DIM};

    const CODE_BYTES: usize = INDEX_DIM / 2;
    const SCALE_GROUP_BYTES: usize = 32 / 2;
    let packed = rows
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<u8>()?;
    let mut values = Vec::with_capacity(rows.dim(0)? * INDEX_DIM);
    for row in packed.chunks_exact(PACKED_INDEX_DIM) {
        for (byte, &pair) in row[..CODE_BYTES].iter().enumerate() {
            let exp = row[CODE_BYTES + byte / SCALE_GROUP_BYTES];
            let scale = f32::from_bits(u32::from(exp) << 23);
            for code in [pair & 15, pair >> 4] {
                let magnitude = FP4_LEVELS[usize::from(code & 7)] * scale;
                values.push(half::f16::from_f32(if code & 8 == 0 {
                    magnitude
                } else {
                    -magnitude
                }));
            }
        }
    }
    Tensor::from_vec(values, (rows.dim(0)?, INDEX_DIM), rows.device())
}

#[derive(Clone, Copy, Default)]
pub(super) enum MainKvFormat {
    #[default]
    F16,
    #[cfg(feature = "v100")]
    PackedFp4,
}

#[derive(Clone, Copy)]
pub(super) struct KvCacheFormat {
    pub main: MainKvFormat,
    #[cfg(feature = "v100")]
    pub packed_index: bool,
    pub dcp_size: usize,
    pub dcp_rank: usize,
}

impl Default for KvCacheFormat {
    fn default() -> Self {
        Self {
            main: MainKvFormat::default(),
            #[cfg(feature = "v100")]
            packed_index: false,
            dcp_size: 1,
            dcp_rank: 0,
        }
    }
}

/// What a KV source layer keeps between calls: the carried rows of the open compression group, the compressed KV and the
/// indexer keys.
pub struct SourceState {
    pub ratio: usize,
    pub dcp_size: usize,
    pub dcp_rank: usize,
    /// Tokens the compressor has taken so far; `pushed % ratio` of them wait in an open group.
    pub pushed: usize,
    /// `[1, ratio, dim]` f32 projected kv rows, row = position % ratio, holding the latest token of each residue.
    kv_state: Tensor,
    /// Gate scores in the same layout, initialised to `-inf`.
    score_state: Tensor,
    kv_rows: Tensor,
    score_rows: Tensor,
    pub kv: RowCache,
    pub index_k: RowCache,
    verify_raw: Option<verify::VerifyRaw>,
}

fn source_entries(
    capacity_positions: usize,
    ratio: usize,
    dcp_size: usize,
    dcp_rank: usize,
) -> usize {
    let full_capacity = capacity_positions.div_ceil(ratio) + 1;
    dcp_local_entries(full_capacity, dcp_size, dcp_rank, DCP_CAND_BLOCK).max(1)
}

impl SourceState {
    #[cfg(test)]
    pub fn new(
        config: &Deepseek41Config,
        ratio: usize,
        capacity_positions: usize,
        device: &Device,
    ) -> Result<Self> {
        Self::with_kv_format(
            config,
            ratio,
            capacity_positions,
            device,
            KvCacheFormat::default(),
        )
    }

    pub(crate) fn local_entry_count(&self, total_positions: usize) -> usize {
        dcp_local_entries(
            total_positions / self.ratio,
            self.dcp_size,
            self.dcp_rank,
            DCP_CAND_BLOCK,
        )
    }

    fn with_kv_format(
        config: &Deepseek41Config,
        ratio: usize,
        capacity_positions: usize,
        device: &Device,
        format: KvCacheFormat,
    ) -> Result<Self> {
        let dcp_size = format.dcp_size.max(1);
        let dcp_rank = format.dcp_rank % dcp_size;
        let capacity = source_entries(capacity_positions, ratio, dcp_size, dcp_rank);
        let shape = (1, ratio, config.head_dim);
        let kv_state = Tensor::zeros(shape, DType::F32, device)?;
        let score_state = Tensor::full(f32::NEG_INFINITY, shape, device)?;
        let index_layout = (config.index_head_dim, DType::F16);
        #[cfg(feature = "v100")]
        let index_layout = if format.packed_index {
            (crate::v100::dsv41_idx::PACKED_INDEX_DIM, DType::U8)
        } else {
            index_layout
        };
        Ok(Self {
            ratio,
            dcp_size,
            dcp_rank,
            pushed: 0,
            kv_rows: kv_state.reshape((ratio, config.head_dim))?,
            score_rows: score_state.reshape((ratio, config.head_dim))?,
            kv_state,
            score_state,
            kv: match format.main {
                MainKvFormat::F16 => RowCache::new(capacity, config.head_dim, device)?,
                #[cfg(feature = "v100")]
                MainKvFormat::PackedFp4 => RowCache::with_storage(
                    capacity,
                    crate::v100::dsv41_idx::PACKED_KV_DIM,
                    DType::U8,
                    device,
                )?,
            },
            index_k: RowCache::with_storage(capacity, index_layout.0, index_layout.1, device)?,
            verify_raw: None,
        })
    }

    pub fn reset(&mut self) {
        self.pushed = 0;
        self.kv.reset();
        self.index_k.reset();
        self.verify_raw = None;
    }

    pub(super) fn record_verify_raw(&mut self, kv: &Tensor, score: Option<&Tensor>) -> Result<()> {
        if let Some(raw) = &mut self.verify_raw {
            if raw.projections.is_some() {
                candle_core::bail!("compressor ran twice during verification");
            }
            let score = score.ok_or_else(|| {
                candle_core::Error::msg("ratio-2 verification needs raw compressor gate scores")
            })?;
            raw.projections = Some((kv.clone(), score.clone()));
        }
        Ok(())
    }

    /// Tokens of the open group.
    pub fn pending(&self) -> usize {
        self.pushed % self.ratio
    }

    /// The open group's projected kv rows `[pending, dim]` f32, if it has any.
    pub fn pending_kv(&self) -> Option<Tensor> {
        match self.pending() {
            0 => None,
            pending => self.kv_rows.narrow(0, 0, pending).ok(),
        }
    }

    /// Both carried-state buffers `[1, ratio, dim]` f32, in the layout of the compressor kernel.
    pub fn carry_pool(&self) -> (&Tensor, &Tensor) {
        (&self.kv_state, &self.score_state)
    }

    /// The first `pending` carried rows, which open a group the next token continues.
    pub fn carried(&self) -> Result<Option<(Tensor, Tensor)>> {
        let pending = self.pending();
        if pending == 0 {
            return Ok(None);
        }
        Ok(Some((
            self.kv_rows.narrow(0, 0, pending)?,
            self.score_rows.narrow(0, 0, pending)?,
        )))
    }

    /// Stores the last `min(n, ratio)` rows of a call that took `n` tokens ending at `pushed` (call this before
    /// `pushed` moves on), each in the row of its position's residue, as the compressor kernel does.
    pub fn store_tail(&self, kv: &Tensor, score: &Tensor, first_position: usize) -> Result<()> {
        let n = kv.dim(0)?;
        let kept = n.min(self.ratio);
        let first = first_position + n - kept;
        write_wrapped(
            &self.kv_rows,
            first % self.ratio,
            &kv.narrow(0, n - kept, kept)?.to_dtype(DType::F32)?,
        )?;
        write_wrapped(
            &self.score_rows,
            first % self.ratio,
            &score.narrow(0, n - kept, kept)?.to_dtype(DType::F32)?,
        )
    }
}

/// Compressed positions `[rows, width]`, ascending, `-1` for unused slots.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TopkRows {
    pub width: usize,
    pub idx: Vec<i32>,
}

impl TopkRows {
    pub fn rows(&self) -> usize {
        self.idx.len().checked_div(self.width).unwrap_or(0)
    }

    pub fn row(&self, row: usize) -> &[i32] {
        &self.idx[row * self.width..(row + 1) * self.width]
    }

    /// `[rows, width]` f32 on the host, for probes.
    pub fn to_tensor(&self) -> Result<Tensor> {
        let values: Vec<f32> = self.idx.iter().map(|&v| v as f32).collect();
        Tensor::from_vec(values, (self.rows(), self.width), &Device::Cpu)
    }
}

/// Candidate positions of the chunk's queries `[rows * width]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CandidateMask {
    pub width: usize,
    pub keep: Vec<bool>,
}

/// Device tensors describing one forward call to the kernels: token positions, cache slots and the attention rows.
#[derive(Clone)]
pub struct StepMeta {
    pub start: usize,
    pub tokens: usize,
    /// Entries already in the window ring when the call starts; part of the key because rings can differ per layer.
    pub ring_valid: usize,
    /// i32 `[T]`.
    pub pos: Tensor,
    /// i32 `[T]`, all `SEQUENCE_SLOT`.
    pub slot: Tensor,
    /// i32 `[T, 4]`, one `AttnRow` per token.
    pub rows: Tensor,
}

/// What the device attention path shares between the layers of one call.
#[derive(Default)]
pub struct FastFrame {
    pub steps: Vec<StepMeta>,
    /// The latest index layer and its selection `[T, 512]` i32; layers that reuse a selection read it from here.
    pub selected: Option<(usize, Tensor)>,
    /// Candidate blocks `[T, 2048]` i32 that must survive reuse of the shared index scratch.
    pub candidates: Option<Tensor>,
    /// The candidate source ran in this call and its blocks are in the scratch or in `candidates`.
    pub candidates_ready: bool,
    pub(super) isolate_decode_candidates: bool,
    pub sp_candidates: Option<SpCandidates>,
}

impl FastFrame {
    pub(super) fn saves_candidates(&self, prefill: bool, tiled: bool) -> bool {
        self.isolate_decode_candidates || prefill || tiled
    }
}

pub struct SpCandidates {
    pub start: usize,
    pub rows: usize,
    pub local_offset: usize,
    pub local_rows: usize,
    pub candidates: Option<Tensor>,
    pub ready: bool,
}

/// Values the layers of one forward call pass on to later layers.
#[derive(Default)]
pub struct Frame {
    pub topk: HashMap<usize, TopkRows>,
    pub candidates: Option<CandidateMask>,
    pub fast: FastFrame,
}

pub struct SeqState {
    #[cfg(feature = "v100")]
    pub(super) decode: super::model_graph::DecodeState,
    pub windows: HashMap<usize, WindowRing>,
    pub sources: HashMap<usize, SourceState>,
    /// Compressed token ids for the Engram hash, `DEAD_TOKEN` for dead positions.
    pub ngram_history: Vec<u32>,
    pub position: usize,
    pub(crate) dspark_taps: Option<super::dspark_taps::DsparkTaps>,
    verify_active: bool,
}

impl SeqState {
    pub fn new(
        config: &Deepseek41Config,
        plans: &[LayerPlan],
        layers: std::ops::Range<usize>,
        capacity_positions: usize,
        device: &Device,
    ) -> Result<Self> {
        Self::with_kv_format(
            config,
            plans,
            layers,
            capacity_positions,
            device,
            KvCacheFormat::default(),
        )
    }

    pub(super) fn with_kv_format(
        config: &Deepseek41Config,
        plans: &[LayerPlan],
        layers: std::ops::Range<usize>,
        capacity_positions: usize,
        device: &Device,
        format: KvCacheFormat,
    ) -> Result<Self> {
        let mut windows = HashMap::new();
        let mut sources = HashMap::new();
        for layer in layers {
            windows.insert(
                layer,
                WindowRing::new(config.window_size, config.head_dim, device)?,
            );
            let plan = &plans[layer];
            if plan.owns_compressor() {
                sources.insert(
                    layer,
                    SourceState::with_kv_format(
                        config,
                        plan.compress_ratio,
                        capacity_positions,
                        device,
                        format,
                    )?,
                );
            }
        }
        Ok(Self {
            #[cfg(feature = "v100")]
            decode: Default::default(),
            windows,
            sources,
            ngram_history: Vec::new(),
            position: 0,
            dspark_taps: None,
            verify_active: false,
        })
    }

    pub fn reset(&mut self) {
        #[cfg(feature = "v100")]
        {
            self.decode.begin_sequence();
        }
        self.windows.values_mut().for_each(WindowRing::reset);
        self.sources.values_mut().for_each(SourceState::reset);
        self.ngram_history.clear();
        self.position = 0;
        self.dspark_taps = None;
        self.verify_active = false;
    }

    pub fn clear_decode_graph(&mut self) {
        #[cfg(feature = "v100")]
        self.decode.clear_graph();
    }

    pub(super) fn grow_to(
        &mut self,
        config: &Deepseek41Config,
        plans: &[LayerPlan],
        new_capacity_positions: usize,
        format: KvCacheFormat,
    ) -> Result<()> {
        let _ = config;
        let dcp_size = format.dcp_size.max(1);
        let dcp_rank = format.dcp_rank % dcp_size;
        let mut targets = Vec::new();
        for (&layer, source) in &self.sources {
            let plan = plans.get(layer).ok_or_else(|| {
                candle_core::Error::msg(format!("layer {layer} missing from layer plans"))
            })?;
            if !plan.owns_compressor() {
                candle_core::bail!("layer {layer} in SeqState does not own a compressor");
            }
            if source.ratio != plan.compress_ratio
                || source.dcp_size != dcp_size
                || source.dcp_rank != dcp_rank
            {
                candle_core::bail!("SeqState source {layer} layout does not match growth format");
            }
            let new_entries =
                source_entries(new_capacity_positions, source.ratio, dcp_size, dcp_rank);
            if new_entries > source.kv.capacity() || new_entries > source.index_k.capacity() {
                targets.push((layer, new_entries));
            }
        }
        if targets.is_empty() {
            return Ok(());
        }
        self.clear_decode_graph();
        for (layer, new_entries) in targets {
            let source = self.sources.get_mut(&layer).unwrap();
            source.kv.grow_to(new_entries)?;
            source.index_k.grow_to(new_entries)?;
        }
        Ok(())
    }

    pub(super) fn verifying(&self) -> bool {
        self.verify_active
    }

    pub(super) fn estimate_kv_bytes(
        config: &Deepseek41Config,
        plans: &[LayerPlan],
        layers: std::ops::Range<usize>,
        capacity_positions: usize,
        format: KvCacheFormat,
    ) -> usize {
        let dcp_size = format.dcp_size.max(1);
        let dcp_rank = format.dcp_rank % dcp_size;
        let window_bytes = config
            .window_size
            .saturating_mul(config.head_dim)
            .saturating_mul(DType::F16.size_in_bytes());
        let kv_row_bytes = match format.main {
            MainKvFormat::F16 => config.head_dim.saturating_mul(DType::F16.size_in_bytes()),
            #[cfg(feature = "v100")]
            MainKvFormat::PackedFp4 => crate::v100::dsv41_idx::PACKED_KV_DIM,
        };
        let index_row_bytes = {
            #[cfg(feature = "v100")]
            if format.packed_index {
                crate::v100::dsv41_idx::PACKED_INDEX_DIM
            } else {
                config
                    .index_head_dim
                    .saturating_mul(DType::F16.size_in_bytes())
            }
            #[cfg(not(feature = "v100"))]
            {
                config
                    .index_head_dim
                    .saturating_mul(DType::F16.size_in_bytes())
            }
        };
        let mut total = 0usize;
        for layer in layers {
            total = total.saturating_add(window_bytes);
            let plan = &plans[layer];
            if plan.owns_compressor() {
                let ratio = plan.compress_ratio;
                let capacity = source_entries(capacity_positions, ratio, dcp_size, dcp_rank);
                let carry_bytes = 2usize
                    .saturating_mul(ratio)
                    .saturating_mul(config.head_dim)
                    .saturating_mul(DType::F32.size_in_bytes());
                let kv_bytes = capacity.saturating_mul(kv_row_bytes);
                let index_bytes = capacity.saturating_mul(index_row_bytes);
                total = total
                    .saturating_add(carry_bytes)
                    .saturating_add(kv_bytes)
                    .saturating_add(index_bytes);
            }
        }
        total
    }

    pub(crate) fn kv_allocation_bytes(&self) -> usize {
        let windows = self
            .windows
            .values()
            .map(|ring| tensor_bytes(ring.buffer()));
        let sources = self.sources.values().map(|source| {
            let (kv_carry, score_carry) = source.carry_pool();
            tensor_bytes(source.kv.pool())
                + tensor_bytes(source.index_k.pool())
                + tensor_bytes(kv_carry)
                + tensor_bytes(score_carry)
        });
        windows.chain(sources).sum::<usize>()
            + self
                .dspark_taps
                .as_ref()
                .map_or(0, |taps| taps.allocation_bytes())
    }

    /// Accounts for `tokens` positions that a replayed device graph appended to every cache without the host running the layers
    /// (a graph is captured on the state of its first call, which `forward` accounts for itself).
    pub fn account_device_step(&mut self, tokens: usize) -> Result<()> {
        for ring in self.windows.values_mut() {
            ring.advance(tokens);
        }
        for source in self.sources.values_mut() {
            let before = source.local_entry_count(source.pushed);
            let after = source.local_entry_count(source.pushed + tokens);
            let groups = after - before;
            source.kv.advance(groups)?;
            source.index_k.advance(groups)?;
            source.pushed += tokens;
        }
        self.position += tokens;
        Ok(())
    }

    /// Continues at `position` without window entries for the positions in between.
    pub fn skip_to(&mut self, position: usize) {
        self.windows
            .values_mut()
            .for_each(|ring| ring.skip_to(position));
        self.position = position;
    }

    pub(crate) fn snapshot_byte_len(&self) -> usize {
        let windows = self
            .windows
            .values()
            .map(|ring| KV_SNAPSHOT_WINDOW_HEADER + ring.valid() * snapshot_row_bytes(&ring.rows))
            .sum::<usize>();
        let sources = self
            .sources
            .values()
            .map(|source| {
                KV_SNAPSHOT_SOURCE_HEADER
                    + source.kv.len * snapshot_row_bytes(&source.kv.rows)
                    + source.index_k.len * snapshot_row_bytes(&source.index_k.rows)
                    + source.pending()
                        * (snapshot_row_bytes(&source.kv_rows)
                            + snapshot_row_bytes(&source.score_rows))
            })
            .sum::<usize>();
        KV_SNAPSHOT_HEADER + self.ngram_history.len() * size_of::<u32>() + windows + sources
    }

    pub(crate) fn snapshot_bytes(&self) -> Result<Vec<u8>> {
        self.check_snapshot_capture()?;
        let mut bytes = Vec::with_capacity(self.snapshot_byte_len());
        self.visit_snapshot_fields(|field| match field {
            SnapshotField::Bytes(value) => {
                bytes.extend_from_slice(value);
                Ok(())
            }
            SnapshotField::Number(value) => put_snapshot_u32(&mut bytes, value),
            SnapshotField::Rows(tensor, first, rows) => {
                put_snapshot_rows(&mut bytes, tensor, first, rows)
            }
        })?;
        Ok(bytes)
    }

    fn check_snapshot_capture(&self) -> Result<()> {
        if self.verify_active {
            candle_core::bail!("cannot snapshot a verification in progress");
        }
        if !cfg!(target_endian = "little") {
            candle_core::bail!("DeepSeek KV snapshots require a little-endian host");
        }
        if !self.ngram_history.is_empty() && self.ngram_history.len() != self.position {
            candle_core::bail!("cannot snapshot an unfinished DeepSeek token history");
        }
        Ok(())
    }

    fn visit_snapshot_fields(
        &self,
        mut visit: impl FnMut(SnapshotField<'_>) -> Result<()>,
    ) -> Result<()> {
        use SnapshotField::{Bytes, Number, Rows};

        visit(Bytes(KV_SNAPSHOT_MAGIC))?;
        visit(Number(self.position))?;
        visit(Number(self.ngram_history.len()))?;
        visit(Number(self.windows.len()))?;
        visit(Number(self.sources.len()))?;
        visit(Bytes(bytemuck::cast_slice(&self.ngram_history)))?;

        let mut windows: Vec<_> = self.windows.iter().collect();
        windows.sort_unstable_by_key(|(&layer, _)| layer);
        for (&layer, ring) in windows {
            if ring.seen != self.position || ring.base > ring.seen {
                candle_core::bail!("cannot snapshot an unfinished DeepSeek window");
            }
            visit(Number(layer))?;
            visit(Number(ring.window))?;
            visit(Number(ring.base))?;
            for (first, count) in ring_spans(ring.window, ring.seen, ring.base) {
                visit(Rows(&ring.rows, first, count))?;
            }
        }
        let mut sources: Vec<_> = self.sources.iter().collect();
        sources.sort_unstable_by_key(|(&layer, _)| layer);
        for (&layer, source) in sources {
            let rows = source.local_entry_count(source.pushed);
            if source.pushed != self.position || source.kv.len != rows || source.index_k.len != rows
            {
                candle_core::bail!("cannot snapshot an unfinished DeepSeek source");
            }
            visit(Number(layer))?;
            visit(Number(source.ratio))?;
            for (tensor, count) in [
                (&source.kv.rows, rows),
                (&source.index_k.rows, rows),
                (&source.kv_rows, source.pending()),
                (&source.score_rows, source.pending()),
            ] {
                visit(Rows(tensor, 0, count))?;
            }
        }
        Ok(())
    }

    pub(crate) fn restore_snapshot(&mut self, bytes: &[u8]) -> Result<()> {
        let ParsedSnapshot {
            position,
            history,
            loads,
            bases,
        } = self.parse_snapshot(bytes)?;
        for load in loads {
            load.restore()?;
        }
        let history = history
            .chunks_exact(size_of::<u32>())
            .map(|value| u32::from_le_bytes(value.try_into().unwrap()))
            .collect();
        self.finish_snapshot(position, bases, history);
        Ok(())
    }

    fn parse_snapshot<'a>(&self, bytes: &'a [u8]) -> Result<ParsedSnapshot<'a>> {
        if self.verify_active {
            candle_core::bail!("cannot restore during verification");
        }
        if !cfg!(target_endian = "little") {
            candle_core::bail!("DeepSeek KV snapshots require a little-endian host");
        }
        if self.position != 0 {
            candle_core::bail!("DeepSeek snapshot restore requires a fresh sequence");
        }
        let mut input = SnapshotInput(bytes);
        if input.take(KV_SNAPSHOT_MAGIC.len())? != KV_SNAPSHOT_MAGIC {
            candle_core::bail!("unsupported DeepSeek KV snapshot");
        }
        let position = input.usize()?;
        let history_len = input.usize()?;
        if (history_len != 0 && history_len != position)
            || input.usize()? != self.windows.len()
            || input.usize()? != self.sources.len()
        {
            candle_core::bail!("DeepSeek KV snapshot layout does not match the model");
        }
        let history =
            input.take(history_len.checked_mul(size_of::<u32>()).ok_or_else(|| {
                candle_core::Error::msg("DeepSeek KV snapshot history is too large")
            })?)?;

        let mut loads = Vec::new();
        let mut windows: Vec<_> = self.windows.iter().collect();
        windows.sort_unstable_by_key(|(&layer, _)| layer);
        let mut bases = Vec::with_capacity(windows.len());
        for (&layer, ring) in windows {
            if input.usize()? != layer || input.usize()? != ring.window {
                candle_core::bail!("DeepSeek KV snapshot window layout does not match");
            }
            let base = input.usize()?;
            if base > position {
                candle_core::bail!("invalid DeepSeek KV snapshot window cursor");
            }
            for (first, count) in ring_spans(ring.window, position, base) {
                loads.push(input.rows(&ring.rows, first, count)?);
            }
            bases.push((layer, base));
        }
        let mut sources: Vec<_> = self.sources.iter().collect();
        sources.sort_unstable_by_key(|(&layer, _)| layer);
        for (&layer, source) in sources {
            if input.usize()? != layer || input.usize()? != source.ratio {
                candle_core::bail!("DeepSeek KV snapshot source layout does not match");
            }
            let rows = position / source.ratio;
            let pending = position % source.ratio;
            for (tensor, count) in [
                (&source.kv.rows, rows),
                (&source.index_k.rows, rows),
                (&source.kv_rows, pending),
                (&source.score_rows, pending),
            ] {
                loads.push(input.rows(tensor, 0, count)?);
            }
        }
        if !input.0.is_empty() {
            candle_core::bail!("DeepSeek KV snapshot has trailing data");
        }

        Ok(ParsedSnapshot {
            position,
            history,
            loads,
            bases,
        })
    }

    fn finish_snapshot(&mut self, position: usize, bases: Vec<(usize, usize)>, history: Vec<u32>) {
        for (layer, base) in bases {
            let ring = self.windows.get_mut(&layer).unwrap();
            ring.seen = position;
            ring.base = base;
        }
        for source in self.sources.values_mut() {
            source.pushed = position;
            source.kv.len = position / source.ratio;
            source.index_k.len = position / source.ratio;
        }
        self.ngram_history = history;
        self.position = position;
        self.dspark_taps = None;
    }
}

enum SnapshotField<'a> {
    Bytes(&'a [u8]),
    Number(usize),
    Rows(&'a Tensor, usize, usize),
}

struct ParsedSnapshot<'a> {
    position: usize,
    history: &'a [u8],
    loads: Vec<SnapshotRows<'a>>,
    bases: Vec<(usize, usize)>,
}

const KV_SNAPSHOT_MAGIC: &[u8] = b"DS41KV\0\x01";
const KV_SNAPSHOT_TRANSFER_BYTES: usize = 8 << 20;
const KV_SNAPSHOT_HEADER: usize = KV_SNAPSHOT_MAGIC.len() + 4 * size_of::<u32>();
const KV_SNAPSHOT_TENSOR_HEADER: usize = 2 * size_of::<u32>();
const KV_SNAPSHOT_WINDOW_HEADER: usize = 3 * size_of::<u32>() + 2 * KV_SNAPSHOT_TENSOR_HEADER;
const KV_SNAPSHOT_SOURCE_HEADER: usize = 2 * size_of::<u32>() + 4 * KV_SNAPSHOT_TENSOR_HEADER;

fn put_snapshot_u32(out: &mut Vec<u8>, value: usize) -> Result<()> {
    let value = u32::try_from(value)
        .map_err(|_| candle_core::Error::msg("DeepSeek KV snapshot position is too large"))?;
    out.extend_from_slice(&value.to_le_bytes());
    Ok(())
}

fn snapshot_dtype(dtype: DType) -> Result<usize> {
    Ok(match dtype {
        DType::U8 => 1,
        DType::F16 => 2,
        DType::F32 => 3,
        _ => candle_core::bail!("unsupported DeepSeek KV snapshot dtype {dtype:?}"),
    })
}

fn ring_spans(window: usize, seen: usize, base: usize) -> [(usize, usize); 2] {
    let count = (seen - base).min(window);
    let first = (seen - count) % window;
    let head = count.min(window - first);
    [(first, head), (0, count - head)]
}

fn snapshot_row_bytes(tensor: &Tensor) -> usize {
    tensor.dims()[1] * tensor.dtype().size_in_bytes()
}

fn put_snapshot_rows(out: &mut Vec<u8>, tensor: &Tensor, first: usize, rows: usize) -> Result<()> {
    use half::slice::HalfFloatSliceExt;

    let width = tensor.dim(1)?;
    let dtype = tensor.dtype();
    put_snapshot_u32(out, snapshot_dtype(dtype)?)?;
    put_snapshot_u32(out, width)?;
    let batch = (KV_SNAPSHOT_TRANSFER_BYTES / snapshot_row_bytes(tensor)).max(1);
    for offset in (0..rows).step_by(batch) {
        let slice = tensor.narrow(0, first + offset, batch.min(rows - offset))?;
        // Candle moves the underlying allocation on a device transfer, even for a narrowed tensor.
        let slice = if slice.device().is_cpu() || slice.elem_count() == tensor.elem_count() {
            slice
        } else {
            slice.force_contiguous()?
        }
        .flatten_all()?;
        match dtype {
            DType::U8 => out.extend_from_slice(&slice.to_vec1::<u8>()?),
            DType::F16 => out.extend_from_slice(bytemuck::cast_slice(
                slice.to_vec1::<half::f16>()?.reinterpret_cast(),
            )),
            DType::F32 => out.extend_from_slice(bytemuck::cast_slice(&slice.to_vec1::<f32>()?)),
            _ => unreachable!(),
        }
    }
    Ok(())
}

struct SnapshotInput<'a>(&'a [u8]);

impl<'a> SnapshotInput<'a> {
    fn take(&mut self, count: usize) -> Result<&'a [u8]> {
        let Some((head, tail)) = self.0.split_at_checked(count) else {
            candle_core::bail!("truncated DeepSeek KV snapshot");
        };
        self.0 = tail;
        Ok(head)
    }

    fn usize(&mut self) -> Result<usize> {
        Ok(u32::from_le_bytes(self.take(size_of::<u32>())?.try_into().unwrap()) as usize)
    }

    fn rows(&mut self, tensor: &Tensor, first: usize, rows: usize) -> Result<SnapshotRows<'a>> {
        let (capacity, width) = tensor.dims2()?;
        let dtype = tensor.dtype();
        if self.usize()? != snapshot_dtype(dtype)?
            || self.usize()? != width
            || first > capacity
            || rows > capacity - first
        {
            candle_core::bail!("DeepSeek KV snapshot tensor layout or capacity does not match");
        }
        let row_bytes = snapshot_row_bytes(tensor);
        let bytes = rows
            .checked_mul(row_bytes)
            .ok_or_else(|| candle_core::Error::msg("DeepSeek KV snapshot tensor is too large"))?;
        Ok(SnapshotRows {
            tensor: tensor.clone(),
            first,
            rows,
            row_bytes,
            data: self.take(bytes)?,
        })
    }
}

struct SnapshotRows<'a> {
    tensor: Tensor,
    first: usize,
    rows: usize,
    row_bytes: usize,
    data: &'a [u8],
}

impl SnapshotRows<'_> {
    fn restore(self) -> Result<()> {
        let dtype = self.tensor.dtype();
        let width = self.tensor.dim(1)?;
        let batch = (KV_SNAPSHOT_TRANSFER_BYTES / self.row_bytes).max(1);
        for first in (0..self.rows).step_by(batch) {
            let end = (first + batch).min(self.rows);
            let rows = Tensor::from_raw_buffer(
                &self.data[first * self.row_bytes..end * self.row_bytes],
                dtype,
                &[end - first, width],
                self.tensor.device(),
            )?;
            self.tensor.slice_set(&rows, 0, self.first + first)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interleaved_decode_keeps_candidates_outside_shared_scratch() {
        let mut frame = FastFrame::default();
        assert!(!frame.saves_candidates(false, false));
        assert!(frame.saves_candidates(true, false));
        assert!(frame.saves_candidates(false, true));
        frame.isolate_decode_candidates = true;
        assert!(frame.saves_candidates(false, false));
    }
    use crate::models::deepseek41::config::tests::tiny_config;

    fn rows(range: std::ops::Range<usize>) -> Tensor {
        let values: Vec<f32> = range
            .clone()
            .flat_map(|p| [p as f32, p as f32 + 0.5])
            .collect();
        Tensor::from_vec(values, (range.len(), 2), &Device::Cpu).unwrap()
    }

    fn values(t: &Tensor) -> Vec<f32> {
        t.to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap()
    }

    #[test]
    fn estimate_kv_bytes_matches_real_state_allocation() -> Result<()> {
        let cfg = tiny_config();
        let plans = cfg.layer_plans().unwrap();
        let layers = 0..cfg.num_hidden_layers;
        for capacity in [1, 17, 64, 512] {
            let state = SeqState::new(&cfg, &plans, layers.clone(), capacity, &Device::Cpu)?;
            let estimated = SeqState::estimate_kv_bytes(
                &cfg,
                &plans,
                layers.clone(),
                capacity,
                KvCacheFormat::default(),
            );
            assert_eq!(estimated, state.kv_allocation_bytes());
        }
        Ok(())
    }

    #[test]
    fn window_ring_keeps_the_last_positions_across_chunks() -> Result<()> {
        let mut ring = WindowRing::new(8, 2, &Device::Cpu)?;
        assert!(ring.recent()?.0.is_none());
        ring.append(&rows(0..5))?;
        let (recent, first) = ring.recent()?;
        assert_eq!((first, values(&recent.unwrap())), (0, values(&rows(0..5))));
        ring.append(&rows(5..9))?;
        let (recent, first) = ring.recent()?;
        assert_eq!(first, 2);
        assert_eq!(values(&recent.unwrap()), values(&rows(2..9)));
        ring.append(&rows(9..30))?;
        let (recent, first) = ring.recent()?;
        assert_eq!(first, 23);
        assert_eq!(values(&recent.unwrap()), values(&rows(23..30)));
        assert_eq!(ring.seen(), 30);
        Ok(())
    }

    #[test]
    fn window_ring_is_chunking_invariant() -> Result<()> {
        let mut whole = WindowRing::new(8, 2, &Device::Cpu)?;
        whole.append(&rows(0..37))?;
        for sizes in [
            [1usize, 1, 1, 34],
            [7, 7, 7, 16],
            [20, 17, 0, 0],
            [30, 3, 4, 0],
        ] {
            let mut ring = WindowRing::new(8, 2, &Device::Cpu)?;
            let mut at = 0;
            for size in sizes.into_iter().filter(|&s| s > 0) {
                ring.append(&rows(at..at + size))?;
                at += size;
            }
            assert_eq!(values(ring.buffer()), values(whole.buffer()));
            assert_eq!(ring.seen(), 37);
        }
        Ok(())
    }

    #[test]
    fn window_ring_after_a_skip_holds_only_what_it_saw() -> Result<()> {
        let mut ring = WindowRing::new(8, 2, &Device::Cpu)?;
        ring.append(&rows(0..3))?;
        assert_eq!(ring.valid(), 3);
        ring.skip_to(100);
        assert!(ring.recent()?.0.is_none());
        assert_eq!(ring.valid(), 0);
        ring.append(&rows(100..102))?;
        let (recent, first) = ring.recent()?;
        assert_eq!(first, 100);
        assert_eq!(values(&recent.unwrap()), values(&rows(100..102)));
        assert_eq!(ring.valid(), 2);
        Ok(())
    }

    #[test]
    fn window_ring_valid_saturates_at_the_window() -> Result<()> {
        let mut ring = WindowRing::new(8, 2, &Device::Cpu)?;
        ring.append(&rows(0..30))?;
        assert_eq!(ring.valid(), 8);
        ring.advance(5);
        assert_eq!((ring.seen(), ring.valid()), (35, 8));
        Ok(())
    }

    #[test]
    fn row_cache_appends_and_refuses_overflow() -> Result<()> {
        let mut cache = RowCache::new(5, 2, &Device::Cpu)?;
        cache.append(&rows(0..2))?;
        cache.append(&rows(2..5))?;
        assert_eq!(cache.len(), 5);
        assert_eq!(values(&cache.view()?), values(&rows(0..5)));
        assert!(cache.append(&rows(5..6)).is_err());
        assert!(cache.advance(1).is_err());
        cache.reset();
        assert_eq!(cache.view()?.dim(0)?, 0);
        cache.advance(3)?;
        assert_eq!(cache.len(), 3);
        assert_eq!(cache.pool().dims(), &[1, 5, 2]);
        Ok(())
    }

    #[test]
    fn the_carry_rows_follow_the_position_residue() -> Result<()> {
        let config = tiny_config();
        let dim = config.head_dim;
        let mut state = SourceState::new(&config, 2, 16, &Device::Cpu)?;
        assert_eq!(state.pending(), 0);
        assert!(state.pending_kv().is_none() && state.carried()?.is_none());
        let token = |value: f32| Tensor::full(value, (1, dim), &Device::Cpu).unwrap();
        // one token at position 0 opens a group
        state.store_tail(&token(1.0), &token(0.1), 0)?;
        state.pushed = 1;
        assert_eq!(state.pending(), 1);
        let (kv, score) = state.carried()?.unwrap();
        assert_eq!((values(&kv)[0], values(&score)[0]), (1.0, 0.1));
        // positions 1 and 2: the first completes the group, the second opens the next
        let pair = Tensor::cat(&[token(2.0), token(3.0)], 0)?;
        state.store_tail(&pair, &pair, 1)?;
        state.pushed = 3;
        let (kv, _) = state.carried()?.unwrap();
        assert_eq!(values(&kv)[0], 3.0);
        assert_eq!(values(&state.pending_kv().unwrap())[0], 3.0);
        // the latest token of the other residue stays in its row
        assert_eq!(values(&state.carry_pool().0.narrow(1, 1, 1)?)[0], 2.0);
        Ok(())
    }

    #[test]
    fn a_device_step_advances_every_counter_like_a_call_would() -> Result<()> {
        let config = tiny_config();
        let plans = config.layer_plans().unwrap();
        let mut state = SeqState::new(&config, &plans, 1..3, 16, &Device::Cpu)?;
        assert!(state.sources.contains_key(&1) && !state.sources.contains_key(&2));
        for (step, tokens) in [3usize, 1, 2].into_iter().enumerate() {
            state.account_device_step(tokens)?;
            let seen: usize = [3, 4, 6][step];
            assert_eq!(state.position, seen);
            assert_eq!(state.windows[&2].seen(), seen);
            let source = &state.sources[&1];
            assert_eq!(
                (source.pushed, source.kv.len(), source.index_k.len()),
                (seen, seen / 2, seen / 2)
            );
            assert_eq!(source.pending(), seen % 2);
        }
        Ok(())
    }

    #[test]
    fn kv_snapshot_restores_wrapped_windows_and_open_compression_group() -> Result<()> {
        let config = tiny_config();
        let plans = config.layer_plans().unwrap();
        let make = |capacity| SeqState::new(&config, &plans, 1..3, capacity, &Device::Cpu);
        let mut state = make(16)?;
        let position = 9;
        let tokens = Tensor::full(1.5f32, (position, config.head_dim), &Device::Cpu)?;
        for ring in state.windows.values_mut() {
            ring.append(&tokens)?;
        }
        state.windows.get_mut(&2).unwrap().skip_to(position - 1);
        state
            .windows
            .get_mut(&2)
            .unwrap()
            .append(&tokens.narrow(0, 0, 1)?)?;
        let source = state.sources.get_mut(&1).unwrap();
        let groups = position / source.ratio;
        source.kv.append(&tokens.narrow(0, 0, groups)?)?;
        source.index_k.append(&Tensor::full(
            half::f16::from_bits(0x8000),
            (groups, config.index_head_dim),
            &Device::Cpu,
        )?)?;
        let carry = Tensor::full(
            f32::from_bits(0x7fc0_1234),
            (1, config.head_dim),
            &Device::Cpu,
        )?;
        source.store_tail(&carry, &carry, position - 1)?;
        source.pushed = position;
        state.position = position;
        state.ngram_history = (0..position as u32).collect();
        let bytes = state.snapshot_bytes()?;
        assert_eq!(bytes.len(), state.snapshot_byte_len());

        let mut restored = make(32)?;
        assert!(restored
            .restore_snapshot(&bytes[..bytes.len() - 1])
            .is_err());
        assert_eq!(restored.position, 0);
        assert!(restored.ngram_history.is_empty());
        assert_eq!(restored.sources[&1].kv.len(), 0);
        assert!(make(2)?.restore_snapshot(&bytes).is_err());

        restored.restore_snapshot(&bytes)?;
        assert_eq!(restored.snapshot_bytes()?, bytes);
        assert_eq!(restored.windows[&1].valid(), config.window_size);
        assert_eq!(restored.windows[&2].valid(), 1);
        assert_eq!(restored.sources[&1].pending(), 1);
        assert_eq!(restored.ngram_history, state.ngram_history);
        assert!(restored.restore_snapshot(&bytes).is_err());
        Ok(())
    }

    #[test]
    fn kv_snapshot_preserves_packed_bytes_without_unpacking() -> Result<()> {
        let packed = Tensor::from_vec(vec![0u8, 17, 129, 255], (2, 2), &Device::Cpu)?;
        let mut data = Vec::new();
        put_snapshot_rows(&mut data, &packed, 0, 2)?;
        let dst = Tensor::zeros((3, 2), DType::U8, &Device::Cpu)?;
        let mut input = SnapshotInput(&data);
        input.rows(&dst, 1, 2)?.restore()?;
        assert!(input.0.is_empty());
        assert_eq!(dst.flatten_all()?.to_vec1::<u8>()?, [0, 0, 0, 17, 129, 255]);
        Ok(())
    }

    #[test]
    fn the_kernel_pool_layout_aliases_the_reference_rows() -> Result<()> {
        let mut ring = WindowRing::new(8, 2, &Device::Cpu)?;
        ring.append(&rows(0..3))?;
        assert_eq!(ring.buffer().dims(), &[1, 8, 2]);
        assert_eq!(values(&ring.buffer().narrow(1, 0, 3)?), values(&rows(0..3)));
        Ok(())
    }

    #[test]
    fn topk_rows_slice_by_width() {
        let rows = TopkRows {
            width: 3,
            idx: vec![0, 1, -1, 2, 3, 4],
        };
        assert_eq!(rows.rows(), 2);
        assert_eq!(rows.row(1), [2, 3, 4]);
        assert_eq!(
            TopkRows {
                width: 0,
                idx: vec![]
            }
            .rows(),
            0
        );
    }

    fn f16_bits(t: &Tensor) -> Result<Vec<u16>> {
        Ok(t.flatten_all()?
            .to_vec1::<half::f16>()?
            .into_iter()
            .map(half::f16::to_bits)
            .collect())
    }

    #[test]
    fn row_cache_grow_to_preserves_f16_and_packed_u8_bit_for_bit() -> Result<()> {
        let mut f16_cache = RowCache::new(4, 2, &Device::Cpu)?;
        let initial = Tensor::from_vec(
            vec![
                half::f16::from_bits(0x3c00),
                half::f16::from_bits(0x8000),
                half::f16::from_bits(0xc200),
                half::f16::from_bits(0x3555),
                half::f16::from_bits(0x7bff),
                half::f16::from_bits(0xfbff),
            ],
            (3, 2),
            &Device::Cpu,
        )?;
        f16_cache.rows.slice_set(&initial, 0, 0)?;
        f16_cache.advance(3)?;
        let expected_bits = f16_bits(&initial)?;

        f16_cache.grow_to(2)?;
        assert_eq!(f16_cache.capacity(), 4);
        f16_cache.grow_to(4)?;
        assert_eq!(f16_cache.capacity(), 4);

        f16_cache.grow_to(10)?;
        assert_eq!((f16_cache.capacity(), f16_cache.len()), (10, 3));
        assert_eq!(f16_cache.pool().dims(), &[1, 10, 2]);
        assert_eq!(f16_bits(&f16_cache.pool().narrow(1, 0, 3)?)?, expected_bits);
        assert_eq!(f16_bits(&f16_cache.view()?)?, expected_bits);
        assert!(f16_bits(&f16_cache.pool().narrow(1, 3, 7)?)?
            .into_iter()
            .all(|bits| bits == 0));
        f16_cache.append(&rows(3..10))?;
        assert_eq!(f16_cache.len(), 10);

        let mut u8_cache = RowCache::with_storage(3, 4, DType::U8, &Device::Cpu)?;
        let packed = vec![0x00u8, 0x5a, 0xa5, 0xff, 0x13, 0x37, 0x80, 0x7f];
        let packed_tensor = Tensor::from_vec(packed.clone(), (2, 4), &Device::Cpu)?;
        u8_cache.rows.slice_set(&packed_tensor, 0, 0)?;
        u8_cache.advance(2)?;
        u8_cache.grow_to(8)?;
        assert_eq!((u8_cache.capacity(), u8_cache.len()), (8, 2));
        assert_eq!(u8_cache.pool().dims(), &[1, 8, 4]);
        assert_eq!(
            u8_cache
                .pool()
                .narrow(1, 0, 2)?
                .flatten_all()?
                .to_vec1::<u8>()?,
            packed
        );
        assert!(u8_cache
            .pool()
            .narrow(1, 2, 6)?
            .flatten_all()?
            .to_vec1::<u8>()?
            .into_iter()
            .all(|byte| byte == 0));
        Ok(())
    }

    #[test]
    fn seq_state_grow_to_preserves_f16_and_packed_u8_caches() -> Result<()> {
        let cfg = tiny_config();
        let plans = cfg.layer_plans().unwrap();
        let layers = 0..cfg.num_hidden_layers;
        let mut f16_state = SeqState::new(&cfg, &plans, layers.clone(), 8, &Device::Cpu)?;
        let position = 5usize;
        let win_tokens = Tensor::full(1.25f32, (position, cfg.head_dim), &Device::Cpu)?;
        for ring in f16_state.windows.values_mut() {
            ring.append(&win_tokens)?;
        }
        let mut expected_kv = HashMap::new();
        let mut expected_idx = HashMap::new();
        for (&layer, source) in &mut f16_state.sources {
            let entries = position / source.ratio;
            let kv_rows = Tensor::from_vec(
                (0..entries * cfg.head_dim)
                    .map(|i| half::f16::from_f32(((layer + 1) * 100 + i) as f32 * 0.25))
                    .collect::<Vec<_>>(),
                (entries, cfg.head_dim),
                &Device::Cpu,
            )?;
            let idx_rows = Tensor::from_vec(
                (0..entries * cfg.index_head_dim)
                    .map(|i| half::f16::from_f32(((layer + 3) * 50 + i) as f32 * 0.125))
                    .collect::<Vec<_>>(),
                (entries, cfg.index_head_dim),
                &Device::Cpu,
            )?;
            source.kv.append(&kv_rows)?;
            source.index_k.append(&idx_rows)?;
            source.pushed = position;
            expected_kv.insert(layer, f16_bits(&kv_rows)?);
            expected_idx.insert(layer, f16_bits(&idx_rows)?);
        }
        f16_state.position = position;
        f16_state.ngram_history = vec![10, 20, 30, 40, 50];

        f16_state.grow_to(&cfg, &plans, 4, KvCacheFormat::default())?;
        assert_eq!(
            f16_state.kv_allocation_bytes(),
            SeqState::estimate_kv_bytes(&cfg, &plans, layers.clone(), 8, KvCacheFormat::default())
        );

        f16_state.grow_to(&cfg, &plans, 64, KvCacheFormat::default())?;
        assert_eq!(f16_state.position, position);
        assert_eq!(f16_state.ngram_history, vec![10, 20, 30, 40, 50]);
        assert_eq!(
            f16_state.kv_allocation_bytes(),
            SeqState::estimate_kv_bytes(&cfg, &plans, layers.clone(), 64, KvCacheFormat::default())
        );
        for (&layer, source) in &f16_state.sources {
            let expected_cap = source_entries(64, source.ratio, 1, 0);
            assert_eq!(source.kv.capacity(), expected_cap);
            assert_eq!(source.index_k.capacity(), expected_cap);
            assert_eq!(source.pushed, position);
            assert_eq!(f16_bits(&source.kv.view()?)?, expected_kv[&layer]);
            assert_eq!(f16_bits(&source.index_k.view()?)?, expected_idx[&layer]);
        }

        let mut u8_state = SeqState::new(&cfg, &plans, layers.clone(), 8, &Device::Cpu)?;
        let mut expected_u8_kv = HashMap::new();
        let mut expected_u8_idx = HashMap::new();
        for (&layer, source) in &mut u8_state.sources {
            let cap = source.kv.capacity();
            let entries = position / source.ratio;
            let kv_width = 16;
            let idx_width = 8;
            let mut kv_cache = RowCache::with_storage(cap, kv_width, DType::U8, &Device::Cpu)?;
            let mut idx_cache = RowCache::with_storage(cap, idx_width, DType::U8, &Device::Cpu)?;
            let kv_bytes: Vec<u8> = (0..entries * kv_width)
                .map(|i| ((layer * 31 + i * 17 + 5) & 0xff) as u8)
                .collect();
            let idx_bytes: Vec<u8> = (0..entries * idx_width)
                .map(|i| ((layer * 13 + i * 29 + 3) & 0xff) as u8)
                .collect();
            kv_cache.rows.slice_set(
                &Tensor::from_vec(kv_bytes.clone(), (entries, kv_width), &Device::Cpu)?,
                0,
                0,
            )?;
            kv_cache.advance(entries)?;
            idx_cache.rows.slice_set(
                &Tensor::from_vec(idx_bytes.clone(), (entries, idx_width), &Device::Cpu)?,
                0,
                0,
            )?;
            idx_cache.advance(entries)?;
            source.kv = kv_cache;
            source.index_k = idx_cache;
            source.pushed = position;
            expected_u8_kv.insert(layer, kv_bytes);
            expected_u8_idx.insert(layer, idx_bytes);
        }
        u8_state.grow_to(&cfg, &plans, 64, KvCacheFormat::default())?;
        for (&layer, source) in &u8_state.sources {
            let expected_cap = source_entries(64, source.ratio, 1, 0);
            let entries = position / source.ratio;
            assert_eq!(source.kv.capacity(), expected_cap);
            assert_eq!(source.index_k.capacity(), expected_cap);
            assert_eq!(
                source
                    .kv
                    .pool()
                    .narrow(1, 0, entries)?
                    .flatten_all()?
                    .to_vec1::<u8>()?,
                expected_u8_kv[&layer]
            );
            assert_eq!(
                source
                    .index_k
                    .pool()
                    .narrow(1, 0, entries)?
                    .flatten_all()?
                    .to_vec1::<u8>()?,
                expected_u8_idx[&layer]
            );
        }

        #[cfg(feature = "v100")]
        {
            let packed_fmt = KvCacheFormat {
                main: MainKvFormat::PackedFp4,
                packed_index: true,
                dcp_size: 1,
                dcp_rank: 0,
            };
            let mut packed_state = SeqState::with_kv_format(
                &cfg,
                &plans,
                layers.clone(),
                8,
                &Device::Cpu,
                packed_fmt,
            )?;
            for (&layer, source) in &mut packed_state.sources {
                let entries = position / source.ratio;
                let kv_w = crate::v100::dsv41_idx::PACKED_KV_DIM;
                let idx_w = crate::v100::dsv41_idx::PACKED_INDEX_DIM;
                let kv_bytes: Vec<u8> = (0..entries * kv_w)
                    .map(|i| ((layer * 19 + i * 7 + 1) & 0xff) as u8)
                    .collect();
                let idx_bytes: Vec<u8> = (0..entries * idx_w)
                    .map(|i| ((layer * 23 + i * 11 + 2) & 0xff) as u8)
                    .collect();
                source.kv.rows.slice_set(
                    &Tensor::from_vec(kv_bytes.clone(), (entries, kv_w), &Device::Cpu)?,
                    0,
                    0,
                )?;
                source.kv.advance(entries)?;
                source.index_k.rows.slice_set(
                    &Tensor::from_vec(idx_bytes.clone(), (entries, idx_w), &Device::Cpu)?,
                    0,
                    0,
                )?;
                source.index_k.advance(entries)?;
                source.pushed = position;
                expected_u8_kv.insert(layer, kv_bytes);
                expected_u8_idx.insert(layer, idx_bytes);
            }
            packed_state.grow_to(&cfg, &plans, 64, packed_fmt)?;
            assert_eq!(
                packed_state.kv_allocation_bytes(),
                SeqState::estimate_kv_bytes(&cfg, &plans, layers, 64, packed_fmt)
            );
            for (&layer, source) in &packed_state.sources {
                let entries = position / source.ratio;
                assert_eq!(
                    source
                        .kv
                        .pool()
                        .narrow(1, 0, entries)?
                        .flatten_all()?
                        .to_vec1::<u8>()?,
                    expected_u8_kv[&layer]
                );
                assert_eq!(
                    source
                        .index_k
                        .pool()
                        .narrow(1, 0, entries)?
                        .flatten_all()?
                        .to_vec1::<u8>()?,
                    expected_u8_idx[&layer]
                );
            }
        }
        Ok(())
    }
}
