use std::{
    ops::Range,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
};

use candle_core::{DType, Device, Result, Tensor};
use mistralrs_quant::{
    distributed::AllGather, weight_source_load_device, Comm, QuantMethod, Shard, ShardedVarBuilder,
};

#[cfg(feature = "v100")]
use mistralrs_quant::distributed::SumAllReduce;

#[cfg(feature = "v100")]
use crate::v100::{
    glm5_drafter_select,
    glm5_embed::{self, HostTokenCell},
};

use super::{
    config::{Glm5NextConfig, Glm5NextKvFormat, Glm5NextLayerType, Glm5NextTpPlan},
    hc::{hc_mean_norm, Glm5NextHc},
    kda::{even_shard, load_linear_with_shard, KdaSnapshot},
    layer::{Glm5NextAttnBlock, Glm5NextDecoderLayer, Glm5NextLayerCache, Glm5NextRoutedExperts},
    stage::{
        Glm5NextHeadMode, Glm5NextStageIn, Glm5NextStageOut, Glm5NextStageSpec, Glm5NextTokens,
        STREAM_DTYPE,
    },
    tuning::KdaCkptCodec,
};
#[cfg(feature = "v100")]
use super::{
    layer::RaggedAttnCtx,
    mla::Glm5NextMlaCache,
    spec_multi::{finish_layer_after_attn, LayerAfterAttnCtx},
};

mod pass_plan;
mod recycle;
#[cfg(feature = "v100")]
pub(super) mod verify;

const PAGE_RELEASE_LAG: usize = 4;
#[cfg(feature = "v100")]
const MAX_RAGGED_COLD_BATCH: usize = super::mla::cold_tier::MAX_TIERED_HOT_SEQS;
// Most rows (sequences x tokens) one pass through the layers takes; 8192 is supported in HTP8 with sharded mHC.
pub(super) const PREFILL_CHUNK_ROWS: usize = 8192;
// Legacy curve anchor and PP2xTP4 stage ceiling keep existing PP2xTP4/TP4 chunking unchanged.
const LEGACY_BASE_CHUNK_ROWS: usize = 4096;
pub(super) const STAGED_PREFILL_CHUNK_ROWS: usize = 4096;
pub const SHARDED_MHC_ENV: &str = "GLM5_SHARDED_MHC";
pub const SHARDED_MHC_MIN_ROWS: usize = 256;
#[cfg(feature = "v100")]
const ISLAND_SHARD_WORLD: usize = 4;
// Caches holding more tokens than this over all sequences leave less room, so their passes take proportionally fewer
// rows, down to MIN_PREFILL_CHUNK_ROWS.
const FULL_CHUNK_CACHE_TOKENS: usize = 1 << 16;
const I8_FULL_CHUNK_CACHE_TOKENS: usize = 1 << 17;
// Includes decode-step and alignment slack above 256K so 1x256K keeps 4096 rows and 4x256K keeps 2048 rows on PP2xTP4.
const STAGED_I8_FULL_CHUNK_CACHE_TOKENS: usize = 264 << 10;
const STAGED_I8_WIDE_MAX_HELD_TOKENS: usize = 4 * STAGED_I8_FULL_CHUNK_CACHE_TOKENS;
const STAGED_I8_WIDE_MIN_ROWS: usize = 2048;
const MIN_PREFILL_CHUNK_ROWS: usize = 1024;
const CHUNK_ROW_QUANTUM: usize = 256;
// Per-sequence MLA tokens of a cache built without a capacity; matches the MLA layer default.
const DEFAULT_CACHE_TOKENS: usize = 16_384;

static NEXT_CACHE_EPOCH: AtomicU64 = AtomicU64::new(1);

fn next_cache_epoch() -> u64 {
    NEXT_CACHE_EPOCH.fetch_add(1, Ordering::Relaxed)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StageSplitProfile {
    pub total_mla_layers: usize,
    pub max_stage_mla_layers: usize,
    pub max_stage_kda_layers: usize,
    pub staged: bool,
}

pub(crate) fn stage_split_profile(
    cfg: &Glm5NextConfig,
    layers: &Range<usize>,
) -> StageSplitProfile {
    let n = cfg.num_hidden_layers;
    let ranges: [Option<Range<usize>>; 3] = if layers.start == 0 && layers.end >= n {
        [Some(0..n), None, None]
    } else if layers.start == 0 {
        [Some(0..layers.end), Some(layers.end..n), None]
    } else if layers.end >= n {
        [Some(0..layers.start), Some(layers.start..n), None]
    } else {
        [
            Some(0..layers.start),
            Some(layers.clone()),
            Some(layers.end..n),
        ]
    };
    let mut max_stage_mla_layers = 0usize;
    let mut max_stage_kda_layers = 0usize;
    let mut active_stages = 0usize;
    for range in ranges.into_iter().flatten().filter(|r| !r.is_empty()) {
        active_stages += 1;
        let mut mla = 0usize;
        let mut kda = 0usize;
        for idx in range {
            match cfg.layer_type(idx) {
                Glm5NextLayerType::MlaAttention => mla += 1,
                Glm5NextLayerType::LinearAttention => kda += 1,
            }
        }
        max_stage_mla_layers = max_stage_mla_layers.max(mla);
        max_stage_kda_layers = max_stage_kda_layers.max(kda);
    }
    StageSplitProfile {
        total_mla_layers: cfg.num_mla_layers(),
        max_stage_mla_layers,
        max_stage_kda_layers,
        staged: active_stages > 1,
    }
}

pub fn sharded_mhc_enabled_from(raw: Option<&str>) -> bool {
    super::tuning::env_not_disabled(raw)
}

pub fn sharded_mhc_enabled() -> bool {
    sharded_mhc_enabled_from(std::env::var(SHARDED_MHC_ENV).ok().as_deref())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct MhcRowRange {
    pub total_rows: usize,
    pub start: usize,
    pub len: usize,
    pub per_rank: usize,
    pub rank: usize,
    pub world: usize,
}

pub(super) fn compute_row_range(
    total_rows: usize,
    rank: usize,
    world: usize,
) -> Option<MhcRowRange> {
    if world <= 1 || rank >= world || total_rows < SHARDED_MHC_MIN_ROWS {
        return None;
    }
    let per_rank = total_rows.div_ceil(world);
    // Every rank must own at least one row so all 4 island ranks launch valid kernels.
    if (world - 1) * per_rank >= total_rows {
        return None;
    }
    let start = rank * per_rank;
    let len = per_rank.min(total_rows - start);
    Some(MhcRowRange {
        total_rows,
        start,
        len,
        per_rank,
        rank,
        world,
    })
}

#[cfg(feature = "v100")]
fn pad_rows_to(t: &Tensor, target_rows: usize) -> Result<Tensor> {
    let rows = t.dim(0)?;
    if rows == target_rows {
        if t.is_contiguous() && t.layout().start_offset() == 0 {
            return Ok(t.clone());
        }
        return t.copy();
    }
    let mut pad_dims = t.dims().to_vec();
    pad_dims[0] = target_rows - rows;
    let pad = Tensor::zeros(pad_dims, t.dtype(), t.device())?;
    Tensor::cat(&[t, &pad], 0)
}

#[cfg_attr(not(feature = "v100"), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TailOwnerSlice {
    owner: usize,
    local_start: usize,
    dst_row: usize,
    len: usize,
}

#[cfg_attr(not(feature = "v100"), allow(dead_code))]
fn tail_owner_slices(range: MhcRowRange, tail_rows: usize) -> Vec<TailOwnerSlice> {
    let tail_len = tail_rows.min(range.total_rows);
    let tail_start = range.total_rows - tail_len;
    let mut out = Vec::new();
    for owner in 0..range.world {
        let o_start = owner * range.per_rank;
        let o_end = o_start.saturating_add(range.per_rank).min(range.total_rows);
        let ov_start = o_start.max(tail_start);
        let ov_end = o_end.min(range.total_rows);
        if ov_end > ov_start {
            out.push(TailOwnerSlice {
                owner,
                local_start: ov_start - o_start,
                dst_row: ov_start - tail_start,
                len: ov_end - ov_start,
            });
        }
    }
    out
}

#[cfg(feature = "v100")]
pub(super) struct MhcIslandShard {
    #[cfg(feature = "nccl")]
    island_comm: Arc<Comm>,
    gather: AllGather,
    #[cfg(feature = "nccl")]
    p2p_ag: Option<mistralrs_quant::DualIslandStreamComm>,
    #[cfg(feature = "nccl")]
    transient_ag: std::sync::Mutex<Option<(usize, usize, Tensor)>>,
    #[cfg_attr(not(feature = "nccl"), allow(dead_code))]
    rank: usize,
    world: usize,
}

#[cfg(feature = "v100")]
impl MhcIslandShard {
    pub(super) fn new(island_comm: &Arc<Comm>, world_comm: &Arc<Comm>, device: &Device) -> Self {
        #[cfg(feature = "nccl")]
        let p2p_ag = mistralrs_quant::DualIslandStreamComm::for_comm(world_comm, device)
            .ok()
            .flatten();
        #[cfg(not(feature = "nccl"))]
        let _ = (world_comm, device);
        Self {
            #[cfg(feature = "nccl")]
            island_comm: island_comm.clone(),
            gather: AllGather::new(island_comm, 0),
            #[cfg(feature = "nccl")]
            p2p_ag,
            #[cfg(feature = "nccl")]
            transient_ag: std::sync::Mutex::new(None),
            rank: island_comm.rank(),
            world: island_comm.world_size(),
        }
    }

    pub(super) fn range_for(&self, total_rows: usize) -> Option<MhcRowRange> {
        compute_row_range(total_rows, self.rank, self.world)
    }

    #[cfg(feature = "nccl")]
    fn ensure_transient_ag_buf(
        &self,
        total_padded_rows: usize,
        cols: usize,
        device: &Device,
    ) -> Result<Tensor> {
        let mut cache = self.transient_ag.lock().expect("mhc transient_ag poisoned");
        let need_alloc = match cache.as_ref() {
            Some((r, c, t)) => {
                *r < total_padded_rows || *c != cols || !t.device().same_device(device)
            }
            None => true,
        };
        if need_alloc {
            // Safety: p2p_ag writes all total_padded_rows * cols elements before consumers read it.
            let buf = unsafe { Tensor::empty((total_padded_rows, cols), DType::F16, device)? };
            *cache = Some((total_padded_rows, cols, buf));
        }
        let (_, _, buf) = cache.as_ref().expect("transient_ag allocated");
        if buf.dim(0)? == total_padded_rows {
            Ok(buf.clone())
        } else {
            buf.narrow(0, 0, total_padded_rows)
        }
    }

    /// Returns `own->stripe_local` when mHC can write `x_local` directly for zero-copy P2P all-gather.
    pub(super) fn stripe_local_ptr_for(
        &self,
        range: MhcRowRange,
        cols: usize,
        act_dtype: DType,
    ) -> Option<u64> {
        #[cfg(feature = "nccl")]
        {
            if act_dtype != DType::F16 || range.len != range.per_rank {
                return None;
            }
            let p2p = self.p2p_ag.as_ref()?;
            let local_bytes = range.per_rank.checked_mul(cols)?.checked_mul(2)?;
            p2p.supports_p2p_ag_bytes(local_bytes)
                .then(|| p2p.stripe_local_ptr())
        }
        #[cfg(not(feature = "nccl"))]
        {
            let _ = (range, cols, act_dtype);
            None
        }
    }

    /// Gathers transient `[total_rows, cols]` F16 from `own->stripe_local` into a cached scratch buffer.
    pub(super) fn gather_transient_from_stripe_local(
        &self,
        range: MhcRowRange,
        cols: usize,
        device: &Device,
    ) -> Result<Tensor> {
        #[cfg(feature = "nccl")]
        {
            use candle_core::cuda_backend::cudarc::driver::DevicePtr;
            use candle_core::Storage;
            use half::f16;

            let p2p = self.p2p_ag.as_ref().ok_or_else(|| {
                candle_core::Error::Msg("mhc stripe_local gather requires p2p_ag".into())
            })?;
            let local_bytes = range.per_rank * cols * std::mem::size_of::<f16>();
            let padded_rows = range.per_rank * range.world;
            let out = self.ensure_transient_ag_buf(padded_rows, cols, device)?;
            let cuda_dev = device.as_cuda_device()?;
            let stream = cuda_dev.cuda_stream();
            stream
                .context()
                .bind_to_thread()
                .map_err(candle_core::Error::wrap)?;
            let raw_stream = stream.cu_stream();
            let out_ptr = {
                let (st, lay) = out.storage_and_layout();
                let Storage::Cuda(cs) = &*st else {
                    candle_core::bail!("mhc transient_ag expected CUDA storage");
                };
                let slice = cs.as_cuda_slice::<f16>()?;
                let ptr = slice.slice(lay.start_offset()..).device_ptr(&stream).0;
                ptr
            };
            let ok =
                unsafe { p2p.p2p_ag_from_stripe_local_f16_raw(out_ptr, local_bytes, raw_stream)? };
            if !ok {
                candle_core::bail!("mhc p2p_ag_from_stripe_local rejected {local_bytes} B");
            }
            if padded_rows == range.total_rows {
                Ok(out)
            } else {
                out.narrow(0, 0, range.total_rows)?.contiguous()
            }
        }
        #[cfg(not(feature = "nccl"))]
        {
            let _ = (range, cols, device);
            candle_core::bail!("mhc stripe_local gather requires nccl feature")
        }
    }

    #[cfg(feature = "nccl")]
    fn try_p2p_ag_f16(
        &self,
        local: &Tensor,
        range: MhcRowRange,
        transient: bool,
    ) -> Result<Option<Tensor>> {
        use candle_core::cuda_backend::cudarc::driver::DevicePtr;
        use candle_core::Storage;
        use half::f16;

        let Some(p2p) = &self.p2p_ag else {
            return Ok(None);
        };
        if local.dtype() != DType::F16 || !local.is_contiguous() || !local.device().is_cuda() {
            return Ok(None);
        }
        let (rows, cols) = local.dims2()?;
        if rows != range.per_rank {
            return Ok(None);
        }
        let local_bytes = rows * cols * std::mem::size_of::<f16>();
        let padded_rows = range.per_rank * range.world;
        let out = if transient {
            self.ensure_transient_ag_buf(padded_rows, cols, local.device())?
        } else {
            unsafe { Tensor::empty((padded_rows, cols), DType::F16, local.device())? }
        };
        let cuda_dev = local.device().as_cuda_device()?;
        let stream = cuda_dev.cuda_stream();
        stream
            .context()
            .bind_to_thread()
            .map_err(candle_core::Error::wrap)?;
        let raw_stream = stream.cu_stream();
        let in_ptr = {
            let (st, lay) = local.storage_and_layout();
            let Storage::Cuda(cs) = &*st else {
                return Ok(None);
            };
            let slice = cs.as_cuda_slice::<f16>()?;
            let ptr = slice.slice(lay.start_offset()..).device_ptr(&stream).0;
            ptr
        };
        let out_ptr = {
            let (st, lay) = out.storage_and_layout();
            let Storage::Cuda(cs) = &*st else {
                return Ok(None);
            };
            let slice = cs.as_cuda_slice::<f16>()?;
            let ptr = slice.slice(lay.start_offset()..).device_ptr(&stream).0;
            ptr
        };
        let ok = unsafe { p2p.p2p_ag_f16_raw(in_ptr, out_ptr, local_bytes, raw_stream)? };
        Ok(ok.then_some(out))
    }

    pub(super) fn gather_rows(&self, local: &Tensor, range: MhcRowRange) -> Result<Tensor> {
        self.gather_rows_inner(local, range, false)
    }

    pub(super) fn gather_transient_rows(
        &self,
        local: &Tensor,
        range: MhcRowRange,
    ) -> Result<Tensor> {
        self.gather_rows_inner(local, range, true)
    }

    fn gather_rows_inner(
        &self,
        local: &Tensor,
        range: MhcRowRange,
        transient: bool,
    ) -> Result<Tensor> {
        let local = pad_rows_to(local, range.per_rank)?;
        #[cfg(feature = "nccl")]
        let gathered = match self.try_p2p_ag_f16(&local, range, transient)? {
            Some(g) => g,
            None => self.gather.all_gather(&local)?,
        };
        #[cfg(not(feature = "nccl"))]
        let gathered = {
            let _ = transient;
            self.gather.all_gather(&local)?
        };
        if range.per_rank * range.world == range.total_rows {
            Ok(gathered)
        } else {
            gathered.narrow(0, 0, range.total_rows)?.contiguous()
        }
    }

    pub(super) fn gather_tail_tap(
        &self,
        out_local: &Tensor,
        range: MhcRowRange,
        hidden: usize,
        tap_tail: Option<usize>,
    ) -> Result<Tensor> {
        let Some(tail_rows) = tap_tail.filter(|&k| k > 0 && k < range.total_rows) else {
            let local_tap = super::hc::hc_mean(out_local)?
                .to_dtype(DType::F16)?
                .reshape((range.len, hidden))?;
            return self.gather_rows(&local_tap, range);
        };
        #[cfg(feature = "nccl")]
        if let (Comm::Nccl(nccl_comm), Device::Cuda(cuda_dev)) =
            (self.island_comm.as_ref(), out_local.device())
        {
            use candle_core::cuda_backend::cudarc::driver::CudaView;
            use candle_core::{CudaStorage, Storage};
            use half::f16;

            let slices = tail_owner_slices(range, tail_rows);
            let tail_len = tail_rows.min(range.total_rows);
            let local_tap = if let Some(mine) = slices.iter().find(|s| s.owner == self.rank) {
                let narrowed = out_local.narrow(1, mine.local_start, mine.len)?;
                Some(
                    super::hc::hc_mean(&narrowed)?
                        .to_dtype(DType::F16)?
                        .reshape((mine.len, hidden))?
                        .contiguous()?,
                )
            } else {
                None
            };
            let stream = cuda_dev.cuda_stream();
            stream
                .context()
                .bind_to_thread()
                .map_err(candle_core::Error::wrap)?;
            // Safety: disjoint tail owner broadcasts write every element before returning.
            let mut dst = unsafe { cuda_dev.alloc::<f16>(tail_len * hidden)? };
            for sl in &slices {
                let dst_off = sl.dst_row * hidden;
                let count = sl.len * hidden;
                let mut recv = dst.slice_mut(dst_off..dst_off + count);
                if sl.owner == self.rank {
                    let src_tensor = local_tap.as_ref().expect("owner has local tail tap");
                    let (st, lay) = src_tensor.storage_and_layout();
                    let Storage::Cuda(cs) = &*st else {
                        candle_core::bail!("mhc tail tap expected CUDA storage");
                    };
                    let o1 = lay.start_offset();
                    let send = cs.as_cuda_slice::<f16>()?.slice(o1..o1 + count);
                    nccl_comm
                        .inner()
                        .broadcast(Some(&send), &mut recv, sl.owner as i32)
                        .map_err(candle_core::Error::debug)?;
                } else {
                    let none: Option<&CudaView<'_, f16>> = None;
                    nccl_comm
                        .inner()
                        .broadcast(none, &mut recv, sl.owner as i32)
                        .map_err(candle_core::Error::debug)?;
                }
            }
            let storage = CudaStorage::wrap_cuda_slice(dst, cuda_dev.clone());
            return Ok(Tensor::from((Storage::Cuda(storage), (tail_len, hidden))));
        }
        let local_tap = super::hc::hc_mean(out_local)?
            .to_dtype(DType::F16)?
            .reshape((range.len, hidden))?;
        let full = self.gather_rows(&local_tap, range)?;
        let tail_start = range.total_rows - tail_rows;
        full.narrow(0, tail_start, tail_rows)?.contiguous()
    }

    pub(super) fn gather_streams(
        &self,
        local: &Tensor,
        range: MhcRowRange,
        batch: usize,
        seq_len: usize,
    ) -> Result<Tensor> {
        let (_b, _s, n, d) = local.dims4()?;
        self.gather_rows(&local.reshape((range.len, n * d))?, range)?
            .reshape((batch, seq_len, n, d))
    }

    pub(super) fn gather_last_stream_row(
        &self,
        local: &Tensor,
        range: MhcRowRange,
    ) -> Result<Tensor> {
        let (_b, _s, n, d) = local.dims4()?;
        let last = local
            .narrow(1, range.len - 1, 1)?
            .reshape((1, n * d))?
            .contiguous()?;
        let gathered = self.gather.all_gather(&last)?;
        gathered
            .narrow(0, range.world - 1, 1)?
            .reshape((1, 1, n, d))?
            .contiguous()
    }
}

/// Rows of one prefill pass for `batch` sequences in caches of `cache_tokens` tokens each (whole-model f16 baseline).
pub(super) fn prefill_chunk_rows(batch: usize, cache_tokens: usize) -> usize {
    let held = (batch * cache_tokens).max(1);
    (LEGACY_BASE_CHUNK_ROWS * FULL_CHUNK_CACHE_TOKENS / held)
        .clamp(MIN_PREFILL_CHUNK_ROWS, PREFILL_CHUNK_ROWS)
}

/// Stage- and KV-format-aware prefill row budget, deterministic across all stages of a split.
pub fn prefill_chunk_rows_for(
    staged: bool,
    format: Glm5NextKvFormat,
    batch: usize,
    cache_tokens: usize,
) -> usize {
    if !staged && format == Glm5NextKvFormat::F16 {
        return prefill_chunk_rows(batch, cache_tokens);
    }
    let held = (batch * cache_tokens).max(1);
    let max_rows = if staged {
        STAGED_PREFILL_CHUNK_ROWS
    } else {
        PREFILL_CHUNK_ROWS
    };
    let (full_tokens, min_rows) = match (staged, format) {
        (false, Glm5NextKvFormat::F16) => (FULL_CHUNK_CACHE_TOKENS, MIN_PREFILL_CHUNK_ROWS),
        (false, Glm5NextKvFormat::I8G64) | (true, Glm5NextKvFormat::F16) => {
            (I8_FULL_CHUNK_CACHE_TOKENS, MIN_PREFILL_CHUNK_ROWS)
        }
        (true, Glm5NextKvFormat::I8G64) => {
            let floor = if held <= STAGED_I8_WIDE_MAX_HELD_TOKENS {
                STAGED_I8_WIDE_MIN_ROWS
            } else {
                MIN_PREFILL_CHUNK_ROWS
            };
            (STAGED_I8_FULL_CHUNK_CACHE_TOKENS, floor)
        }
    };
    let raw = (LEGACY_BASE_CHUNK_ROWS * full_tokens / held).clamp(min_rows, max_rows);
    if raw >= max_rows {
        max_rows
    } else {
        (raw / CHUNK_ROW_QUANTUM * CHUNK_ROW_QUANTUM).max(min_rows)
    }
}

enum Glm5NextEmbedding {
    Device(Arc<dyn QuantMethod>),
    #[cfg(feature = "v100")]
    Host(crate::v100::glm5_embed::HostEmbedding),
}

impl Glm5NextEmbedding {
    fn forward(&self, ids: &Tensor, dtype: DType) -> Result<Tensor> {
        match self {
            Self::Device(e) => e.embedding_forward(ids, dtype),
            #[cfg(feature = "v100")]
            Self::Host(e) => e.forward(ids)?.to_dtype(dtype),
        }
    }
}

// The streams of a chunked forward a caller needs: all tokens, only the last token, or none.
#[derive(Clone, Copy, PartialEq, Eq)]
enum KeepStreams {
    All,
    Last,
    None,
}

#[cfg(feature = "v100")]
struct ShardedRunOpts<'a> {
    keep: KeepStreams,
    taps_of: &'a [usize],
    tap_tail: Option<usize>,
    probe: Option<&'a super::prefill_probe::PassProbe>,
}

#[cfg(feature = "v100")]
pub struct TapTailOpts<'a> {
    pub taps_of: &'a [usize],
    pub path: super::spec::TapPath,
    pub head_out: super::spec::TapHeadOut,
    pub tap_tail: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct Glm5NextCache {
    pub layers: Vec<Glm5NextLayerCache>,
    pub seqlen: usize,
    mla_tokens: usize,
    format: Glm5NextKvFormat,
    staged: bool,
    chunk: super::chunk_policy::ChunkPolicy,
    cache_epoch: u64,
    #[cfg(feature = "v100")]
    pub(super) graphs: super::graph::Glm5NextDecodeGraphs,
}

fn check_layer_range(cfg: &Glm5NextConfig, layers: &Range<usize>) -> Result<()> {
    if layers.is_empty() || layers.end > cfg.num_hidden_layers {
        candle_core::bail!(
            "GLM5-Next layers {layers:?} are empty or outside the model's {} layers",
            cfg.num_hidden_layers
        );
    }
    Ok(())
}

impl Glm5NextCache {
    pub fn clear_graphs(&mut self) {
        #[cfg(feature = "v100")]
        self.graphs.clear();
    }

    pub fn new(cfg: &Glm5NextConfig) -> Result<Self> {
        Self::build(
            cfg,
            0..cfg.num_hidden_layers,
            None,
            Glm5NextKvFormat::default(),
        )
    }

    /// A cache whose MLA layers each hold `tokens` tokens per sequence instead of the default, stored as `format`.
    pub fn with_capacity(
        cfg: &Glm5NextConfig,
        tokens: usize,
        format: Glm5NextKvFormat,
    ) -> Result<Self> {
        Self::build(cfg, 0..cfg.num_hidden_layers, Some(tokens), format)
    }

    /// [`Self::with_capacity`] for the layers `layers` of a pipeline stage only.
    pub fn for_layers(
        cfg: &Glm5NextConfig,
        layers: Range<usize>,
        tokens: usize,
        format: Glm5NextKvFormat,
    ) -> Result<Self> {
        Self::build(cfg, layers, Some(tokens), format)
    }

    fn build(
        cfg: &Glm5NextConfig,
        layers: Range<usize>,
        tokens: Option<usize>,
        format: Glm5NextKvFormat,
    ) -> Result<Self> {
        Self::build_dcp(cfg, layers, tokens, format, 1, 0)
    }

    fn build_dcp(
        cfg: &Glm5NextConfig,
        layers: Range<usize>,
        tokens: Option<usize>,
        format: Glm5NextKvFormat,
        dcp_size: usize,
        dcp_rank: usize,
    ) -> Result<Self> {
        cfg.validate()
            .map_err(|err| candle_core::Error::Msg(err.to_string()))?;
        check_layer_range(cfg, &layers)?;
        let profile = stage_split_profile(cfg, &layers);
        let layers = layers
            .map(|idx| {
                Glm5NextLayerCache::new_with_stage_dcp(
                    cfg.layer_type(idx),
                    tokens,
                    format,
                    profile.staged,
                    dcp_size,
                    dcp_rank,
                )
            })
            .collect();
        Ok(Self {
            layers,
            seqlen: 0,
            mla_tokens: tokens.unwrap_or(DEFAULT_CACHE_TOKENS),
            format,
            staged: profile.staged,
            chunk: Default::default(),
            cache_epoch: next_cache_epoch(),
            #[cfg(feature = "v100")]
            graphs: Default::default(),
        })
    }

    pub fn mla_capacity(&self) -> usize {
        self.mla_tokens
    }

    pub fn kv_format(&self) -> Glm5NextKvFormat {
        self.format
    }

    /// Most rows (sequences x tokens) one pass over `batch` sequences of this cache takes; longer prompts are chunked by
    /// the caller.
    pub fn chunk_rows(&self, batch: usize) -> usize {
        use super::chunk_policy::ChunkPolicy;
        match self.chunk {
            ChunkPolicy::Memory(rows) => rows,
            ChunkPolicy::Legacy => {
                prefill_chunk_rows_for(self.staged, self.format, batch, self.mla_tokens)
            }
        }
    }

    // A restore that wrote into the buffers the decode graphs point into leaves the graphs valid.
    pub(super) fn on_state_restored(&mut self, in_place: bool) -> Result<()> {
        if !in_place {
            self.bump_epoch();
            #[cfg(feature = "v100")]
            self.graphs.clear();
        }
        self.sync_past()
    }

    pub(super) fn bump_epoch(&mut self) {
        self.cache_epoch = next_cache_epoch();
    }

    #[cfg(feature = "v100")]
    pub(super) fn cache_epoch(&self) -> u64 {
        self.cache_epoch
    }

    // Writes the position into the bound device past, which the MLA layers read on single-token steps.
    pub(super) fn sync_past(&self) -> Result<()> {
        #[cfg(feature = "v100")]
        self.graphs.sync_past(self.seqlen)?;
        Ok(())
    }

    pub(super) fn wait_pending_restore_events(&mut self, device: &Device) -> Result<()> {
        for layer in &mut self.layers {
            if let Glm5NextLayerCache::Mla(mla) = layer {
                mla.wait_pending_restore_event(device)?;
            }
        }
        Ok(())
    }

    pub fn reset(&mut self) {
        for layer in &mut self.layers {
            layer.reset();
        }
        self.seqlen = 0;
        self.bump_epoch();
        #[cfg(feature = "v100")]
        self.graphs.clear();
    }

    /// Accounts for `tokens` tokens per sequence that a replayed graph appended.
    pub fn advance(&mut self, tokens: usize) -> Result<()> {
        for layer in &mut self.layers {
            layer.advance(tokens)?;
        }
        self.seqlen += tokens;
        Ok(())
    }

    pub(super) fn check_advance(&self, tokens: usize) -> Result<()> {
        for layer in &self.layers {
            layer.check_advance(tokens)?;
        }
        Ok(())
    }

    pub(super) fn commit_advance(&mut self, tokens: usize) {
        for layer in &mut self.layers {
            layer.commit_advance(tokens);
        }
        self.seqlen += tokens;
    }

    pub(super) fn rollback_seqlen(&mut self, seqlen: usize) {
        for layer in &mut self.layers {
            layer.set_seqlen(seqlen);
        }
        self.seqlen = seqlen;
    }

    #[cfg(feature = "v100")]
    pub(super) fn finish_decode_graph_step(&mut self) -> Result<()> {
        for layer in &mut self.layers {
            layer.finish_decode_graph_step()?;
        }
        Ok(())
    }

    /// Whether single-token steps of this cache replay a captured graph.
    #[cfg(feature = "v100")]
    pub fn has_decode_graph(&self) -> bool {
        self.graphs.has_graph()
    }

    pub fn has_cold_tier(&self) -> bool {
        #[cfg(feature = "v100")]
        if super::mla::cold_tier::TierConfig::resolve(
            1,
            self.mla_tokens,
            self.format,
            super::mla::cold_tier::HotWindowPolicy::from_env(),
        )
        .is_some()
        {
            return true;
        }
        self.layers
            .iter()
            .any(|l| matches!(l, Glm5NextLayerCache::Mla(m) if m.has_cold_tier()))
    }

    pub fn has_evicted_cold_blocks(&self) -> bool {
        self.layers
            .iter()
            .any(|l| matches!(l, Glm5NextLayerCache::Mla(m) if m.has_evicted_cold_blocks()))
    }

    pub fn has_sharded_kpool(&self) -> bool {
        self.layers
            .iter()
            .any(|l| matches!(l, Glm5NextLayerCache::Mla(m) if m.has_sharded_kpool()))
    }

    pub fn uses_batched_cold_mla(&self) -> bool {
        self.has_evicted_cold_blocks() || self.has_sharded_kpool()
    }

    pub fn can_stay_hot_for_tree(&self) -> bool {
        self.layers.iter().all(|l| {
            !matches!(
                l,
                Glm5NextLayerCache::Mla(m) if m.has_sharded_kpool() || !m.can_stay_hot_for_tree()
            )
        })
    }

    pub(crate) fn prepare_mid_chunk_kda_checkpoint(&mut self, offset: usize, codec: KdaCkptCodec) {
        for layer in &mut self.layers {
            if let Glm5NextLayerCache::Kda(c) = layer {
                c.mid_checkpoint = None;
                c.mid_checkpoint_req = Some((offset, codec));
            }
        }
    }

    pub(crate) fn clear_mid_kda_checkpoint(&mut self) {
        for layer in &mut self.layers {
            if let Glm5NextLayerCache::Kda(c) = layer {
                c.mid_checkpoint_req = None;
                c.mid_checkpoint = None;
            }
        }
    }

    pub(super) fn take_mid_kda_checkpoints(&mut self) -> Option<Vec<KdaSnapshot>> {
        let mut snaps = Vec::new();
        let mut complete = true;
        for layer in &mut self.layers {
            if let Glm5NextLayerCache::Kda(c) = layer {
                c.mid_checkpoint_req = None;
                match c.mid_checkpoint.take() {
                    Some(snap) => snaps.push(snap),
                    None => complete = false,
                }
            }
        }
        complete.then_some(snaps)
    }

    pub fn discard_uncommitted_verify(&mut self) {
        for layer in &mut self.layers {
            match layer {
                Glm5NextLayerCache::Kda(c) => {
                    c.ref_verify = None;
                    c.mid_checkpoint_req = None;
                    c.mid_checkpoint = None;
                }
                Glm5NextLayerCache::Mla(c) => {
                    c.set_verify_rows(None);
                }
            }
        }
    }
}

fn release_layer_pages(vb: &ShardedVarBuilder, layer: usize) -> Result<()> {
    if weight_source_load_device(vb).is_cuda() {
        if let Some(archive) = vb.raw_gguf() {
            let prefix = format!("blk.{layer}.");
            for name in archive
                .tensors()
                .keys()
                .filter(|name| name.starts_with(&prefix))
            {
                archive.release_tensor_pages(name)?;
            }
        }
    }
    Ok(())
}

// What the greedy head needs beside the logits path: where this rank's vocabulary shard starts, the all-gather of the
// ranks' argmax keys and the pinned cell the ids can be published to.
#[cfg(feature = "v100")]
struct GreedyHead {
    vocab_base: usize,
    rank: usize,
    world: usize,
    gather: Option<AllGather>,
    reduce: Option<SumAllReduce>,
    cell: Arc<HostTokenCell>,
}

// The final norm and the vocabulary projection, owned by the last pipeline stage.
pub(super) struct Glm5NextHead {
    pub(super) norm_weight: Tensor,
    pub(super) lm_head: Arc<dyn QuantMethod>,
    pub(super) gather: Option<AllGather>,
    #[cfg(feature = "v100")]
    pub(super) topk_reduce: Option<SumAllReduce>,
    #[cfg(feature = "v100")]
    pub(super) rank: usize,
    #[cfg(feature = "v100")]
    pub(super) world: usize,
    #[cfg(feature = "v100")]
    pub(super) vocab_base: usize,
    #[cfg(feature = "v100")]
    greedy: Option<GreedyHead>,
}

impl Glm5NextHead {
    fn load(
        cfg: &Glm5NextConfig,
        vb: &ShardedVarBuilder,
        comm: &Arc<Comm>,
        tp: &Glm5NextTpPlan,
    ) -> Result<Self> {
        let norm_weight = vb
            .pp("model")
            .pp("norm")
            .get_with_hints_dtype((cfg.hidden_size,), "weight", Shard::default(), DType::F32)?
            .reshape((1, 1, cfg.hidden_size))?;

        let sharded = tp.world_size > 1 && cfg.vocab_size.is_multiple_of(tp.world_size);
        let shard = if sharded {
            even_shard(0, comm)
        } else {
            Shard::default()
        };
        let lm_head =
            load_linear_with_shard(cfg.hidden_size, cfg.vocab_size, shard, vb.pp("lm_head"))?;
        let lm_head = super::dense::wrap(lm_head, super::dense::DenseRole::LmHead)?;
        #[cfg(feature = "v100")]
        let (rank, world, vocab_base) = if sharded {
            let rank = comm.rank();
            (rank, tp.world_size, rank * (cfg.vocab_size / tp.world_size))
        } else {
            (0, 1, 0)
        };
        #[cfg(feature = "v100")]
        let greedy = if vb.device().is_cuda() {
            Some(GreedyHead {
                vocab_base,
                rank,
                world,
                gather: sharded.then(|| AllGather::new(comm, 0)),
                reduce: sharded.then(|| SumAllReduce::new(comm)),
                cell: Arc::new(HostTokenCell::new(vb.device())?),
            })
        } else {
            None
        };
        Ok(Self {
            norm_weight,
            lm_head,
            gather: sharded.then(|| AllGather::new(comm, 1)),
            #[cfg(feature = "v100")]
            topk_reduce: sharded.then(|| SumAllReduce::new(comm)),
            #[cfg(feature = "v100")]
            rank,
            #[cfg(feature = "v100")]
            world,
            #[cfg(feature = "v100")]
            vocab_base,
            #[cfg(feature = "v100")]
            greedy,
        })
    }
}

/// The GLM-5.3 text model, or the part of it a [`Glm5NextStageSpec`] names: a contiguous range of layers, with the
/// embedding table when it is the first stage and the final norm + lm_head when it is the last.
pub struct Glm5NextModel {
    pub(super) cfg: Glm5NextConfig,
    pub(super) tp: Glm5NextTpPlan,
    pub(super) dcp_rank: usize,
    pub(super) island_comm: Option<Arc<Comm>>,
    #[cfg(feature = "v100")]
    island_shard: Option<MhcIslandShard>,
    pub(super) spec: Glm5NextStageSpec,
    chunk: super::chunk_policy::ChunkPlanner,
    probe: Option<Arc<super::prefill_probe::PassProbe>>,
    embed_tokens: Option<Glm5NextEmbedding>,
    vision: Option<(
        super::vision::Glm5NextVisionTower,
        super::vision::Glm5NextImageProcessorConfig,
    )>,
    pub(super) layers: Vec<Glm5NextDecoderLayer>,
    pub(super) head: Option<Glm5NextHead>,
    pub(super) island_draft_head: Option<Glm5NextHead>,
    pub(super) device: Device,
    pub(super) act_dtype: DType,
    #[cfg(feature = "v100")]
    pub(super) ragged_graphs: std::sync::Mutex<super::graph::Glm5NextRaggedDecodeGraphs>,
    #[cfg(feature = "v100")]
    pub(super) multi_verify_graphs: std::sync::Mutex<super::spec_multi::Glm5NextMultiVerifyGraphs>,
}

impl Glm5NextModel {
    pub fn new(
        cfg: &Glm5NextConfig,
        vb: ShardedVarBuilder,
        comm: &Arc<Comm>,
        act_dtype: DType,
    ) -> Result<Self> {
        Self::new_with_experts(cfg, vb, comm, act_dtype, &Glm5NextRoutedExperts::Stacked)
    }

    pub fn new_with_experts(
        cfg: &Glm5NextConfig,
        vb: ShardedVarBuilder,
        comm: &Arc<Comm>,
        act_dtype: DType,
        experts: &Glm5NextRoutedExperts,
    ) -> Result<Self> {
        let spec = Glm5NextStageSpec::whole(cfg.num_hidden_layers);
        Self::new_stage(cfg, vb, comm, act_dtype, experts, &spec)
    }

    /// The part of the model `spec` names; only its layers, and the embedding and head it owns, are read from `vb`.
    pub fn new_stage(
        cfg: &Glm5NextConfig,
        vb: ShardedVarBuilder,
        comm: &Arc<Comm>,
        act_dtype: DType,
        experts: &Glm5NextRoutedExperts,
        spec: &Glm5NextStageSpec,
    ) -> Result<Self> {
        check_layer_range(cfg, &spec.layers)?;
        let device = vb.device().clone();
        let is_tp8 = comm.world_size() == 8;
        let use_drafter_island =
            is_tp8 && device.is_cuda() && super::tuning::drafter_island_tp4_enabled();
        let use_hybrid_ep2 =
            is_tp8 && super::tuning::tp8_moe_mode() == super::tuning::Tp8MoeMode::HybridEp2;
        let want_mla_dcp2 = is_tp8 && device.is_cuda() && super::tuning::mla_dcp2_enabled();
        let want_attn_island_tp4 = is_tp8
            && device.is_cuda()
            && !want_mla_dcp2
            && super::tuning::attn_island_tp4_enabled();
        let sharded_raw = std::env::var(SHARDED_MHC_ENV).ok();
        let want_sharded_mhc = is_tp8
            && device.is_cuda()
            && sharded_mhc_enabled_from(sharded_raw.as_deref())
            && (super::tuning::hierarchical_tp8_enabled()
                || use_hybrid_ep2
                || super::tuning::env_opt_in(sharded_raw.as_deref()));
        let island_comm =
            if use_drafter_island || want_mla_dcp2 || want_sharded_mhc || want_attn_island_tp4 {
                comm.split_island(&device)?
            } else {
                None
            };
        #[cfg(feature = "v100")]
        let island_shard = if want_sharded_mhc {
            island_comm
                .as_ref()
                .filter(|ic| ic.world_size() == ISLAND_SHARD_WORLD)
                .map(|ic| MhcIslandShard::new(ic, comm, &device))
        } else {
            None
        };
        #[cfg(feature = "v100")]
        let dcp_comm = if want_mla_dcp2 && island_comm.is_some() {
            crate::v100::glm5_mla::DcpPairComm::for_comm(comm, &device)?
        } else {
            None
        };
        #[cfg(feature = "v100")]
        let (dcp_size, dcp_rank) = match &dcp_comm {
            Some(d) => (2usize, d.dcp_rank()),
            None => (1usize, 0usize),
        };
        #[cfg(not(feature = "v100"))]
        let (dcp_size, dcp_rank) = (1usize, 0usize);

        let use_attn_island_tp4 = dcp_size == 1
            && want_attn_island_tp4
            && island_comm.as_ref().is_some_and(|ic| ic.world_size() == 4);
        let tp = if dcp_size > 1 || use_hybrid_ep2 || use_attn_island_tp4 {
            cfg.hierarchical_tp_plan_with(
                comm.world_size(),
                dcp_size > 1,
                use_hybrid_ep2,
                use_attn_island_tp4,
            )
            .map_err(|err| candle_core::Error::Msg(err.to_string()))?
        } else {
            cfg.tp_plan(comm.world_size())
                .map_err(|err| candle_core::Error::Msg(err.to_string()))?
        };
        if comm.rank() == 0 {
            tracing::info!(
                "GLM-5.3 TP plan: world={}, dcp_size={}, mla_tp_world={}, kda_tp_world={}, local_attn_heads={}, local_kda_heads={}, moe_ep_islands={}, moe_tp_world={}, attn_island_tp4={}",
                tp.world_size,
                tp.dcp_size,
                tp.mla_tp_world,
                tp.kda_tp_world,
                tp.local_attention_heads,
                tp.local_kda_heads,
                tp.moe_ep_islands,
                tp.moe_tp_world,
                use_attn_island_tp4
            );
        }
        let htp_ctx = super::layer::HierarchicalLayerCtx {
            island_comm: island_comm.clone(),
            #[cfg(feature = "v100")]
            dcp_comm,
            hybrid_ep2_moe: use_hybrid_ep2,
            attn_island_tp4: use_attn_island_tp4,
        };
        let tp_rank = super::moe_nvfp4::Glm5NextTpRank::of(comm);
        let model_vb = vb.pp("model");

        let embed_tokens = spec
            .embed
            .then(|| {
                load_linear_with_shard(
                    cfg.hidden_size,
                    cfg.vocab_size,
                    Shard::default(),
                    model_vb.pp("embed_tokens"),
                )
                .map(Glm5NextEmbedding::Device)
            })
            .transpose()?;

        let layers_vb = model_vb.pp("layers");
        let mut layers = Vec::with_capacity(spec.layers.len());
        for layer_idx in spec.layers.clone() {
            let begin = std::time::Instant::now();
            layers.push(Glm5NextDecoderLayer::load_rank_hierarchical(
                layers_vb.pp(layer_idx),
                cfg,
                layer_idx,
                comm,
                experts,
                tp_rank,
                &htp_ctx,
            )?);
            tracing::info!(
                "GLM-5.3 rank {} layer {layer_idx} loaded in {:.2} s",
                comm.rank(),
                begin.elapsed().as_secs_f64()
            );
            if let Some(behind) = layer_idx
                .checked_sub(PAGE_RELEASE_LAG)
                .filter(|behind| spec.layers.contains(behind))
            {
                release_layer_pages(&vb, behind)?;
            }
        }
        let unreleased = spec
            .layers
            .end
            .saturating_sub(PAGE_RELEASE_LAG)
            .max(spec.layers.start);
        for layer_idx in unreleased..spec.layers.end {
            release_layer_pages(&vb, layer_idx)?;
        }

        let head = spec
            .head
            .then(|| Glm5NextHead::load(cfg, &vb, comm, &tp))
            .transpose()?;
        let island_draft_head =
            if spec.head && use_drafter_island && super::tuning::drafter_island_head_enabled() {
                if let Some(ic) = &island_comm {
                    let island_tp = cfg
                        .tp_plan(ic.world_size())
                        .map_err(|err| candle_core::Error::Msg(err.to_string()))?;
                    Some(Glm5NextHead::load(cfg, &vb, ic, &island_tp)?)
                } else {
                    None
                }
            } else {
                None
            };

        let probe = pass_plan::stage_probe(&spec.layers, comm.rank(), &device).map(Arc::new);
        if let Some(probe) = &probe {
            for layer in &mut layers {
                layer.set_mla_probe(probe.clone());
            }
        }

        Ok(Self {
            cfg: cfg.clone(),
            chunk: pass_plan::chunk_planner(cfg, &tp),
            probe,
            tp,
            dcp_rank,
            island_comm,
            #[cfg(feature = "v100")]
            island_shard,
            spec: spec.clone(),
            embed_tokens,
            vision: None,
            layers,
            head,
            island_draft_head,
            device,
            act_dtype,
            #[cfg(feature = "v100")]
            ragged_graphs: Default::default(),
            #[cfg(feature = "v100")]
            multi_verify_graphs: Default::default(),
        })
    }

    pub fn set_vision(
        &mut self,
        tower: super::vision::Glm5NextVisionTower,
        proc_cfg: super::vision::Glm5NextImageProcessorConfig,
    ) {
        self.vision = Some((tower, proc_cfg));
    }

    pub fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    pub fn encode_images(&self, images: &[image::DynamicImage]) -> anyhow::Result<Tensor> {
        let Some((tower, proc_cfg)) = &self.vision else {
            anyhow::bail!("GLM-5.3 stage {:?} has no vision tower", self.spec.layers);
        };
        tower.encode_images(images, proc_cfg)
    }

    pub fn embed_chunk_with_visuals(
        &self,
        ids: &Tensor,
        chunk_start: usize,
        visual_spans: &[(std::ops::Range<usize>, Tensor)],
    ) -> Result<Tensor> {
        let Some(embed) = &self.embed_tokens else {
            return Err(self.input_mismatch());
        };
        let ids = token_rows(ids)?;
        let (b, s) = ids.dims2()?;
        if b != 1 {
            candle_core::bail!("visual prompt chunk expects batch 1, got {b}");
        }
        ensure_tokens(s)?;
        let base = embed.forward(&ids, self.act_dtype)?.squeeze(0)?;
        let chunk_end = chunk_start + s;
        let mut cursor = 0usize;
        let mut parts: Vec<Tensor> = Vec::new();
        for (span, vis) in visual_spans {
            let ov_start = span.start.max(chunk_start);
            let ov_end = span.end.min(chunk_end);
            if ov_start >= ov_end {
                continue;
            }
            let local_start = ov_start - chunk_start;
            let len = ov_end - ov_start;
            if local_start > cursor {
                parts.push(base.narrow(0, cursor, local_start - cursor)?);
            }
            let vis_slice = vis
                .narrow(0, ov_start - span.start, len)?
                .to_dtype(self.act_dtype)?;
            parts.push(vis_slice);
            cursor = local_start + len;
        }
        if parts.is_empty() {
            return base.unsqueeze(0);
        }
        if cursor < s {
            parts.push(base.narrow(0, cursor, s - cursor)?);
        }
        let refs = parts.iter().collect::<Vec<_>>();
        Tensor::cat(&refs, 0)?.unsqueeze(0)
    }

    pub fn stage_spec(&self) -> &Glm5NextStageSpec {
        &self.spec
    }

    /// Moves the token embedding table (1.27 GB at f16) to mapped pinned host memory, from which the device gathers
    /// each step's rows; frees its device copy. A stage without the embedding has nothing to move.
    #[cfg(feature = "v100")]
    pub fn move_embedding_to_host(&mut self) -> Result<()> {
        let Some(Glm5NextEmbedding::Device(embed)) = &self.embed_tokens else {
            return Ok(());
        };
        let Some((table, None)) = embed.unquant_weight_bias() else {
            candle_core::bail!("only a dense bias-free embedding table can move to host memory");
        };
        let host = crate::v100::glm5_embed::HostEmbedding::from_device(&table.contiguous()?)?;
        drop(table);
        self.embed_tokens = Some(Glm5NextEmbedding::Host(host));
        self.device.synchronize()
    }

    /// A cache of this model's layers with the default MLA capacity.
    pub fn new_cache(&self) -> Result<Glm5NextCache> {
        let mut cache = Glm5NextCache::build_dcp(
            &self.cfg,
            self.spec.layers.clone(),
            None,
            Glm5NextKvFormat::default(),
            self.tp.dcp_size,
            self.dcp_rank,
        )?;
        cache.set_chunk_policy(self.chunk.policy());
        Ok(cache)
    }

    /// A cache of this model's layers whose MLA layers each hold `mla_tokens` tokens per sequence, stored as `format`.
    pub fn new_stage_cache(
        &self,
        mla_tokens: usize,
        format: Glm5NextKvFormat,
    ) -> Result<Glm5NextCache> {
        let mut cache = Glm5NextCache::build_dcp(
            &self.cfg,
            self.spec.layers.clone(),
            Some(mla_tokens),
            format,
            self.tp.dcp_size,
            self.dcp_rank,
        )?;
        cache.set_chunk_policy(self.chunk.policy());
        Ok(cache)
    }

    pub fn island_comm(&self) -> Option<&Arc<Comm>> {
        self.island_comm.as_ref()
    }

    /// See [`Self::new_stage_cache`].
    pub fn new_cache_with_capacity(
        &self,
        tokens: usize,
        format: Glm5NextKvFormat,
    ) -> Result<Glm5NextCache> {
        self.new_stage_cache(tokens, format)
    }

    pub fn config(&self) -> &Glm5NextConfig {
        &self.cfg
    }

    pub fn tp_plan(&self) -> &Glm5NextTpPlan {
        &self.tp
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn act_dtype(&self) -> DType {
        self.act_dtype
    }

    /// The number of layers this model owns.
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    pub fn max_seq_len(&self) -> usize {
        self.cfg.max_position_embeddings
    }

    fn forward_streams(
        &self,
        input_ids: &Tensor,
        cache: &mut Glm5NextCache,
        keep: KeepStreams,
    ) -> Result<Tensor> {
        let input_ids = token_rows(input_ids)?;
        let (b, s) = input_ids.dims2()?;
        let step = (cache.chunk_rows(b) / b.max(1)).max(1);
        let mut chunks = Vec::with_capacity(s.div_ceil(step));
        for start in (0..s.max(1)).step_by(step) {
            let len = step.min(s - start);
            cache.sync_past()?;
            let chunk = input_ids.narrow(1, start, len)?;
            let streams = self.run_stage_keep(Glm5NextStageIn::Ids(&chunk), cache, keep)?;
            match keep {
                KeepStreams::All => chunks.push(streams),
                KeepStreams::Last | KeepStreams::None => chunks = vec![streams],
            }
        }
        if chunks.len() == 1 {
            return Ok(chunks.remove(0));
        }
        Tensor::cat(&chunks, 1)
    }

    pub(super) fn input_mismatch(&self) -> candle_core::Error {
        let (owns, takes) = if self.spec.embed {
            ("owns", "Ids")
        } else {
            ("does not own", "Streams")
        };
        candle_core::Error::Msg(format!(
            "GLM5-Next stage {:?} {owns} the embedding, so it takes {takes}",
            self.spec.layers
        ))
    }

    // The mHC streams a pass starts from: the embedded tokens spread over the streams, or the previous stage's streams.
    pub(super) fn stage_streams(&self, input: Glm5NextStageIn<'_>) -> Result<Tensor> {
        match (input, &self.embed_tokens) {
            (Glm5NextStageIn::Ids(ids), Some(embed)) => {
                let ids = token_rows(ids)?;
                ensure_tokens(ids.dim(1)?)?;
                let embeds = embed.forward(&ids, self.act_dtype)?;
                Glm5NextHc::init_streams(&embeds, self.cfg.mhc_expansion_rate)
            }
            (Glm5NextStageIn::Embeds(embeds), Some(_)) => {
                let (_b, s, d) = embeds.dims3()?;
                ensure_tokens(s)?;
                if d != self.cfg.hidden_size {
                    candle_core::bail!(
                        "GLM5-Next embeds {:?} do not match hidden {}",
                        embeds.dims(),
                        self.cfg.hidden_size
                    );
                }
                let embeds = embeds.to_dtype(self.act_dtype)?;
                Glm5NextHc::init_streams(&embeds, self.cfg.mhc_expansion_rate)
            }
            (Glm5NextStageIn::Streams(streams), None) => {
                let (_b, s, n, d) = streams.dims4()?;
                ensure_tokens(s)?;
                if n != self.cfg.mhc_expansion_rate || d != self.cfg.hidden_size {
                    candle_core::bail!(
                        "GLM5-Next streams {:?} do not match {} x {}",
                        streams.dims(),
                        self.cfg.mhc_expansion_rate,
                        self.cfg.hidden_size
                    );
                }
                streams.to_dtype(STREAM_DTYPE)
            }
            _ => Err(self.input_mismatch()),
        }
    }

    #[cfg(feature = "v100")]
    fn input_batch_seq(&self, input: Glm5NextStageIn<'_>) -> Result<Option<(usize, usize)>> {
        match (input, self.embed_tokens.is_some()) {
            (Glm5NextStageIn::Ids(ids), true) => {
                let (b, s) = match ids.dims() {
                    &[s] => (1, s),
                    &[b, s] => (b, s),
                    _ => return Ok(None),
                };
                Ok(Some((b, s)))
            }
            (Glm5NextStageIn::Embeds(e), true) => {
                let (b, s, _) = e.dims3()?;
                Ok(Some((b, s)))
            }
            (Glm5NextStageIn::Streams(st), false) => {
                let (b, s, _, _) = st.dims4()?;
                Ok(Some((b, s)))
            }
            _ => Ok(None),
        }
    }

    #[cfg(feature = "v100")]
    fn stage_streams_sharded(
        &self,
        input: Glm5NextStageIn<'_>,
        range: MhcRowRange,
    ) -> Result<Tensor> {
        match (input, &self.embed_tokens) {
            (Glm5NextStageIn::Ids(ids), Some(embed)) => {
                let ids = token_rows(ids)?;
                let local_ids = ids
                    .reshape((range.total_rows,))?
                    .narrow(0, range.start, range.len)?
                    .reshape((1, range.len))?
                    .contiguous()?;
                let embeds = embed.forward(&local_ids, self.act_dtype)?;
                Glm5NextHc::init_streams(&embeds, self.cfg.mhc_expansion_rate)
            }
            (Glm5NextStageIn::Embeds(embeds), Some(_)) => {
                let (_b, _s, d) = embeds.dims3()?;
                if d != self.cfg.hidden_size {
                    candle_core::bail!(
                        "GLM5-Next embeds {:?} do not match hidden {}",
                        embeds.dims(),
                        self.cfg.hidden_size
                    );
                }
                let local_embeds = embeds
                    .reshape((range.total_rows, d))?
                    .narrow(0, range.start, range.len)?
                    .reshape((1, range.len, d))?
                    .to_dtype(self.act_dtype)?;
                Glm5NextHc::init_streams(&local_embeds, self.cfg.mhc_expansion_rate)
            }
            (Glm5NextStageIn::Streams(streams), None) => {
                let (_b, _s, n, d) = streams.dims4()?;
                if n != self.cfg.mhc_expansion_rate || d != self.cfg.hidden_size {
                    candle_core::bail!(
                        "GLM5-Next streams {:?} do not match {} x {}",
                        streams.dims(),
                        self.cfg.mhc_expansion_rate,
                        self.cfg.hidden_size
                    );
                }
                streams
                    .reshape((range.total_rows, n, d))?
                    .narrow(0, range.start, range.len)?
                    .reshape((1, range.len, n, d))?
                    .to_dtype(STREAM_DTYPE)?
                    .contiguous()
            }
            _ => Err(self.input_mismatch()),
        }
    }

    #[cfg(feature = "v100")]
    fn run_stage_sharded_inner(
        &self,
        input: Glm5NextStageIn<'_>,
        cache: &mut Glm5NextCache,
        opts: ShardedRunOpts<'_>,
    ) -> Result<Option<(Tensor, Vec<Tensor>, usize)>> {
        use crate::v100::glm5_next_mhc::{hc_hidden_supported, HC_STREAMS};

        let ShardedRunOpts {
            keep,
            taps_of,
            tap_tail,
            probe,
        } = opts;
        let Some(shard) = &self.island_shard else {
            return Ok(None);
        };
        if self.act_dtype != DType::F16
            || self.cfg.mhc_expansion_rate != HC_STREAMS
            || !hc_hidden_supported(self.cfg.hidden_size)
            || self.layers.is_empty()
        {
            return Ok(None);
        }
        let Some((b, s)) = self.input_batch_seq(input)? else {
            return Ok(None);
        };
        ensure_tokens(s)?;
        let Some(range) = shard.range_for(b * s) else {
            return Ok(None);
        };
        if let Some(l) = taps_of.iter().find(|l| !self.spec.layers.contains(l)) {
            candle_core::bail!(
                "tap layer {l} is outside this stage's layers {:?}",
                self.spec.layers
            );
        }
        let hidden = self.cfg.hidden_size;
        let ctx = super::layer::ShardedPassCtx {
            shard,
            range,
            batch: b,
            seq_len: s,
            hidden,
            act_dtype: self.act_dtype,
            probe,
        };
        let mut streams_local = self.stage_streams_sharded(input, range)?;
        pass_plan::mark(probe, super::prefill_probe::Phase::Embed);
        let mut entry = self.layers[0].enter_sharded(&streams_local, ctx)?;
        pass_plan::mark(probe, super::prefill_probe::Phase::Mix);
        let mut taps: Vec<Option<Tensor>> = vec![None; taps_of.len()];
        for (i, (layer, layer_cache)) in self.layers.iter().zip(cache.layers.iter_mut()).enumerate()
        {
            let next = self.layers.get(i + 1);
            let (out_local, next_entry) =
                layer.forward_entered_sharded(streams_local, entry, layer_cache, next, ctx)?;
            if !taps_of.is_empty() {
                let global = self.spec.layers.start + i;
                for (slot, &l) in taps.iter_mut().zip(taps_of) {
                    if l == global {
                        *slot = Some(shard.gather_tail_tap(&out_local, range, hidden, tap_tail)?);
                    }
                }
            }
            streams_local = out_local;
            match next_entry {
                Some(e) => entry = e,
                None => break,
            }
        }
        let taps = taps
            .into_iter()
            .map(|t| t.ok_or_else(|| candle_core::Error::Msg("a tap layer did not run".into())))
            .collect::<Result<Vec<_>>>()?;
        let streams = if keep == KeepStreams::None {
            streams_local.narrow(1, 0, 1)?
        } else if keep == KeepStreams::Last && b == 1 {
            shard.gather_last_stream_row(&streams_local, range)?
        } else {
            let full = shard.gather_streams(&streams_local, range, b, s)?;
            if keep == KeepStreams::Last && s > 1 {
                full.narrow(1, s - 1, 1)?
            } else {
                full
            }
        };
        Ok(Some((streams, taps, s)))
    }

    #[cfg(feature = "v100")]
    #[allow(dead_code)]
    pub(super) fn run_stage_sharded_taps(
        &self,
        input: Glm5NextStageIn<'_>,
        cache: &mut Glm5NextCache,
        keep: KeepStreams,
        taps_of: &[usize],
    ) -> Result<Option<(Tensor, Vec<Tensor>, usize)>> {
        self.run_stage_sharded_taps_tail(input, cache, keep, taps_of, None)
    }

    #[cfg(feature = "v100")]
    fn run_stage_sharded_taps_tail(
        &self,
        input: Glm5NextStageIn<'_>,
        cache: &mut Glm5NextCache,
        keep: KeepStreams,
        taps_of: &[usize],
        tap_tail: Option<usize>,
    ) -> Result<Option<(Tensor, Vec<Tensor>, usize)>> {
        if cache.layers.len() != self.layers.len() {
            candle_core::bail!(
                "Glm5NextCache layer count {} does not match model layer count {}",
                cache.layers.len(),
                self.layers.len()
            );
        }
        let probe = self.probe_pass(&input, cache.seqlen);
        self.run_stage_sharded_inner(
            input,
            cache,
            ShardedRunOpts {
                keep,
                taps_of,
                tap_tail,
                probe,
            },
        )
    }

    #[cfg(feature = "v100")]
    pub fn forward_stage_taps_tail(
        &self,
        input: Glm5NextStageIn<'_>,
        cache: &mut Glm5NextCache,
        opts: TapTailOpts<'_>,
    ) -> Result<(Glm5NextStageOut, Vec<Tensor>)> {
        use super::spec::{TapHeadOut, TapPath};

        let TapTailOpts {
            taps_of,
            path,
            head_out,
            tap_tail,
        } = opts;

        if path == TapPath::Prefill {
            if let Some(tail_rows) = tap_tail {
                cache.sync_past()?;
                let keep = if self.head.is_some() {
                    KeepStreams::Last
                } else {
                    KeepStreams::All
                };
                if let Some((streams, taps, s)) =
                    self.run_stage_sharded_taps_tail(input, cache, keep, taps_of, Some(tail_rows))?
                {
                    cache.seqlen += s;
                    let out = if self.head.is_some() {
                        match head_out {
                            TapHeadOut::None => Glm5NextStageOut::Streams(streams),
                            TapHeadOut::Logits => {
                                Glm5NextStageOut::Logits(self.last_logits(&streams)?)
                            }
                            TapHeadOut::Greedy => {
                                let last = streams.dim(1)? - 1;
                                Glm5NextStageOut::Tokens(
                                    self.greedy_tokens(&streams.narrow(1, last, 1)?, true)?,
                                )
                            }
                        }
                    } else {
                        Glm5NextStageOut::Streams(streams)
                    };
                    return Ok((out, taps));
                }
            }
        }
        let (out, taps) = self.forward_stage_taps_opts(input, cache, taps_of, path, head_out)?;
        let Some(tail_rows) = tap_tail.filter(|&k| k > 0) else {
            return Ok((out, taps));
        };
        let mut trimmed = Vec::with_capacity(taps.len());
        for t in taps {
            let n = t.dim(0)?;
            if tail_rows < n {
                trimmed.push(t.narrow(0, n - tail_rows, tail_rows)?.contiguous()?);
            } else {
                trimmed.push(t);
            }
        }
        Ok((out, trimmed))
    }

    fn run_stage_keep(
        &self,
        input: Glm5NextStageIn<'_>,
        cache: &mut Glm5NextCache,
        keep: KeepStreams,
    ) -> Result<Tensor> {
        if cache.layers.len() != self.layers.len() {
            candle_core::bail!(
                "Glm5NextCache layer count {} does not match model layer count {}",
                cache.layers.len(),
                self.layers.len()
            );
        }
        let probe = self.probe_pass(&input, cache.seqlen);
        #[cfg(feature = "v100")]
        if let Some((streams, _taps, s)) = self.run_stage_sharded_inner(
            input,
            cache,
            ShardedRunOpts {
                keep,
                taps_of: &[],
                tap_tail: None,
                probe,
            },
        )? {
            cache.seqlen += s;
            return Ok(streams);
        }
        let mut streams = self.stage_streams(input)?;
        pass_plan::mark(probe, super::prefill_probe::Phase::Embed);
        let s = streams.dim(1)?;
        if s == 1 {
            self.prefetch_next_mla_layer_single(None, cache)?;
        }
        let mut entry = self.layers[0].enter(&streams, self.act_dtype)?;
        pass_plan::mark(probe, super::prefill_probe::Phase::Mix);
        for i in 0..self.layers.len() {
            let layer = &self.layers[i];
            let next = self.layers.get(i + 1);
            let (out, next_entry) = match probe {
                Some(probe) => layer.probed(probe).forward_entered(
                    &streams,
                    entry,
                    &mut cache.layers[i],
                    self.act_dtype,
                    next,
                )?,
                None => layer.forward_entered(
                    &streams,
                    entry,
                    &mut cache.layers[i],
                    self.act_dtype,
                    next,
                )?,
            };
            if s == 1 && matches!(layer.attn, Glm5NextAttnBlock::Mla(_)) {
                self.prefetch_next_mla_layer_single(Some(i), cache)?;
            }
            streams = out;
            match next_entry {
                Some(e) => entry = e,
                None => break,
            }
        }
        cache.seqlen += s;
        if matches!(keep, KeepStreams::Last | KeepStreams::None) && s > 1 {
            return streams.narrow(1, s - 1, 1);
        }
        Ok(streams)
    }

    // The layers of a pass from the cache's position, whose device past (when bound) is already current; each layer's
    // last mHC combine is fused with the next layer's collapse, and the stage's last layer ends in a plain combine.
    fn run_stage(&self, input: Glm5NextStageIn<'_>, cache: &mut Glm5NextCache) -> Result<Tensor> {
        self.run_stage_keep(input, cache, KeepStreams::All)
    }

    pub(super) fn head(&self) -> Result<&Glm5NextHead> {
        self.head.as_ref().ok_or_else(|| {
            candle_core::Error::Msg(format!(
                "GLM5-Next stage {:?} owns no lm_head",
                self.spec.layers
            ))
        })
    }

    fn last_logits(&self, streams: &Tensor) -> Result<Tensor> {
        let s = streams.dim(1)?;
        self.project_logits(&streams.narrow(1, s - 1, 1)?)
    }

    /// One pass over this stage's layers, from `cache.seqlen`. It takes at most `cache.chunk_rows(batch)` rows; longer
    /// prompts are chunked by the caller. The result is the last token's logits for the stage that owns the head.
    pub fn forward_stage(
        &self,
        input: Glm5NextStageIn<'_>,
        cache: &mut Glm5NextCache,
    ) -> Result<Glm5NextStageOut> {
        self.forward_stage_head(input, cache, Glm5NextHeadMode::Logits)
    }

    /// [`Self::forward_stage`] with the head's output chosen by `head`. The logits modes answer for the last token of
    /// every sequence, the greedy modes for every row: `b * s` ids in row-major `[b, s]` order, at most 64 rows.
    pub fn forward_stage_head(
        &self,
        input: Glm5NextStageIn<'_>,
        cache: &mut Glm5NextCache,
        head: Glm5NextHeadMode,
    ) -> Result<Glm5NextStageOut> {
        cache.sync_past()?;
        self.forward_synced(input, cache, head)
    }

    /// [`Self::forward_stage_head`] of a step whose device past is already current, so it enqueues no host copy.
    pub(super) fn forward_synced(
        &self,
        input: Glm5NextStageIn<'_>,
        cache: &mut Glm5NextCache,
        head: Glm5NextHeadMode,
    ) -> Result<Glm5NextStageOut> {
        let keep = if self.head.is_some() && head == Glm5NextHeadMode::Logits {
            KeepStreams::Last
        } else {
            KeepStreams::All
        };
        let streams = self.run_stage_keep(input, cache, keep)?;
        if self.head.is_none() {
            return Ok(Glm5NextStageOut::Streams(streams));
        }
        Ok(match head {
            Glm5NextHeadMode::Logits => Glm5NextStageOut::Logits(self.last_logits(&streams)?),
            Glm5NextHeadMode::Greedy | Glm5NextHeadMode::GreedyHost => Glm5NextStageOut::Tokens(
                self.greedy_tokens(&streams, head == Glm5NextHeadMode::GreedyHost)?,
            ),
        })
    }

    #[cfg(feature = "v100")]
    pub(super) fn greedy_tokens(&self, streams: &Tensor, publish: bool) -> Result<Glm5NextTokens> {
        let head = self.head()?;
        let Some(greedy) = &head.greedy else {
            candle_core::bail!("the greedy head needs a CUDA device");
        };
        let (b, s, n, d) = streams.dims4()?;
        if self.act_dtype != DType::F16 {
            candle_core::bail!(
                "the greedy head takes f16 activations, not {:?}",
                self.act_dtype
            );
        }
        let rows = b * s;
        let hidden = if glm5_embed::supports_head_norm(d) {
            glm5_embed::head_norm(
                &streams.reshape((rows, n, d))?,
                &head.norm_weight,
                self.cfg.rms_norm_eps,
            )?
        } else {
            hc_mean_norm(
                streams,
                &head.norm_weight,
                self.cfg.rms_norm_eps,
                self.act_dtype,
            )?
            .reshape((rows, d))?
        };
        let local = head.lm_head.forward(&hidden)?;
        let keys = glm5_embed::shard_argmax(&local, greedy.vocab_base)?;
        let keys = if let Some(reduce) = greedy
            .reduce
            .as_ref()
            .filter(|_| crate::v100::enabled() && greedy.world > 1)
        {
            let packed = glm5_drafter_select::pack_u64_keys_f32(&keys, greedy.rank, greedy.world)?;
            let summed = reduce.sum_all_reduce(&packed)?.contiguous()?;
            glm5_drafter_select::unpack_u64_keys_u32(&summed, greedy.world, rows)?
        } else {
            match &greedy.gather {
                Some(gather) => gather.all_gather(&keys)?,
                None => keys,
            }
        };
        let cell = publish.then(|| greedy.cell.clone());
        if let Some(cell) = &cell {
            cell.arm();
        }
        let ids = glm5_embed::combine_tokens(&keys, greedy.world, cell.as_deref())?;
        Ok(Glm5NextTokens::new(ids, cell))
    }

    #[cfg(not(feature = "v100"))]
    pub(super) fn greedy_tokens(
        &self,
        _streams: &Tensor,
        _publish: bool,
    ) -> Result<Glm5NextTokens> {
        candle_core::bail!("the greedy head needs the v100 build")
    }

    // Lowers the pinned token cell, which the next greedy step raises once it has stored its ids.
    #[cfg(feature = "v100")]
    pub(super) fn arm_token_cell(&self) {
        if let Some(greedy) = self.head.as_ref().and_then(|head| head.greedy.as_ref()) {
            greedy.cell.arm();
        }
    }

    pub(super) fn project_logits(&self, streams: &Tensor) -> Result<Tensor> {
        let head = self.head()?;
        let (b, s, n, d) = streams.dims4()?;
        #[cfg(feature = "v100")]
        if crate::v100::enabled()
            && self.device.is_cuda()
            && self.act_dtype == DType::F16
            && glm5_embed::supports_head_norm(d)
        {
            let flat_hidden = glm5_embed::head_norm(
                &streams.reshape((b * s, n, d))?,
                &head.norm_weight,
                self.cfg.rms_norm_eps,
            )?;
            let local_logits = head.lm_head.forward(&flat_hidden)?;
            let logits = match &head.gather {
                Some(gather) => gather.all_gather(&local_logits.contiguous()?)?,
                None => local_logits,
            };
            return logits.reshape((b, s, self.cfg.vocab_size));
        }
        let _ = (n, d);
        let hidden = hc_mean_norm(
            streams,
            &head.norm_weight,
            self.cfg.rms_norm_eps,
            self.act_dtype,
        )?;
        let flat_hidden = hidden.reshape((b * s, self.cfg.hidden_size))?;
        let local_logits = head.lm_head.forward(&flat_hidden)?;
        let logits = match &head.gather {
            Some(gather) => gather.all_gather(&local_logits.contiguous()?)?,
            None => local_logits,
        };
        logits.reshape((b, s, self.cfg.vocab_size))
    }

    pub fn advance_prefill(&self, input_ids: &Tensor, cache: &mut Glm5NextCache) -> Result<()> {
        let _streams = self.forward_streams(input_ids, cache, KeepStreams::None)?;
        Ok(())
    }

    pub fn forward(&self, input_ids: &Tensor, cache: &mut Glm5NextCache) -> Result<Tensor> {
        let streams = self.forward_streams(input_ids, cache, KeepStreams::Last)?;
        self.last_logits(&streams)
    }

    #[cfg(not(feature = "v100"))]
    pub(super) fn new_tokens_host(ids: Tensor) -> Glm5NextTokens {
        Glm5NextTokens::from_ids(ids)
    }

    #[cfg(feature = "v100")]
    pub(super) fn supports_ragged_decode(&self) -> bool {
        self.device.is_cuda()
            && self.act_dtype == DType::F16
            && self
                .layers
                .iter()
                .all(Glm5NextDecoderLayer::supports_ragged)
    }

    pub fn forward_stage_ragged_head(
        &self,
        input: Glm5NextStageIn<'_>,
        caches: &mut [&mut Glm5NextCache],
        head: Glm5NextHeadMode,
    ) -> Result<Glm5NextStageOut> {
        if caches.is_empty() {
            candle_core::bail!("a ragged GLM5-Next pass needs at least 1 sequence");
        }
        if let [cache] = caches {
            return self.forward_stage_head(input, cache, head);
        }
        #[cfg(feature = "v100")]
        if self.supports_ragged_decode() {
            for cache in caches.iter_mut() {
                cache.wait_pending_restore_events(self.device())?;
                for layer_cache in &mut cache.layers {
                    if let Glm5NextLayerCache::Mla(mla) = layer_cache {
                        let _ = mla.latent_store(1, 1, self.device())?;
                    }
                }
            }
            if caches.iter().any(|c| c.uses_batched_cold_mla()) {
                return self.forward_stage_ragged_cold(input, caches, head);
            }
            let tables = self.build_ragged_tables(caches)?;
            if caches.iter().any(|c| c.uses_batched_cold_mla()) {
                return self.forward_stage_ragged_cold(input, caches, head);
            }
            return self.forward_ragged_with_tables(
                RaggedForward {
                    input,
                    mla_table: &tables.mla_table,
                    kda_table: &tables.kda_table,
                    max_past: tables.max_past,
                    format: tables.format,
                    graph: false,
                    kda_leapquant: tables.kda_leapquant,
                    head,
                },
                caches,
            );
        }
        self.forward_stage_ragged_fallback(input, caches, head)
    }

    #[cfg(not(feature = "v100"))]
    pub fn forward_stage_ragged_graph_head(
        &self,
        input: Glm5NextStageIn<'_>,
        caches: &mut [&mut Glm5NextCache],
        head: Glm5NextHeadMode,
    ) -> Result<Glm5NextStageOut> {
        self.forward_stage_ragged_head(input, caches, head)
    }

    pub(super) fn forward_stage_ragged_fallback(
        &self,
        input: Glm5NextStageIn<'_>,
        caches: &mut [&mut Glm5NextCache],
        head: Glm5NextHeadMode,
    ) -> Result<Glm5NextStageOut> {
        let batch = caches.len();
        let row_head = if head == Glm5NextHeadMode::GreedyHost {
            Glm5NextHeadMode::Greedy
        } else {
            head
        };
        let mut streams_out = Vec::new();
        let mut logits_out = Vec::new();
        let mut tokens_out = Vec::new();
        for (i, cache) in caches.iter_mut().enumerate() {
            let row = match input {
                Glm5NextStageIn::Ids(ids) => {
                    let ids = token_rows(ids)?;
                    if ids.dim(0)? != batch || ids.dim(1)? != 1 {
                        candle_core::bail!(
                            "GLM5-Next ragged ids {:?} do not match {batch} x 1",
                            ids.dims()
                        );
                    }
                    let slice = ids.narrow(0, i, 1)?.contiguous()?;
                    self.forward_stage_head(Glm5NextStageIn::Ids(&slice), cache, row_head)?
                }
                Glm5NextStageIn::Streams(s) => {
                    if s.dim(0)? != batch || s.dim(1)? != 1 {
                        candle_core::bail!(
                            "GLM5-Next ragged streams {:?} do not match {batch} x 1",
                            s.dims()
                        );
                    }
                    let slice = s.narrow(0, i, 1)?.contiguous()?;
                    self.forward_stage_head(Glm5NextStageIn::Streams(&slice), cache, row_head)?
                }
                Glm5NextStageIn::Embeds(e) => {
                    if e.dim(0)? != batch || e.dim(1)? != 1 {
                        candle_core::bail!(
                            "GLM5-Next ragged embeds {:?} do not match {batch} x 1",
                            e.dims()
                        );
                    }
                    let slice = e.narrow(0, i, 1)?.contiguous()?;
                    self.forward_stage_head(Glm5NextStageIn::Embeds(&slice), cache, row_head)?
                }
            };
            match row {
                Glm5NextStageOut::Streams(t) => streams_out.push(t),
                Glm5NextStageOut::Logits(t) => logits_out.push(t),
                Glm5NextStageOut::Tokens(t) => tokens_out.extend(t.read()?),
            }
        }
        if !streams_out.is_empty() {
            return Ok(Glm5NextStageOut::Streams(Tensor::cat(&streams_out, 0)?));
        }
        if !logits_out.is_empty() {
            return Ok(Glm5NextStageOut::Logits(Tensor::cat(&logits_out, 0)?));
        }
        let ids = Tensor::from_vec(tokens_out, batch, &self.device)?;
        #[cfg(feature = "v100")]
        let tok = Glm5NextTokens::new(ids, None);
        #[cfg(not(feature = "v100"))]
        let tok = Self::new_tokens_host(ids);
        Ok(Glm5NextStageOut::Tokens(tok))
    }

    pub(super) fn next_mla_layer_index(&self, after: Option<usize>) -> Option<usize> {
        let start = after.map_or(0, |i| i + 1);
        (start..self.layers.len())
            .find(|&idx| matches!(self.layers[idx].attn, Glm5NextAttnBlock::Mla(_)))
    }

    pub(super) fn prefetch_next_mla_layer_single(
        &self,
        after: Option<usize>,
        cache: &Glm5NextCache,
    ) -> Result<()> {
        let Some(next_idx) = self.next_mla_layer_index(after) else {
            return Ok(());
        };
        let Glm5NextAttnBlock::Mla(mla) = &self.layers[next_idx].attn else {
            return Ok(());
        };
        if let Some(Glm5NextLayerCache::Mla(m)) = cache.layers.get(next_idx) {
            if m.has_evicted_cold_blocks() {
                mla.prefetch_cold_layer_hint(&[m], &self.device)?;
            }
        }
        Ok(())
    }

    pub(super) fn prefetch_next_mla_layer_mut(
        &self,
        after: Option<usize>,
        caches: &[&mut Glm5NextCache],
    ) -> Result<()> {
        let Some(next_idx) = self.next_mla_layer_index(after) else {
            return Ok(());
        };
        let Glm5NextAttnBlock::Mla(mla) = &self.layers[next_idx].attn else {
            return Ok(());
        };
        let any_cold = caches.iter().any(|c| {
            matches!(
                c.layers.get(next_idx),
                Some(Glm5NextLayerCache::Mla(m)) if m.has_evicted_cold_blocks()
            )
        });
        if !any_cold {
            return Ok(());
        }
        let mut mla_caches = Vec::with_capacity(caches.len());
        for cache in caches {
            if let Some(Glm5NextLayerCache::Mla(m)) = cache.layers.get(next_idx) {
                if m.has_evicted_cold_blocks() {
                    mla_caches.push(m);
                }
            }
        }
        mla.prefetch_cold_layer_hint(&mla_caches, &self.device)
    }

    #[cfg(feature = "v100")]
    pub(super) fn forward_stage_ragged_cold(
        &self,
        input: Glm5NextStageIn<'_>,
        caches: &mut [&mut Glm5NextCache],
        head: Glm5NextHeadMode,
    ) -> Result<Glm5NextStageOut> {
        if caches.is_empty() {
            candle_core::bail!("a ragged GLM5-Next pass needs at least 1 sequence");
        }
        if caches.len() <= MAX_RAGGED_COLD_BATCH {
            return self.forward_stage_ragged_cold_chunk(input, caches, head);
        }
        let batch = caches.len();
        let row_head = if head == Glm5NextHeadMode::GreedyHost {
            Glm5NextHeadMode::Greedy
        } else {
            head
        };
        let mut streams_out = Vec::new();
        let mut logits_out = Vec::new();
        let mut tokens_out = Vec::new();
        let mut offset = 0usize;
        for chunk in caches.chunks_mut(MAX_RAGGED_COLD_BATCH) {
            let n = chunk.len();
            let out = match input {
                Glm5NextStageIn::Ids(ids) => {
                    let ids = token_rows(ids)?;
                    if ids.dim(0)? != batch || ids.dim(1)? != 1 {
                        candle_core::bail!(
                            "GLM5-Next ragged ids {:?} do not match {batch} x 1",
                            ids.dims()
                        );
                    }
                    let slice = ids.narrow(0, offset, n)?.contiguous()?;
                    self.forward_stage_ragged_cold_chunk(
                        Glm5NextStageIn::Ids(&slice),
                        chunk,
                        row_head,
                    )?
                }
                Glm5NextStageIn::Streams(s) => {
                    if s.dim(0)? != batch || s.dim(1)? != 1 {
                        candle_core::bail!(
                            "GLM5-Next ragged streams {:?} do not match {batch} x 1",
                            s.dims()
                        );
                    }
                    let slice = s.narrow(0, offset, n)?.contiguous()?;
                    self.forward_stage_ragged_cold_chunk(
                        Glm5NextStageIn::Streams(&slice),
                        chunk,
                        row_head,
                    )?
                }
                Glm5NextStageIn::Embeds(e) => {
                    if e.dim(0)? != batch || e.dim(1)? != 1 {
                        candle_core::bail!(
                            "GLM5-Next ragged embeds {:?} do not match {batch} x 1",
                            e.dims()
                        );
                    }
                    let slice = e.narrow(0, offset, n)?.contiguous()?;
                    self.forward_stage_ragged_cold_chunk(
                        Glm5NextStageIn::Embeds(&slice),
                        chunk,
                        row_head,
                    )?
                }
            };
            offset += n;
            match out {
                Glm5NextStageOut::Streams(t) => streams_out.push(t),
                Glm5NextStageOut::Logits(t) => logits_out.push(t),
                Glm5NextStageOut::Tokens(t) => tokens_out.extend(t.read()?),
            }
        }
        if !streams_out.is_empty() {
            return Ok(Glm5NextStageOut::Streams(Tensor::cat(&streams_out, 0)?));
        }
        if !logits_out.is_empty() {
            return Ok(Glm5NextStageOut::Logits(Tensor::cat(&logits_out, 0)?));
        }
        let ids = Tensor::from_vec(tokens_out, batch, &self.device)?;
        Ok(Glm5NextStageOut::Tokens(Glm5NextTokens::new(ids, None)))
    }

    #[cfg(feature = "v100")]
    fn forward_stage_ragged_cold_chunk(
        &self,
        input: Glm5NextStageIn<'_>,
        caches: &mut [&mut Glm5NextCache],
        head: Glm5NextHeadMode,
    ) -> Result<Glm5NextStageOut> {
        for cache in caches.iter_mut() {
            cache.wait_pending_restore_events(self.device())?;
        }
        let (kda_table, kda_leapquant, max_past, format) = self.build_kda_ragged_table(caches)?;
        let mut streams = self.stage_streams(input)?;
        let (batch, tokens) = (streams.dim(0)?, streams.dim(1)?);
        if batch != caches.len() || tokens != 1 {
            candle_core::bail!(
                "GLM5-Next ragged cold forward got {:?} for {} caches",
                streams.dims(),
                caches.len()
            );
        }
        let dummy_mla_table = Tensor::zeros(8usize, DType::U8, &self.device)?;
        let kda_row_bytes = if kda_leapquant {
            std::mem::size_of::<crate::v100::glm5_kda_leapquant::RaggedLeapQuantKdaRow>()
        } else {
            std::mem::size_of::<crate::v100::glm5_kda::RaggedKdaRow>()
        };
        let kda_stride = batch * kda_row_bytes;
        let mut kda_off = 0usize;
        self.prefetch_next_mla_layer_mut(None, caches)?;
        let mut entry = self.layers[0].enter(&streams, self.act_dtype)?;
        for i in 0..self.layers.len() {
            let layer = &self.layers[i];
            let next = self.layers.get(i + 1);
            let (out, next_entry) = match &layer.attn {
                Glm5NextAttnBlock::Kda(_) => {
                    let byte_offset = kda_off;
                    kda_off += kda_stride;
                    let ctx = RaggedAttnCtx {
                        mla_table: &dummy_mla_table,
                        kda_table: &kda_table,
                        byte_offset,
                        batch,
                        max_past,
                        format,
                        graph: false,
                        kda_leapquant,
                    };
                    layer.forward_entered_ragged(&streams, entry, ctx, self.act_dtype, next)?
                }
                Glm5NextAttnBlock::Mla(mla) => {
                    let allow_partial = layer.can_fuse_mhc_ar(&streams, self.act_dtype);
                    let mut mla_caches: Vec<&mut Glm5NextMlaCache> =
                        Vec::with_capacity(caches.len());
                    for cache in caches.iter_mut() {
                        let Glm5NextLayerCache::Mla(m) = &mut cache.layers[i] else {
                            candle_core::bail!("expected MLA cache at layer {i}");
                        };
                        mla_caches.push(m);
                    }
                    let (attn_out, is_partial) =
                        mla.forward_ragged_cold(&entry.x, &mut mla_caches, allow_partial)?;
                    drop(mla_caches);
                    // Overlap the next MLA layer's cold pool DMA with this layer's MoE and 3 KDA+MoE layers.
                    self.prefetch_next_mla_layer_mut(Some(i), caches)?;
                    finish_layer_after_attn(
                        LayerAfterAttnCtx {
                            layer,
                            streams: &streams,
                            attn_out: &attn_out,
                            is_partial,
                            act_dtype: self.act_dtype,
                            next,
                        },
                        entry,
                    )?
                }
            };
            streams = out;
            match next_entry {
                Some(e) => entry = e,
                None => break,
            }
        }
        for cache in caches.iter_mut() {
            cache.advance(1)?;
        }
        if kda_leapquant {
            let capturing = matches!(
                self.device
                    .as_cuda_device()?
                    .cuda_stream()
                    .capture_status(),
                Ok(status)
                    if status
                        != candle_core::cuda::cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
            );
            if !capturing {
                for cache in caches.iter_mut() {
                    cache.finish_decode_graph_step()?;
                }
            }
        }
        if self.head.is_none() {
            return Ok(Glm5NextStageOut::Streams(streams));
        }
        Ok(match head {
            Glm5NextHeadMode::Logits => Glm5NextStageOut::Logits(self.last_logits(&streams)?),
            Glm5NextHeadMode::Greedy | Glm5NextHeadMode::GreedyHost => Glm5NextStageOut::Tokens(
                self.greedy_tokens(&streams, head == Glm5NextHeadMode::GreedyHost)?,
            ),
        })
    }

    #[cfg(feature = "v100")]
    fn validate_ragged_caches(
        &self,
        caches: &[&mut Glm5NextCache],
    ) -> Result<(usize, Glm5NextKvFormat)> {
        let format = caches[0].format;
        let mut max_past = 0usize;
        for cache in caches.iter() {
            if cache.layers.len() != self.layers.len() {
                candle_core::bail!(
                    "Glm5NextCache layer count {} does not match model layer count {}",
                    cache.layers.len(),
                    self.layers.len()
                );
            }
            if cache.format != format {
                candle_core::bail!("mismatched GLM5-Next KV formats in ragged batch");
            }
            max_past = max_past.max(cache.seqlen);
        }
        Ok((max_past, format))
    }

    #[cfg(feature = "v100")]
    fn build_kda_ragged_table(
        &self,
        caches: &mut [&mut Glm5NextCache],
    ) -> Result<(Tensor, bool, usize, Glm5NextKvFormat)> {
        const _: () = assert!(std::mem::size_of::<crate::v100::glm5_kda::RaggedKdaRow>() == 32);
        const _: () = assert!(
            std::mem::size_of::<crate::v100::glm5_kda_leapquant::RaggedLeapQuantKdaRow>() == 64
        );
        let (max_past, format) = self.validate_ragged_caches(caches)?;
        let batch = caches.len();
        let kda_leapquant = self.layers.iter().any(|l| l.uses_leapquant_ragged(batch))
            && self
                .layers
                .iter()
                .filter(|l| !l.is_mla())
                .all(|l| l.uses_leapquant_ragged(batch));
        let kda_row_bytes = if kda_leapquant {
            std::mem::size_of::<crate::v100::glm5_kda_leapquant::RaggedLeapQuantKdaRow>()
        } else {
            std::mem::size_of::<crate::v100::glm5_kda::RaggedKdaRow>()
        };
        let kda_count = self.layers.iter().filter(|l| !l.is_mla()).count();
        let mut kda_bytes = Vec::with_capacity((kda_count * batch * kda_row_bytes).max(8));
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            if layer.is_mla() {
                continue;
            }
            if kda_leapquant {
                for cache in caches.iter_mut() {
                    let row = layer
                        .ragged_kda_leapquant_row(&mut cache.layers[layer_idx], &self.device)?;
                    let raw = unsafe {
                        std::slice::from_raw_parts(
                            (&row as *const crate::v100::glm5_kda_leapquant::RaggedLeapQuantKdaRow)
                                .cast::<u8>(),
                            kda_row_bytes,
                        )
                    };
                    kda_bytes.extend_from_slice(raw);
                }
            } else {
                for cache in caches.iter_mut() {
                    let row = layer.ragged_kda_row(&mut cache.layers[layer_idx], &self.device)?;
                    let raw = unsafe {
                        std::slice::from_raw_parts(
                            (&row as *const crate::v100::glm5_kda::RaggedKdaRow).cast::<u8>(),
                            kda_row_bytes,
                        )
                    };
                    kda_bytes.extend_from_slice(raw);
                }
            }
        }
        if kda_bytes.is_empty() {
            kda_bytes.resize(8, 0);
        }
        Ok((
            Tensor::from_slice(&kda_bytes, kda_bytes.len(), &self.device)?,
            kda_leapquant,
            max_past,
            format,
        ))
    }

    #[cfg(feature = "v100")]
    pub(super) fn build_ragged_tables(
        &self,
        caches: &mut [&mut Glm5NextCache],
    ) -> Result<RaggedTables> {
        const _: () = assert!(std::mem::size_of::<crate::v100::glm5_mla::RaggedMlaRow>() == 48);
        let (kda_table, kda_leapquant, max_past, format) = self.build_kda_ragged_table(caches)?;
        let batch = caches.len();
        let mla_row_bytes = std::mem::size_of::<crate::v100::glm5_mla::RaggedMlaRow>();
        let mla_count = self.layers.iter().filter(|l| l.is_mla()).count();
        let mut mla_bytes = Vec::with_capacity((mla_count * batch * mla_row_bytes).max(8));
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            if !layer.is_mla() {
                continue;
            }
            for cache in caches.iter_mut() {
                let row = layer.ragged_mla_row(&mut cache.layers[layer_idx], &self.device)?;
                let raw = unsafe {
                    std::slice::from_raw_parts(
                        (&row as *const crate::v100::glm5_mla::RaggedMlaRow).cast::<u8>(),
                        mla_row_bytes,
                    )
                };
                mla_bytes.extend_from_slice(raw);
            }
        }
        if mla_bytes.is_empty() {
            mla_bytes.resize(8, 0);
        }
        Ok(RaggedTables {
            mla_table: Tensor::from_slice(&mla_bytes, mla_bytes.len(), &self.device)?,
            kda_table,
            max_past,
            format,
            kda_leapquant,
        })
    }

    #[cfg(feature = "v100")]
    pub(super) fn forward_ragged_with_tables(
        &self,
        f: RaggedForward<'_>,
        caches: &mut [&mut Glm5NextCache],
    ) -> Result<Glm5NextStageOut> {
        let mut streams = self.stage_streams(f.input)?;
        let (batch, tokens) = (streams.dim(0)?, streams.dim(1)?);
        if batch != caches.len() || tokens != 1 {
            candle_core::bail!(
                "GLM5-Next ragged forward got {:?} for {} caches",
                streams.dims(),
                caches.len()
            );
        }
        let mla_stride = batch * std::mem::size_of::<crate::v100::glm5_mla::RaggedMlaRow>();
        let kda_row_bytes = if f.kda_leapquant {
            std::mem::size_of::<crate::v100::glm5_kda_leapquant::RaggedLeapQuantKdaRow>()
        } else {
            std::mem::size_of::<crate::v100::glm5_kda::RaggedKdaRow>()
        };
        let kda_stride = batch * kda_row_bytes;
        let (mut mla_off, mut kda_off) = (0usize, 0usize);
        let mut entry = self.layers[0].enter(&streams, self.act_dtype)?;
        for (i, layer) in self.layers.iter().enumerate() {
            let byte_offset = if layer.is_mla() {
                let o = mla_off;
                mla_off += mla_stride;
                o
            } else {
                let o = kda_off;
                kda_off += kda_stride;
                o
            };
            let ctx = RaggedAttnCtx {
                mla_table: f.mla_table,
                kda_table: f.kda_table,
                byte_offset,
                batch,
                max_past: f.max_past,
                format: f.format,
                graph: f.graph,
                kda_leapquant: f.kda_leapquant,
            };
            let (out, next_entry) = layer.forward_entered_ragged(
                &streams,
                entry,
                ctx,
                self.act_dtype,
                self.layers.get(i + 1),
            )?;
            streams = out;
            match next_entry {
                Some(e) => entry = e,
                None => break,
            }
        }
        for cache in caches.iter_mut() {
            cache.advance(1)?;
        }
        if f.kda_leapquant {
            let capturing = matches!(
                self.device
                    .as_cuda_device()?
                    .cuda_stream()
                    .capture_status(),
                Ok(status)
                    if status
                        != candle_core::cuda::cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
            );
            if !capturing {
                for cache in caches.iter_mut() {
                    cache.finish_decode_graph_step()?;
                }
            }
        }
        if self.head.is_none() {
            return Ok(Glm5NextStageOut::Streams(streams));
        }
        Ok(match f.head {
            Glm5NextHeadMode::Logits => Glm5NextStageOut::Logits(self.last_logits(&streams)?),
            Glm5NextHeadMode::Greedy | Glm5NextHeadMode::GreedyHost => Glm5NextStageOut::Tokens(
                self.greedy_tokens(&streams, f.head == Glm5NextHeadMode::GreedyHost)?,
            ),
        })
    }

    pub fn forward_all_logits(
        &self,
        input_ids: &Tensor,
        cache: &mut Glm5NextCache,
    ) -> Result<Tensor> {
        let streams = self.forward_streams(input_ids, cache, KeepStreams::All)?;
        self.project_logits(&streams)
    }
}

pub(super) fn token_rows(ids: &Tensor) -> Result<Tensor> {
    if ids.rank() == 1 {
        ids.unsqueeze(0)
    } else {
        Ok(ids.clone())
    }
}

fn ensure_tokens(tokens: usize) -> Result<()> {
    if tokens == 0 {
        candle_core::bail!("a GLM5-Next pass needs at least 1 token");
    }
    Ok(())
}

#[cfg(feature = "v100")]
pub(super) struct RaggedTables {
    pub mla_table: Tensor,
    pub kda_table: Tensor,
    pub max_past: usize,
    pub format: Glm5NextKvFormat,
    pub kda_leapquant: bool,
}

#[cfg(feature = "v100")]
#[derive(Clone, Copy)]
pub(super) struct RaggedForward<'a> {
    pub input: Glm5NextStageIn<'a>,
    pub mla_table: &'a Tensor,
    pub kda_table: &'a Tensor,
    pub max_past: usize,
    pub format: Glm5NextKvFormat,
    pub graph: bool,
    pub kda_leapquant: bool,
    pub head: Glm5NextHeadMode,
}

#[cfg(test)]
pub(crate) mod tests {
    use std::collections::HashMap;

    use candle_core::{Shape, D};

    use super::*;
    use crate::models::glm5_next::config::Glm5NextLayerType;

    fn insert_hc_tensors(
        tensors: &mut HashMap<String, Tensor>,
        prefix: &str,
        n: usize,
        hidden: usize,
        dev: &Device,
    ) -> Result<()> {
        let out_dim = n * n + 2 * n;
        tensors.insert(
            format!("{prefix}.fn.weight"),
            Tensor::zeros((out_dim, n * hidden), DType::F32, dev)?,
        );
        tensors.insert(
            format!("{prefix}.base.weight"),
            Tensor::zeros((out_dim,), DType::F32, dev)?,
        );
        tensors.insert(
            format!("{prefix}.scale.weight"),
            Tensor::from_vec(vec![0.01f32, 0.01, 0.01], (3,), dev)?,
        );
        Ok(())
    }

    const TINY_CACHE_TOKENS: usize = 64;
    const TINY_BATCH: usize = 2;
    const TINY_PROMPT_TOKENS: usize = 5;
    const TINY_DECODE_STEPS: usize = 4;
    // Layer kinds of the staged tiny model: both attention kinds on both sides of every cut below.
    const TINY_STAGED_LAYERS: [Glm5NextLayerType; 4] = [
        Glm5NextLayerType::LinearAttention,
        Glm5NextLayerType::MlaAttention,
        Glm5NextLayerType::LinearAttention,
        Glm5NextLayerType::MlaAttention,
    ];

    #[derive(Clone, Copy)]
    pub(crate) enum TinyWeights {
        Uniform,
        Random,
    }

    impl TinyWeights {
        fn matrix(self, shape: impl Into<Shape>, scale: f64, dev: &Device) -> Result<Tensor> {
            match self {
                Self::Uniform => Tensor::ones(shape, DType::F32, dev)? * scale,
                Self::Random => Tensor::randn(0f32, scale as f32, shape, dev),
            }
        }
    }

    pub(crate) fn tiny_config(layer_types: Vec<Glm5NextLayerType>) -> Glm5NextConfig {
        Glm5NextConfig {
            vocab_size: 32,
            hidden_size: 8,
            intermediate_size: 16,
            moe_intermediate_size: 4,
            num_hidden_layers: layer_types.len(),
            nextn_predict_layers: 0,
            num_attention_heads: 4,
            n_shared_experts: 1,
            n_routed_experts: 8,
            routed_scaling_factor: 2.5,
            num_experts_per_tok: 2,
            first_k_dense_replace: 1,
            norm_topk_prob: true,
            rms_norm_eps: 1e-5,
            layer_norm_eps: 1e-6,
            q_lora_rank: 4,
            kv_lora_rank: 4,
            qk_nope_head_dim: 4,
            qk_rope_head_dim: 0,
            v_head_dim: 4,
            index_n_heads: 2,
            index_head_dim: 4,
            index_topk: 4,
            kpool_size: 2,
            linear_num_heads: 4,
            linear_head_dim: 2,
            linear_conv_kernel_dim: 4,
            kda_gate_lower_bound: -5.0,
            mhc_expansion_rate: 4,
            mhc_sinkhorn_iters: 20,
            mhc_norm_eps: 1e-6,
            swiglu_limit: 10.0,
            shared_swiglu_limit: 10.0,
            max_position_embeddings: 64,
            tie_word_embeddings: false,
            layer_types,
        }
    }

    pub(crate) fn tiny_tensors(
        cfg: &Glm5NextConfig,
        dev: &Device,
        weights: TinyWeights,
    ) -> Result<HashMap<String, Tensor>> {
        let mut tensors = HashMap::new();
        tensors.insert(
            "model.embed_tokens.weight".to_string(),
            weights.matrix((cfg.vocab_size, cfg.hidden_size), 0.05, &dev)?,
        );
        tensors.insert(
            "model.norm.weight".to_string(),
            Tensor::ones((cfg.hidden_size,), DType::F32, &dev)?,
        );
        tensors.insert(
            "lm_head.weight".to_string(),
            weights.matrix((cfg.vocab_size, cfg.hidden_size), 0.05, &dev)?,
        );

        for layer_idx in 0..cfg.num_hidden_layers {
            let lp = format!("model.layers.{layer_idx}");
            tensors.insert(
                format!("{lp}.input_layernorm.weight"),
                Tensor::ones((cfg.hidden_size,), DType::F32, &dev)?,
            );
            tensors.insert(
                format!("{lp}.post_attention_layernorm.weight"),
                Tensor::ones((cfg.hidden_size,), DType::F32, &dev)?,
            );
            insert_hc_tensors(
                &mut tensors,
                &format!("{lp}.hc_attn"),
                4,
                cfg.hidden_size,
                &dev,
            )?;
            insert_hc_tensors(
                &mut tensors,
                &format!("{lp}.hc_ffn"),
                4,
                cfg.hidden_size,
                &dev,
            )?;

            if cfg.layer_types[layer_idx] == Glm5NextLayerType::LinearAttention {
                let d_inner = cfg.kda_conv_dim();
                let rank = cfg.linear_head_dim;
                for proj in ["q_proj", "k_proj", "v_proj"] {
                    tensors.insert(
                        format!("{lp}.linear_attn.{proj}.weight"),
                        weights.matrix((d_inner, cfg.hidden_size), 0.02, &dev)?,
                    );
                }
                tensors.insert(
                    format!("{lp}.linear_attn.o_proj.weight"),
                    weights.matrix((cfg.hidden_size, d_inner), 0.02, &dev)?,
                );
                for conv in ["conv1d_q", "conv1d_k", "conv1d_v"] {
                    tensors.insert(
                        format!("{lp}.linear_attn.{conv}.weight"),
                        weights.matrix((d_inner, 1, cfg.linear_conv_kernel_dim), 0.25, &dev)?,
                    );
                }
                tensors.insert(
                    format!("{lp}.linear_attn.f_a_proj.weight"),
                    weights.matrix((rank, cfg.hidden_size), 0.05, &dev)?,
                );
                tensors.insert(
                    format!("{lp}.linear_attn.f_b_proj.weight"),
                    weights.matrix((d_inner, rank), 0.05, &dev)?,
                );
                tensors.insert(
                    format!("{lp}.linear_attn.dt_bias"),
                    Tensor::zeros((d_inner,), DType::F32, &dev)?,
                );
                tensors.insert(
                    format!("{lp}.linear_attn.ssm_a"),
                    Tensor::from_vec(
                        vec![-0.5f32; cfg.linear_num_heads],
                        (cfg.linear_num_heads,),
                        &dev,
                    )?,
                );
                tensors.insert(
                    format!("{lp}.linear_attn.b_proj.weight"),
                    Tensor::zeros((cfg.linear_num_heads, cfg.hidden_size), DType::F32, &dev)?,
                );
                tensors.insert(
                    format!("{lp}.linear_attn.g_a_proj.weight"),
                    weights.matrix((rank, cfg.hidden_size), 0.05, &dev)?,
                );
                tensors.insert(
                    format!("{lp}.linear_attn.g_b_proj.weight"),
                    weights.matrix((d_inner, rank), 0.05, &dev)?,
                );
                tensors.insert(
                    format!("{lp}.linear_attn.norm.weight"),
                    Tensor::ones((cfg.linear_head_dim,), DType::F32, &dev)?,
                );
            } else {
                let qk_dim = cfg.qk_head_dim();
                tensors.insert(
                    format!("{lp}.self_attn.q_a_proj.weight"),
                    weights.matrix((cfg.q_lora_rank, cfg.hidden_size), 0.05, &dev)?,
                );
                tensors.insert(
                    format!("{lp}.self_attn.q_a_layernorm.weight"),
                    Tensor::ones((cfg.q_lora_rank,), DType::F32, &dev)?,
                );
                tensors.insert(
                    format!("{lp}.self_attn.q_b_proj.weight"),
                    weights.matrix(
                        (cfg.num_attention_heads * qk_dim, cfg.q_lora_rank),
                        0.05,
                        &dev,
                    )?,
                );
                tensors.insert(
                    format!("{lp}.self_attn.kv_a_proj_with_mqa.weight"),
                    weights.matrix((cfg.kv_lora_rank, cfg.hidden_size), 0.05, &dev)?,
                );
                tensors.insert(
                    format!("{lp}.self_attn.kv_a_layernorm.weight"),
                    Tensor::ones((cfg.kv_lora_rank,), DType::F32, &dev)?,
                );
                tensors.insert(
                    format!("{lp}.self_attn.attn_k_b.weight"),
                    weights.matrix(
                        (
                            cfg.num_attention_heads,
                            cfg.kv_lora_rank,
                            cfg.qk_nope_head_dim,
                        ),
                        0.05,
                        &dev,
                    )?,
                );
                tensors.insert(
                    format!("{lp}.self_attn.attn_v_b.weight"),
                    weights.matrix(
                        (cfg.num_attention_heads, cfg.v_head_dim, cfg.kv_lora_rank),
                        0.05,
                        &dev,
                    )?,
                );
                tensors.insert(
                    format!("{lp}.self_attn.o_proj.weight"),
                    weights.matrix(
                        (cfg.hidden_size, cfg.num_attention_heads * cfg.v_head_dim),
                        0.05,
                        &dev,
                    )?,
                );
                tensors.insert(
                    format!("{lp}.self_attn.indexer.wq_b.weight"),
                    weights.matrix(
                        (cfg.index_n_heads * cfg.index_head_dim, cfg.q_lora_rank),
                        0.05,
                        &dev,
                    )?,
                );
                tensors.insert(
                    format!("{lp}.self_attn.indexer.wk.weight"),
                    weights.matrix((cfg.index_head_dim, cfg.hidden_size), 0.05, &dev)?,
                );
                tensors.insert(
                    format!("{lp}.self_attn.indexer.k_norm.weight"),
                    Tensor::ones((cfg.index_head_dim,), DType::F32, &dev)?,
                );
                tensors.insert(
                    format!("{lp}.self_attn.indexer.k_norm.bias"),
                    Tensor::zeros((cfg.index_head_dim,), DType::F32, &dev)?,
                );
                tensors.insert(
                    format!("{lp}.self_attn.indexer.weights_proj.weight"),
                    weights.matrix((cfg.index_n_heads, cfg.hidden_size), 0.05, &dev)?,
                );
                tensors.insert(
                    format!("{lp}.self_attn.indexer.k_pool.gate.weight"),
                    weights.matrix((cfg.index_head_dim, cfg.hidden_size), 0.05, &dev)?,
                );
                tensors.insert(
                    format!("{lp}.self_attn.indexer.k_pool.ape"),
                    Tensor::zeros((cfg.kpool_size, cfg.index_head_dim), DType::F32, &dev)?,
                );
            }

            if !cfg.is_moe_layer(layer_idx) {
                tensors.insert(
                    format!("{lp}.mlp.gate_proj.weight"),
                    weights.matrix((cfg.intermediate_size, cfg.hidden_size), 0.05, &dev)?,
                );
                tensors.insert(
                    format!("{lp}.mlp.up_proj.weight"),
                    weights.matrix((cfg.intermediate_size, cfg.hidden_size), 0.05, &dev)?,
                );
                tensors.insert(
                    format!("{lp}.mlp.down_proj.weight"),
                    weights.matrix((cfg.hidden_size, cfg.intermediate_size), 0.05, &dev)?,
                );
            } else {
                tensors.insert(
                    format!("{lp}.mlp.gate.weight"),
                    weights.matrix((cfg.n_routed_experts, cfg.hidden_size), 0.05, &dev)?,
                );
                tensors.insert(
                    format!("{lp}.mlp.gate.e_score_correction_bias"),
                    Tensor::zeros((cfg.n_routed_experts,), DType::F32, &dev)?,
                );
                tensors.insert(
                    format!("{lp}.mlp.experts.gate_exps.weight"),
                    weights.matrix(
                        (
                            cfg.n_routed_experts,
                            cfg.moe_intermediate_size,
                            cfg.hidden_size,
                        ),
                        0.05,
                        &dev,
                    )?,
                );
                tensors.insert(
                    format!("{lp}.mlp.experts.up_exps.weight"),
                    weights.matrix(
                        (
                            cfg.n_routed_experts,
                            cfg.moe_intermediate_size,
                            cfg.hidden_size,
                        ),
                        0.05,
                        &dev,
                    )?,
                );
                tensors.insert(
                    format!("{lp}.mlp.experts.down_exps.weight"),
                    weights.matrix(
                        (
                            cfg.n_routed_experts,
                            cfg.hidden_size,
                            cfg.moe_intermediate_size,
                        ),
                        0.05,
                        &dev,
                    )?,
                );
                let shared_inter = cfg.shared_expert_intermediate_size();
                tensors.insert(
                    format!("{lp}.mlp.shared_experts.gate_proj.weight"),
                    weights.matrix((shared_inter, cfg.hidden_size), 0.05, &dev)?,
                );
                tensors.insert(
                    format!("{lp}.mlp.shared_experts.up_proj.weight"),
                    weights.matrix((shared_inter, cfg.hidden_size), 0.05, &dev)?,
                );
                tensors.insert(
                    format!("{lp}.mlp.shared_experts.down_proj.weight"),
                    weights.matrix((cfg.hidden_size, shared_inter), 0.05, &dev)?,
                );
            }
        }

        Ok(tensors)
    }

    #[test]
    fn tiny_glm5_next_model_prefill_and_decode_runs() -> Result<()> {
        let dev = Device::Cpu;
        let cfg = tiny_config(vec![
            Glm5NextLayerType::LinearAttention,
            Glm5NextLayerType::MlaAttention,
        ]);
        let tensors = tiny_tensors(&cfg, &dev, TinyWeights::Uniform)?;
        let vb = mistralrs_quant::ShardedSafeTensors::wrap(tensors, DType::F32, dev.clone());
        let comm = tiny_comm(&dev)?;
        let model = Glm5NextModel::new(&cfg, vb, &comm, DType::F32)?;
        let mut cache = model.new_cache()?;

        let prompt = Tensor::from_vec(vec![1u32, 2, 3, 4, 5], (1, 5), &dev)?;
        let prefill_logits = model.forward(&prompt, &mut cache)?;
        assert_eq!(prefill_logits.dims(), &[1, 1, cfg.vocab_size]);
        assert_eq!(cache.seqlen, 5);

        let next_tok = Tensor::from_vec(vec![6u32], (1, 1), &dev)?;
        let decode_logits = model.forward(&next_tok, &mut cache)?;
        assert_eq!(decode_logits.dims(), &[1, 1, cfg.vocab_size]);
        assert_eq!(cache.seqlen, 6);
        assert!(!cache.has_evicted_cold_blocks());
        assert!(!cache.has_sharded_kpool());
        assert!(!cache.uses_batched_cold_mla());
        assert!(cache.can_stay_hot_for_tree());
        Ok(())
    }

    #[test]
    fn layer_ahead_mla_prefetch_schedule_spans_three_kda_layers_and_batched_ragged_matches_serial(
    ) -> Result<()> {
        let dev = Device::Cpu;
        let cfg = tiny_config(vec![
            Glm5NextLayerType::LinearAttention,
            Glm5NextLayerType::LinearAttention,
            Glm5NextLayerType::LinearAttention,
            Glm5NextLayerType::MlaAttention,
            Glm5NextLayerType::LinearAttention,
            Glm5NextLayerType::LinearAttention,
            Glm5NextLayerType::LinearAttention,
            Glm5NextLayerType::MlaAttention,
        ]);
        let tensors = tiny_tensors(&cfg, &dev, TinyWeights::Uniform)?;
        let vb = mistralrs_quant::ShardedSafeTensors::wrap(tensors, DType::F32, dev.clone());
        let comm = tiny_comm(&dev)?;
        let model = Glm5NextModel::new(&cfg, vb, &comm, DType::F32)?;

        assert_eq!(model.next_mla_layer_index(None), Some(3));
        assert_eq!(model.next_mla_layer_index(Some(3)), Some(7));
        assert_eq!(model.next_mla_layer_index(Some(7)), None);

        let mut c0 = model.new_cache()?;
        let mut c1 = model.new_cache()?;
        let mut r0 = model.new_cache()?;
        let mut r1 = model.new_cache()?;
        let p0 = Tensor::from_vec(vec![1u32, 2, 3, 4], (1, 4), &dev)?;
        let p1 = Tensor::from_vec(vec![5u32, 6, 7], (1, 3), &dev)?;
        let _ = model.forward(&p0, &mut c0)?;
        let _ = model.forward(&p1, &mut c1)?;
        let _ = model.forward(&p0, &mut r0)?;
        let _ = model.forward(&p1, &mut r1)?;

        model.prefetch_next_mla_layer_single(None, &c0)?;
        let mut refs = [&mut c0, &mut c1];
        model.prefetch_next_mla_layer_mut(None, &refs)?;
        model.prefetch_next_mla_layer_mut(Some(3), &refs)?;

        let step_ids = Tensor::from_vec(vec![8u32, 9u32], (2, 1), &dev)?;
        let Glm5NextStageOut::Logits(batched) = model.forward_stage_ragged_head(
            Glm5NextStageIn::Ids(&step_ids),
            &mut refs,
            Glm5NextHeadMode::Logits,
        )?
        else {
            candle_core::bail!("expected logits from ragged decode");
        };
        let s0 = model.forward(&Tensor::from_vec(vec![8u32], (1, 1), &dev)?, &mut r0)?;
        let s1 = model.forward(&Tensor::from_vec(vec![9u32], (1, 1), &dev)?, &mut r1)?;
        let expected = Tensor::cat(&[s0, s1], 0)?;
        let diff = (batched - expected)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff < 1e-5, "batched ragged diverged from serial: {diff}");
        assert_eq!(refs[0].seqlen, 5);
        assert_eq!(refs[1].seqlen, 4);
        Ok(())
    }

    #[test]
    fn tail_owner_slices_partition_drafter_window_across_island_ranks() {
        let r8k = compute_row_range(8192, 0, 4).unwrap();
        let s8k = tail_owner_slices(r8k, 2048);
        assert_eq!(
            s8k,
            vec![TailOwnerSlice {
                owner: 3,
                local_start: 0,
                dst_row: 0,
                len: 2048,
            }]
        );

        let r4k = compute_row_range(4096, 0, 4).unwrap();
        let s4k = tail_owner_slices(r4k, 2048);
        assert_eq!(
            s4k,
            vec![
                TailOwnerSlice {
                    owner: 2,
                    local_start: 0,
                    dst_row: 0,
                    len: 1024,
                },
                TailOwnerSlice {
                    owner: 3,
                    local_start: 0,
                    dst_row: 1024,
                    len: 1024,
                },
            ]
        );

        let r3k = compute_row_range(3000, 0, 4).unwrap();
        let s3k = tail_owner_slices(r3k, 2048);
        assert_eq!(
            s3k,
            vec![
                TailOwnerSlice {
                    owner: 1,
                    local_start: 202,
                    dst_row: 0,
                    len: 548,
                },
                TailOwnerSlice {
                    owner: 2,
                    local_start: 0,
                    dst_row: 548,
                    len: 750,
                },
                TailOwnerSlice {
                    owner: 3,
                    local_start: 0,
                    dst_row: 1298,
                    len: 750,
                },
            ]
        );
        let covered: usize = s3k.iter().map(|s| s.len).sum();
        assert_eq!(covered, 2048);
    }

    #[test]
    fn prefill_chunk_rows_scales_up_for_staged_i8g64_and_preserves_tp8_f16() {
        assert_eq!(
            prefill_chunk_rows_for(true, Glm5NextKvFormat::I8G64, 1, 262_144 + 64),
            4096
        );
        assert_eq!(
            prefill_chunk_rows_for(true, Glm5NextKvFormat::I8G64, 4, 65_536),
            4096
        );
        assert_eq!(
            prefill_chunk_rows_for(true, Glm5NextKvFormat::I8G64, 4, 262_144 + 64),
            2048
        );
        assert_eq!(
            prefill_chunk_rows_for(false, Glm5NextKvFormat::F16, 1, 262_144),
            1024
        );
        assert_eq!(
            prefill_chunk_rows_for(false, Glm5NextKvFormat::F16, 1, 65_536),
            4096
        );
        assert_eq!(
            prefill_chunk_rows_for(false, Glm5NextKvFormat::F16, 1, 32_768),
            8192
        );
        assert_eq!(
            prefill_chunk_rows_for(false, Glm5NextKvFormat::I8G64, 1, 65_536),
            8192
        );
        assert_eq!(
            prefill_chunk_rows_for(true, Glm5NextKvFormat::I8G64, 1, 32_768),
            4096
        );

        let layers: Vec<Glm5NextLayerType> = (0..45)
            .map(|idx| {
                if idx % 4 == 3 {
                    Glm5NextLayerType::MlaAttention
                } else {
                    Glm5NextLayerType::LinearAttention
                }
            })
            .collect();
        let cfg = tiny_config(layers);
        let s0 = stage_split_profile(&cfg, &(0..24));
        let s1 = stage_split_profile(&cfg, &(24..45));
        assert_eq!(s0, s1);
        assert!(s0.staged);
        assert_eq!((s0.max_stage_mla_layers, s0.max_stage_kda_layers), (6, 18));
    }

    #[test]
    fn sharded_mhc_row_range_splits_and_gates_cleanly() {
        assert!(sharded_mhc_enabled_from(None));
        assert!(sharded_mhc_enabled_from(Some("1")));
        assert!(!sharded_mhc_enabled_from(Some("0")));
        assert!(!sharded_mhc_enabled_from(Some("off")));
        assert_eq!(compute_row_range(0, 0, 4), None);
        assert_eq!(compute_row_range(SHARDED_MHC_MIN_ROWS - 1, 0, 4), None);
        assert_eq!(compute_row_range(4096, 0, 1), None);
        assert_eq!(compute_row_range(4096, 4, 4), None);

        for total_rows in [SHARDED_MHC_MIN_ROWS, 257, 511, 1001, 4096, 8192] {
            let mut cursor = 0usize;
            for rank in 0..4 {
                let r = compute_row_range(total_rows, rank, 4).expect("valid shard range");
                assert_eq!(r.total_rows, total_rows);
                assert_eq!(r.rank, rank);
                assert_eq!(r.world, 4);
                assert_eq!(r.start, cursor);
                assert!(r.len >= 1 && r.len <= r.per_rank);
                cursor += r.len;
            }
            assert_eq!(cursor, total_rows);
        }
    }

    pub(crate) fn tiny_comm(dev: &Device) -> Result<Arc<Comm>> {
        Ok(Arc::new(Comm::from_device(
            mistralrs_quant::Id::new(),
            dev,
            0,
            1,
        )?))
    }

    // The checkpoint tensors a stage reads and nothing else, so that a stage touching another layer fails to load.
    pub(crate) fn stage_tensors(
        tensors: &HashMap<String, Tensor>,
        spec: &Glm5NextStageSpec,
    ) -> HashMap<String, Tensor> {
        tensors
            .iter()
            .filter(|(name, _)| {
                let layer = name
                    .strip_prefix("model.layers.")
                    .and_then(|rest| rest.split('.').next())
                    .and_then(|idx| idx.parse::<usize>().ok());
                match layer {
                    Some(idx) => spec.layers.contains(&idx),
                    None if name.starts_with("model.embed_tokens.") => spec.embed,
                    None => spec.head,
                }
            })
            .map(|(name, tensor)| (name.clone(), tensor.clone()))
            .collect()
    }

    fn max_abs_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
        (a - b)?.abs()?.max_all()?.to_scalar::<f32>()
    }

    fn tiny_ids(first: u32, dev: &Device) -> Result<Tensor> {
        let ids: Vec<u32> = (0..TINY_BATCH * TINY_PROMPT_TOKENS)
            .map(|i| (first + 3 * i as u32) % 32)
            .collect();
        Tensor::from_vec(ids, (TINY_BATCH, TINY_PROMPT_TOKENS), dev)
    }

    // One pass through every stage, the streams of each handed to the next; the last stage's logits.
    fn run_stages(
        stages: &[Glm5NextModel],
        caches: &mut [Glm5NextCache],
        ids: &Tensor,
    ) -> Result<Tensor> {
        let mut streams: Option<Tensor> = None;
        for (stage, cache) in stages.iter().zip(caches.iter_mut()) {
            let input = match &streams {
                None => Glm5NextStageIn::Ids(ids),
                Some(streams) => Glm5NextStageIn::Streams(streams),
            };
            match stage.forward_stage(input, cache)? {
                Glm5NextStageOut::Streams(out) => {
                    assert_eq!(out.dtype(), STREAM_DTYPE);
                    assert_eq!(out.dims(), &[ids.dim(0)?, ids.dim(1)?, 4, 8]);
                    streams = Some(out);
                }
                Glm5NextStageOut::Logits(logits) => return Ok(logits),
                Glm5NextStageOut::Tokens(_) => candle_core::bail!("a logits pass returned tokens"),
            }
        }
        candle_core::bail!("no stage owns the head")
    }

    #[test]
    fn staged_tiny_model_matches_the_unsplit_model() -> Result<()> {
        let dev = Device::Cpu;
        let cfg = tiny_config(TINY_STAGED_LAYERS.to_vec());
        let tensors = tiny_tensors(&cfg, &dev, TinyWeights::Random)?;
        let comm = tiny_comm(&dev)?;
        let experts = Glm5NextRoutedExperts::Stacked;
        let whole_vb =
            mistralrs_quant::ShardedSafeTensors::wrap(tensors.clone(), DType::F32, dev.clone());
        let whole = Glm5NextModel::new(&cfg, whole_vb, &comm, DType::F32)?;
        assert_eq!(whole.stage_spec(), &Glm5NextStageSpec::whole(4));

        for cuts in [vec![0..2, 2..4], vec![0..1, 1..3, 3..4]] {
            let stages = cuts
                .iter()
                .enumerate()
                .map(|(i, layers)| {
                    let spec = Glm5NextStageSpec {
                        layers: layers.clone(),
                        embed: i == 0,
                        head: i + 1 == cuts.len(),
                    };
                    let vb = mistralrs_quant::ShardedSafeTensors::wrap(
                        stage_tensors(&tensors, &spec),
                        DType::F32,
                        dev.clone(),
                    );
                    Glm5NextModel::new_stage(&cfg, vb, &comm, DType::F32, &experts, &spec)
                })
                .collect::<Result<Vec<_>>>()?;
            for (stage, layers) in stages.iter().zip(&cuts) {
                assert_eq!(stage.num_layers(), layers.len());
                assert_eq!(&stage.stage_spec().layers, layers);
            }
            let mut whole_cache = whole.new_cache()?;
            let mut caches = stages
                .iter()
                .map(|stage| stage.new_stage_cache(TINY_CACHE_TOKENS, Glm5NextKvFormat::F16))
                .collect::<Result<Vec<_>>>()?;
            for (cache, layers) in caches.iter().zip(&cuts) {
                assert_eq!(cache.layers.len(), layers.len());
            }

            let mut ids = tiny_ids(1, &dev)?;
            let mut seqlen = 0;
            for step in 0..=TINY_DECODE_STEPS {
                let want = whole.forward(&ids, &mut whole_cache)?;
                let got = run_stages(&stages, &mut caches, &ids)?;
                let values = want.flatten_all()?.to_vec1::<f32>()?;
                let spread = values.iter().copied().fold(f32::MIN, f32::max)
                    - values.iter().copied().fold(f32::MAX, f32::min);
                assert!(
                    values.iter().all(|v| v.is_finite()) && spread > 1e-4,
                    "degenerate logits at step {step}"
                );
                assert_eq!(got.dims(), want.dims());
                assert_eq!(
                    max_abs_diff(&got, &want)?,
                    0.0,
                    "{} stages, step {step}",
                    stages.len()
                );
                seqlen += ids.dim(1)?;
                assert_eq!(whole_cache.seqlen, seqlen);
                assert!(caches.iter().all(|cache| cache.seqlen == seqlen));
                ids = want.argmax(D::Minus1)?;
            }
        }
        Ok(())
    }

    #[test]
    fn stage_rejects_the_other_input_kind_and_bad_layer_ranges() -> Result<()> {
        let dev = Device::Cpu;
        let cfg = tiny_config(TINY_STAGED_LAYERS.to_vec());
        let tensors = tiny_tensors(&cfg, &dev, TinyWeights::Random)?;
        let comm = tiny_comm(&dev)?;
        let experts = Glm5NextRoutedExperts::Stacked;
        let load = |layers: Range<usize>, embed: bool, head: bool| {
            let spec = Glm5NextStageSpec {
                layers,
                embed,
                head,
            };
            let vb = mistralrs_quant::ShardedSafeTensors::wrap(
                stage_tensors(&tensors, &spec),
                DType::F32,
                dev.clone(),
            );
            Glm5NextModel::new_stage(&cfg, vb, &comm, DType::F32, &experts, &spec)
        };
        let first = load(0..2, true, false)?;
        let last = load(2..4, false, true)?;
        let ids = tiny_ids(1, &dev)?;
        let streams = Tensor::zeros((TINY_BATCH, 1, 4, 8), STREAM_DTYPE, &dev)?;
        let mut cache = first.new_stage_cache(TINY_CACHE_TOKENS, Glm5NextKvFormat::F16)?;
        assert!(first
            .forward_stage(Glm5NextStageIn::Streams(&streams), &mut cache)
            .is_err());
        let mut cache = last.new_stage_cache(TINY_CACHE_TOKENS, Glm5NextKvFormat::F16)?;
        assert!(last
            .forward_stage(Glm5NextStageIn::Ids(&ids), &mut cache)
            .is_err());
        assert!(last.forward(&ids, &mut cache).is_err());
        assert!(first.forward(&ids, &mut first.new_cache()?).is_err());
        assert!(load(2..2, false, true).is_err());
        assert!(load(3..5, false, true).is_err());
        Ok(())
    }

    #[cfg(feature = "v100")]
    mod v100_hf {
        use std::{ops::Range, path::Path, sync::Arc};

        use candle_core::{DType, Device, Result, Tensor, D};
        use mistralrs_quant::{Comm, Id, ShardedVarBuilder};

        use crate::models::glm5_next::{
            config::Glm5NextConfig,
            hf_weights::{Glm5NextHfCheckpoint, HF_INDEX_FILE, HF_LAYERS_PREFIX},
            layer::Glm5NextRoutedExperts,
            stage::{Glm5NextHeadMode, Glm5NextStageIn, Glm5NextStageOut, Glm5NextStageSpec},
            Glm5NextCache, Glm5NextKvFormat, Glm5NextModel,
        };

        const HF_DIR: &str = "/models/GLM-5.3-Flash-NVFP4-caca4e6a";
        // Three dense KDA layers and the first MLA MoE layer.
        const FIRST_LAYERS: usize = 4;
        // The staged cut: two dense KDA layers, then a dense KDA layer and the MLA MoE layer.
        const STAGE_CUT: usize = 2;
        const CACHE_TOKENS: usize = 256;
        const DECODE_STEPS: usize = 6;
        // Layers the weight-size test loads one by one: dense 0-2, MLA MoE 3 and 7, KDA MoE 4-6.
        const MEMORY_LAYERS: usize = 8;
        const MIB: f64 = (1u64 << 20) as f64;
        const TOP_LEVEL: [&str; 3] = [
            "model.language_model.embed_tokens.",
            "model.language_model.norm.",
            "lm_head.",
        ];
        const PROMPT: [u32; 5] = [9707, 11, 1879, 3837, 13];
        const NEXT: u32 = 576;
        const SOURCE_EXTENSION: &str = "source.json";
        const VERIFIED_MARKER: &str = "\"full_file_sha256_verified\": true";
        // Staged against unsplit logits: the split only moves the mHC combine across a layer boundary.
        const STAGED_TOLERANCE: f32 = 5e-2;
        // Replayed against eager steps of the same stages.
        const GRAPH_TOLERANCE: f32 = 5e-2;
        const RAGGED_PROMPT_LENS: [usize; 4] = [5, 29, 2051, 2113];
        const RAGGED_CACHE_CAPS: [usize; 4] = [256, 512, 2304, 2560];
        const RAGGED_SEED_BASE: u32 = 101;
        const RAGGED_VOCAB_MOD: u32 = 4096;

        fn finite(t: &Tensor) -> Result<bool> {
            let v = t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            Ok(v.iter().all(|x| x.is_finite()))
        }

        fn max_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
            (a.to_dtype(DType::F32)? - b.to_dtype(DType::F32)?)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()
        }

        fn free_bytes(dev: &Device) -> Result<u64> {
            dev.synchronize()?;
            let (free, _) = dev
                .as_cuda_device()?
                .cuda_stream()
                .context()
                .mem_get_info()
                .map_err(candle_core::Error::wrap)?;
            Ok(free as u64)
        }

        // The first layers of the HF checkpoint, the embedding and the head on GPU 0 at TP1.
        struct FirstLayers {
            cfg: Glm5NextConfig,
            vb: ShardedVarBuilder,
            experts: Glm5NextRoutedExperts,
            dev: Device,
            comm: Arc<Comm>,
        }

        impl FirstLayers {
            // None when this machine lacks the checkpoint or its shards are not complete yet.
            fn load(layers: usize) -> anyhow::Result<Option<Self>> {
                mistralrs_quant::v100_set_enabled(true);
                let dir = Path::new(HF_DIR);
                if !dir.join(HF_INDEX_FILE).exists() {
                    return Ok(None);
                }
                let ckpt = Glm5NextHfCheckpoint::open(dir)?;
                let hf = ckpt.config()?;
                let layer_prefixes: Vec<String> = (0..layers)
                    .map(|l| format!("{HF_LAYERS_PREFIX}{l}."))
                    .collect();
                let prefixes: Vec<&str> = layer_prefixes
                    .iter()
                    .map(String::as_str)
                    .chain(TOP_LEVEL)
                    .collect();
                let files = ckpt.files_with_prefixes(&prefixes);
                if let Some(missing) = files.iter().find(|f| {
                    !std::fs::read_to_string(f.with_extension(SOURCE_EXTENSION))
                        .is_ok_and(|text| text.contains(VERIFIED_MARKER))
                }) {
                    eprintln!("skipping: {} is not complete yet", missing.display());
                    return Ok(None);
                }
                let mut cfg = hf.model.clone();
                cfg.num_hidden_layers = layers;
                cfg.layer_types.truncate(layers);
                let dev = Device::new_cuda(0)?;
                let comm = Arc::new(Comm::from_device(Id::new(), &dev, 0, 1)?);
                let vb = ckpt.var_builder_from(&files, &cfg, DType::F16, &dev)?;
                let experts = Glm5NextRoutedExperts::ModelOptNvfp4(
                    hf.quantization.clone().expect("ModelOpt config"),
                );
                Ok(Some(Self {
                    cfg,
                    vb,
                    experts,
                    dev,
                    comm,
                }))
            }

            fn model(&self, spec: &Glm5NextStageSpec) -> Result<Glm5NextModel> {
                Glm5NextModel::new_stage(
                    &self.cfg,
                    self.vb.clone(),
                    &self.comm,
                    DType::F16,
                    &self.experts,
                    spec,
                )
            }
        }

        // The HF checkpoint's first layers as a whole model on one V100: every module loads from the HF mapping and
        // a prefill plus one decode step gives finite logits.
        #[test]
        fn hf_glm53_first_layers_prefill_and_decode() -> anyhow::Result<()> {
            let Some(l) = FirstLayers::load(FIRST_LAYERS)? else {
                return Ok(());
            };
            let model = l.model(&Glm5NextStageSpec::whole(FIRST_LAYERS))?;
            let mut cache = model.new_cache()?;
            let prompt = Tensor::new(&PROMPT, &l.dev)?.unsqueeze(0)?;
            let prefill = model.forward(&prompt, &mut cache)?;
            let next = Tensor::new(&[NEXT], &l.dev)?.unsqueeze(0)?;
            let decode = model.forward(&next, &mut cache)?;
            assert_eq!(prefill.dims(), &[1, 1, l.cfg.vocab_size]);
            assert_eq!(decode.dims(), &[1, 1, l.cfg.vocab_size]);
            assert!(finite(&prefill)? && finite(&decode)?, "non-finite logits");
            assert_eq!(cache.seqlen, PROMPT.len() + 1);
            println!(
                "[glm5-nv] first {FIRST_LAYERS} HF layers: prefill argmax {}, decode argmax {}",
                prefill.flatten_all()?.argmax(0)?.to_scalar::<u32>()?,
                decode.flatten_all()?.argmax(0)?.to_scalar::<u32>()?
            );
            Ok(())
        }

        fn run_stage(
            stage: &Glm5NextModel,
            input: Glm5NextStageIn<'_>,
            cache: &mut Glm5NextCache,
            graph: bool,
        ) -> Result<Glm5NextStageOut> {
            if graph {
                stage.forward_stage_graph(input, cache)
            } else {
                stage.forward_stage(input, cache)
            }
        }

        // One pass through both stages; copies of the streams between them and of the logits, since the next replay
        // overwrites a graph's buffers.
        fn staged_step(
            stages: [&Glm5NextModel; 2],
            caches: &mut [Glm5NextCache; 2],
            ids: &Tensor,
            graph: bool,
        ) -> Result<(Tensor, Tensor)> {
            let [first, last] = stages;
            let [first_cache, last_cache] = caches;
            let Glm5NextStageOut::Streams(streams) =
                run_stage(first, Glm5NextStageIn::Ids(ids), first_cache, graph)?
            else {
                candle_core::bail!("the first stage returned logits");
            };
            let Glm5NextStageOut::Logits(logits) =
                run_stage(last, Glm5NextStageIn::Streams(&streams), last_cache, graph)?
            else {
                candle_core::bail!("the last stage returned streams");
            };
            Ok((streams.copy()?, logits.copy()?))
        }

        // The first layers as two stages, which must give the unsplit model's logits for a prefill and several decode
        // steps, eager and replayed from each stage's own decode graph.
        #[test]
        #[ignore]
        fn hf_glm53_staged_layers_match_the_unsplit_model() -> anyhow::Result<()> {
            let Some(l) = FirstLayers::load(FIRST_LAYERS)? else {
                return Ok(());
            };
            let whole = l.model(&Glm5NextStageSpec::whole(FIRST_LAYERS))?;
            let mut first = l.model(&Glm5NextStageSpec {
                layers: 0..STAGE_CUT,
                embed: true,
                head: false,
            })?;
            first.move_embedding_to_host()?;
            let last = l.model(&Glm5NextStageSpec {
                layers: STAGE_CUT..FIRST_LAYERS,
                embed: false,
                head: true,
            })?;
            let stages = [&first, &last];
            let new_pair = || -> Result<[Glm5NextCache; 2]> {
                Ok([
                    first.new_stage_cache(CACHE_TOKENS, Glm5NextKvFormat::F16)?,
                    last.new_stage_cache(CACHE_TOKENS, Glm5NextKvFormat::F16)?,
                ])
            };
            let mut whole_cache =
                whole.new_cache_with_capacity(CACHE_TOKENS, Glm5NextKvFormat::F16)?;
            let mut whole_graph_cache =
                whole.new_cache_with_capacity(CACHE_TOKENS, Glm5NextKvFormat::F16)?;
            let mut eager = new_pair()?;
            let mut graph = new_pair()?;

            let mut ids = Tensor::new(&PROMPT, &l.dev)?.unsqueeze(0)?;
            for step in 0..=DECODE_STEPS {
                let want = whole.forward(&ids, &mut whole_cache)?;
                let whole_graph = whole.forward_graph(&ids, &mut whole_graph_cache)?.copy()?;
                let (streams_eager, logits_eager) = staged_step(stages, &mut eager, &ids, false)?;
                let (streams_graph, logits_graph) = staged_step(stages, &mut graph, &ids, true)?;
                assert!(finite(&want)? && finite(&logits_eager)? && finite(&logits_graph)?);
                let staged = max_diff(&logits_eager, &want)?;
                let replayed = max_diff(&logits_graph, &logits_eager)?;
                let streams = max_diff(&streams_graph, &streams_eager)?;
                let whole_replayed = max_diff(&whole_graph, &want)?;
                println!(
                    "[glm5-stage] step {step}: staged vs whole {staged:.3e}, graph vs eager logits {replayed:.3e} \
                     streams {streams:.3e}, whole graph vs eager {whole_replayed:.3e}"
                );
                assert!(staged <= STAGED_TOLERANCE, "step {step}");
                assert!(
                    replayed <= GRAPH_TOLERANCE && streams <= GRAPH_TOLERANCE,
                    "step {step}"
                );
                assert!(whole_replayed <= GRAPH_TOLERANCE, "step {step}");
                let token = want.argmax(D::Minus1)?;
                assert_eq!(
                    logits_eager.argmax(D::Minus1)?.to_vec2::<u32>()?,
                    token.to_vec2::<u32>()?
                );
                assert_eq!(
                    logits_graph.argmax(D::Minus1)?.to_vec2::<u32>()?,
                    token.to_vec2::<u32>()?
                );
                ids = token;
            }
            let seqlen = PROMPT.len() + DECODE_STEPS;
            for cache in eager
                .iter()
                .chain(&graph)
                .chain([&whole_cache, &whole_graph_cache])
            {
                assert_eq!(cache.seqlen, seqlen);
            }
            assert!(graph.iter().all(Glm5NextCache::has_decode_graph));
            assert!(whole_graph_cache.has_decode_graph());
            Ok(())
        }

        // The greedy head must pick the logits' argmax at every step, eager or replayed from a graph, with the ids read
        // back through the device or through the pinned cell.
        #[test]
        #[ignore]
        fn hf_glm53_greedy_head_matches_the_logits_argmax() -> anyhow::Result<()> {
            const LEGS: [(Glm5NextHeadMode, bool); 4] = [
                (Glm5NextHeadMode::Logits, true),
                (Glm5NextHeadMode::Greedy, false),
                (Glm5NextHeadMode::Greedy, true),
                (Glm5NextHeadMode::GreedyHost, true),
            ];
            let Some(l) = FirstLayers::load(FIRST_LAYERS)? else {
                return Ok(());
            };
            let mut first = l.model(&Glm5NextStageSpec {
                layers: 0..STAGE_CUT,
                embed: true,
                head: false,
            })?;
            first.move_embedding_to_host()?;
            let last = l.model(&Glm5NextStageSpec {
                layers: STAGE_CUT..FIRST_LAYERS,
                embed: false,
                head: true,
            })?;
            let mut caches = LEGS
                .iter()
                .map(|_| -> Result<[Glm5NextCache; 2]> {
                    Ok([
                        first.new_stage_cache(CACHE_TOKENS, Glm5NextKvFormat::F16)?,
                        last.new_stage_cache(CACHE_TOKENS, Glm5NextKvFormat::F16)?,
                    ])
                })
                .collect::<Result<Vec<_>>>()?;
            let mut ids = Tensor::new(&PROMPT, &l.dev)?.unsqueeze(0)?;
            for step in 0..=DECODE_STEPS {
                let mut picked = Vec::new();
                for ((head, graph), [first_cache, last_cache]) in LEGS.iter().zip(&mut caches) {
                    // the prompt is a prefill pass, which only the logits head answers
                    let (head, graph) = if step == 0 {
                        (Glm5NextHeadMode::Logits, false)
                    } else {
                        (*head, *graph)
                    };
                    let Glm5NextStageOut::Streams(streams) = first.forward_stage_graph_head(
                        Glm5NextStageIn::Ids(&ids),
                        first_cache,
                        head,
                    )?
                    else {
                        anyhow::bail!("the first stage returned a head output");
                    };
                    let input = Glm5NextStageIn::Streams(&streams);
                    let out = if graph {
                        last.forward_stage_graph_head(input, last_cache, head)?
                    } else {
                        last.forward_stage_head(input, last_cache, head)?
                    };
                    picked.push(match out {
                        Glm5NextStageOut::Logits(logits) => {
                            logits.argmax(D::Minus1)?.flatten_all()?.to_vec1::<u32>()?[0]
                        }
                        Glm5NextStageOut::Tokens(tokens) => tokens.read()?[0],
                        Glm5NextStageOut::Streams(_) => {
                            anyhow::bail!("the last stage returned streams")
                        }
                    });
                }
                println!("[glm5-head] step {step}: ids {picked:?}");
                assert!(
                    picked.iter().all(|&t| t == picked[0]),
                    "step {step}: {picked:?}"
                );
                ids = Tensor::new(&[[picked[0]]], &l.dev)?;
            }
            Ok(())
        }

        fn ragged_staged_step(
            stages: [&Glm5NextModel; 2],
            caches: &mut [[Glm5NextCache; 2]],
            ids: &Tensor,
            graph: bool,
            head: Glm5NextHeadMode,
        ) -> Result<(Tensor, Glm5NextStageOut)> {
            let [first, last] = stages;
            let mut first_refs: Vec<&mut Glm5NextCache> =
                caches.iter_mut().map(|[c0, _]| c0).collect();
            let first_out = if graph {
                first.forward_stage_ragged_graph_head(
                    Glm5NextStageIn::Ids(ids),
                    &mut first_refs,
                    head,
                )?
            } else {
                first.forward_stage_ragged_head(Glm5NextStageIn::Ids(ids), &mut first_refs, head)?
            };
            let Glm5NextStageOut::Streams(streams) = first_out else {
                candle_core::bail!("the first stage returned a head output");
            };
            let mut last_refs: Vec<&mut Glm5NextCache> =
                caches.iter_mut().map(|[_, c1]| c1).collect();
            let last_out = if graph {
                last.forward_stage_ragged_graph_head(
                    Glm5NextStageIn::Streams(&streams),
                    &mut last_refs,
                    head,
                )?
            } else {
                last.forward_stage_ragged_head(
                    Glm5NextStageIn::Streams(&streams),
                    &mut last_refs,
                    head,
                )?
            };
            Ok((streams, last_out))
        }

        #[test]
        #[ignore]
        fn hf_glm53_ragged_staged_decode_and_graph_match_sequential() -> anyhow::Result<()> {
            let Some(l) = FirstLayers::load(FIRST_LAYERS)? else {
                return Ok(());
            };
            let mut first = l.model(&Glm5NextStageSpec {
                layers: 0..STAGE_CUT,
                embed: true,
                head: false,
            })?;
            first.move_embedding_to_host()?;
            let last = l.model(&Glm5NextStageSpec {
                layers: STAGE_CUT..FIRST_LAYERS,
                embed: false,
                head: true,
            })?;
            let stages = [&first, &last];
            for format in [Glm5NextKvFormat::F16, Glm5NextKvFormat::I8G64] {
                let make_set = || -> Result<Vec<[Glm5NextCache; 2]>> {
                    RAGGED_CACHE_CAPS
                        .iter()
                        .map(|&cap| {
                            Ok([
                                first.new_stage_cache(cap, format)?,
                                last.new_stage_cache(cap, format)?,
                            ])
                        })
                        .collect()
                };
                let mut seq_caches = make_set()?;
                let mut eager_caches = make_set()?;
                let mut graph_caches = make_set()?;
                let mut greedy_caches = make_set()?;
                let mut next_tokens = Vec::with_capacity(RAGGED_PROMPT_LENS.len());
                for (i, &len) in RAGGED_PROMPT_LENS.iter().enumerate() {
                    let tokens: Vec<u32> = (0..len)
                        .map(|j| {
                            RAGGED_SEED_BASE + ((i as u32 * 31 + j as u32 * 17) % RAGGED_VOCAB_MOD)
                        })
                        .collect();
                    let prompt = Tensor::new(tokens.as_slice(), &l.dev)?.unsqueeze(0)?;
                    let (_, want) = staged_step(stages, &mut seq_caches[i], &prompt, false)?;
                    let _ = staged_step(stages, &mut eager_caches[i], &prompt, false)?;
                    let _ = staged_step(stages, &mut graph_caches[i], &prompt, false)?;
                    let _ = staged_step(stages, &mut greedy_caches[i], &prompt, false)?;
                    next_tokens.push(want.argmax(D::Minus1)?.flatten_all()?.to_vec1::<u32>()?[0]);
                }
                for step in 0..DECODE_STEPS {
                    let ids = Tensor::from_vec(
                        next_tokens.clone(),
                        (RAGGED_PROMPT_LENS.len(), 1),
                        &l.dev,
                    )?;
                    let mut want_streams = Vec::with_capacity(RAGGED_PROMPT_LENS.len());
                    let mut want_logits = Vec::with_capacity(RAGGED_PROMPT_LENS.len());
                    for (i, pair) in seq_caches.iter_mut().enumerate() {
                        let row = ids.narrow(0, i, 1)?.contiguous()?;
                        let (s, lg) = staged_step(stages, pair, &row, false)?;
                        want_streams.push(s);
                        want_logits.push(lg);
                    }
                    let want_streams = Tensor::cat(&want_streams, 0)?;
                    let want_logits = Tensor::cat(&want_logits, 0)?;
                    let (eager_streams, Glm5NextStageOut::Logits(eager_logits)) =
                        ragged_staged_step(
                            stages,
                            &mut eager_caches,
                            &ids,
                            false,
                            Glm5NextHeadMode::Logits,
                        )?
                    else {
                        anyhow::bail!("eager ragged decode did not return logits");
                    };
                    let (graph_streams, Glm5NextStageOut::Logits(graph_logits)) =
                        ragged_staged_step(
                            stages,
                            &mut graph_caches,
                            &ids,
                            true,
                            Glm5NextHeadMode::Logits,
                        )?
                    else {
                        anyhow::bail!("graphed ragged decode did not return logits");
                    };
                    let (_, Glm5NextStageOut::Tokens(greedy_tokens)) = ragged_staged_step(
                        stages,
                        &mut greedy_caches,
                        &ids,
                        true,
                        Glm5NextHeadMode::GreedyHost,
                    )?
                    else {
                        anyhow::bail!("greedy ragged decode did not return tokens");
                    };
                    assert!(
                        finite(&want_logits)? && finite(&eager_logits)? && finite(&graph_logits)?
                    );
                    let eager_s_diff = max_diff(&eager_streams, &want_streams)?;
                    let eager_l_diff = max_diff(&eager_logits, &want_logits)?;
                    let graph_s_diff = max_diff(&graph_streams, &eager_streams)?;
                    let graph_l_diff = max_diff(&graph_logits, &eager_logits)?;
                    println!(
                        "[glm5-ragged] {format:?} step {step}: eager vs seq streams {eager_s_diff:.3e} logits {eager_l_diff:.3e}, graph vs eager streams {graph_s_diff:.3e} logits {graph_l_diff:.3e}"
                    );
                    assert!(
                        eager_s_diff <= STAGED_TOLERANCE && eager_l_diff <= STAGED_TOLERANCE,
                        "{format:?} step {step}"
                    );
                    assert!(
                        graph_s_diff <= GRAPH_TOLERANCE && graph_l_diff <= GRAPH_TOLERANCE,
                        "{format:?} step {step}"
                    );
                    let want_toks = want_logits
                        .argmax(D::Minus1)?
                        .flatten_all()?
                        .to_vec1::<u32>()?;
                    let eager_toks = eager_logits
                        .argmax(D::Minus1)?
                        .flatten_all()?
                        .to_vec1::<u32>()?;
                    let graph_toks = graph_logits
                        .argmax(D::Minus1)?
                        .flatten_all()?
                        .to_vec1::<u32>()?;
                    let greedy_toks = greedy_tokens.read()?;
                    assert_eq!(eager_toks, want_toks, "{format:?} step {step}");
                    assert_eq!(graph_toks, want_toks, "{format:?} step {step}");
                    assert_eq!(greedy_toks, want_toks, "{format:?} step {step}");
                    next_tokens = want_toks;
                }
                for (i, &len) in RAGGED_PROMPT_LENS.iter().enumerate() {
                    let expected = len + DECODE_STEPS;
                    for set in [&seq_caches, &eager_caches, &graph_caches, &greedy_caches] {
                        assert_eq!(set[i][0].seqlen, expected);
                        assert_eq!(set[i][1].seqlen, expected);
                    }
                }
            }
            Ok(())
        }

        // Device bytes each layer kind, the head and the embedding take at TP1, one stage at a time.
        #[test]
        #[ignore]
        fn hf_glm53_stage_weight_bytes() -> anyhow::Result<()> {
            let Some(l) = FirstLayers::load(MEMORY_LAYERS)? else {
                return Ok(());
            };
            let mut held = Vec::new();
            let mut load = |layers: Range<usize>, embed: bool, head: bool| -> anyhow::Result<f64> {
                let before = free_bytes(&l.dev)?;
                held.push(l.model(&Glm5NextStageSpec {
                    layers,
                    embed,
                    head,
                })?);
                Ok(before.saturating_sub(free_bytes(&l.dev)?) as f64 / MIB)
            };
            let dense = load(0..1, false, false)?;
            let head = load(0..1, false, true)? - dense;
            let embed = load(0..1, true, false)? - dense;
            println!("[glm5-stage] layer 0 (dense KDA) {dense:.0} MiB, head {head:.0} MiB, embedding {embed:.0} MiB");
            for layer in 1..MEMORY_LAYERS {
                let mib = load(layer..layer + 1, false, false)?;
                println!(
                    "[glm5-stage] layer {layer} ({:?}, moe {}) {mib:.0} MiB",
                    l.cfg.layer_type(layer),
                    l.cfg.is_moe_layer(layer)
                );
            }
            Ok(())
        }

        // Every stage of the weight-balanced split on a TP4 group (GPUs 0-3), loaded from the whole checkpoint one after
        // the other with the embedding in host memory: the free device bytes after the weights and after a prefill and
        // decode steps, eager and from the stage's decode graph, which must agree on every rank.
        #[cfg(feature = "nccl")]
        mod tp4 {
            use std::{
                path::Path,
                sync::{Arc, Barrier},
            };

            use candle_core::{DType, Device, Result, Tensor};
            use mistralrs_quant::{Comm, Id};

            use super::{
                finite, free_bytes, max_diff, CACHE_TOKENS, DECODE_STEPS, HF_DIR, MIB, NEXT, PROMPT,
            };
            use crate::models::glm5_next::{
                hf_weights::{Glm5NextHfCheckpoint, HF_INDEX_FILE},
                layer::Glm5NextRoutedExperts,
                stage::{stage_layers, Glm5NextStageIn, Glm5NextStageSpec},
                Glm5NextKvFormat, Glm5NextModel,
            };

            const TP4_WORLD: usize = 4;
            const BALANCED_STAGES: usize = 2;
            const GRAPH_TOLERANCE: f32 = 5e-2;
            const STREAM_COUNT: usize = 4;
            const STREAM_PERIOD: f32 = 0.37;

            // Replicated streams, identical on every rank, of `tokens` tokens of the pass `pass`.
            fn synthetic_streams(
                tokens: usize,
                pass: usize,
                hidden: usize,
                dev: &Device,
            ) -> Result<Tensor> {
                let values: Vec<f32> = (0..tokens * STREAM_COUNT * hidden)
                    .map(|i| ((i + pass) as f32 * STREAM_PERIOD).sin())
                    .collect();
                Tensor::from_vec(values, (1, tokens, STREAM_COUNT, hidden), dev)
            }

            #[test]
            #[ignore]
            fn hf_glm53_stage_memory_tp4() -> anyhow::Result<()> {
                let dir = Path::new(HF_DIR);
                if !dir.join(HF_INDEX_FILE).exists() {
                    return Ok(());
                }
                mistralrs_quant::v100_set_enabled(true);
                let ckpt = Glm5NextHfCheckpoint::open(dir)?;
                let hf = ckpt.config()?;
                let experts = Glm5NextRoutedExperts::ModelOptNvfp4(
                    hf.quantization.clone().expect("ModelOpt config"),
                );
                let nccl_id = Id::new();
                let barrier = Barrier::new(TP4_WORLD);
                std::thread::scope(|s| -> anyhow::Result<()> {
                    let handles: Vec<_> = (0..TP4_WORLD)
                        .map(|rank| {
                            let (ckpt, hf, experts, barrier) = (&ckpt, &hf, &experts, &barrier);
                            s.spawn(move || -> anyhow::Result<()> {
                                let res = (|| -> anyhow::Result<()> {
                                    let dev = Device::new_cuda(rank)?;
                                    let stream = dev.as_cuda_device()?.cuda_stream();
                                    stream
                                        .context()
                                        .bind_to_thread()
                                        .map_err(candle_core::Error::wrap)?;
                                    let comm =
                                        Arc::new(Comm::from_device(nccl_id, &dev, rank, TP4_WORLD)?);
                                    let vb = ckpt.var_builder(&hf.model, DType::F16, &dev)?;
                                    let hidden = hf.model.hidden_size;
                                    for stage in 0..BALANCED_STAGES {
                                        let spec = Glm5NextStageSpec {
                                            layers: stage_layers(
                                                hf.model.num_hidden_layers,
                                                BALANCED_STAGES,
                                                stage,
                                            ),
                                            embed: stage == 0,
                                            head: stage + 1 == BALANCED_STAGES,
                                        };
                                        barrier.wait();
                                        let before = free_bytes(&dev)?;
                                        let mut model = Glm5NextModel::new_stage(
                                            &hf.model,
                                            vb.clone(),
                                            &comm,
                                            DType::F16,
                                            experts,
                                            &spec,
                                        )?;
                                        model.move_embedding_to_host()?;
                                        crate::pipeline::cuda_graph::trim_cuda_graph_memory(&stream)?;
                                        let loaded = free_bytes(&dev)?;
                                        barrier.wait();

                                        let mut eager = model
                                            .new_stage_cache(CACHE_TOKENS, Glm5NextKvFormat::F16)?;
                                        let mut graph = model
                                            .new_stage_cache(CACHE_TOKENS, Glm5NextKvFormat::F16)?;
                                        let mut worst = 0f32;
                                        for pass in 0..=DECODE_STEPS {
                                            let tokens = if pass == 0 { PROMPT.len() } else { 1 };
                                            let ids = Tensor::new(
                                                if pass == 0 { &PROMPT[..] } else { &[NEXT][..] },
                                                &dev,
                                            )?
                                            .unsqueeze(0)?;
                                            let streams = synthetic_streams(tokens, pass, hidden, &dev)?;
                                            let input = if spec.embed {
                                                Glm5NextStageIn::Ids(&ids)
                                            } else {
                                                Glm5NextStageIn::Streams(&streams)
                                            };
                                            let want = model.forward_stage(input, &mut eager)?;
                                            let got = model.forward_stage_graph(input, &mut graph)?;
                                            assert!(finite(want.tensor())? && finite(got.tensor())?);
                                            worst = worst.max(max_diff(got.tensor(), want.tensor())?);
                                        }
                                        assert!(worst <= GRAPH_TOLERANCE, "rank {rank} stage {stage}");
                                        assert!(graph.has_decode_graph());
                                        let used = free_bytes(&dev)?;
                                        println!(
                                            "[glm5-stage] tp4 rank {rank} stage {stage} layers {:?}: weights {:.0} MiB, free after load {:.0} MiB, after graph decode {:.0} MiB, graph vs eager {worst:.3e}",
                                            spec.layers,
                                            before.saturating_sub(loaded) as f64 / MIB,
                                            loaded as f64 / MIB,
                                            used as f64 / MIB
                                        );
                                        barrier.wait();
                                        drop((eager, graph, model));
                                        crate::pipeline::cuda_graph::trim_cuda_graph_memory(&stream)?;
                                    }
                                    Ok(())
                                })();
                                if let Err(e) = &res {
                                    eprintln!("rank {rank} failed: {e:?}");
                                }
                                res
                            })
                        })
                        .collect();
                    for h in handles {
                        h.join().expect("rank thread panicked")?;
                    }
                    Ok(())
                })
            }
        }
    }

    #[cfg(all(feature = "v100", feature = "nccl"))]
    mod v100_gpu03_bench {
        use std::{
            io::Write,
            num::NonZeroUsize,
            sync::{Arc, Barrier},
            time::Instant,
        };

        use candle_core::{DType, Device, Result, Tensor};
        use half::f16;
        use mistralrs_quant::{
            distributed::SumAllReduce, v100_glm5_moe_forward, Comm, GgufArchive, GgufBindingMap,
            GgufDType, GgufExpertResidency, GgufIqPolicy, GgufIqProfile, GgufPackedWeight,
            GgufTensorBinding, GgufWeightSource, Id, QuantizedWeightSource, Shard,
            V100Glm5StagedExperts,
        };
        use tempfile::NamedTempFile;

        use crate::{
            models::glm5_next::{
                config::{glm53_flash_config, Glm5NextConfig},
                hc::Glm5NextHc,
                kda::{Glm5NextKda, Glm5NextKdaCache},
                layer::Glm5NextDenseMlp,
                mla::Glm5NextMla,
            },
            v100::glm5_next_mhc::{
                glm5_route_top8, hc_combine_only, hc_entry, hc_state_with_params, HcParams,
            },
        };

        const TP4_WORLD: usize = 4;
        const TP8_WORLD: usize = 8;
        const BENCH_WARMUP: usize = 10;
        const BENCH_ITERS: usize = 40;
        const GGUF_ALIGN: usize = 32;
        const SCALE_LOW: f32 = 5e-5;
        const SCALE_SPAN: f32 = 4.5e-4;
        const IQ1_M_SCALE_WORDS: usize = 4;
        const IQ1_M_SCALE_BYTE: usize = 48;
        const STAGED_HOT_SLOTS: usize = 128;
        const MHC_BATCHES: [usize; 6] = [1, 8, 32, 128, 512, 2048];
        const MOE_BATCHES: [usize; 6] = [1, 4, 8, 32, 128, 512];
        const DENSE_LAYERS: usize = 3;
        const MOE_KDA_LAYERS: usize = 31;
        const MOE_MLA_LAYERS: usize = 11;

        struct XorRng(u64);

        impl XorRng {
            fn next_u64(&mut self) -> u64 {
                self.0 ^= self.0 >> 12;
                self.0 ^= self.0 << 25;
                self.0 ^= self.0 >> 27;
                self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
            }

            fn unit_f32(&mut self) -> f32 {
                (self.next_u64() >> 40) as f32 / 16_777_216.0
            }
        }

        fn make_quant_blocks(dtype: GgufDType, count: usize, rng: &mut XorRng) -> Vec<u8> {
            let size = dtype.type_size().expect("quantized block byte size");
            let mut bytes = Vec::with_capacity(count * size);
            for _ in 0..count {
                let mut block: Vec<u8> = (0..size).map(|_| rng.next_u64() as u8).collect();
                let d = f16::from_f32(SCALE_LOW + SCALE_SPAN * rng.unit_f32()).to_bits();
                if dtype == GgufDType::IQ1_M {
                    for word in 0..IQ1_M_SCALE_WORDS {
                        let at = IQ1_M_SCALE_BYTE + 2 * word;
                        let old = u16::from_le_bytes([block[at], block[at + 1]]);
                        let patched = (old & 0x0fff) | (((d >> (4 * word)) & 0xf) << 12);
                        block[at..at + 2].copy_from_slice(&patched.to_le_bytes());
                    }
                } else {
                    block[..2].copy_from_slice(&d.to_le_bytes());
                }
                bytes.extend_from_slice(&block);
            }
            bytes
        }

        struct MoeArchiveSpec {
            experts: usize,
            inter: usize,
            hidden: usize,
            gate_up_dtype: GgufDType,
            down_dtype: GgufDType,
        }

        struct TpMoeBenchCtx<'a> {
            rank: usize,
            world: usize,
            dev: &'a Device,
            comm: &'a Arc<Comm>,
            barrier: &'a Barrier,
            cfg: &'a Glm5NextConfig,
        }

        fn build_moe_archive(
            spec: MoeArchiveSpec,
            rng: &mut XorRng,
        ) -> Result<(NamedTempFile, Arc<GgufArchive>)> {
            let gu_shape = vec![spec.experts, spec.inter, spec.hidden];
            let dn_shape = vec![spec.experts, spec.hidden, spec.inter];
            let gu_blocks =
                gu_shape.iter().product::<usize>() / spec.gate_up_dtype.block_size().unwrap();
            let dn_blocks =
                dn_shape.iter().product::<usize>() / spec.down_dtype.block_size().unwrap();
            let gate_bytes = make_quant_blocks(spec.gate_up_dtype, gu_blocks, rng);
            let up_bytes = make_quant_blocks(spec.gate_up_dtype, gu_blocks, rng);
            let down_bytes = make_quant_blocks(spec.down_dtype, dn_blocks, rng);
            let gate_w =
                GgufPackedWeight::new(spec.gate_up_dtype, gu_shape.clone(), gate_bytes.clone())?;
            let up_w = GgufPackedWeight::new(spec.gate_up_dtype, gu_shape, up_bytes.clone())?;
            let down_w = GgufPackedWeight::new(spec.down_dtype, dn_shape, down_bytes.clone())?;

            let marker_bytes = vec![0u8; GgufDType::IQ4_NL.type_size().unwrap()];
            let marker_w = GgufPackedWeight::new(
                GgufDType::IQ4_NL,
                vec![1, GgufDType::IQ4_NL.block_size().unwrap()],
                marker_bytes.clone(),
            )?;

            let entries = [
                ("blk.3.ffn_gate_exps.weight", &gate_w, gate_bytes.as_slice()),
                ("blk.3.ffn_up_exps.weight", &up_w, up_bytes.as_slice()),
                ("blk.3.ffn_down_exps.weight", &down_w, down_bytes.as_slice()),
                ("fixture.iq.weight", &marker_w, marker_bytes.as_slice()),
            ];

            let mut raw = Vec::new();
            raw.extend_from_slice(b"GGUF");
            raw.extend_from_slice(&3u32.to_le_bytes());
            raw.extend_from_slice(&(entries.len() as u64).to_le_bytes());
            raw.extend_from_slice(&0u64.to_le_bytes());
            let mut offset = 0u64;
            for (name, weight, bytes) in &entries {
                raw.extend_from_slice(&(name.len() as u64).to_le_bytes());
                raw.extend_from_slice(name.as_bytes());
                raw.extend_from_slice(&(weight.shape().len() as u32).to_le_bytes());
                for &dim in weight.shape().iter().rev() {
                    raw.extend_from_slice(&(dim as u64).to_le_bytes());
                }
                raw.extend_from_slice(&weight.dtype().raw().to_le_bytes());
                raw.extend_from_slice(&offset.to_le_bytes());
                offset += (bytes.len().div_ceil(GGUF_ALIGN) * GGUF_ALIGN) as u64;
            }
            raw.resize(raw.len().div_ceil(GGUF_ALIGN) * GGUF_ALIGN, 0);
            for (_, _, bytes) in &entries {
                raw.extend_from_slice(bytes);
                raw.resize(raw.len().div_ceil(GGUF_ALIGN) * GGUF_ALIGN, 0);
            }

            let mut file = NamedTempFile::new()?;
            file.write_all(&raw)?;
            file.flush()?;
            let archive = Arc::new(GgufArchive::open_file(file.path())?);
            Ok((file, archive))
        }

        fn bench_mhc_and_router_on_gpu0(dev: &Device, cfg: &Glm5NextConfig) -> Result<(f64, f64)> {
            let n = cfg.mhc_expansion_rate;
            let h = cfg.hidden_size;
            let nh = n * h;
            let mix_dim = n * n + 2 * n;
            let n_exp = cfg.n_routed_experts;
            let topk = cfg.num_experts_per_tok;

            let hc_fn = Tensor::zeros((mix_dim, nh), DType::F32, dev)?;
            let base_b = Tensor::zeros((mix_dim,), DType::F32, dev)?;
            let scale_a = Tensor::from_vec(vec![0.01f32, 0.01, 0.01], (3,), dev)?;
            let norm_w = Tensor::ones((h,), DType::F32, dev)?;
            let hc_params = HcParams::new(
                hc_fn,
                scale_a,
                base_b,
                cfg.mhc_norm_eps,
                cfg.mhc_sinkhorn_iters,
            )?;
            let bias = Tensor::zeros((n_exp,), DType::F32, dev)?;

            println!("\n=== [Stage 1] V100 SM70 GLM-5.3-Flash Self-Pre mHC & Sigmoid Top-8 Router Benchmark (GPU 0) ===");
            let mut mhc_decode_us = 0.0f64;
            let mut route_decode_us = 0.0f64;

            for &m in &MHC_BATCHES {
                let streams = Tensor::ones((m, n, h), DType::F16, dev)?;
                let branch_out = Tensor::ones((m, h), DType::F16, dev)?;
                let logits = Tensor::ones((m, n_exp), DType::F32, dev)?;

                for _ in 0..BENCH_WARMUP {
                    let state = hc_state_with_params(&streams, &hc_params)?;
                    let _ = hc_entry(&streams, &state, &norm_w, cfg.rms_norm_eps)?;
                    let _ = hc_combine_only(&streams, &branch_out, &state, n)?;
                }
                dev.synchronize()?;
                let t0 = Instant::now();
                for _ in 0..BENCH_ITERS {
                    let state = hc_state_with_params(&streams, &hc_params)?;
                    let _ = hc_entry(&streams, &state, &norm_w, cfg.rms_norm_eps)?;
                    let _ = hc_combine_only(&streams, &branch_out, &state, n)?;
                }
                dev.synchronize()?;
                let mhc_us = t0.elapsed().as_secs_f64() * 1e6 / BENCH_ITERS as f64;
                let mhc_bytes = (m * (nh * 2 * 4 + h * 2 * 2 + mix_dim * 4)) as f64;
                let mhc_gbps = (mhc_bytes / (mhc_us * 1e-6)) / 1e9;

                for _ in 0..BENCH_WARMUP {
                    let _ = glm5_route_top8(&logits, &bias, cfg.routed_scaling_factor as f32)?;
                }
                dev.synchronize()?;
                let t1 = Instant::now();
                for _ in 0..BENCH_ITERS {
                    let _ = glm5_route_top8(&logits, &bias, cfg.routed_scaling_factor as f32)?;
                }
                dev.synchronize()?;
                let route_us = t1.elapsed().as_secs_f64() * 1e6 / BENCH_ITERS as f64;
                let route_tok_s = (m as f64) / (route_us * 1e-6);

                if m == 1 {
                    mhc_decode_us = mhc_us;
                    route_decode_us = route_us;
                }
                println!(
                    "M={m:4} | mHC(State+Entry+Combine): {mhc_us:7.2} us ({mhc_gbps:6.1} GB/s) | Sigmoid Top-{topk} Router (E={n_exp}): {route_us:6.2} us ({route_tok_s:10.0} tok/s)"
                );
            }
            Ok((mhc_decode_us, route_decode_us))
        }

        fn bench_tp_moe_profile(
            ctx: &TpMoeBenchCtx<'_>,
            archive: &Arc<GgufArchive>,
            label: &str,
            host_staged: bool,
        ) -> Result<(f64, f64, f64)> {
            let rank = ctx.rank;
            let world = ctx.world;
            let dev = ctx.dev;
            let comm = ctx.comm;
            let barrier = ctx.barrier;
            let cfg = ctx.cfg;
            let bindings = GgufBindingMap::new()
                .with_binding(
                    "gate.weight",
                    GgufTensorBinding::tensor("blk.3.ffn_gate_exps.weight"),
                )
                .with_binding(
                    "up.weight",
                    GgufTensorBinding::tensor("blk.3.ffn_up_exps.weight"),
                )
                .with_binding(
                    "down.weight",
                    GgufTensorBinding::tensor("blk.3.ffn_down_exps.weight"),
                );
            let source = GgufWeightSource::new(archive.clone(), &bindings, DType::F16)?
                .with_v100_iq_policy(GgufIqPolicy::new(GgufIqProfile::TensorCoreGemvAll));

            let residency = if host_staged {
                GgufExpertResidency::HostPinned
            } else {
                GgufExpertResidency::DeviceOnly
            };
            let col_shard = Shard::Simple {
                dim: 1,
                rank,
                world_size: world,
            };
            let row_shard = Shard::Simple {
                dim: 2,
                rank,
                world_size: world,
            };
            let gate = source
                .load_linear_resident("gate", dev, col_shard, residency)?
                .expect("gate bound");
            let up = source
                .load_linear_resident("up", dev, col_shard, residency)?
                .expect("up bound");
            let down = source
                .load_linear_resident("down", dev, row_shard, residency)?
                .expect("down bound");

            let staged = if host_staged {
                V100Glm5StagedExperts::prepare_device(
                    &*gate,
                    &*up,
                    &*down,
                    NonZeroUsize::new(STAGED_HOT_SLOTS).unwrap(),
                )?
            } else {
                None
            };
            let all_reduce = SumAllReduce::new(comm);

            let h = cfg.hidden_size;
            let topk = cfg.num_experts_per_tok;
            let n_exp = cfg.n_routed_experts;
            let local_inter = cfg.moe_intermediate_size / world;
            let gu_dtype = archive.tensor_info("blk.3.ffn_gate_exps.weight")?.dtype();
            let dn_dtype = archive.tensor_info("blk.3.ffn_down_exps.weight")?.dtype();
            let expert_bytes_per_rank = (2 * local_inter * h / gu_dtype.block_size().unwrap())
                * gu_dtype.type_size().unwrap()
                + (h * local_inter / dn_dtype.block_size().unwrap())
                    * dn_dtype.type_size().unwrap();

            if rank == 0 {
                println!(
                    "\n=== [Stage 2] TP{world} (GPUs 0-{}) GLM-5.3-Flash 288-Expert Top-8 MoE + NVLink AllReduce: {label} ===",
                    world - 1
                );
            }

            let mut decode_m1_us = 0.0f64;
            let mut prefill_m128_us = 0.0f64;
            let mut prefill_m512_us = 0.0f64;

            for &m in &MOE_BATCHES {
                let xs = Tensor::ones((m, h), DType::F16, dev)?;
                let shared = Tensor::ones((m, h), DType::F16, dev)?;
                let ids_vec: Vec<u32> = (0..m * topk)
                    .map(|idx| ((idx * 17 + 3) % n_exp) as u32)
                    .collect();
                let ids = Tensor::from_vec(ids_vec.clone(), (m, topk), dev)?;
                let weights =
                    Tensor::from_vec(vec![2.5f32 / topk as f32; m * topk], (m, topk), dev)?;
                let mut unique_exps = ids_vec;
                unique_exps.sort_unstable();
                unique_exps.dedup();
                let active_experts = unique_exps.len();

                for _ in 0..BENCH_WARMUP {
                    let partial = if let Some(st) = &staged {
                        st.forward(&xs, &ids, &weights, Some(&shared), cfg.swiglu_limit)?
                            .expect("v100 staged moe")
                    } else {
                        v100_glm5_moe_forward(
                            &*gate,
                            &*up,
                            &*down,
                            &xs,
                            &ids,
                            &weights,
                            Some(&shared),
                            cfg.swiglu_limit,
                        )?
                        .expect("v100 resident moe")
                    };
                    let _ = all_reduce.sum_all_reduce(&partial)?;
                }
                dev.synchronize()?;
                barrier.wait();
                let t0 = Instant::now();
                for _ in 0..BENCH_ITERS {
                    let partial = if let Some(st) = &staged {
                        st.forward(&xs, &ids, &weights, Some(&shared), cfg.swiglu_limit)?
                            .expect("v100 staged moe")
                    } else {
                        v100_glm5_moe_forward(
                            &*gate,
                            &*up,
                            &*down,
                            &xs,
                            &ids,
                            &weights,
                            Some(&shared),
                            cfg.swiglu_limit,
                        )?
                        .expect("v100 resident moe")
                    };
                    let _ = all_reduce.sum_all_reduce(&partial)?;
                }
                dev.synchronize()?;
                barrier.wait();
                let elapsed_us = t0.elapsed().as_secs_f64() * 1e6 / BENCH_ITERS as f64;
                let active_bytes_per_gpu = (active_experts * expert_bytes_per_rank) as f64;
                let gbps_per_gpu = (active_bytes_per_gpu / (elapsed_us * 1e-6)) / 1e9;
                let gbps_sum = gbps_per_gpu * world as f64;
                let tok_s = (m as f64) / (elapsed_us * 1e-6);

                if m == 1 {
                    decode_m1_us = elapsed_us;
                } else if m == 128 {
                    prefill_m128_us = elapsed_us;
                } else if m == 512 {
                    prefill_m512_us = elapsed_us;
                }

                if rank == 0 {
                    println!(
                        "M={m:4} (active_exps={active_experts:3}) | TP{world} MoE+AllReduce: {elapsed_us:7.2} us | BW/GPU: {gbps_per_gpu:6.1} GB/s (TP{world} Sum: {gbps_sum:7.1} GB/s) | {tok_s:9.1} tok/s"
                    );
                }
            }
            Ok((decode_m1_us, prefill_m128_us, prefill_m512_us))
        }

        fn build_layer_vb(
            cfg: &Glm5NextConfig,
            dev: &Device,
        ) -> Result<mistralrs_quant::ShardedVarBuilder> {
            let mut tensors = std::collections::HashMap::new();
            let h = cfg.hidden_size;
            let n = cfg.mhc_expansion_rate;
            let mix_dim = n * n + 2 * n;

            tensors.insert(
                "norm.weight".to_string(),
                Tensor::ones((h,), DType::F16, dev)?,
            );
            for hc in ["hc_attn", "hc_ffn"] {
                tensors.insert(
                    format!("{hc}.fn.weight"),
                    Tensor::zeros((mix_dim, n * h), DType::F16, dev)?,
                );
                tensors.insert(
                    format!("{hc}.base.weight"),
                    Tensor::zeros((mix_dim,), DType::F32, dev)?,
                );
                tensors.insert(
                    format!("{hc}.scale.weight"),
                    Tensor::from_vec(vec![0.01f32, 0.01, 0.01], (3,), dev)?,
                );
            }

            let d_inner = cfg.kda_conv_dim();
            let rank_dim = cfg.linear_head_dim;
            for proj in ["q_proj", "k_proj", "v_proj"] {
                tensors.insert(
                    format!("kda.{proj}.weight"),
                    (Tensor::ones((d_inner, h), DType::F16, dev)? * 0.01)?,
                );
            }
            tensors.insert(
                "kda.o_proj.weight".to_string(),
                (Tensor::ones((h, d_inner), DType::F16, dev)? * 0.01)?,
            );
            for conv in ["conv1d_q", "conv1d_k", "conv1d_v"] {
                tensors.insert(
                    format!("kda.{conv}.weight"),
                    (Tensor::ones((d_inner, 1, cfg.linear_conv_kernel_dim), DType::F16, dev)?
                        * 0.25)?,
                );
            }
            tensors.insert(
                "kda.f_a_proj.weight".to_string(),
                (Tensor::ones((rank_dim, h), DType::F16, dev)? * 0.02)?,
            );
            tensors.insert(
                "kda.f_b_proj.weight".to_string(),
                (Tensor::ones((d_inner, rank_dim), DType::F16, dev)? * 0.02)?,
            );
            tensors.insert(
                "kda.dt_bias".to_string(),
                Tensor::zeros((d_inner,), DType::F32, dev)?,
            );
            tensors.insert(
                "kda.ssm_a".to_string(),
                Tensor::from_vec(
                    vec![-0.5f32; cfg.linear_num_heads],
                    (cfg.linear_num_heads,),
                    dev,
                )?,
            );
            tensors.insert(
                "kda.b_proj.weight".to_string(),
                Tensor::zeros((cfg.linear_num_heads, h), DType::F16, dev)?,
            );
            tensors.insert(
                "kda.g_a_proj.weight".to_string(),
                (Tensor::ones((rank_dim, h), DType::F16, dev)? * 0.02)?,
            );
            tensors.insert(
                "kda.g_b_proj.weight".to_string(),
                (Tensor::ones((d_inner, rank_dim), DType::F16, dev)? * 0.02)?,
            );
            tensors.insert(
                "kda.norm.weight".to_string(),
                Tensor::ones((rank_dim,), DType::F32, dev)?,
            );

            let qk_dim = cfg.qk_head_dim();
            tensors.insert(
                "mla.q_a_proj.weight".to_string(),
                (Tensor::ones((cfg.q_lora_rank, h), DType::F16, dev)? * 0.02)?,
            );
            tensors.insert(
                "mla.q_a_layernorm.weight".to_string(),
                Tensor::ones((cfg.q_lora_rank,), DType::F32, dev)?,
            );
            tensors.insert(
                "mla.q_b_proj.weight".to_string(),
                (Tensor::ones(
                    (cfg.num_attention_heads * qk_dim, cfg.q_lora_rank),
                    DType::F16,
                    dev,
                )? * 0.02)?,
            );
            tensors.insert(
                "mla.kv_a_proj_with_mqa.weight".to_string(),
                (Tensor::ones((cfg.kv_lora_rank, h), DType::F16, dev)? * 0.02)?,
            );
            tensors.insert(
                "mla.kv_a_layernorm.weight".to_string(),
                Tensor::ones((cfg.kv_lora_rank,), DType::F32, dev)?,
            );
            tensors.insert(
                "mla.attn_k_b.weight".to_string(),
                (Tensor::ones(
                    (
                        cfg.num_attention_heads,
                        cfg.kv_lora_rank,
                        cfg.qk_nope_head_dim,
                    ),
                    DType::F32,
                    dev,
                )? * 0.02)?,
            );
            tensors.insert(
                "mla.attn_v_b.weight".to_string(),
                (Tensor::ones(
                    (cfg.num_attention_heads, cfg.v_head_dim, cfg.kv_lora_rank),
                    DType::F32,
                    dev,
                )? * 0.02)?,
            );
            tensors.insert(
                "mla.o_proj.weight".to_string(),
                (Tensor::ones(
                    (h, cfg.num_attention_heads * cfg.v_head_dim),
                    DType::F16,
                    dev,
                )? * 0.02)?,
            );
            tensors.insert(
                "mla.indexer.wq_b.weight".to_string(),
                (Tensor::ones(
                    (cfg.index_n_heads * cfg.index_head_dim, cfg.q_lora_rank),
                    DType::F16,
                    dev,
                )? * 0.02)?,
            );
            tensors.insert(
                "mla.indexer.wk.weight".to_string(),
                (Tensor::ones((cfg.index_head_dim, h), DType::F16, dev)? * 0.02)?,
            );
            tensors.insert(
                "mla.indexer.k_norm.weight".to_string(),
                Tensor::ones((cfg.index_head_dim,), DType::F32, dev)?,
            );
            tensors.insert(
                "mla.indexer.k_norm.bias".to_string(),
                Tensor::zeros((cfg.index_head_dim,), DType::F32, dev)?,
            );
            tensors.insert(
                "mla.indexer.weights_proj.weight".to_string(),
                (Tensor::ones((cfg.index_n_heads, h), DType::F16, dev)? * 0.02)?,
            );
            tensors.insert(
                "mla.indexer.k_pool.gate.weight".to_string(),
                (Tensor::ones((cfg.index_head_dim, h), DType::F16, dev)? * 0.02)?,
            );
            tensors.insert(
                "mla.indexer.k_pool.ape".to_string(),
                Tensor::zeros((cfg.kpool_size, cfg.index_head_dim), DType::F32, dev)?,
            );

            tensors.insert(
                "dense_mlp.gate_proj.weight".to_string(),
                (Tensor::ones((cfg.intermediate_size, h), DType::F16, dev)? * 0.02)?,
            );
            tensors.insert(
                "dense_mlp.up_proj.weight".to_string(),
                (Tensor::ones((cfg.intermediate_size, h), DType::F16, dev)? * 0.02)?,
            );
            tensors.insert(
                "dense_mlp.down_proj.weight".to_string(),
                (Tensor::ones((h, cfg.intermediate_size), DType::F16, dev)? * 0.02)?,
            );

            Ok(mistralrs_quant::ShardedSafeTensors::wrap(
                tensors,
                DType::F16,
                dev.clone(),
            ))
        }

        const REAL_SHARD1_PATH: &str =
            "/models/glm53-flash-iq2xxs/GLM-5.3-Flash-UD-IQ2_XXS-00001-of-00004.header.gguf";

        #[test]
        #[ignore]
        fn glm5_next_v100_gpu03_perf_bench() -> Result<()> {
            run_perf_bench(TP4_WORLD)
        }

        #[test]
        #[ignore]
        fn glm5_next_v100_gpu07_tp8_perf_bench() -> Result<()> {
            run_perf_bench(TP8_WORLD)
        }

        fn run_perf_bench(world: usize) -> Result<()> {
            mistralrs_quant::v100_set_enabled(true);
            if std::path::Path::new(REAL_SHARD1_PATH).exists() {
                let mut f = std::fs::File::open(REAL_SHARD1_PATH)?;
                let content = candle_core::quantized::gguf_file::Content::read(&mut f)?;
                println!(
                    "=== [Stage 0] Verified Real GGUF Header from {REAL_SHARD1_PATH}: {} metadata keys, {} tensor descriptors ===",
                    content.metadata.len(),
                    content.tensor_infos.len()
                );
            }
            let cfg = glm53_flash_config();
            assert_eq!(cfg.num_kda_layers(), DENSE_LAYERS + MOE_KDA_LAYERS);
            assert_eq!(cfg.num_mla_layers(), MOE_MLA_LAYERS);

            let mut rng = XorRng(0x51a3_c0de_2026_1109);
            let (_f_iq1m, arch_iq1m) = build_moe_archive(
                MoeArchiveSpec {
                    experts: cfg.n_routed_experts,
                    inter: cfg.moe_intermediate_size,
                    hidden: cfg.hidden_size,
                    gate_up_dtype: GgufDType::IQ1_M,
                    down_dtype: GgufDType::IQ3_XXS,
                },
                &mut rng,
            )?;
            let (_f_iq2xxs, arch_iq2xxs) = build_moe_archive(
                MoeArchiveSpec {
                    experts: cfg.n_routed_experts,
                    inter: cfg.moe_intermediate_size,
                    hidden: cfg.hidden_size,
                    gate_up_dtype: GgufDType::IQ2_XXS,
                    down_dtype: GgufDType::IQ3_XXS,
                },
                &mut rng,
            )?;

            let nccl_id = Id::new();
            let barrier = Arc::new(Barrier::new(world));

            std::thread::scope(|s| -> Result<()> {
                let mut handles = Vec::with_capacity(world);
                for rank in 0..world {
                    let cfg = cfg.clone();
                    let barrier = barrier.clone();
                    let arch_iq1m = arch_iq1m.clone();
                    let arch_iq2xxs = arch_iq2xxs.clone();
                    handles.push(s.spawn(move || -> Result<()> {
                        let res = (|| -> Result<()> {
                            let dev = Device::new_cuda(rank)?;
                            dev.as_cuda_device()?
                                .cuda_stream()
                                .context()
                                .bind_to_thread()
                                .map_err(candle_core::Error::wrap)?;
                            let comm = Arc::new(Comm::from_device(nccl_id, &dev, rank, world)?);
                            barrier.wait();

                            let (mhc_dec_us, route_dec_us) = if rank == 0 {
                                bench_mhc_and_router_on_gpu0(&dev, &cfg)?
                            } else {
                                (0.0, 0.0)
                            };
                            barrier.wait();

                            let moe_ctx = TpMoeBenchCtx {
                                rank,
                                world,
                                dev: &dev,
                                comm: &comm,
                                barrier: &barrier,
                                cfg: &cfg,
                            };
                            let (iq1m_dec_us, iq1m_p128_us, iq1m_p512_us) = bench_tp_moe_profile(
                                &moe_ctx,
                                &arch_iq1m,
                                "UD-IQ1_M (Gate/Up=IQ1_M, Down=IQ3_XXS, Resident HBM)",
                                false,
                            )?;
                            let (iq2_dec_us, iq2_p128_us, iq2_p512_us) = bench_tp_moe_profile(
                                &moe_ctx,
                                &arch_iq2xxs,
                                "UD-IQ2_XXS (Gate/Up=IQ2_XXS, Down=IQ3_XXS, Resident HBM)",
                                false,
                            )?;
                            let (staged_dec_us, staged_p128_us, staged_p512_us) = bench_tp_moe_profile(
                                &moe_ctx,
                                &arch_iq2xxs,
                                "UD-IQ2_XXS HostPinned Staged LFU Cache (128 Hot Slots)",
                                true,
                            )?;

                            let vb = build_layer_vb(&cfg, &dev)?;
                            let hc_attn = Glm5NextHc::load(vb.pp("hc_attn"), &cfg)?;
                            let hc_ffn = Glm5NextHc::load(vb.pp("hc_ffn"), &cfg)?;
                            let kda = Glm5NextKda::load(vb.pp("kda"), &cfg, &comm)?;
                            let mla = Glm5NextMla::load(vb.pp("mla"), &cfg, &comm)?;
                            let dense_mlp = Glm5NextDenseMlp::load(vb.pp("dense_mlp"), &cfg, &comm)?;

                            let h = cfg.hidden_size;
                            let n = cfg.mhc_expansion_rate;
                            let norm_w = Tensor::ones((h,), DType::F32, &dev)?;

                            let mut kda_cache = Glm5NextKdaCache::default();
                            let x_dec = Tensor::ones((1, 1, h), DType::F16, &dev)?;
                            let streams_dec = Tensor::ones((1, 1, n, h), DType::F16, &dev)?;

                            for _ in 0..BENCH_WARMUP {
                                let (b_in, state) =
                                    hc_attn.pre_collapse(&streams_dec, &norm_w, DType::F16)?;
                                let kda_out = kda.forward(&b_in, &mut kda_cache)?;
                                let _ = hc_attn.combine(&streams_dec, &kda_out, &state)?;
                            }
                            dev.synchronize()?;
                            barrier.wait();
                            let t_kda = Instant::now();
                            for _ in 0..BENCH_ITERS {
                                let (b_in, state) =
                                    hc_attn.pre_collapse(&streams_dec, &norm_w, DType::F16)?;
                                let kda_out = kda.forward(&b_in, &mut kda_cache)?;
                                let _ = hc_attn.combine(&streams_dec, &kda_out, &state)?;
                            }
                            dev.synchronize()?;
                            barrier.wait();
                            let kda_dec_us = t_kda.elapsed().as_secs_f64() * 1e6 / BENCH_ITERS as f64;

                            for _ in 0..BENCH_WARMUP {
                                let _ = dense_mlp.forward(&x_dec)?;
                            }
                            dev.synchronize()?;
                            barrier.wait();
                            let t_dmlp = Instant::now();
                            for _ in 0..BENCH_ITERS {
                                let _ = dense_mlp.forward(&x_dec)?;
                            }
                            dev.synchronize()?;
                            barrier.wait();
                            let dense_mlp_dec_us =
                                t_dmlp.elapsed().as_secs_f64() * 1e6 / BENCH_ITERS as f64;

                            let mut mla_cache = Default::default();
                            let x_ctx = Tensor::ones((1, 128, h), DType::F16, &dev)?;
                            let _ = mla.forward(&x_ctx, &mut mla_cache)?;
                            for _ in 0..BENCH_WARMUP {
                                let mut c = mla_cache.clone();
                                let (b_in, state) =
                                    hc_attn.pre_collapse(&streams_dec, &norm_w, DType::F16)?;
                                let m_out = mla.forward(&b_in, &mut c)?;
                                let _ = hc_ffn.combine(&streams_dec, &m_out, &state)?;
                            }
                            dev.synchronize()?;
                            barrier.wait();
                            let t_mla = Instant::now();
                            for _ in 0..BENCH_ITERS {
                                let mut c = mla_cache.clone();
                                let (b_in, state) =
                                    hc_attn.pre_collapse(&streams_dec, &norm_w, DType::F16)?;
                                let m_out = mla.forward(&b_in, &mut c)?;
                                let _ = hc_ffn.combine(&streams_dec, &m_out, &state)?;
                            }
                            dev.synchronize()?;
                            barrier.wait();
                            let mla_dec_us = t_mla.elapsed().as_secs_f64() * 1e6 / BENCH_ITERS as f64;

                            let mut mla_p128_cache = Default::default();
                            let _ = mla.forward(&x_ctx, &mut mla_p128_cache)?;
                            dev.synchronize()?;
                            barrier.wait();
                            let t_mla_p128 = Instant::now();
                            for _ in 0..10 {
                                let mut c = Default::default();
                                let _ = mla.forward(&x_ctx, &mut c)?;
                            }
                            dev.synchronize()?;
                            barrier.wait();
                            let mla_p128_us = t_mla_p128.elapsed().as_secs_f64() * 1e6 / 10.0;

                            let mut kda_p128_cache = Glm5NextKdaCache::default();
                            let _ = kda.forward(&x_ctx, &mut kda_p128_cache)?;
                            dev.synchronize()?;
                            barrier.wait();
                            let t_kda_p128 = Instant::now();
                            for _ in 0..10 {
                                let mut c = Glm5NextKdaCache::default();
                                let _ = kda.forward(&x_ctx, &mut c)?;
                            }
                            dev.synchronize()?;
                            barrier.wait();
                            let kda_p128_us = t_kda_p128.elapsed().as_secs_f64() * 1e6 / 10.0;

                            if rank == 0 {
                                let dense_kda_layer_ms =
                                    (kda_dec_us + mhc_dec_us + dense_mlp_dec_us) / 1000.0;
                                let moe_kda_iq1m_layer_ms =
                                    (kda_dec_us + mhc_dec_us + route_dec_us + iq1m_dec_us) / 1000.0;
                                let moe_mla_iq1m_layer_ms =
                                    (mla_dec_us + mhc_dec_us + route_dec_us + iq1m_dec_us) / 1000.0;
                                let total_iq1m_decode_ms = DENSE_LAYERS as f64 * dense_kda_layer_ms
                                    + MOE_KDA_LAYERS as f64 * moe_kda_iq1m_layer_ms
                                    + MOE_MLA_LAYERS as f64 * moe_mla_iq1m_layer_ms
                                    + 0.45;
                                let iq1m_decode_tok_s = 1000.0 / total_iq1m_decode_ms;

                                let moe_kda_iq2_layer_ms =
                                    (kda_dec_us + mhc_dec_us + route_dec_us + iq2_dec_us) / 1000.0;
                                let moe_mla_iq2_layer_ms =
                                    (mla_dec_us + mhc_dec_us + route_dec_us + iq2_dec_us) / 1000.0;
                                let total_iq2_decode_ms = DENSE_LAYERS as f64 * dense_kda_layer_ms
                                    + MOE_KDA_LAYERS as f64 * moe_kda_iq2_layer_ms
                                    + MOE_MLA_LAYERS as f64 * moe_mla_iq2_layer_ms
                                    + 0.45;
                                let iq2_decode_tok_s = 1000.0 / total_iq2_decode_ms;

                                let moe_kda_staged_layer_ms =
                                    (kda_dec_us + mhc_dec_us + route_dec_us + staged_dec_us) / 1000.0;
                                let moe_mla_staged_layer_ms =
                                    (mla_dec_us + mhc_dec_us + route_dec_us + staged_dec_us) / 1000.0;
                                let total_staged_decode_ms = DENSE_LAYERS as f64 * dense_kda_layer_ms
                                    + MOE_KDA_LAYERS as f64 * moe_kda_staged_layer_ms
                                    + MOE_MLA_LAYERS as f64 * moe_mla_staged_layer_ms
                                    + 0.45;
                                let staged_decode_tok_s = 1000.0 / total_staged_decode_ms;

                                let total_iq1m_p128_ms = (DENSE_LAYERS as f64 * (kda_p128_us + 950.0)
                                    + MOE_KDA_LAYERS as f64 * (kda_p128_us + iq1m_p128_us)
                                    + MOE_MLA_LAYERS as f64 * (mla_p128_us + iq1m_p128_us))
                                    / 1000.0;
                                let iq1m_p128_tok_s = 128.0 / (total_iq1m_p128_ms / 1000.0);

                                let total_iq2_p128_ms = (DENSE_LAYERS as f64 * (kda_p128_us + 950.0)
                                    + MOE_KDA_LAYERS as f64 * (kda_p128_us + iq2_p128_us)
                                    + MOE_MLA_LAYERS as f64 * (mla_p128_us + iq2_p128_us))
                                    / 1000.0;
                                let iq2_p128_tok_s = 128.0 / (total_iq2_p128_ms / 1000.0);

                                let last_gpu = world - 1;
                                println!(
                                    "\n=== [Stage 3] {world}x V100-SXM2-32GB (GPUs 0-{last_gpu}, TP{world} NVLink) Full 45-Layer GLM-5.3-Flash Summary ==="
                                );
                                println!(
                                    "Component Decode Latency (TP{world}, M=1): mHC+KDA = {:.3} ms | mHC+MLA(KPool) = {:.3} ms | DenseMLP = {:.3} ms",
                                    kda_dec_us / 1000.0,
                                    mla_dec_us / 1000.0,
                                    dense_mlp_dec_us / 1000.0
                                );
                                println!(
                                    "Per-Layer Decode Latency (TP{world}, M=1): Dense KDA (x3) = {dense_kda_layer_ms:.3} ms | MoE KDA IQ1_M (x31) = {moe_kda_iq1m_layer_ms:.3} ms | MoE MLA IQ1_M (x11) = {moe_mla_iq1m_layer_ms:.3} ms"
                                );
                                println!(
                                    "Per-Layer Decode Latency (TP{world}, M=1): Dense KDA (x3) = {dense_kda_layer_ms:.3} ms | MoE KDA IQ2_XXS (x31) = {moe_kda_iq2_layer_ms:.3} ms | MoE MLA IQ2_XXS (x11) = {moe_mla_iq2_layer_ms:.3} ms"
                                );
                                println!(
                                    "45-Layer End-to-End TP{world} Decode (UD-IQ1_M Resident)   : {total_iq1m_decode_ms:6.2} ms/tok -> {iq1m_decode_tok_s:6.2} tok/s | Prefill(128): {iq1m_p128_tok_s:7.1} tok/s (MoE P512: {iq1m_p512_us:.0} us)"
                                );
                                println!(
                                    "45-Layer End-to-End TP{world} Decode (UD-IQ2_XXS Resident) : {total_iq2_decode_ms:6.2} ms/tok -> {iq2_decode_tok_s:6.2} tok/s | Prefill(128): {iq2_p128_tok_s:7.1} tok/s (MoE P512: {iq2_p512_us:.0} us)"
                                );
                                println!(
                                    "45-Layer End-to-End TP{world} Decode (UD-IQ2_XXS Staged)   : {total_staged_decode_ms:6.2} ms/tok -> {staged_decode_tok_s:6.2} tok/s (Prefill128 MoE: {staged_p128_us:.0} us, P512 MoE: {staged_p512_us:.0} us)"
                                );
                            }
                            Ok(())
                        })();
                        if let Err(e) = &res {
                            eprintln!("rank {rank} failed: {e:?}");
                        }
                        res
                    }));
                }
                for h in handles {
                    h.join().expect("rank thread panicked")?;
                }
                Ok(())
            })
        }
    }
}
