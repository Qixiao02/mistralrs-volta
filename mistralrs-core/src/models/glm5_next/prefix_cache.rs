#[cfg(feature = "cuda")]
use std::sync::Mutex;
use std::{
    cmp::Reverse,
    collections::HashMap,
    ops::Range,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    time::Instant,
};

use candle_core::{DType, Device, Result, Storage, Tensor};
use half::{bf16, f16};
use mistralrs_quant::distributed::AllGather;

#[cfg(feature = "cuda")]
use crate::cuda::pinned_arena::{
    compute_cu_stream, tensor_device_ptr, OwnedArenaBuffer, PinnedSlabArena, RawDmaEvent,
    RawDmaStream,
};

use super::{
    config::{Glm5NextConfig, Glm5NextKvFormat},
    kda::KdaSnapshot,
    layer::Glm5NextLayerCache,
    mla::{latent_kernels_fit, MlaRing, MlaSpan},
    model::{stage_split_profile, Glm5NextCache},
    tuning::{glm5_next_tuning, KdaCkptCodec, KdaStateCodec},
};
use crate::v100::glm5_kda_leapquant::{LEAPQUANT_DIM, LEAPQUANT_HEAD_BYTES};

pub const BLOCK_TOKENS: usize = 1024;
pub const DEFAULT_MIN_PREFIX_TOKENS: usize = 16;
pub const PREFILL_CHECKPOINT_SHORT_LIMIT: usize = 32_768;
pub const PREFILL_CHECKPOINT_SHORT_STEP: usize = 16_384;
pub const PREFILL_CHECKPOINT_LONG_STEP: usize = 16_384;
pub const DEFAULT_STAGED_GPU_POOL_MIB: usize = 3_712;
pub const DEFAULT_WHOLE_GPU_POOL_MIB: usize = 2_048;
pub const DEFAULT_CPU_POOL_MIB: usize = 256;
pub const DEFAULT_HOST_RAM_MIB: usize = 4_096;
pub const AUTO_HOST_RAM_MAX_TOKENS: usize = 524_288;
pub const AUTO_HOST_RAM_LARGE_MEM_GIB: u64 = 96;
pub const LEGACY_RAM_CACHE_WARN_MAX_MIB: usize = 16_384;
pub const LEGACY_RAM_CACHE_WARN_MIN_SEQ_LEN: usize = 65_536;
pub const LEGACY_RAM_CACHE_WARN_MIN_MEM_GIB: u64 = 64;
pub const RESTORE_STREAM_WINDOW_BLOCKS: usize = 8;

const MIB: usize = 1 << 20;
const MIB_U64: u64 = 1 << 20;
const GIB_U64: u64 = 1 << 30;
const AUTO_HOST_RAM_MEM_NUMERATOR: u64 = 55;
const AUTO_HOST_RAM_MEM_DENOMINATOR: u64 = 100;
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
const LATENT_F16_TOKEN_BYTES: usize = 1088;
const LATENT_I8_TOKEN_BYTES: usize = 592;
const LATENT_RING_BYTES: usize = 2048;
const U32_BYTES: usize = 4;
const HOST_RUN_MIN_BLOCKS: usize = 2;
const HOST_RUN_MAX_BLOCKS: usize = RESTORE_STREAM_WINDOW_BLOCKS;

const TRACE_TARGET: &str = "glm5_prefix";

static GLOBAL_HIT_TOKENS: AtomicU64 = AtomicU64::new(0);
static GLOBAL_LOOKUP_TOKENS: AtomicU64 = AtomicU64::new(0);

pub fn global_prefix_cache_stats() -> (u64, u64) {
    (
        GLOBAL_HIT_TOKENS.load(Ordering::Relaxed),
        GLOBAL_LOOKUP_TOKENS.load(Ordering::Relaxed),
    )
}

struct PhaseClock {
    traced: Option<Device>,
    last: Instant,
}

impl PhaseClock {
    fn start(device: &Device) -> Self {
        let traced = tracing::enabled!(target: TRACE_TARGET, tracing::Level::DEBUG);
        Self {
            traced: traced.then(|| device.clone()),
            last: Instant::now(),
        }
    }

    fn lap_ms(&mut self) -> Result<f64> {
        if let Some(device) = &self.traced {
            device.synchronize()?;
        }
        let now = Instant::now();
        let ms = now.duration_since(self.last).as_secs_f64() * 1e3;
        self.last = now;
        Ok(ms)
    }
}

#[derive(Default)]
struct HostRunTiming {
    upload_ms: f64,
    gather_ms: f64,
    reorder_ms: f64,
}

#[cfg(feature = "v100")]
#[derive(Clone, Copy)]
struct HostMlaSpanCapture {
    start: usize,
    len: usize,
    allow_shard: bool,
    for_hibernate: bool,
}

pub trait MlaShardGather: Send + Sync {
    fn gather_dim0(&self, local: &Tensor) -> Result<Tensor>;
}

impl MlaShardGather for AllGather {
    fn gather_dim0(&self, local: &Tensor) -> Result<Tensor> {
        self.all_gather(local)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrefixCacheStats {
    pub gpu_hits: u64,
    pub host_hits: u64,
    pub exact_hits: u64,
    pub misses: u64,
    pub saved_tokens: u64,
    pub checkpoints_saved: u64,
    pub demotions: u64,
    pub promotions: u64,
    pub host_evictions: u64,
    pub host_run_blocks: u64,
}

#[derive(Debug)]
pub enum PrefixMatch {
    Miss,
    Partial { len: usize },
    Exact { logits: Option<Tensor> },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RamCacheCap {
    Auto,
    Mib(usize),
}

impl Default for RamCacheCap {
    fn default() -> Self {
        Self::Mib(DEFAULT_HOST_RAM_MIB)
    }
}

impl std::fmt::Display for RamCacheCap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Mib(mib) => write!(f, "{mib}"),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct AutoHostRamCtx<'a> {
    pub model_cfg: &'a Glm5NextConfig,
    pub spec_layers: &'a Range<usize>,
    pub kv_format: Glm5NextKvFormat,
    pub tp_size: usize,
    pub num_stages: usize,
    pub is_cuda: bool,
    pub mem_available_bytes: Option<u64>,
}

impl RamCacheCap {
    pub fn resolve_mib(self, ctx: AutoHostRamCtx<'_>) -> usize {
        match self {
            Self::Mib(mib) => mib,
            Self::Auto => auto_host_ram_mib(ctx),
        }
    }
}

pub fn parse_proc_mem_available_bytes(meminfo: &str) -> Option<u64> {
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kib = rest.split_whitespace().next()?.parse::<u64>().ok()?;
            return kib.checked_mul(1024);
        }
    }
    None
}

pub fn host_mem_available_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        parse_proc_mem_available_bytes(&text)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

pub fn auto_host_ram_mib(ctx: AutoHostRamCtx<'_>) -> usize {
    let Some(avail_bytes) = ctx.mem_available_bytes else {
        return DEFAULT_HOST_RAM_MIB;
    };
    let total_ranks = u128::from((ctx.num_stages.max(1) * ctx.tp_size.max(1)) as u64);
    let budget_bytes = u128::from(avail_bytes) * u128::from(AUTO_HOST_RAM_MEM_NUMERATOR)
        / u128::from(AUTO_HOST_RAM_MEM_DENOMINATOR);
    let per_rank_mib = (budget_bytes / total_ranks / u128::from(MIB_U64)) as usize;
    if avail_bytes < AUTO_HOST_RAM_LARGE_MEM_GIB * GIB_U64 {
        return per_rank_mib
            .min(DEFAULT_HOST_RAM_MIB)
            .max(usize::from(avail_bytes > 0));
    }
    let cache_cfg = Glm5PrefixCacheConfig {
        kv_format: ctx.kv_format,
        kda_ckpt: KdaCkptCodec::F32,
        tp_size: ctx.tp_size.max(1),
        ..Glm5PrefixCacheConfig::default()
    };
    let profile = MemoryProfile::new(ctx.model_cfg, ctx.spec_layers, &cache_cfg, ctx.is_cuda);
    let tokens_cap_mib = profile
        .host_bytes_for_tokens(AUTO_HOST_RAM_MAX_TOKENS)
        .div_ceil(MIB);
    tokens_cap_mib.min(per_rank_mib).max(1)
}

pub fn should_advise_legacy_ram_cache(
    ram_cache: RamCacheCap,
    max_model_len: usize,
    mem_available_bytes: Option<u64>,
) -> bool {
    let RamCacheCap::Mib(mib) = ram_cache else {
        return false;
    };
    mib <= LEGACY_RAM_CACHE_WARN_MAX_MIB
        && max_model_len >= LEGACY_RAM_CACHE_WARN_MIN_SEQ_LEN
        && mem_available_bytes
            .is_some_and(|avail| avail >= LEGACY_RAM_CACHE_WARN_MIN_MEM_GIB * GIB_U64)
}

#[derive(Clone)]
pub struct Glm5PrefixCacheConfig {
    pub gpu_pool_mib: Option<usize>,
    pub host_ram_mib: usize,
    pub min_prefix_tokens: usize,
    pub kv_format: Glm5NextKvFormat,
    pub kda_ckpt: KdaCkptCodec,
    pub kda_state: KdaStateCodec,
    pub rank: usize,
    pub tp_size: usize,
    pub gather: Option<Arc<dyn MlaShardGather>>,
}

impl Default for Glm5PrefixCacheConfig {
    fn default() -> Self {
        let tuning = glm5_next_tuning();
        Self {
            gpu_pool_mib: None,
            host_ram_mib: DEFAULT_HOST_RAM_MIB,
            min_prefix_tokens: DEFAULT_MIN_PREFIX_TOKENS,
            kv_format: Glm5NextKvFormat::default(),
            kda_ckpt: tuning.kda_ckpt,
            kda_state: tuning.kda_state,
            rank: 0,
            tp_size: 1,
            gather: None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct MemoryProfile {
    staged: bool,
    latent_mode: bool,
    max_stage_mla_layers: usize,
    max_stage_kda_layers: usize,
    mla_token_bytes: usize,
    mla_ring_bytes: usize,
    kda_live_layer_bytes: usize,
    kda_ckpt_layer_bytes: usize,
    exact_logits_bytes: usize,
    tp_shard_blocks: bool,
    tp_size: usize,
}

impl MemoryProfile {
    fn new(
        cfg: &Glm5NextConfig,
        spec_layers: &Range<usize>,
        cache_cfg: &Glm5PrefixCacheConfig,
        is_cuda: bool,
    ) -> Self {
        let split = stage_split_profile(cfg, spec_layers);
        let tp = cache_cfg.tp_size.max(1);
        let local_heads = cfg.effective_linear_num_heads() / tp;
        let local_conv_dim = local_heads * cfg.linear_head_dim;
        let conv_state_elems = 3 * local_conv_dim * cfg.linear_conv_kernel_dim.saturating_sub(1);
        let rec_state_elems = local_heads * cfg.linear_head_dim * cfg.linear_head_dim;
        let conv_bytes = conv_state_elems * DType::F32.size_in_bytes();
        let rec_live_bytes = rec_state_elems * DType::F32.size_in_bytes();
        let rec_ckpt_bytes =
            if cache_cfg.kda_ckpt == KdaCkptCodec::R4i8 && cfg.linear_head_dim == LEAPQUANT_DIM {
                local_heads * LEAPQUANT_HEAD_BYTES
            } else {
                rec_live_bytes
            };
        let kda_live_layer_bytes = conv_bytes + rec_live_bytes;
        let kda_ckpt_layer_bytes = conv_bytes + rec_ckpt_bytes;
        let latent_mode = is_cuda && latent_kernels_fit(cfg, cfg.num_attention_heads / tp);
        let (mla_token_bytes, mla_ring_bytes) = if latent_mode {
            let tok = match cache_cfg.kv_format {
                Glm5NextKvFormat::F16 => LATENT_F16_TOKEN_BYTES,
                Glm5NextKvFormat::I8G64 => LATENT_I8_TOKEN_BYTES,
            };
            (tok, LATENT_RING_BYTES)
        } else {
            let tok = (cfg.kv_lora_rank + 2 * cfg.index_head_dim) * DType::F32.size_in_bytes();
            (tok, 0)
        };
        let exact_logits_bytes = cfg.vocab_size
            * if is_cuda {
                DType::F16.size_in_bytes()
            } else {
                DType::F32.size_in_bytes()
            };
        let kpool = cfg.kpool_size.max(1);
        let tp_shard_blocks = tp > 1
            && cache_cfg.gather.is_some()
            && BLOCK_TOKENS.is_multiple_of(tp)
            && BLOCK_TOKENS.is_multiple_of(kpool)
            && (BLOCK_TOKENS / kpool).is_multiple_of(tp);
        Self {
            staged: split.staged,
            latent_mode,
            max_stage_mla_layers: split.max_stage_mla_layers,
            max_stage_kda_layers: split.max_stage_kda_layers,
            mla_token_bytes,
            mla_ring_bytes,
            kda_live_layer_bytes,
            kda_ckpt_layer_bytes,
            exact_logits_bytes,
            tp_shard_blocks,
            tp_size: tp,
        }
    }

    fn default_gpu_pool_bytes(&self, is_cuda: bool) -> usize {
        let mib = if !is_cuda {
            DEFAULT_CPU_POOL_MIB
        } else if self.staged {
            DEFAULT_STAGED_GPU_POOL_MIB
        } else {
            DEFAULT_WHOLE_GPU_POOL_MIB
        };
        mib * MIB
    }

    fn slot_bytes(&self, tokens: usize) -> usize {
        self.mla_span_gpu_bytes(tokens) + self.max_stage_kda_layers * self.kda_live_layer_bytes
    }

    fn mla_span_gpu_bytes(&self, tokens: usize) -> usize {
        self.max_stage_mla_layers * tokens * self.mla_token_bytes
    }

    fn mla_block_gpu_bytes(&self) -> usize {
        self.mla_span_gpu_bytes(BLOCK_TOKENS)
    }

    fn should_shard_latent(&self, _for_hibernate: bool) -> bool {
        // Shard full MLA latent blocks across TP ranks to avoid TP-fold duplicate host RAM and PCIe traffic.
        self.tp_shard_blocks
    }

    fn prefix_mla_block_host_bytes(&self) -> usize {
        let gpu = self.mla_block_gpu_bytes();
        if self.should_shard_latent(false) {
            gpu / self.tp_size
        } else {
            gpu
        }
    }

    fn hibernate_mla_block_host_bytes(&self) -> usize {
        let gpu = self.mla_block_gpu_bytes();
        if self.should_shard_latent(true) {
            gpu / self.tp_size
        } else {
            gpu
        }
    }

    fn checkpoint_bytes(&self, has_exact_logits: bool) -> usize {
        self.max_stage_kda_layers * self.kda_ckpt_layer_bytes
            + self.max_stage_mla_layers * self.mla_ring_bytes
            + if has_exact_logits {
                self.exact_logits_bytes
            } else {
                0
            }
    }

    fn host_bytes_for_tokens(&self, tokens: usize) -> usize {
        let blocks = tokens.div_ceil(BLOCK_TOKENS);
        let per_block = self
            .mla_block_gpu_bytes()
            .saturating_add(self.checkpoint_bytes(true));
        blocks.saturating_mul(per_block)
    }
}

fn hash_tokens(tokens: &[u32]) -> u64 {
    tokens
        .iter()
        .flat_map(|t| t.to_le_bytes())
        .fold(FNV_OFFSET, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(FNV_PRIME)
        })
}

pub fn should_checkpoint_prefill_step(pos: usize) -> bool {
    if pos == 0 {
        return false;
    }
    if pos <= PREFILL_CHECKPOINT_SHORT_LIMIT {
        pos.is_multiple_of(PREFILL_CHECKPOINT_SHORT_STEP)
    } else {
        pos.is_multiple_of(PREFILL_CHECKPOINT_LONG_STEP)
    }
}

pub fn should_checkpoint_prefill_span(start: usize, end: usize) -> bool {
    if end == 0 || end <= start || !end.is_multiple_of(BLOCK_TOKENS) {
        return false;
    }
    let step = if end <= PREFILL_CHECKPOINT_SHORT_LIMIT {
        PREFILL_CHECKPOINT_SHORT_STEP
    } else {
        PREFILL_CHECKPOINT_LONG_STEP
    };
    start / step < end / step
}

#[cfg(feature = "v100")]
fn clone_latent_store(
    mla: &super::mla::Glm5NextMlaCache,
) -> Option<crate::v100::glm5_mla::LatentCache> {
    if !mla.uses_latent_store() {
        return None;
    }
    let mut view = mla.clone();
    view.latent_store_mut().cloned()
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct TensorMeta {
    offset: usize,
    len_bytes: usize,
    dtype: DType,
    dims: Vec<usize>,
}

#[derive(Clone, Debug)]
enum HostStorage {
    Cpu(Arc<Vec<u8>>),
    #[cfg(feature = "cuda")]
    Arena(Arc<Mutex<OwnedArenaBuffer>>),
}

#[derive(Clone, Debug)]
struct HostBlob {
    metas: Vec<TensorMeta>,
    total_bytes: usize,
    storage: HostStorage,
}

impl HostBlob {
    fn len_bytes(&self) -> usize {
        self.total_bytes
    }
}

#[cfg(feature = "cuda")]
struct KdaStageBuf {
    storage: Tensor,
    capacity_bytes: usize,
    stage_free: RawDmaEvent,
}

#[cfg(feature = "cuda")]
const KDA_STAGE_SLOTS: usize = 2;

#[cfg(feature = "cuda")]
struct CudaDmaState {
    kda_stages: [Option<KdaStageBuf>; KDA_STAGE_SLOTS],
    kda_stage_next: usize,
    mla_layer_events: Vec<Arc<RawDmaEvent>>,
    pending_src_keeps: std::collections::VecDeque<(u64, Vec<Tensor>)>,
    dma: RawDmaStream,
    arena: Arc<Mutex<PinnedSlabArena>>,
}

#[cfg(feature = "cuda")]
impl Drop for CudaDmaState {
    fn drop(&mut self) {
        crate::cuda::pinned_arena::clear_pending_cache_dma(self.dma.context());
        let _ = self.dma.synchronize();
        self.pending_src_keeps.clear();
    }
}

#[cfg(feature = "cuda")]
const PREWARM_PINNED_SLAB_BYTES: usize = 512 << 20;

#[cfg(feature = "cuda")]
impl CudaDmaState {
    fn new(device: &Device, host_budget_bytes: usize) -> Result<Self> {
        let dma = RawDmaStream::new(device)?;
        let mut arena = PinnedSlabArena::new(device, Some(host_budget_bytes))?;
        arena.prewarm_pinned(PREWARM_PINNED_SLAB_BYTES);
        let arena = Arc::new(Mutex::new(arena));
        Ok(Self {
            kda_stages: [None, None],
            kda_stage_next: 0,
            mla_layer_events: Vec::new(),
            pending_src_keeps: std::collections::VecDeque::new(),
            dma,
            arena,
        })
    }

    fn next_kda_stage(&mut self, device: &Device, need_bytes: usize) -> Result<usize> {
        let slot = self.kda_stage_next % KDA_STAGE_SLOTS;
        self.kda_stage_next = self.kda_stage_next.wrapping_add(1);
        let realloc = self.kda_stages[slot]
            .as_ref()
            .is_none_or(|s| s.capacity_bytes < need_bytes);
        if realloc {
            if let Some(prev) = &self.kda_stages[slot] {
                prev.stage_free.synchronize()?;
            }
            let cap = need_bytes.max(MIB);
            // Safety: written by D2D on compute_stream before xfer_stream reads it.
            let storage = unsafe { Tensor::empty((cap,), DType::U8, device)? };
            let stage_free = RawDmaEvent::new(self.dma.context())?;
            self.kda_stages[slot] = Some(KdaStageBuf {
                storage,
                capacity_bytes: cap,
                stage_free,
            });
        }
        Ok(slot)
    }

    fn acquire_mla_event(&mut self) -> Result<Arc<RawDmaEvent>> {
        if let Some(ev) = self
            .mla_layer_events
            .iter()
            .find(|ev| Arc::strong_count(ev) == 1 && ev.is_complete().unwrap_or(false))
        {
            return Ok(Arc::clone(ev));
        }
        let ev = Arc::new(RawDmaEvent::new(self.dma.context())?);
        self.mla_layer_events.push(Arc::clone(&ev));
        Ok(ev)
    }
}

fn cpu_append_bytes(t: &Tensor, out: &mut Vec<u8>) -> Result<()> {
    let t = t.to_device(&Device::Cpu)?.contiguous()?;
    let (storage, layout) = t.storage_and_layout();
    let Storage::Cpu(cpu) = &*storage else {
        candle_core::bail!("expected CPU storage");
    };
    let start = layout.start_offset();
    let count = layout.shape().elem_count();
    match cpu {
        candle_core::CpuStorage::U8(v) => out.extend_from_slice(&v[start..start + count]),
        candle_core::CpuStorage::U32(v) => {
            out.extend_from_slice(bytemuck::cast_slice(&v[start..start + count]))
        }
        candle_core::CpuStorage::I32(v) => {
            out.extend_from_slice(bytemuck::cast_slice(&v[start..start + count]))
        }
        candle_core::CpuStorage::BF16(v) => {
            out.extend_from_slice(bytemuck::cast_slice(&v[start..start + count]))
        }
        candle_core::CpuStorage::F16(v) => {
            out.extend_from_slice(bytemuck::cast_slice(&v[start..start + count]))
        }
        candle_core::CpuStorage::F32(v) => {
            out.extend_from_slice(bytemuck::cast_slice(&v[start..start + count]))
        }
        _ => {
            let flat = t.flatten_all()?;
            match t.dtype() {
                DType::U8 => out.extend_from_slice(&flat.to_vec1::<u8>()?),
                DType::U32 => out.extend_from_slice(bytemuck::cast_slice(&flat.to_vec1::<u32>()?)),
                DType::I32 => out.extend_from_slice(bytemuck::cast_slice(&flat.to_vec1::<i32>()?)),
                DType::BF16 => {
                    out.extend_from_slice(bytemuck::cast_slice(&flat.to_vec1::<bf16>()?))
                }
                DType::F16 => out.extend_from_slice(bytemuck::cast_slice(&flat.to_vec1::<f16>()?)),
                DType::F32 => out.extend_from_slice(bytemuck::cast_slice(&flat.to_vec1::<f32>()?)),
                other => candle_core::bail!("unsupported CPU prefix snapshot dtype {other:?}"),
            }
        }
    }
    Ok(())
}

struct TransferEngine {
    #[allow(dead_code)]
    host_budget_bytes: usize,
    #[cfg(feature = "cuda")]
    cuda: Mutex<Option<CudaDmaState>>,
}

impl TransferEngine {
    fn new(host_budget_bytes: usize) -> Self {
        Self {
            host_budget_bytes,
            #[cfg(feature = "cuda")]
            cuda: Mutex::new(None),
        }
    }

    #[cfg(feature = "cuda")]
    fn with_cuda<T>(
        &self,
        device: &Device,
        f: impl FnOnce(&mut CudaDmaState) -> Result<T>,
    ) -> Result<T> {
        let mut guard = self
            .cuda
            .lock()
            .map_err(|_| candle_core::Error::Msg("CUDA DMA lock poisoned".into()))?;
        if guard.is_none() {
            *guard = Some(CudaDmaState::new(device, self.host_budget_bytes)?);
        }
        f(guard.as_mut().expect("initialized"))
    }

    fn pack(&self, tensors: &[Tensor]) -> Result<HostBlob> {
        let mut metas = Vec::with_capacity(tensors.len());
        let mut total_bytes = 0usize;
        let mut contiguous = Vec::with_capacity(tensors.len());
        for t in tensors {
            let c = t.contiguous()?;
            let len_bytes = c.elem_count() * c.dtype().size_in_bytes();
            metas.push(TensorMeta {
                offset: total_bytes,
                len_bytes,
                dtype: c.dtype(),
                dims: c.dims().to_vec(),
            });
            total_bytes = total_bytes
                .checked_add(len_bytes)
                .ok_or_else(|| candle_core::Error::Msg("host snapshot byte overflow".into()))?;
            contiguous.push(c);
        }

        #[cfg(feature = "cuda")]
        if let Some(first) = contiguous.first().filter(|t| t.device().is_cuda()) {
            let dev = first.device();
            let mut sources = Vec::with_capacity(contiguous.len());
            for (t, meta) in contiguous.iter().zip(&metas) {
                if meta.len_bytes > 0 {
                    sources.push((tensor_device_ptr(t)?, meta.offset, meta.len_bytes));
                }
            }
            let arena_buf = self.with_cuda(dev, |state| {
                let mut buf = OwnedArenaBuffer::allocate(&state.arena, total_bytes, true)?;
                if !sources.is_empty() {
                    state.dma.wait_compute(dev)?;
                    for &(src_ptr, off, len) in &sources {
                        buf.dtoh_range_async(off, len, src_ptr, &mut state.dma)?;
                    }
                    let seq = state.dma.record_completion_ticket()?;
                    buf.set_pending_dtoh_seq(seq);
                    // Stream-orders any subsequent cuMemFreeAsync of temporary GPU source tensors after DtoH.
                    state.dma.make_compute_wait(dev)?;
                }
                Ok(buf)
            })?;
            return Ok(HostBlob {
                metas,
                total_bytes,
                storage: HostStorage::Arena(Arc::new(Mutex::new(arena_buf))),
            });
        }

        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(total_bytes)
            .map_err(|e| candle_core::Error::Msg(format!("host snapshot reserve failed: {e}")))?;
        for t in &contiguous {
            let (storage, layout) = t.storage_and_layout();
            if let Storage::Cpu(cpu) = &*storage {
                let start = layout.start_offset();
                let count = layout.shape().elem_count();
                match cpu {
                    candle_core::CpuStorage::U8(v) => {
                        bytes.extend_from_slice(&v[start..start + count])
                    }
                    candle_core::CpuStorage::U32(v) => {
                        bytes.extend_from_slice(bytemuck::cast_slice(&v[start..start + count]))
                    }
                    candle_core::CpuStorage::I32(v) => {
                        bytes.extend_from_slice(bytemuck::cast_slice(&v[start..start + count]))
                    }
                    candle_core::CpuStorage::BF16(v) => {
                        bytes.extend_from_slice(bytemuck::cast_slice(&v[start..start + count]))
                    }
                    candle_core::CpuStorage::F16(v) => {
                        bytes.extend_from_slice(bytemuck::cast_slice(&v[start..start + count]))
                    }
                    candle_core::CpuStorage::F32(v) => {
                        bytes.extend_from_slice(bytemuck::cast_slice(&v[start..start + count]))
                    }
                    _ => cpu_append_bytes(t, &mut bytes)?,
                }
            } else {
                cpu_append_bytes(t, &mut bytes)?;
            }
        }
        Ok(HostBlob {
            metas,
            total_bytes,
            storage: HostStorage::Cpu(Arc::new(bytes)),
        })
    }

    fn unpack(&self, blob: &HostBlob, device: &Device) -> Result<Vec<Tensor>> {
        match &blob.storage {
            #[cfg(feature = "cuda")]
            HostStorage::Arena(buf_arc) if device.is_cuda() => {
                let mut out = Vec::with_capacity(blob.metas.len());
                let mut copies = Vec::with_capacity(blob.metas.len());
                for meta in &blob.metas {
                    // Safety: every byte is written on xfer_stream before compute_stream waits on xfer_done.
                    let t = unsafe { Tensor::empty(meta.dims.as_slice(), meta.dtype, device)? };
                    if meta.len_bytes > 0 {
                        copies.push((meta.offset, meta.len_bytes, tensor_device_ptr(&t)?));
                    }
                    out.push(t);
                }
                if !copies.is_empty() {
                    self.with_cuda(device, |state| {
                        state.dma.wait_compute(device)?;
                        let buf = buf_arc.lock().expect("arena buffer lock");
                        for &(off, len, dst_ptr) in &copies {
                            buf.htod_range_async(off, len, dst_ptr, &mut state.dma)?;
                        }
                        state.dma.make_compute_wait(device)
                    })?;
                }
                Ok(out)
            }
            #[cfg(feature = "cuda")]
            HostStorage::Arena(buf_arc) => {
                let raw = self.with_cuda(&self.fallback_cuda_device_or(device)?, |state| {
                    let buf = buf_arc.lock().expect("arena buffer lock");
                    buf.read_host_bytes(0, blob.total_bytes, Some(&mut state.dma))
                })?;
                Self::unpack_cpu_slice(&blob.metas, &raw, device)
            }
            HostStorage::Cpu(bytes) => {
                #[cfg(feature = "cuda")]
                if device.is_cuda() {
                    let mut out = Vec::with_capacity(blob.metas.len());
                    let mut copies = Vec::with_capacity(blob.metas.len());
                    for meta in &blob.metas {
                        // Safety: htod_pageable writes every byte before compute_stream waits on xfer_done.
                        let t = unsafe { Tensor::empty(meta.dims.as_slice(), meta.dtype, device)? };
                        if meta.len_bytes > 0 {
                            copies.push((meta.offset, meta.len_bytes, tensor_device_ptr(&t)?));
                        }
                        out.push(t);
                    }
                    if !copies.is_empty() {
                        self.with_cuda(device, |state| {
                            state.dma.wait_compute(device)?;
                            for &(off, len, dst_ptr) in &copies {
                                state.dma.htod_pageable(dst_ptr, &bytes[off..off + len])?;
                            }
                            state.dma.make_compute_wait(device)
                        })?;
                    }
                    return Ok(out);
                }
                Self::unpack_cpu_slice(&blob.metas, bytes, device)
            }
        }
    }

    fn unpack_cpu_slice(
        metas: &[TensorMeta],
        bytes: &[u8],
        device: &Device,
    ) -> Result<Vec<Tensor>> {
        let mut out = Vec::with_capacity(metas.len());
        for meta in metas {
            let slice = &bytes[meta.offset..meta.offset + meta.len_bytes];
            let cpu_t = Tensor::from_raw_buffer(slice, meta.dtype, &meta.dims, &Device::Cpu)?;
            out.push(if device.is_cpu() {
                cpu_t
            } else {
                cpu_t.to_device(device)?
            });
        }
        Ok(out)
    }

    #[cfg(feature = "cuda")]
    fn fallback_cuda_device_or(&self, device: &Device) -> Result<Device> {
        if device.is_cuda() {
            Ok(device.clone())
        } else {
            Device::new_cuda(0)
        }
    }

    fn unpack_stacked(&self, blobs: &[&HostBlob], device: &Device) -> Result<Vec<Tensor>> {
        let Some(first) = blobs.first() else {
            return Ok(Vec::new());
        };
        let stacked_dims = |meta: &TensorMeta| -> Vec<usize> {
            std::iter::once(blobs.len())
                .chain(meta.dims.iter().copied())
                .collect()
        };

        #[cfg(feature = "cuda")]
        if device.is_cuda() {
            let mut out = Vec::with_capacity(first.metas.len());
            let mut bases = Vec::with_capacity(first.metas.len());
            for meta in &first.metas {
                // Safety: every slice is populated on xfer_stream before compute_stream waits on xfer_done.
                let t = unsafe { Tensor::empty(stacked_dims(meta), meta.dtype, device)? };
                bases.push(if meta.len_bytes > 0 {
                    tensor_device_ptr(&t)?
                } else {
                    0
                });
                out.push(t);
            }
            self.with_cuda(device, |state| {
                state.dma.wait_compute(device)?;
                for (idx, blob) in blobs.iter().enumerate() {
                    match &blob.storage {
                        HostStorage::Arena(buf_arc) => {
                            let buf = buf_arc.lock().expect("arena buffer lock");
                            for (meta, &base) in blob.metas.iter().zip(&bases) {
                                if meta.len_bytes > 0 {
                                    let dst = base + (idx * meta.len_bytes) as u64;
                                    buf.htod_range_async(
                                        meta.offset,
                                        meta.len_bytes,
                                        dst,
                                        &mut state.dma,
                                    )?;
                                }
                            }
                        }
                        HostStorage::Cpu(bytes) => {
                            for (meta, &base) in blob.metas.iter().zip(&bases) {
                                if meta.len_bytes > 0 {
                                    let dst = base + (idx * meta.len_bytes) as u64;
                                    state.dma.htod_pageable(
                                        dst,
                                        &bytes[meta.offset..meta.offset + meta.len_bytes],
                                    )?;
                                }
                            }
                        }
                    }
                }
                state.dma.make_compute_wait(device)
            })?;
            return Ok(out);
        }

        let mut cpu_blobs: Vec<Arc<Vec<u8>>> = Vec::with_capacity(blobs.len());
        for blob in blobs {
            match &blob.storage {
                HostStorage::Cpu(b) => cpu_blobs.push(Arc::clone(b)),
                #[cfg(feature = "cuda")]
                HostStorage::Arena(buf_arc) => {
                    let raw = self.with_cuda(&self.fallback_cuda_device_or(device)?, |state| {
                        let buf = buf_arc.lock().expect("arena buffer lock");
                        buf.read_host_bytes(0, blob.total_bytes, Some(&mut state.dma))
                    })?;
                    cpu_blobs.push(Arc::new(raw));
                }
            }
        }
        let mut out = Vec::with_capacity(first.metas.len());
        for (slot, meta) in first.metas.iter().enumerate() {
            let mut raw = Vec::with_capacity(blobs.len() * meta.len_bytes);
            for (blob, bytes) in blobs.iter().zip(&cpu_blobs) {
                let m = &blob.metas[slot];
                raw.extend_from_slice(&bytes[m.offset..m.offset + m.len_bytes]);
            }
            let cpu_t =
                Tensor::from_raw_buffer(&raw, meta.dtype, &stacked_dims(meta), &Device::Cpu)?;
            out.push(if device.is_cpu() {
                cpu_t
            } else {
                cpu_t.to_device(device)?
            });
        }
        Ok(out)
    }
}

#[derive(Clone, Debug)]
struct GpuMlaBlock {
    spans: Vec<MlaSpan>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum HostSpanKind {
    #[cfg(feature = "v100")]
    Latent {
        format: Glm5NextKvFormat,
        has_kpool: bool,
        u8_as_u32_width: Option<usize>,
    },
    Reference,
}

#[derive(Clone, Debug)]
struct HostMlaBlock {
    kinds: Vec<HostSpanKind>,
    sharded: bool,
    accounted_bytes: usize,
    blob: HostBlob,
}

fn validate_blob_meta(meta: &TensorMeta, total_bytes: usize, what: &str) -> Result<()> {
    let elems = meta
        .dims
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d));
    let expected = elems.and_then(|n| n.checked_mul(meta.dtype.size_in_bytes()));
    if expected != Some(meta.len_bytes) {
        candle_core::bail!(
            "{what} byte length {} != expected {:?}",
            meta.len_bytes,
            expected
        );
    }
    if meta
        .offset
        .checked_add(meta.len_bytes)
        .is_none_or(|end| end > total_bytes)
    {
        candle_core::bail!(
            "{what} span [{}..+{}] out of bounds ({total_bytes})",
            meta.offset,
            meta.len_bytes
        );
    }
    Ok(())
}

impl HostMlaBlock {
    fn same_layout(&self, other: &Self) -> bool {
        self.sharded == other.sharded
            && self.kinds == other.kinds
            && self.blob.metas == other.blob.metas
    }

    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    fn parse_layout(&self, expected_layers: Option<usize>) -> Result<Vec<usize>> {
        if let Some(expected) = expected_layers {
            if self.kinds.len() != expected {
                candle_core::bail!(
                    "host MLA block layer count {} != expected {expected}",
                    self.kinds.len()
                );
            }
        }
        let total_bytes = self.blob.total_bytes;
        let mut meta_idx = 0usize;
        let next_meta = |idx: &mut usize, what: &'static str| -> Result<&TensorMeta> {
            let meta = self
                .blob
                .metas
                .get(*idx)
                .ok_or_else(|| candle_core::Error::Msg(what.into()))?;
            *idx += 1;
            validate_blob_meta(meta, total_bytes, what)?;
            Ok(meta)
        };
        let mut offsets = Vec::with_capacity(self.kinds.len());
        for kind in &self.kinds {
            offsets.push(meta_idx);
            match kind {
                #[cfg(feature = "v100")]
                HostSpanKind::Latent {
                    format,
                    has_kpool,
                    u8_as_u32_width,
                } => {
                    if !self.sharded && u8_as_u32_width.is_some() {
                        candle_core::bail!("unsharded host MLA block carries u8_as_u32_width");
                    }
                    if self.sharded
                        && u8_as_u32_width.is_some_and(|w| {
                            w == 0 || !w.is_multiple_of(4) || *format != Glm5NextKvFormat::I8G64
                        })
                    {
                        candle_core::bail!("invalid host MLA u8_as_u32_width");
                    }
                    let latent = next_meta(&mut meta_idx, "truncated host MLA latent metadata")?;
                    let expected_lat_dtype = match (format, u8_as_u32_width.is_some()) {
                        (Glm5NextKvFormat::I8G64, true) => DType::U32,
                        (Glm5NextKvFormat::I8G64, false) => DType::U8,
                        (Glm5NextKvFormat::F16, false) => DType::F16,
                        (Glm5NextKvFormat::F16, true) => {
                            candle_core::bail!("invalid F16 host MLA u8_as_u32_width")
                        }
                    };
                    if latent.dtype != expected_lat_dtype {
                        candle_core::bail!(
                            "host MLA latent dtype {:?} != expected {:?}",
                            latent.dtype,
                            expected_lat_dtype
                        );
                    }
                    if *has_kpool {
                        let kp = next_meta(&mut meta_idx, "truncated host MLA kpool metadata")?;
                        if kp.dtype != DType::F16 {
                            candle_core::bail!("invalid host MLA kpool dtype {:?}", kp.dtype);
                        }
                    }
                }
                HostSpanKind::Reference => {
                    let _ = next_meta(&mut meta_idx, "truncated host ref latent metadata")?;
                    let _ = next_meta(&mut meta_idx, "truncated host ref k_idx metadata")?;
                    let _ = next_meta(&mut meta_idx, "truncated host ref gate metadata")?;
                }
            }
        }
        if meta_idx != self.blob.metas.len() {
            candle_core::bail!("host MLA block metadata length mismatch");
        }
        Ok(offsets)
    }

    #[cfg(feature = "v100")]
    fn is_unsharded_latent(&self) -> bool {
        !self.sharded
            && self.kinds.iter().all(|k| {
                matches!(
                    k,
                    HostSpanKind::Latent {
                        u8_as_u32_width: None,
                        ..
                    }
                )
            })
    }
}

#[derive(Clone, Debug)]
struct GpuCheckpoint {
    kda: Vec<KdaSnapshot>,
    rings: Vec<MlaRing>,
    exact_logits: Option<Tensor>,
    has_exact_logits: bool,
}

enum KdaCaptureSource {
    Live,
    Mid(Vec<KdaSnapshot>),
}

#[derive(Clone, Debug)]
enum HostRingKind {
    #[cfg(feature = "v100")]
    Latent,
    Reference,
}

#[derive(Clone, Debug)]
struct HostCheckpoint {
    kda_heads: Vec<usize>,
    ring_kinds: Vec<HostRingKind>,
    stored_logits: bool,
    has_exact_logits: bool,
    blob: HostBlob,
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
struct HostKdaLayerMeta<'a> {
    heads: usize,
    conv: [&'a TensorMeta; 3],
    rec: &'a TensorMeta,
    rec_f32_dims: [usize; 4],
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
struct HostCheckpointLayout<'a> {
    kda: Vec<HostKdaLayerMeta<'a>>,
    mla_rings: Vec<Option<&'a TensorMeta>>,
    exact_logits: Option<&'a TensorMeta>,
}

impl HostCheckpoint {
    // Grouped blob order: all KDA layers (q, k, v, rec), then Latent MLA rings, then exact_logits.
    fn parse_layout(&self) -> Result<HostCheckpointLayout<'_>> {
        let total_bytes = self.blob.total_bytes;
        let mut meta_idx = 0usize;
        let mut next_meta = |err_msg: &'static str| -> Result<&TensorMeta> {
            let meta = self
                .blob
                .metas
                .get(meta_idx)
                .ok_or_else(|| candle_core::Error::Msg(err_msg.into()))?;
            meta_idx += 1;
            validate_blob_meta(meta, total_bytes, err_msg)?;
            Ok(meta)
        };

        let mut kda = Vec::with_capacity(self.kda_heads.len());
        for &heads in &self.kda_heads {
            let conv = [
                next_meta("truncated host KDA metadata")?,
                next_meta("truncated host KDA metadata")?,
                next_meta("truncated host KDA metadata")?,
            ];
            for c in &conv {
                if c.dtype != DType::F32 {
                    candle_core::bail!("invalid host KDA conv dtype {:?}", c.dtype);
                }
            }
            let rec = next_meta("truncated host KDA recurrent metadata")?;
            let rec_f32_dims: [usize; 4] = if rec.dtype == DType::U8 {
                if rec.len_bytes != heads * LEAPQUANT_HEAD_BYTES {
                    candle_core::bail!("invalid host KDA recurrent dims");
                }
                [1, heads, LEAPQUANT_DIM, LEAPQUANT_DIM]
            } else {
                if rec.dtype != DType::F32 {
                    candle_core::bail!("invalid host KDA recurrent dtype {:?}", rec.dtype);
                }
                let dims: [usize; 4] = rec.dims.as_slice().try_into().map_err(|_| {
                    candle_core::Error::Msg("invalid host KDA recurrent dims".into())
                })?;
                if dims[0] != 1 || dims[1] != heads {
                    candle_core::bail!("invalid host KDA recurrent dims");
                }
                dims
            };
            kda.push(HostKdaLayerMeta {
                heads,
                conv,
                rec,
                rec_f32_dims,
            });
        }

        let mut mla_rings = Vec::with_capacity(self.ring_kinds.len());
        for kind in &self.ring_kinds {
            match kind {
                #[cfg(feature = "v100")]
                HostRingKind::Latent => {
                    mla_rings.push(Some(next_meta("truncated host MLA ring metadata")?));
                }
                HostRingKind::Reference => mla_rings.push(None),
            }
        }

        let exact_logits = if self.stored_logits {
            Some(next_meta("truncated host exact logits metadata")?)
        } else {
            None
        };
        if meta_idx != self.blob.metas.len() {
            candle_core::bail!("host checkpoint metadata length mismatch");
        }
        Ok(HostCheckpointLayout {
            kda,
            mla_rings,
            exact_logits,
        })
    }
}

#[derive(Clone, Debug)]
enum Resident<G, H> {
    Gpu(G),
    Host(H),
}

impl<G, H> Resident<G, H> {
    fn is_gpu(&self) -> bool {
        matches!(self, Self::Gpu(_))
    }
}

#[derive(Debug)]
pub struct HibernatedSlot {
    seqlen: usize,
    host_bytes: usize,
    full_blocks: Vec<HostMlaBlock>,
    tail_mla: Option<HostMlaBlock>,
    ckpt: Option<HostCheckpoint>,
}

impl HibernatedSlot {
    pub fn seqlen(&self) -> usize {
        self.seqlen
    }

    pub fn host_bytes(&self) -> usize {
        self.host_bytes
    }
}

struct CheckpointEntry {
    state: Resident<Arc<GpuCheckpoint>, HostCheckpoint>,
    has_exact_logits: bool,
    last_access: u64,
}

struct TailEntry {
    tokens: Vec<u32>,
    hash: u64,
    mla: Resident<Arc<GpuMlaBlock>, HostMlaBlock>,
    ckpt: CheckpointEntry,
}

struct BlockNode {
    parent: Option<(usize, u64)>,
    depth: usize,
    tokens: Vec<u32>,
    children: HashMap<u64, Vec<usize>>,
    mla: Option<Resident<Arc<GpuMlaBlock>, HostMlaBlock>>,
    boundary: Option<CheckpointEntry>,
    tails: Vec<TailEntry>,
    last_access: u64,
}

impl BlockNode {
    fn root() -> Self {
        Self {
            parent: None,
            depth: 0,
            tokens: Vec::new(),
            children: HashMap::new(),
            mla: None,
            boundary: None,
            tails: Vec::new(),
            last_access: 0,
        }
    }

    fn is_prunable(&self) -> bool {
        self.depth > 0
            && self.children.is_empty()
            && self.boundary.is_none()
            && self.tails.is_empty()
    }
}

struct TreeMatch {
    path: Vec<usize>,
    hit_nid: usize,
    hit_tail: Option<usize>,
    hit_pos: usize,
    is_exact: bool,
}

struct HitSpec<'a> {
    hit_nid: usize,
    hit_tail: Option<usize>,
    hit_pos: usize,
    prompt_len: usize,
    is_exact: bool,
    tick: u64,
    target_capacity: usize,
    block_ids: &'a [usize],
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EvictTarget {
    Tail { node_id: usize, tail_idx: usize },
    Boundary { node_id: usize },
    Block { node_id: usize },
}

pub struct Glm5PrefixCache {
    device: Device,
    cfg: Glm5PrefixCacheConfig,
    profile: MemoryProfile,
    gpu_pool_budget: usize,
    host_budget: usize,
    active_reserved_bytes: usize,
    gpu_bytes: usize,
    host_bytes: usize,
    swap_host_bytes: usize,
    pinned_node: Option<usize>,
    tick: u64,
    nodes: Vec<Option<BlockNode>>,
    xfer: TransferEngine,
    stats: PrefixCacheStats,
}

impl Glm5PrefixCache {
    pub fn new(
        model_cfg: &Glm5NextConfig,
        spec_layers: &Range<usize>,
        device: Device,
        cfg: Glm5PrefixCacheConfig,
    ) -> Self {
        let profile = MemoryProfile::new(model_cfg, spec_layers, &cfg, device.is_cuda());
        let gpu_pool_budget = match cfg.gpu_pool_mib {
            Some(mib) => mib * MIB,
            None => profile.default_gpu_pool_bytes(device.is_cuda()),
        };
        let host_budget = cfg.host_ram_mib.saturating_mul(MIB);
        Self {
            device,
            cfg,
            profile,
            gpu_pool_budget,
            host_budget,
            active_reserved_bytes: 0,
            gpu_bytes: 0,
            host_bytes: 0,
            swap_host_bytes: 0,
            pinned_node: None,
            tick: 0,
            nodes: vec![Some(BlockNode::root())],
            xfer: TransferEngine::new(host_budget),
            stats: PrefixCacheStats::default(),
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.gpu_pool_budget > 0 || self.host_budget > 0
    }

    pub fn stats(&self) -> PrefixCacheStats {
        self.stats
    }

    pub fn gpu_bytes(&self) -> usize {
        self.gpu_bytes
    }

    pub fn host_bytes(&self) -> usize {
        self.host_bytes
    }

    pub fn swap_host_bytes(&self) -> usize {
        self.swap_host_bytes
    }

    pub fn gpu_pool_budget_bytes(&self) -> usize {
        self.gpu_pool_budget
    }

    pub fn slot_bytes_for_tokens(&self, tokens: usize) -> usize {
        self.profile.slot_bytes(tokens)
    }

    pub fn checkpoint_bytes(&self, has_exact_logits: bool) -> usize {
        self.profile.checkpoint_bytes(has_exact_logits)
    }

    fn effective_gpu_budget(&self) -> usize {
        self.gpu_pool_budget
            .saturating_sub(self.active_reserved_bytes)
    }

    fn effective_host_budget(&self) -> usize {
        self.host_budget.saturating_sub(self.swap_host_bytes)
    }

    fn is_node_prunable(&self, node_id: usize, node: &BlockNode) -> bool {
        self.pinned_node != Some(node_id) && node.is_prunable()
    }

    pub fn set_active_tokens(&mut self, held_tokens: usize, slot_count: usize) -> Result<()> {
        self.active_reserved_bytes = self.profile.mla_span_gpu_bytes(held_tokens)
            + slot_count * self.profile.max_stage_kda_layers * self.profile.kda_live_layer_bytes;
        let target = self.effective_gpu_budget();
        self.evict_gpu_to(target)?;
        self.evict_host_to(self.effective_host_budget());
        Ok(())
    }

    pub fn ensure_lookup_capacity(
        &self,
        tokens: &[u32],
        cache: &mut Glm5NextCache,
        device: &Device,
    ) -> Result<usize> {
        let Some(matched) = self.match_prefix_tree(tokens) else {
            return Ok(0);
        };
        let need = tokens.len().max(matched.hit_pos);
        if need > cache.mla_capacity() {
            cache.recycle()?;
            cache.grow(need)?;
        }
        #[cfg(feature = "v100")]
        if device.is_cuda() && self.profile.latent_mode {
            for layer in &mut cache.layers {
                if let Glm5NextLayerCache::Mla(mla) = layer {
                    mla.set_capacity(need);
                    if !mla.uses_latent_store() && mla.seqlen() == 0 {
                        let _ = mla.latent_store(1, 1, device)?;
                    }
                }
            }
        }
        #[cfg(not(feature = "v100"))]
        let _ = device;
        Ok(matched.hit_pos)
    }

    pub fn evict_all_gpu_resident(&mut self) -> usize {
        let before = self.gpu_bytes;
        if before == 0 {
            return 0;
        }
        let saved_pin = self.pinned_node.take();
        let _ = self.evict_gpu_to(0);
        self.evict_host_to(self.effective_host_budget());
        if self.gpu_bytes > 0 {
            self.force_drop_remaining_gpu();
        }
        self.pinned_node = saved_pin;
        before.saturating_sub(self.gpu_bytes)
    }

    fn force_drop_remaining_gpu(&mut self) {
        let count = self.nodes.len();
        for nid in (1..count).rev() {
            let mut t_idx = 0usize;
            loop {
                let Some(tail) = self.nodes[nid]
                    .as_ref()
                    .and_then(|node| node.tails.get(t_idx))
                else {
                    break;
                };
                if tail.mla.is_gpu() || tail.ckpt.state.is_gpu() {
                    self.remove_tail(nid, t_idx);
                } else {
                    t_idx += 1;
                }
            }
            if self.nodes[nid]
                .as_ref()
                .and_then(|n| n.boundary.as_ref())
                .is_some_and(|b| b.state.is_gpu())
            {
                self.remove_boundary(nid);
            }
            self.prune_empty_ancestors(nid);
        }
        for nid in (1..count).rev() {
            let is_gpu_mla = self.nodes[nid]
                .as_ref()
                .and_then(|n| n.mla.as_ref())
                .is_some_and(Resident::is_gpu);
            if is_gpu_mla {
                self.purge_subtree(nid);
            }
        }
    }

    fn purge_subtree_nodes(&mut self, node_id: usize) {
        let Some(children) = self.nodes.get(node_id).and_then(|s| s.as_ref()).map(|n| {
            n.children
                .values()
                .flat_map(|v| v.iter().copied())
                .collect::<Vec<_>>()
        }) else {
            return;
        };
        for cid in children {
            self.purge_subtree_nodes(cid);
        }
        while let Some(len) = self.nodes[node_id].as_ref().map(|n| n.tails.len()) {
            if len == 0 {
                break;
            }
            self.remove_tail(node_id, len - 1);
        }
        self.remove_boundary(node_id);
        if let Some(removed) = self.nodes[node_id].take() {
            if let Some(mla) = removed.mla {
                match mla {
                    Resident::Gpu(_) => {
                        self.gpu_bytes = self
                            .gpu_bytes
                            .saturating_sub(self.profile.mla_block_gpu_bytes());
                    }
                    Resident::Host(h) => {
                        self.host_bytes = self.host_bytes.saturating_sub(h.accounted_bytes);
                    }
                }
            }
            if let Some((parent_id, edge_hash)) = removed.parent {
                if let Some(parent) = self.nodes[parent_id].as_mut() {
                    if let Some(list) = parent.children.get_mut(&edge_hash) {
                        list.retain(|&cid| cid != node_id);
                        if list.is_empty() {
                            parent.children.remove(&edge_hash);
                        }
                    }
                }
            }
        }
    }

    fn purge_subtree(&mut self, node_id: usize) {
        if node_id == 0 {
            return;
        }
        let parent_id = self
            .nodes
            .get(node_id)
            .and_then(|s| s.as_ref())
            .and_then(|n| n.parent.map(|(pid, _)| pid));
        if let Some(pid) = parent_id {
            if self.pinned_node == Some(node_id) {
                self.pinned_node = Some(pid);
            }
        }
        self.purge_subtree_nodes(node_id);
        if let Some(pid) = parent_id {
            self.prune_empty_ancestors(pid);
        }
    }

    fn invalidate_match(&mut self, hit_nid: usize, hit_tail: Option<usize>) {
        if let Some(t_idx) = hit_tail {
            if self
                .nodes
                .get(hit_nid)
                .and_then(|s| s.as_ref())
                .is_some_and(|n| t_idx < n.tails.len())
            {
                self.remove_tail(hit_nid, t_idx);
                self.prune_empty_ancestors(hit_nid);
            }
        } else if hit_nid > 0
            && self
                .nodes
                .get(hit_nid)
                .and_then(|s| s.as_ref())
                .is_some_and(|n| n.boundary.is_some())
        {
            self.remove_boundary(hit_nid);
            self.prune_empty_ancestors(hit_nid);
        }
    }

    pub fn invalidate_prefix(&mut self, tokens: &[u32]) -> bool {
        let Some(matched) = self.match_prefix_tree(tokens) else {
            return false;
        };
        self.invalidate_match(matched.hit_nid, matched.hit_tail);
        true
    }

    fn next_tick(&mut self) -> u64 {
        self.tick += 1;
        self.tick
    }

    fn touch_chain(&mut self, mut node_id: usize, tick: u64) {
        loop {
            let Some(node) = self.nodes[node_id].as_mut() else {
                break;
            };
            node.last_access = tick;
            match node.parent {
                Some((parent_id, _)) => node_id = parent_id,
                None => break,
            }
        }
    }

    fn find_child(&self, parent_id: usize, block_tokens: &[u32]) -> Option<usize> {
        let h = hash_tokens(block_tokens);
        let node = self.nodes[parent_id].as_ref()?;
        node.children.get(&h)?.iter().copied().find(|&cid| {
            self.nodes[cid]
                .as_ref()
                .is_some_and(|c| c.tokens == block_tokens)
        })
    }

    fn match_prefix_tree(&self, tokens: &[u32]) -> Option<TreeMatch> {
        if !self.is_enabled() || tokens.len() < self.cfg.min_prefix_tokens {
            return None;
        }
        let mut path = vec![0usize];
        let mut cur = 0usize;
        let full_blocks = tokens.len() / BLOCK_TOKENS;
        for b in 0..full_blocks {
            let slice = &tokens[b * BLOCK_TOKENS..(b + 1) * BLOCK_TOKENS];
            let next_id = match self.find_child(cur, slice) {
                Some(id) => id,
                None => break,
            };
            if self.nodes[next_id]
                .as_ref()
                .and_then(|n| n.mla.as_ref())
                .is_none()
            {
                break;
            }
            cur = next_id;
            path.push(cur);
        }

        let matched_blocks = path.len() - 1;
        let mut best: Option<(usize, Option<usize>, usize, bool)> = None;

        for (depth, &nid) in path.iter().enumerate() {
            let base = depth * BLOCK_TOKENS;
            let rem = &tokens[base..];
            let Some(node) = self.nodes[nid].as_ref() else {
                continue;
            };
            if depth > 0 {
                if let Some(ckpt) = &node.boundary {
                    let pos = base;
                    let exact = pos == tokens.len() && ckpt.has_exact_logits;
                    if pos >= self.cfg.min_prefix_tokens && (pos < tokens.len() || exact) {
                        best = Some((nid, None, pos, exact));
                    }
                }
            }
            if depth == matched_blocks && !rem.is_empty() {
                let mut best_tail_len = 0usize;
                for (t_idx, tail) in node.tails.iter().enumerate() {
                    let t_len = tail.tokens.len();
                    if t_len <= rem.len()
                        && t_len >= best_tail_len
                        && rem[..t_len] == tail.tokens[..]
                    {
                        let pos = base + t_len;
                        let exact = pos == tokens.len() && tail.ckpt.has_exact_logits;
                        if pos >= self.cfg.min_prefix_tokens && (pos < tokens.len() || exact) {
                            best_tail_len = t_len;
                            best = Some((nid, Some(t_idx), pos, exact));
                        }
                    }
                }
            }
        }

        let (hit_nid, hit_tail, hit_pos, is_exact) = best?;
        Some(TreeMatch {
            path,
            hit_nid,
            hit_tail,
            hit_pos,
            is_exact,
        })
    }

    pub fn lookup(
        &mut self,
        tokens: &[u32],
        target_capacity: usize,
        cache: &mut Glm5NextCache,
    ) -> Result<PrefixMatch> {
        if !self.is_enabled() || tokens.len() < self.cfg.min_prefix_tokens {
            return Ok(PrefixMatch::Miss);
        }
        GLOBAL_LOOKUP_TOKENS.fetch_add(tokens.len() as u64, Ordering::Relaxed);

        let Some(matched) = self.match_prefix_tree(tokens) else {
            self.stats.misses += 1;
            return Ok(PrefixMatch::Miss);
        };
        let TreeMatch {
            path,
            hit_nid,
            hit_tail,
            hit_pos,
            is_exact,
        } = matched;

        let tick = self.next_tick();
        let block_depth = hit_pos / BLOCK_TOKENS;
        let block_ids = path[1..=block_depth].to_vec();
        let num_mla_layers = cache
            .layers
            .iter()
            .filter(|l| matches!(l, Glm5NextLayerCache::Mla(_)))
            .count();
        for &nid in &block_ids {
            let parse_res = match self.nodes[nid].as_ref().and_then(|n| n.mla.as_ref()) {
                Some(Resident::Host(h)) => h.parse_layout(Some(num_mla_layers)).map(|_| ()),
                _ => Ok(()),
            };
            if let Err(err) = parse_res {
                self.purge_subtree(nid);
                return Err(err);
            }
        }
        let tail_or_ckpt_parse = if let Some(node) = self.nodes[hit_nid].as_ref() {
            match hit_tail {
                Some(t_idx) => match node.tails.get(t_idx) {
                    Some(tail) => {
                        let mla_res = match &tail.mla {
                            Resident::Host(h) => h.parse_layout(Some(num_mla_layers)).map(|_| ()),
                            Resident::Gpu(_) => Ok(()),
                        };
                        mla_res.and_then(|()| match &tail.ckpt.state {
                            Resident::Host(h) => h.parse_layout().map(|_| ()),
                            Resident::Gpu(_) => Ok(()),
                        })
                    }
                    None => Ok(()),
                },
                None => match node.boundary.as_ref().map(|b| &b.state) {
                    Some(Resident::Host(h)) => h.parse_layout().map(|_| ()),
                    _ => Ok(()),
                },
            }
        } else {
            Ok(())
        };
        if let Err(err) = tail_or_ckpt_parse {
            self.invalidate_match(hit_nid, hit_tail);
            return Err(err);
        }

        self.pinned_node = Some(hit_nid);
        let hit_res = self.lookup_hit_inner(
            HitSpec {
                hit_nid,
                hit_tail,
                hit_pos,
                prompt_len: tokens.len(),
                is_exact,
                tick,
                target_capacity,
                block_ids: &block_ids,
            },
            cache,
        );
        self.pinned_node = None;
        let (exact_logits, touched_host, materialize_ms, restore_ms) = match hit_res {
            Ok(ok) => ok,
            Err(err) => {
                let rendered = format!("{err:#}");
                if !crate::utils::cuda_oom_ctx::is_recoverable_oom_rendered(&rendered)
                    && !crate::utils::cuda_oom_ctx::is_sticky_device_rendered(&rendered)
                {
                    cache.reset();
                    self.invalidate_match(hit_nid, hit_tail);
                }
                return Err(err);
            }
        };

        self.touch_chain(hit_nid, tick);
        if let Some(node) = self.nodes[hit_nid].as_mut() {
            match hit_tail {
                Some(t_idx) => {
                    if let Some(tail) = node.tails.get_mut(t_idx) {
                        tail.ckpt.last_access = tick;
                    }
                }
                None => {
                    if let Some(ckpt) = &mut node.boundary {
                        ckpt.last_access = tick;
                    }
                }
            }
        }

        let mut evict_clock = PhaseClock::start(&self.device);
        if let Err(err) = self.evict_gpu_to(self.effective_gpu_budget()) {
            tracing::warn!(
                rank = self.cfg.rank,
                "post-lookup prefix eviction skipped: {err:#}"
            );
        }
        self.evict_host_to(self.effective_host_budget());
        let evict_ms = evict_clock.lap_ms()?;

        if touched_host {
            self.stats.host_hits += 1;
        } else {
            self.stats.gpu_hits += 1;
        }
        self.stats.saved_tokens += hit_pos as u64;
        GLOBAL_HIT_TOKENS.fetch_add(hit_pos as u64, Ordering::Relaxed);
        if is_exact {
            self.stats.exact_hits += 1;
        }
        tracing::debug!(
            target: TRACE_TARGET,
            hit_pos,
            prompt_len = tokens.len(),
            exact = is_exact,
            from_host = touched_host,
            spans = block_ids.len(),
            materialize_ms,
            restore_ms,
            evict_ms,
            rank = self.cfg.rank,
            gpu_mib = self.gpu_bytes / MIB,
            host_mib = self.host_bytes / MIB,
            "GLM-5.3 prefix cache hit"
        );

        if is_exact {
            Ok(PrefixMatch::Exact {
                logits: exact_logits,
            })
        } else {
            Ok(PrefixMatch::Partial { len: hit_pos })
        }
    }

    fn lookup_hit_inner(
        &mut self,
        spec: HitSpec<'_>,
        cache: &mut Glm5NextCache,
    ) -> Result<(Option<Tensor>, bool, f64, f64)> {
        let mut touched_host = false;
        let mut clock = PhaseClock::start(&self.device);
        self.evict_gpu_to(self.effective_gpu_budget())?;
        self.evict_host_to(self.effective_host_budget());

        let buffers = cache.state_buffers();
        let need = spec.target_capacity.max(spec.hit_pos);
        if need > cache.mla_capacity() {
            cache.recycle()?;
            cache.grow(need)?;
        }

        let exact_logits =
            self.restore_checkpoint_for_hit(&spec, need, cache, &mut touched_host)?;
        let materialize_ms = clock.lap_ms()?;

        #[cfg(feature = "v100")]
        if self.can_restore_layer_major_cuda(&spec, cache) {
            self.restore_mla_layer_major_cuda(&spec, cache, &mut touched_host)?;
            let in_place = cache.state_buffers() == buffers;
            cache.on_state_restored(in_place)?;
            let restore_ms = clock.lap_ms()?;
            return Ok((exact_logits, touched_host, materialize_ms, restore_ms));
        }

        let mut offset = 0usize;
        for window in spec.block_ids.chunks(RESTORE_STREAM_WINDOW_BLOCKS) {
            let mut at = 0usize;
            while at < window.len() {
                let nid = window[at];
                if let Some(gpu_blk) = self.gpu_block_arc(nid) {
                    self.write_mla_block_at(cache, offset, BLOCK_TOKENS, &gpu_blk)?;
                    offset += BLOCK_TOKENS;
                    at += 1;
                    continue;
                }
                let block_gpu = self.profile.mla_block_gpu_bytes();
                if self.make_gpu_room(block_gpu, spec.tick)? {
                    let promoted = self.promote_or_load_node_block(nid, true, &mut touched_host)?;
                    self.write_mla_block_at(cache, offset, BLOCK_TOKENS, &promoted)?;
                    offset += BLOCK_TOKENS;
                    at += 1;
                    continue;
                }
                let run = self.host_run_len(&window[at..]);
                if run >= HOST_RUN_MIN_BLOCKS {
                    let temp_blk = {
                        let hosts = window[at..at + run]
                            .iter()
                            .filter_map(|&id| self.host_block(id))
                            .collect::<Vec<_>>();
                        self.mla_run_from_host(&hosts)?
                    };
                    touched_host = true;
                    self.stats.host_run_blocks += run as u64;
                    self.write_mla_block_at(cache, offset, run * BLOCK_TOKENS, &temp_blk)?;
                    offset += run * BLOCK_TOKENS;
                    at += run;
                } else {
                    let temp_blk =
                        self.promote_or_load_node_block(nid, false, &mut touched_host)?;
                    self.write_mla_block_at(cache, offset, BLOCK_TOKENS, &temp_blk)?;
                    offset += BLOCK_TOKENS;
                    at += 1;
                }
            }
        }

        if let Some(t_idx) = spec.hit_tail {
            let tail_len = spec.hit_pos - offset;
            let tail_blk =
                self.materialize_tail_block(spec.hit_nid, t_idx, spec.tick, &mut touched_host)?;
            self.write_mla_block_at(cache, offset, tail_len, &tail_blk)?;
            offset += tail_len;
        }
        if offset != spec.hit_pos {
            candle_core::bail!(
                "restored prefix length {offset} does not match hit position {}",
                spec.hit_pos
            );
        }
        self.finish_cache_restore(cache, spec.hit_pos)?;
        let in_place = cache.state_buffers() == buffers;
        cache.on_state_restored(in_place)?;
        let restore_ms = clock.lap_ms()?;

        Ok((exact_logits, touched_host, materialize_ms, restore_ms))
    }

    fn restore_checkpoint_for_hit(
        &mut self,
        spec: &HitSpec<'_>,
        need: usize,
        cache: &mut Glm5NextCache,
        touched_host: &mut bool,
    ) -> Result<Option<Tensor>> {
        #[cfg(feature = "cuda")]
        if self.device.is_cuda() && self.effective_gpu_budget() == 0 {
            let host_ckpt_opt = {
                let node = self.nodes[spec.hit_nid]
                    .as_ref()
                    .ok_or_else(|| candle_core::Error::Msg("missing checkpoint node".into()))?;
                let entry = match spec.hit_tail {
                    Some(idx) => &node.tails[idx].ckpt,
                    None => node.boundary.as_ref().ok_or_else(|| {
                        candle_core::Error::Msg("missing boundary checkpoint".into())
                    })?,
                };
                match &entry.state {
                    Resident::Host(h) => Some(h.clone()),
                    Resident::Gpu(_) => None,
                }
            };
            if let Some(host_ckpt) = host_ckpt_opt {
                *touched_host = true;
                return self.restore_host_checkpoint_inplace_cuda(
                    &host_ckpt,
                    spec.hit_pos,
                    need,
                    spec.is_exact,
                    cache,
                );
            }
        }

        let gpu_ckpt =
            self.materialize_checkpoint(spec.hit_nid, spec.hit_tail, spec.tick, touched_host)?;
        let exact_logits = if spec.is_exact {
            gpu_ckpt
                .exact_logits
                .as_ref()
                .map(Tensor::copy)
                .transpose()?
        } else {
            None
        };
        self.prepare_cache_restore(cache, &gpu_ckpt, spec.hit_pos, need)?;
        Ok(exact_logits)
    }

    #[cfg(feature = "cuda")]
    fn restore_host_checkpoint_inplace_cuda(
        &self,
        host: &HostCheckpoint,
        pos: usize,
        target_capacity: usize,
        want_exact_logits: bool,
        cache: &mut Glm5NextCache,
    ) -> Result<Option<Tensor>> {
        enum KdaPostRestore {
            LeapquantDirect { heads: usize },
            UnpackU8 { heads: usize, packed: Tensor },
            QuantizeF32 { heads: usize },
            F32Direct,
        }

        let layout = host.parse_layout()?;
        let mut copies: Vec<(usize, usize, u64)> = Vec::with_capacity(host.blob.metas.len());
        let mut kda_post: Vec<KdaPostRestore> = Vec::with_capacity(layout.kda.len());
        let mut kda_iter = layout.kda.into_iter();

        for layer in &mut cache.layers {
            let Glm5NextLayerCache::Kda(k) = layer else {
                continue;
            };
            let entry = kda_iter
                .next()
                .ok_or_else(|| candle_core::Error::Msg("truncated host KDA head count".into()))?;
            let heads = entry.heads;

            for (slot, meta) in [&mut k.conv_q, &mut k.conv_k, &mut k.conv_v]
                .into_iter()
                .zip(entry.conv)
            {
                let reuse = slot.as_ref().is_some_and(|t| {
                    t.dims() == meta.dims.as_slice()
                        && t.dtype() == meta.dtype
                        && t.device().same_device(&self.device)
                        && t.is_contiguous()
                });
                if !reuse {
                    // Safety: every byte is overwritten on xfer_stream before compute_stream waits.
                    let fresh =
                        unsafe { Tensor::empty(meta.dims.as_slice(), meta.dtype, &self.device)? };
                    *slot = Some(fresh);
                }
                if meta.len_bytes > 0 {
                    let dst_ptr = tensor_device_ptr(slot.as_ref().expect("slot initialized"))?;
                    copies.push((meta.offset, meta.len_bytes, dst_ptr));
                }
            }

            let rec_meta = entry.rec;
            let rec_f32_dims = entry.rec_f32_dims;
            let reuse_rec = k.recurrent_state.as_ref().is_some_and(|t| {
                t.dims() == rec_f32_dims
                    && t.dtype() == DType::F32
                    && t.device().same_device(&self.device)
                    && t.is_contiguous()
            });
            if !reuse_rec {
                k.recurrent_state =
                    Some(Tensor::zeros(&rec_f32_dims[..], DType::F32, &self.device)?);
            }
            let dst_rec_ptr =
                tensor_device_ptr(k.recurrent_state.as_ref().expect("rec initialized"))?;

            let want_leapquant = {
                #[cfg(feature = "v100")]
                {
                    crate::v100::enabled() && self.cfg.kda_state == KdaStateCodec::Leapquant
                }
                #[cfg(not(feature = "v100"))]
                {
                    false
                }
            };

            if rec_meta.dtype == DType::U8 {
                if want_leapquant {
                    if rec_meta.len_bytes > 0 {
                        copies.push((rec_meta.offset, rec_meta.len_bytes, dst_rec_ptr));
                    }
                    kda_post.push(KdaPostRestore::LeapquantDirect { heads });
                } else {
                    // Safety: populated on xfer_stream before compute_stream unpacks it.
                    let packed = unsafe {
                        Tensor::empty(rec_meta.dims.as_slice(), DType::U8, &self.device)?
                    };
                    if rec_meta.len_bytes > 0 {
                        copies.push((
                            rec_meta.offset,
                            rec_meta.len_bytes,
                            tensor_device_ptr(&packed)?,
                        ));
                    }
                    kda_post.push(KdaPostRestore::UnpackU8 { heads, packed });
                }
            } else {
                if rec_meta.len_bytes > 0 {
                    copies.push((rec_meta.offset, rec_meta.len_bytes, dst_rec_ptr));
                }
                if want_leapquant && rec_f32_dims == [1, heads, LEAPQUANT_DIM, LEAPQUANT_DIM] {
                    kda_post.push(KdaPostRestore::QuantizeF32 { heads });
                } else {
                    kda_post.push(KdaPostRestore::F32Direct);
                }
            }
            k.ref_verify = None;
        }
        if kda_iter.next().is_some() {
            candle_core::bail!("host KDA head count mismatch");
        }

        #[cfg(feature = "v100")]
        let mut temp_rings: Vec<(usize, Tensor)> = Vec::new();
        let mut mla_iter = layout.mla_rings.into_iter();
        for (layer_idx, layer) in cache.layers.iter_mut().enumerate() {
            let Glm5NextLayerCache::Mla(m) = layer else {
                continue;
            };
            #[cfg(not(feature = "v100"))]
            let _ = layer_idx;
            let ring_meta = mla_iter
                .next()
                .ok_or_else(|| candle_core::Error::Msg("truncated host MLA ring kind".into()))?;
            match ring_meta {
                #[cfg(feature = "v100")]
                Some(meta) => {
                    // Safety: populated by HtoD below and copied into store.ring() after compute_stream waits.
                    let ring_t =
                        unsafe { Tensor::empty(meta.dims.as_slice(), meta.dtype, &self.device)? };
                    if meta.len_bytes > 0 {
                        copies.push((meta.offset, meta.len_bytes, tensor_device_ptr(&ring_t)?));
                    }
                    temp_rings.push((layer_idx, ring_t));
                }
                #[cfg(not(feature = "v100"))]
                Some(_) => unreachable!("Latent MLA rings require v100 feature"),
                None => {
                    m.prepare_restore(pos, target_capacity, &MlaRing::Reference)?;
                }
            }
        }
        if mla_iter.next().is_some() {
            candle_core::bail!("host MLA ring count mismatch");
        }

        let exact_logits = if let (true, Some(meta)) = (want_exact_logits, layout.exact_logits) {
            // Safety: populated on xfer_stream before compute_stream waits on xfer_done.
            let logits = unsafe { Tensor::empty(meta.dims.as_slice(), meta.dtype, &self.device)? };
            if meta.len_bytes > 0 {
                copies.push((meta.offset, meta.len_bytes, tensor_device_ptr(&logits)?));
            }
            Some(logits)
        } else {
            None
        };

        if !copies.is_empty() {
            self.xfer.with_cuda(&self.device, |state| {
                state.dma.wait_compute(&self.device)?;
                match &host.blob.storage {
                    HostStorage::Arena(buf_arc) => {
                        let buf = buf_arc.lock().expect("arena buffer lock");
                        for &(off, len, dst_ptr) in &copies {
                            buf.htod_range_async(off, len, dst_ptr, &mut state.dma)?;
                        }
                    }
                    HostStorage::Cpu(bytes) => {
                        for &(off, len, dst_ptr) in &copies {
                            state.dma.htod_pageable(dst_ptr, &bytes[off..off + len])?;
                        }
                    }
                }
                state.dma.make_compute_wait(&self.device)
            })?;
        }

        let mut post_iter = kda_post.into_iter();
        for layer in &mut cache.layers {
            if let Glm5NextLayerCache::Kda(k) = layer {
                if let Some(action) = post_iter.next() {
                    match action {
                        KdaPostRestore::LeapquantDirect { heads } => {
                            #[cfg(feature = "v100")]
                            {
                                let win = match &mut k.leapquant {
                                    Some(w) if w.heads() == heads => w,
                                    slot => slot.insert(
                                        crate::v100::glm5_kda_leapquant::LeapQuantKdaWindow::new(
                                            heads,
                                            &self.device,
                                        )?,
                                    ),
                                };
                                win.reset_zero()?;
                                k.leapquant_active = true;
                                if k.verify.as_ref().is_none_or(|b| {
                                    b.mode()
                                        != crate::v100::glm5_kda_verify::KdaVerifyMode::LeapQuant
                                }) {
                                    k.verify = None;
                                }
                            }
                            #[cfg(not(feature = "v100"))]
                            let _ = heads;
                        }
                        KdaPostRestore::UnpackU8 { heads, packed } => {
                            #[cfg(feature = "v100")]
                            {
                                let _ = heads;
                                let dst_ref = k.recurrent_state.as_ref().expect("rec initialized");
                                crate::v100::glm5_kda_leapquant::unpack_ckpt_cuda_into(
                                    &packed, dst_ref,
                                )?;
                                if let Some(win) = &mut k.leapquant {
                                    win.reset_zero()?;
                                }
                                k.leapquant_active = false;
                                k.verify = None;
                            }
                            #[cfg(not(feature = "v100"))]
                            {
                                let unpacked = crate::v100::glm5_kda_leapquant::unpack_ckpt_cpu(
                                    &packed.to_device(&Device::Cpu)?,
                                    heads,
                                )?
                                .to_device(&self.device)?;
                                k.recurrent_state
                                    .as_ref()
                                    .expect("rec initialized")
                                    .slice_set(&unpacked, 0, 0)?;
                                k.leapquant_active = false;
                            }
                        }
                        KdaPostRestore::QuantizeF32 { heads } => {
                            #[cfg(feature = "v100")]
                            {
                                if k.leapquant.as_ref().is_none_or(|w| w.heads() != heads) {
                                    k.leapquant = Some(
                                        crate::v100::glm5_kda_leapquant::LeapQuantKdaWindow::new(
                                            heads,
                                            &self.device,
                                        )?,
                                    );
                                }
                                if let (Some(win), Some(live)) = (&k.leapquant, k.live_state()) {
                                    win.quantize_from_f32(&live)?;
                                    k.leapquant_active = true;
                                }
                                if k.verify.as_ref().is_none_or(|b| {
                                    b.mode()
                                        != crate::v100::glm5_kda_verify::KdaVerifyMode::LeapQuant
                                }) {
                                    k.verify = None;
                                }
                            }
                            #[cfg(not(feature = "v100"))]
                            let _ = heads;
                        }
                        KdaPostRestore::F32Direct => {
                            #[cfg(feature = "v100")]
                            {
                                if let Some(win) = &mut k.leapquant {
                                    win.reset_zero()?;
                                }
                                k.verify = None;
                            }
                            k.leapquant_active = false;
                        }
                    }
                }
            }
        }

        #[cfg(feature = "v100")]
        for (layer_idx, ring_t) in temp_rings {
            if let Some(Glm5NextLayerCache::Mla(m)) = cache.layers.get_mut(layer_idx) {
                m.prepare_restore(pos, target_capacity, &MlaRing::Latent(ring_t))?;
            }
        }

        Ok(exact_logits)
    }

    #[cfg(feature = "v100")]
    fn can_restore_layer_major_cuda(&self, spec: &HitSpec<'_>, cache: &Glm5NextCache) -> bool {
        if !self.device.is_cuda() || !self.profile.latent_mode {
            return false;
        }
        let block_gpu = self.profile.mla_block_gpu_bytes();
        let can_promote_any = self.gpu_bytes + block_gpu <= self.effective_gpu_budget();
        let mut any_host = false;
        for &nid in spec.block_ids {
            match self.nodes[nid].as_ref().and_then(|n| n.mla.as_ref()) {
                Some(Resident::Host(h)) => {
                    if can_promote_any || !h.is_unsharded_latent() {
                        return false;
                    }
                    any_host = true;
                }
                Some(Resident::Gpu(g)) => {
                    if !g.spans.iter().all(|s| matches!(s, MlaSpan::Latent { .. })) {
                        return false;
                    }
                }
                None => return false,
            }
        }
        if let Some(t_idx) = spec.hit_tail {
            let Some(tail) = self.nodes[spec.hit_nid]
                .as_ref()
                .and_then(|n| n.tails.get(t_idx))
            else {
                return false;
            };
            match &tail.mla {
                Resident::Host(h) => {
                    let tail_gpu = self.profile.mla_span_gpu_bytes(tail.tokens.len());
                    if self.gpu_bytes + tail_gpu <= self.effective_gpu_budget()
                        || !h.is_unsharded_latent()
                    {
                        return false;
                    }
                    any_host = true;
                }
                Resident::Gpu(g) => {
                    if !g.spans.iter().all(|s| matches!(s, MlaSpan::Latent { .. })) {
                        return false;
                    }
                }
            }
        }
        if !any_host {
            return false;
        }
        cache.layers.iter().all(|layer| match layer {
            Glm5NextLayerCache::Mla(m) => m.uses_latent_store(),
            Glm5NextLayerCache::Kda(_) => true,
        })
    }

    #[cfg(feature = "v100")]
    fn restore_mla_layer_major_cuda(
        &mut self,
        spec: &HitSpec<'_>,
        cache: &mut Glm5NextCache,
        touched_host: &mut bool,
    ) -> Result<()> {
        for window in spec.block_ids.chunks(RESTORE_STREAM_WINDOW_BLOCKS) {
            let mut at = 0usize;
            while at < window.len() {
                if self.gpu_block_arc(window[at]).is_some() {
                    at += 1;
                    continue;
                }
                let run = self.host_run_len(&window[at..]);
                if run >= HOST_RUN_MIN_BLOCKS {
                    self.stats.host_run_blocks += run as u64;
                    at += run;
                } else {
                    at += 1;
                }
            }
        }
        *touched_host = true;

        let num_mla_layers = cache
            .layers
            .iter()
            .filter(|l| matches!(l, Glm5NextLayerCache::Mla(_)))
            .count();

        let mut block_meta_offsets: Vec<Vec<usize>> = Vec::with_capacity(spec.block_ids.len());
        for &nid in spec.block_ids {
            match self.nodes[nid].as_ref().and_then(|n| n.mla.as_ref()) {
                Some(Resident::Host(h)) => {
                    block_meta_offsets.push(h.parse_layout(Some(num_mla_layers))?);
                }
                _ => block_meta_offsets.push(Vec::new()),
            }
        }

        let tail_meta_offsets: Vec<usize> = match spec.hit_tail {
            Some(t_idx) => match self.nodes[spec.hit_nid]
                .as_ref()
                .and_then(|n| n.tails.get(t_idx))
                .map(|t| &t.mla)
            {
                Some(Resident::Host(h)) => h.parse_layout(Some(num_mla_layers))?,
                _ => Vec::new(),
            },
            None => Vec::new(),
        };

        // Multi-token partial hits enter Glm5NextMla::forward_latent layer-by-layer, overlapping PCIe HtoD behind KDA+MoE.
        let overlap_per_layer = !spec.is_exact && spec.prompt_len.saturating_sub(spec.hit_pos) > 1;
        let nodes_ref = &self.nodes;
        let device = &self.device;

        self.xfer.with_cuda(device, |state| {
            state.dma.wait_compute(device)?;

            let mut mla_idx = 0usize;
            for layer in &mut cache.layers {
                let Glm5NextLayerCache::Mla(mla) = layer else {
                    continue;
                };
                let store = mla
                    .latent_store_mut()
                    .ok_or_else(|| candle_core::Error::Msg("missing MLA latent store".into()))?;
                if store.batch() != 1 || store.capacity() < spec.hit_pos {
                    candle_core::bail!(
                        "layer-major MLA store capacity {} < required {} (batch={})",
                        store.capacity(),
                        spec.hit_pos,
                        store.batch()
                    );
                }
                let dst_lat_base = tensor_device_ptr(store.latent())?;
                let dst_kp_base = tensor_device_ptr(store.kpool())?;
                let lat_row_bytes = store.latent().dim(2)? * store.latent().dtype().size_in_bytes();
                let kp_row_bytes = store.kpool().dim(2)? * store.kpool().dtype().size_in_bytes();

                let mut tok_offset = 0usize;
                for (b_idx, &nid) in spec.block_ids.iter().enumerate() {
                    let res = nodes_ref[nid]
                        .as_ref()
                        .and_then(|n| n.mla.as_ref())
                        .expect("verified block resident");
                    Self::enqueue_mla_span_dma(
                        &mut state.dma,
                        res,
                        mla_idx,
                        block_meta_offsets[b_idx].get(mla_idx).copied().unwrap_or(0),
                        tok_offset,
                        BLOCK_TOKENS,
                        dst_lat_base,
                        lat_row_bytes,
                        dst_kp_base,
                        kp_row_bytes,
                    )?;
                    tok_offset += BLOCK_TOKENS;
                }

                if let Some(t_idx) = spec.hit_tail {
                    let tail = &nodes_ref[spec.hit_nid].as_ref().expect("tail node").tails[t_idx];
                    let tail_len = spec.hit_pos - tok_offset;
                    Self::enqueue_mla_span_dma(
                        &mut state.dma,
                        &tail.mla,
                        mla_idx,
                        tail_meta_offsets.get(mla_idx).copied().unwrap_or(0),
                        tok_offset,
                        tail_len,
                        dst_lat_base,
                        lat_row_bytes,
                        dst_kp_base,
                        kp_row_bytes,
                    )?;
                    tok_offset += tail_len;
                }

                if tok_offset != spec.hit_pos {
                    candle_core::bail!(
                        "layer-major MLA restore length {tok_offset} != {}",
                        spec.hit_pos
                    );
                }

                if overlap_per_layer {
                    let ev = state.acquire_mla_event()?;
                    ev.record(state.dma.raw_stream())?;
                    mla.set_pending_restore_event(Some(ev));
                } else {
                    mla.set_pending_restore_event(None);
                }
                mla_idx += 1;
            }

            if !overlap_per_layer {
                state.dma.make_compute_wait(device)?;
            }
            Ok(())
        })?;

        self.finish_cache_restore(cache, spec.hit_pos)
    }

    #[cfg(feature = "v100")]
    #[allow(clippy::too_many_arguments)]
    fn enqueue_host_mla_layer_dma(
        dma: &mut RawDmaStream,
        h: &HostMlaBlock,
        mla_idx: usize,
        meta_base: usize,
        expected_tokens: usize,
        dst_lat: u64,
        lat_row_bytes: usize,
        dst_kp: u64,
        kp_row_bytes: usize,
    ) -> Result<()> {
        let kpool_step = crate::v100::glm5_mla::KPOOL;
        let Some(HostSpanKind::Latent { has_kpool, .. }) = h.kinds.get(mla_idx) else {
            candle_core::bail!("expected latent host span kind");
        };
        let lat_meta =
            h.blob.metas.get(meta_base).ok_or_else(|| {
                candle_core::Error::Msg("missing host MLA latent metadata".into())
            })?;
        validate_blob_meta(lat_meta, h.blob.total_bytes, "host MLA latent")?;
        let expected_lat_bytes = expected_tokens
            .checked_mul(lat_row_bytes)
            .ok_or_else(|| candle_core::Error::Msg("MLA latent copy byte overflow".into()))?;
        if lat_meta.len_bytes != expected_lat_bytes {
            candle_core::bail!(
                "host MLA latent bytes {} != expected {expected_lat_bytes}",
                lat_meta.len_bytes
            );
        }
        let kp_meta = if *has_kpool {
            let meta =
                h.blob.metas.get(meta_base + 1).ok_or_else(|| {
                    candle_core::Error::Msg("missing host MLA kpool metadata".into())
                })?;
            validate_blob_meta(meta, h.blob.total_bytes, "host MLA kpool")?;
            let expected_kp_bytes = (expected_tokens / kpool_step)
                .checked_mul(kp_row_bytes)
                .ok_or_else(|| candle_core::Error::Msg("MLA kpool copy byte overflow".into()))?;
            if meta.len_bytes != expected_kp_bytes {
                candle_core::bail!(
                    "host MLA kpool bytes {} != expected {expected_kp_bytes}",
                    meta.len_bytes
                );
            }
            Some(meta)
        } else {
            None
        };
        match &h.blob.storage {
            HostStorage::Arena(buf_arc) => {
                let buf = buf_arc.lock().expect("arena buffer lock");
                buf.htod_range_async(lat_meta.offset, lat_meta.len_bytes, dst_lat, dma)?;
                if let Some(kp_meta) = kp_meta {
                    buf.htod_range_async(kp_meta.offset, kp_meta.len_bytes, dst_kp, dma)?;
                }
            }
            HostStorage::Cpu(bytes) => {
                let lat_slice = bytes
                    .get(lat_meta.offset..lat_meta.offset + lat_meta.len_bytes)
                    .ok_or_else(|| {
                        candle_core::Error::Msg("host MLA latent CPU buffer truncated".into())
                    })?;
                dma.htod_pageable(dst_lat, lat_slice)?;
                if let Some(kp_meta) = kp_meta {
                    let kp_slice = bytes
                        .get(kp_meta.offset..kp_meta.offset + kp_meta.len_bytes)
                        .ok_or_else(|| {
                            candle_core::Error::Msg("host MLA kpool CPU buffer truncated".into())
                        })?;
                    dma.htod_pageable(dst_kp, kp_slice)?;
                }
            }
        }
        Ok(())
    }

    #[cfg(feature = "v100")]
    #[allow(clippy::too_many_arguments)]
    fn enqueue_mla_span_dma(
        dma: &mut RawDmaStream,
        resident: &Resident<Arc<GpuMlaBlock>, HostMlaBlock>,
        mla_idx: usize,
        meta_base: usize,
        tok_offset: usize,
        expected_tokens: usize,
        dst_lat_base: u64,
        lat_row_bytes: usize,
        dst_kp_base: u64,
        kp_row_bytes: usize,
    ) -> Result<()> {
        let kpool_step = crate::v100::glm5_mla::KPOOL;
        let dst_lat = dst_lat_base + (tok_offset * lat_row_bytes) as u64;
        let dst_kp = dst_kp_base + ((tok_offset / kpool_step) * kp_row_bytes) as u64;
        match resident {
            Resident::Host(h) => Self::enqueue_host_mla_layer_dma(
                dma,
                h,
                mla_idx,
                meta_base,
                expected_tokens,
                dst_lat,
                lat_row_bytes,
                dst_kp,
                kp_row_bytes,
            )?,
            Resident::Gpu(g) => {
                let Some(MlaSpan::Latent { latent, kpool, .. }) = g.spans.get(mla_idx) else {
                    candle_core::bail!("expected latent GPU span");
                };
                let lat_bytes = expected_tokens * lat_row_bytes;
                let src_lat = tensor_device_ptr(latent)?;
                // Safety: both pointers live in valid GPU allocations ordered on dma.raw_stream().
                unsafe {
                    RawDmaStream::dtod_async(dst_lat, src_lat, lat_bytes, dma.raw_stream())?;
                }
                if let Some(kp) = kpool {
                    let pools = expected_tokens / kpool_step;
                    if pools > 0 {
                        let src_kp = tensor_device_ptr(kp)?;
                        // Safety: valid kpool GPU ranges ordered on dma.raw_stream().
                        unsafe {
                            RawDmaStream::dtod_async(
                                dst_kp,
                                src_kp,
                                pools * kp_row_bytes,
                                dma.raw_stream(),
                            )?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    pub fn kda_ckpt_codec(&self) -> KdaCkptCodec {
        self.cfg.kda_ckpt
    }

    pub fn has_prefix_match(&self, tokens: &[u32]) -> bool {
        self.is_enabled() && self.match_prefix_tree(tokens).is_some()
    }

    pub fn save_checkpoint(
        &mut self,
        tokens: &[u32],
        cache: &Glm5NextCache,
        exact_logits: Option<&Tensor>,
        has_exact_logits: bool,
    ) -> Result<()> {
        let pos = tokens.len();
        if pos == 0
            || !self.is_enabled()
            || (self.effective_gpu_budget() == 0 && self.effective_host_budget() == 0)
            || pos < self.cfg.min_prefix_tokens
            || cache.seqlen < pos
            || !self.can_capture_cache(cache, pos)
        {
            return Ok(());
        }

        let last_row_logits = match exact_logits {
            Some(l) if l.dims().len() == 3 && l.dim(1)? > 1 => {
                Some(l.narrow(1, l.dim(1)? - 1, 1)?)
            }
            _ => None,
        };
        let exact_logits = last_row_logits.as_ref().or(exact_logits);

        let demotions_before = self.stats.demotions;
        let mut clock = PhaseClock::start(&self.device);
        let save_res = self.save_checkpoint_inner(
            tokens,
            cache,
            exact_logits,
            has_exact_logits,
            KdaCaptureSource::Live,
        );
        let pinned = self.pinned_node.take();
        if let Err(err) = save_res {
            if let Some(nid) = pinned {
                self.prune_empty_ancestors(nid);
            }
            return Err(err);
        }
        let queued_ms = clock.lap_ms()?;

        let target = self.effective_gpu_budget();
        self.evict_gpu_to(target)?;
        self.evict_host_to(self.effective_host_budget());
        if self.stats.demotions > demotions_before {
            tracing::debug!(
                target: TRACE_TARGET,
                pos,
                demoted = self.stats.demotions - demotions_before,
                queued_ms,
                demote_ms = clock.lap_ms()?,
                rank = self.cfg.rank,
                gpu_mib = self.gpu_bytes / MIB,
                host_mib = self.host_bytes / MIB,
                "GLM-5.3 prefix cache demotion"
            );
        }
        Ok(())
    }

    pub fn save_mid_boundary_checkpoint(
        &mut self,
        tokens: &[u32],
        cache: &mut Glm5NextCache,
    ) -> Result<()> {
        let snaps = cache.take_mid_kda_checkpoints();
        let pos = tokens.len();
        if pos == 0
            || !pos.is_multiple_of(BLOCK_TOKENS)
            || !self.is_enabled()
            || (self.effective_gpu_budget() == 0 && self.effective_host_budget() == 0)
            || pos < self.cfg.min_prefix_tokens
            || cache.seqlen < pos
            || !self.can_capture_cache(cache, pos)
        {
            return Ok(());
        }
        let Some(snaps) = snaps else {
            return Ok(());
        };
        let save_res =
            self.save_checkpoint_inner(tokens, cache, None, false, KdaCaptureSource::Mid(snaps));
        let pinned = self.pinned_node.take();
        if let Err(err) = save_res {
            if let Some(nid) = pinned {
                self.prune_empty_ancestors(nid);
            }
            return Err(err);
        }
        let target = self.effective_gpu_budget();
        self.evict_gpu_to(target)?;
        self.evict_host_to(self.effective_host_budget());
        Ok(())
    }

    fn save_checkpoint_inner(
        &mut self,
        tokens: &[u32],
        cache: &Glm5NextCache,
        exact_logits: Option<&Tensor>,
        has_exact_logits: bool,
        kda_source: KdaCaptureSource,
    ) -> Result<()> {
        let mut kda_source = Some(kda_source);
        let pos = tokens.len();
        let gpu_budget = self.effective_gpu_budget();
        let host_budget = self.effective_host_budget();
        if gpu_budget == 0 && host_budget == 0 {
            return Ok(());
        }
        #[cfg(feature = "v100")]
        let direct_host_mode = self.device.is_cuda()
            && self.profile.latent_mode
            && gpu_budget == 0
            && host_budget >= self.profile.prefix_mla_block_host_bytes();
        #[cfg(feature = "v100")]
        if self.device.is_cuda() && self.profile.latent_mode && gpu_budget == 0 && !direct_host_mode
        {
            return Ok(());
        }

        let tick = self.next_tick();
        let full_blocks = pos / BLOCK_TOKENS;
        let rem_start = full_blocks * BLOCK_TOKENS;
        let rem_tokens = &tokens[rem_start..];
        let mut cur = 0usize;
        self.nodes[0].as_mut().expect("root").last_access = tick;
        self.pinned_node = Some(0);

        for b in 0..full_blocks {
            let start = b * BLOCK_TOKENS;
            let block_slice = &tokens[start..start + BLOCK_TOKENS];
            if let Some(existing_id) = self.find_child(cur, block_slice) {
                cur = existing_id;
                if let Some(node) = self.nodes[cur].as_mut() {
                    node.last_access = tick;
                }
                self.pinned_node = Some(cur);
            } else {
                #[cfg(feature = "v100")]
                if direct_host_mode {
                    if let Some(host_block) = self.capture_host_mla_span_direct_cuda(
                        cache,
                        HostMlaSpanCapture {
                            start,
                            len: BLOCK_TOKENS,
                            allow_shard: true,
                            for_hibernate: false,
                        },
                    )? {
                        let accounted = host_block.accounted_bytes;
                        let edge_hash = hash_tokens(block_slice);
                        let new_id = self.alloc_node(BlockNode {
                            parent: Some((cur, edge_hash)),
                            depth: b + 1,
                            tokens: block_slice.to_vec(),
                            children: HashMap::new(),
                            mla: Some(Resident::Host(host_block)),
                            boundary: None,
                            tails: Vec::new(),
                            last_access: tick,
                        });
                        self.host_bytes += accounted;
                        self.stats.demotions += 1;
                        self.nodes[cur]
                            .as_mut()
                            .expect("parent node")
                            .children
                            .entry(edge_hash)
                            .or_default()
                            .push(new_id);
                        cur = new_id;
                        self.pinned_node = Some(cur);

                        if b + 1 == full_blocks && rem_tokens.is_empty() {
                            let Some(source) = kda_source.take() else {
                                return Ok(());
                            };
                            if let Some(host_ckpt) = self.capture_host_checkpoint_direct_cuda(
                                cache,
                                exact_logits,
                                has_exact_logits,
                                source,
                            )? {
                                self.attach_host_boundary(cur, host_ckpt, tick);
                            }
                        }
                        self.evict_host_to(self.effective_host_budget());
                        continue;
                    }
                }

                let Some(gpu_block) = self.capture_gpu_mla_span(cache, start, BLOCK_TOKENS)? else {
                    return Ok(());
                };
                let edge_hash = hash_tokens(block_slice);
                let new_id = self.alloc_node(BlockNode {
                    parent: Some((cur, edge_hash)),
                    depth: b + 1,
                    tokens: block_slice.to_vec(),
                    children: HashMap::new(),
                    mla: Some(Resident::Gpu(Arc::new(gpu_block))),
                    boundary: None,
                    tails: Vec::new(),
                    last_access: tick,
                });
                self.gpu_bytes += self.profile.mla_block_gpu_bytes();
                self.nodes[cur]
                    .as_mut()
                    .expect("parent node")
                    .children
                    .entry(edge_hash)
                    .or_default()
                    .push(new_id);
                cur = new_id;
                self.pinned_node = Some(cur);
            }

            if b + 1 == full_blocks && rem_tokens.is_empty() {
                if let Some(existing) = self.nodes[cur]
                    .as_mut()
                    .and_then(|n| n.boundary.as_mut())
                    .filter(|e| e.has_exact_logits || !has_exact_logits)
                {
                    existing.last_access = tick;
                    continue;
                }
                let Some(source) = kda_source.take() else {
                    return Ok(());
                };
                #[cfg(feature = "v100")]
                if direct_host_mode {
                    if let Some(host_ckpt) = self.capture_host_checkpoint_direct_cuda(
                        cache,
                        exact_logits,
                        has_exact_logits,
                        source,
                    )? {
                        self.attach_host_boundary(cur, host_ckpt, tick);
                        self.evict_host_to(self.effective_host_budget());
                        continue;
                    }
                    return Ok(());
                }
                let Some(ckpt) =
                    self.capture_gpu_checkpoint(cache, exact_logits, has_exact_logits, source)?
                else {
                    return Ok(());
                };
                self.attach_boundary(cur, Arc::new(ckpt), tick);
            }

            let target = self.effective_gpu_budget();
            if self.gpu_bytes > target {
                self.evict_gpu_to(target)?;
                self.evict_host_to(self.effective_host_budget());
            }
        }

        if !rem_tokens.is_empty() {
            let tail_hash = hash_tokens(rem_tokens);
            if let Some(existing) = self.nodes[cur]
                .as_mut()
                .and_then(|n| {
                    n.tails
                        .iter_mut()
                        .find(|t| t.hash == tail_hash && t.tokens == rem_tokens)
                })
                .filter(|t| t.ckpt.has_exact_logits || !has_exact_logits)
            {
                existing.ckpt.last_access = tick;
                return Ok(());
            }
            #[cfg(feature = "v100")]
            if direct_host_mode {
                let need_tail_host = self.profile.mla_span_gpu_bytes(rem_tokens.len())
                    + self.profile.checkpoint_bytes(has_exact_logits);
                if self.effective_host_budget() >= need_tail_host {
                    if let (Some(host_tail_mla), Some(host_ckpt)) = (
                        self.capture_host_mla_span_direct_cuda(
                            cache,
                            HostMlaSpanCapture {
                                start: rem_start,
                                len: rem_tokens.len(),
                                allow_shard: false,
                                for_hibernate: false,
                            },
                        )?,
                        self.capture_host_checkpoint_direct_cuda(
                            cache,
                            exact_logits,
                            has_exact_logits,
                            KdaCaptureSource::Live,
                        )?,
                    ) {
                        self.attach_host_tail(cur, rem_tokens, host_tail_mla, host_ckpt, tick);
                        self.evict_host_to(self.effective_host_budget());
                        return Ok(());
                    }
                }
            }

            let Some(ckpt) = self.capture_gpu_checkpoint(
                cache,
                exact_logits,
                has_exact_logits,
                KdaCaptureSource::Live,
            )?
            else {
                return Ok(());
            };
            let Some(tail_mla) = self.capture_gpu_mla_span(cache, rem_start, rem_tokens.len())?
            else {
                return Ok(());
            };
            self.attach_tail(cur, rem_tokens, Arc::new(tail_mla), Arc::new(ckpt), tick);
        }
        Ok(())
    }

    #[cfg(feature = "v100")]
    fn capture_host_mla_span_direct_cuda(
        &self,
        cache: &Glm5NextCache,
        spec: HostMlaSpanCapture,
    ) -> Result<Option<HostMlaBlock>> {
        let HostMlaSpanCapture {
            start,
            len,
            allow_shard,
            for_hibernate,
        } = spec;
        let kpool_step = crate::v100::glm5_mla::KPOOL;
        if len == 0 || !start.is_multiple_of(kpool_step) {
            return Ok(None);
        }
        let tp = self.profile.tp_size;
        let rank = self.cfg.rank;
        let do_shard = allow_shard
            && self.profile.should_shard_latent(for_hibernate)
            && len.is_multiple_of(tp)
            && (len / kpool_step).is_multiple_of(tp);

        let mut kinds = Vec::new();
        let mut metas = Vec::new();
        let mut sources: Vec<(u64, usize, usize)> = Vec::new();
        let mut keep_tensors: Vec<Tensor> = Vec::new();
        let mut total_bytes = 0usize;

        for layer in &cache.layers {
            let Glm5NextLayerCache::Mla(mla) = layer else {
                continue;
            };
            let Some(store) = clone_latent_store(mla) else {
                return Ok(None);
            };
            if store.batch() != 1 || start + len > mla.seqlen() {
                return Ok(None);
            }
            let lat_tensor = store.latent();
            let lat_width = lat_tensor.dim(2)?;
            let lat_elem = lat_tensor.dtype().size_in_bytes();
            let lat_row_bytes = lat_width * lat_elem;
            let (lat_tok_start, lat_tok_len) = if do_shard {
                let part = len / tp;
                (start + rank * part, part)
            } else {
                (start, len)
            };
            let lat_bytes = lat_tok_len * lat_row_bytes;
            let (meta_dtype, meta_dims, u8_as_u32_width) = if do_shard
                && lat_tensor.dtype() == DType::U8
                && lat_width.is_multiple_of(U32_BYTES)
            {
                (
                    DType::U32,
                    vec![lat_tok_len, lat_width / U32_BYTES],
                    Some(lat_width),
                )
            } else {
                (lat_tensor.dtype(), vec![1, lat_tok_len, lat_width], None)
            };
            let lat_ptr = tensor_device_ptr(lat_tensor)? + (lat_tok_start * lat_row_bytes) as u64;
            metas.push(TensorMeta {
                offset: total_bytes,
                len_bytes: lat_bytes,
                dtype: meta_dtype,
                dims: meta_dims,
            });
            sources.push((lat_ptr, total_bytes, lat_bytes));
            keep_tensors.push(lat_tensor.clone());
            total_bytes += lat_bytes;

            let total_pools = len / kpool_step;
            let has_kpool = total_pools > 0;
            if has_kpool {
                let kp_tensor = store.kpool();
                let kp_width = kp_tensor.dim(2)?;
                let kp_row_bytes = kp_width * kp_tensor.dtype().size_in_bytes();
                let base_pool = start / kpool_step;
                let (kp_start, kp_len) = if do_shard {
                    let part = total_pools / tp;
                    (base_pool + rank * part, part)
                } else {
                    (base_pool, total_pools)
                };
                let kp_bytes = kp_len * kp_row_bytes;
                let kp_ptr = tensor_device_ptr(kp_tensor)? + (kp_start * kp_row_bytes) as u64;
                metas.push(TensorMeta {
                    offset: total_bytes,
                    len_bytes: kp_bytes,
                    dtype: kp_tensor.dtype(),
                    dims: vec![1, kp_len, kp_width],
                });
                sources.push((kp_ptr, total_bytes, kp_bytes));
                keep_tensors.push(kp_tensor.clone());
                total_bytes += kp_bytes;
            }
            kinds.push(HostSpanKind::Latent {
                format: store.format(),
                has_kpool,
                u8_as_u32_width,
            });
        }

        let arena_buf = self.xfer.with_cuda(&self.device, |state| {
            while let Some((seq, _)) = state.pending_src_keeps.front() {
                if state.dma.is_ticket_complete(*seq)? {
                    state.pending_src_keeps.pop_front();
                } else {
                    break;
                }
            }
            let mut buf = OwnedArenaBuffer::allocate(&state.arena, total_bytes, true)?;
            if !sources.is_empty() {
                state.dma.wait_compute(&self.device)?;
                buf.dtoh_ranges_async(&sources, &mut state.dma)?;
                let seq = buf.pending_dtoh_seq();
                if for_hibernate {
                    state.dma.make_compute_wait(&self.device)?;
                } else {
                    state.dma.record_xfer_done()?;
                    if seq > 0 && !keep_tensors.is_empty() {
                        state.pending_src_keeps.push_back((seq, keep_tensors));
                    }
                }
            }
            Ok(buf)
        })?;

        let accounted_bytes = if len == BLOCK_TOKENS {
            if do_shard {
                self.profile.mla_block_gpu_bytes() / tp
            } else {
                self.profile.mla_block_gpu_bytes()
            }
        } else {
            self.profile.mla_span_gpu_bytes(len)
        };

        Ok(Some(HostMlaBlock {
            kinds,
            sharded: do_shard,
            accounted_bytes,
            blob: HostBlob {
                metas,
                total_bytes,
                storage: HostStorage::Arena(Arc::new(Mutex::new(arena_buf))),
            },
        }))
    }

    #[cfg(feature = "v100")]
    fn capture_host_checkpoint_direct_cuda(
        &self,
        cache: &Glm5NextCache,
        exact_logits: Option<&Tensor>,
        has_exact_logits: bool,
        kda_source: KdaCaptureSource,
    ) -> Result<Option<HostCheckpoint>> {
        let mut metas = Vec::new();
        let mut sources: Vec<(Tensor, usize, usize)> = Vec::new();
        let mut ring_kinds = Vec::new();
        let mut kda_heads = Vec::new();
        let mut total_bytes = 0usize;
        let mut mid_iter = match kda_source {
            KdaCaptureSource::Mid(snaps) => Some(snaps.into_iter()),
            KdaCaptureSource::Live => None,
        };
        let is_mid = mid_iter.is_some();

        for layer in &cache.layers {
            let Glm5NextLayerCache::Kda(k) = layer else {
                continue;
            };
            if let Some(iter) = &mut mid_iter {
                let Some(snap) = iter.next() else {
                    return Ok(None);
                };
                for t in [snap.conv_q, snap.conv_k, snap.conv_v, snap.recurrent_state] {
                    let c = if t.is_contiguous() {
                        t
                    } else {
                        t.contiguous()?
                    };
                    let len_bytes = c.elem_count() * c.dtype().size_in_bytes();
                    metas.push(TensorMeta {
                        offset: total_bytes,
                        len_bytes,
                        dtype: c.dtype(),
                        dims: c.dims().to_vec(),
                    });
                    sources.push((c, total_bytes, len_bytes));
                    total_bytes += len_bytes;
                }
                kda_heads.push(snap.heads);
                continue;
            }
            let (Some(q), Some(ck), Some(v), Some(r)) =
                (&k.conv_q, &k.conv_k, &k.conv_v, &k.recurrent_state)
            else {
                return Ok(None);
            };
            if q.dim(0)? != 1 || r.dim(0)? != 1 {
                return Ok(None);
            }
            let (_, heads, v_dim, k_dim) = r.dims4()?;
            for t in [q, ck, v] {
                let c = if t.is_contiguous() {
                    t.clone()
                } else {
                    t.contiguous()?
                };
                let len_bytes = c.elem_count() * c.dtype().size_in_bytes();
                metas.push(TensorMeta {
                    offset: total_bytes,
                    len_bytes,
                    dtype: c.dtype(),
                    dims: c.dims().to_vec(),
                });
                sources.push((c, total_bytes, len_bytes));
                total_bytes += len_bytes;
            }

            if k.leapquant_active {
                if let (Some(win), Some(live)) = (&k.leapquant, k.live_state()) {
                    win.flush_if_nonempty(&live)?;
                }
            }
            let r_contig = if r.is_contiguous() {
                r.clone()
            } else {
                r.contiguous()?
            };
            let can_r4i8 = self.cfg.kda_ckpt == KdaCkptCodec::R4i8
                && v_dim == LEAPQUANT_DIM
                && k_dim == LEAPQUANT_DIM;
            if k.leapquant_active {
                if can_r4i8 {
                    let len_bytes = heads * LEAPQUANT_HEAD_BYTES;
                    metas.push(TensorMeta {
                        offset: total_bytes,
                        len_bytes,
                        dtype: DType::U8,
                        dims: vec![1, len_bytes],
                    });
                    sources.push((r_contig, total_bytes, len_bytes));
                    total_bytes += len_bytes;
                } else {
                    // Safety: filled by unpack_ckpt_raw_cuda on compute_stream before stage copy.
                    let unpacked = unsafe {
                        Tensor::empty((1, heads, v_dim, k_dim), DType::F32, &self.device)?
                    };
                    crate::v100::glm5_kda_leapquant::unpack_ckpt_raw_cuda(
                        tensor_device_ptr(&r_contig)?,
                        tensor_device_ptr(&unpacked)?,
                        heads,
                        &self.device,
                    )?;
                    let len_bytes = unpacked.elem_count() * DType::F32.size_in_bytes();
                    metas.push(TensorMeta {
                        offset: total_bytes,
                        len_bytes,
                        dtype: DType::F32,
                        dims: unpacked.dims().to_vec(),
                    });
                    sources.push((unpacked, total_bytes, len_bytes));
                    total_bytes += len_bytes;
                }
            } else if can_r4i8 {
                let packed = crate::v100::glm5_kda_leapquant::pack_ckpt_cuda(&r_contig)?;
                let len_bytes = heads * LEAPQUANT_HEAD_BYTES;
                metas.push(TensorMeta {
                    offset: total_bytes,
                    len_bytes,
                    dtype: DType::U8,
                    dims: vec![1, len_bytes],
                });
                sources.push((packed, total_bytes, len_bytes));
                total_bytes += len_bytes;
            } else {
                let len_bytes = r_contig.elem_count() * r_contig.dtype().size_in_bytes();
                metas.push(TensorMeta {
                    offset: total_bytes,
                    len_bytes,
                    dtype: r_contig.dtype(),
                    dims: r_contig.dims().to_vec(),
                });
                sources.push((r_contig, total_bytes, len_bytes));
                total_bytes += len_bytes;
            }
            kda_heads.push(heads);
        }
        if mid_iter.as_mut().is_some_and(|it| it.next().is_some()) {
            return Ok(None);
        }

        for layer in &cache.layers {
            let Glm5NextLayerCache::Mla(m) = layer else {
                continue;
            };
            let Some(store) = clone_latent_store(m) else {
                return Ok(None);
            };
            if store.batch() != 1 {
                return Ok(None);
            }
            let ring = if is_mid {
                let r = store.ring();
                Tensor::zeros(r.dims(), r.dtype(), r.device())?
            } else {
                store.ring().clone()
            };
            let len_bytes = ring.elem_count() * ring.dtype().size_in_bytes();
            metas.push(TensorMeta {
                offset: total_bytes,
                len_bytes,
                dtype: ring.dtype(),
                dims: ring.dims().to_vec(),
            });
            sources.push((ring, total_bytes, len_bytes));
            total_bytes += len_bytes;
            ring_kinds.push(HostRingKind::Latent);
        }

        let mut stored_logits = false;
        if let (true, Some(l)) = (has_exact_logits, exact_logits) {
            let l16 = if l.dtype() == DType::F16 && l.is_contiguous() {
                l.clone()
            } else {
                l.to_dtype(DType::F16)?.contiguous()?
            };
            let len_bytes = l16.elem_count() * l16.dtype().size_in_bytes();
            metas.push(TensorMeta {
                offset: total_bytes,
                len_bytes,
                dtype: l16.dtype(),
                dims: l16.dims().to_vec(),
            });
            sources.push((l16, total_bytes, len_bytes));
            total_bytes += len_bytes;
            stored_logits = true;
        }

        let arena_buf = self.xfer.with_cuda(&self.device, |state| {
            let mut buf = OwnedArenaBuffer::allocate(&state.arena, total_bytes, true)?;
            if total_bytes > 0 {
                state.dma.bind()?;
                let compute_stream = compute_cu_stream(&self.device)?;
                let slot = state.next_kda_stage(&self.device, total_bytes)?;
                let stage = state.kda_stages[slot]
                    .as_ref()
                    .expect("kda_stage initialized");
                stage.stage_free.wait_on(compute_stream)?;
                let stage_ptr = tensor_device_ptr(&stage.storage)?;
                for (src_t, off, len) in &sources {
                    if *len > 0 {
                        let src_ptr = tensor_device_ptr(src_t)?;
                        // Safety: stage_free ensured prior xfer_stream read completed; src_t lives across queueing.
                        unsafe {
                            RawDmaStream::dtod_async(
                                stage_ptr + *off as u64,
                                src_ptr,
                                *len,
                                compute_stream,
                            )?;
                        }
                    }
                }
                state.dma.wait_compute(&self.device)?;
                buf.dtoh_range_async(0, total_bytes, stage_ptr, &mut state.dma)?;
                let stage = state.kda_stages[slot]
                    .as_ref()
                    .expect("kda_stage initialized");
                stage.stage_free.record(state.dma.raw_stream())?;
                let seq = state.dma.record_completion_ticket()?;
                buf.set_pending_dtoh_seq(seq);
            }
            Ok(buf)
        })?;
        drop(sources);

        let host = HostCheckpoint {
            kda_heads,
            ring_kinds,
            stored_logits,
            has_exact_logits,
            blob: HostBlob {
                metas,
                total_bytes,
                storage: HostStorage::Arena(Arc::new(Mutex::new(arena_buf))),
            },
        };
        debug_assert!(host.parse_layout().is_ok());
        Ok(Some(host))
    }

    #[cfg(feature = "v100")]
    fn attach_host_boundary(&mut self, node_id: usize, ckpt: HostCheckpoint, tick: u64) {
        let has_exact_logits = ckpt.has_exact_logits;
        let new_bytes = self.profile.checkpoint_bytes(has_exact_logits);
        let node = self.nodes[node_id].as_mut().expect("boundary node");
        if let Some(existing) = &mut node.boundary {
            if existing.has_exact_logits && !has_exact_logits {
                existing.last_access = tick;
                return;
            }
            let old_bytes = self.profile.checkpoint_bytes(existing.has_exact_logits);
            match &existing.state {
                Resident::Gpu(_) => self.gpu_bytes = self.gpu_bytes.saturating_sub(old_bytes),
                Resident::Host(_) => self.host_bytes = self.host_bytes.saturating_sub(old_bytes),
            }
            *existing = CheckpointEntry {
                state: Resident::Host(ckpt),
                has_exact_logits,
                last_access: tick,
            };
        } else {
            node.boundary = Some(CheckpointEntry {
                state: Resident::Host(ckpt),
                has_exact_logits,
                last_access: tick,
            });
        }
        self.host_bytes += new_bytes;
        self.stats.checkpoints_saved += 1;
        self.stats.demotions += 1;
    }

    #[cfg(feature = "v100")]
    fn attach_host_tail(
        &mut self,
        node_id: usize,
        rem_tokens: &[u32],
        tail_mla: HostMlaBlock,
        ckpt: HostCheckpoint,
        tick: u64,
    ) {
        let has_exact_logits = ckpt.has_exact_logits;
        let tail_hash = hash_tokens(rem_tokens);
        let tail_mla_bytes = tail_mla.accounted_bytes;
        let new_ckpt_bytes = self.profile.checkpoint_bytes(has_exact_logits);
        let node = self.nodes[node_id].as_mut().expect("tail parent node");
        if let Some(existing) = node
            .tails
            .iter_mut()
            .find(|t| t.hash == tail_hash && t.tokens == rem_tokens)
        {
            if existing.ckpt.has_exact_logits && !has_exact_logits {
                existing.ckpt.last_access = tick;
                return;
            }
            match &existing.mla {
                Resident::Gpu(_) => {
                    self.gpu_bytes = self
                        .gpu_bytes
                        .saturating_sub(self.profile.mla_span_gpu_bytes(rem_tokens.len()));
                }
                Resident::Host(h) => {
                    self.host_bytes = self.host_bytes.saturating_sub(h.accounted_bytes);
                }
            }
            let old_ckpt_bytes = self
                .profile
                .checkpoint_bytes(existing.ckpt.has_exact_logits);
            match &existing.ckpt.state {
                Resident::Gpu(_) => self.gpu_bytes = self.gpu_bytes.saturating_sub(old_ckpt_bytes),
                Resident::Host(_) => {
                    self.host_bytes = self.host_bytes.saturating_sub(old_ckpt_bytes);
                }
            }
            existing.mla = Resident::Host(tail_mla);
            existing.ckpt = CheckpointEntry {
                state: Resident::Host(ckpt),
                has_exact_logits,
                last_access: tick,
            };
        } else {
            node.tails.push(TailEntry {
                tokens: rem_tokens.to_vec(),
                hash: tail_hash,
                mla: Resident::Host(tail_mla),
                ckpt: CheckpointEntry {
                    state: Resident::Host(ckpt),
                    has_exact_logits,
                    last_access: tick,
                },
            });
        }
        self.host_bytes += tail_mla_bytes + new_ckpt_bytes;
        self.stats.checkpoints_saved += 1;
        self.stats.demotions += 1;
    }

    fn attach_boundary(&mut self, node_id: usize, ckpt: Arc<GpuCheckpoint>, tick: u64) {
        let has_exact_logits = ckpt.has_exact_logits;
        let new_bytes = self.profile.checkpoint_bytes(has_exact_logits);
        let node = self.nodes[node_id].as_mut().expect("boundary node");
        if let Some(existing) = &mut node.boundary {
            if existing.has_exact_logits && !has_exact_logits {
                existing.last_access = tick;
                return;
            }
            let old_bytes = self.profile.checkpoint_bytes(existing.has_exact_logits);
            match &existing.state {
                Resident::Gpu(_) => self.gpu_bytes = self.gpu_bytes.saturating_sub(old_bytes),
                Resident::Host(_) => self.host_bytes = self.host_bytes.saturating_sub(old_bytes),
            }
            *existing = CheckpointEntry {
                state: Resident::Gpu(ckpt),
                has_exact_logits,
                last_access: tick,
            };
        } else {
            node.boundary = Some(CheckpointEntry {
                state: Resident::Gpu(ckpt),
                has_exact_logits,
                last_access: tick,
            });
        }
        self.gpu_bytes += new_bytes;
        self.stats.checkpoints_saved += 1;
    }

    fn attach_tail(
        &mut self,
        node_id: usize,
        rem_tokens: &[u32],
        tail_mla: Arc<GpuMlaBlock>,
        ckpt: Arc<GpuCheckpoint>,
        tick: u64,
    ) {
        let has_exact_logits = ckpt.has_exact_logits;
        let tail_hash = hash_tokens(rem_tokens);
        let tail_mla_bytes = self.profile.mla_span_gpu_bytes(rem_tokens.len());
        let new_ckpt_bytes = self.profile.checkpoint_bytes(has_exact_logits);
        let node = self.nodes[node_id].as_mut().expect("tail parent node");
        if let Some(existing) = node
            .tails
            .iter_mut()
            .find(|t| t.hash == tail_hash && t.tokens == rem_tokens)
        {
            if existing.ckpt.has_exact_logits && !has_exact_logits {
                existing.ckpt.last_access = tick;
                return;
            }
            match &existing.mla {
                Resident::Gpu(_) => {
                    self.gpu_bytes = self.gpu_bytes.saturating_sub(tail_mla_bytes);
                }
                Resident::Host(h) => {
                    self.host_bytes = self.host_bytes.saturating_sub(h.accounted_bytes);
                }
            }
            let old_ckpt_bytes = self
                .profile
                .checkpoint_bytes(existing.ckpt.has_exact_logits);
            match &existing.ckpt.state {
                Resident::Gpu(_) => self.gpu_bytes = self.gpu_bytes.saturating_sub(old_ckpt_bytes),
                Resident::Host(_) => {
                    self.host_bytes = self.host_bytes.saturating_sub(old_ckpt_bytes);
                }
            }
            existing.mla = Resident::Gpu(tail_mla);
            existing.ckpt = CheckpointEntry {
                state: Resident::Gpu(ckpt),
                has_exact_logits,
                last_access: tick,
            };
        } else {
            node.tails.push(TailEntry {
                tokens: rem_tokens.to_vec(),
                hash: tail_hash,
                mla: Resident::Gpu(tail_mla),
                ckpt: CheckpointEntry {
                    state: Resident::Gpu(ckpt),
                    has_exact_logits,
                    last_access: tick,
                },
            });
        }
        self.gpu_bytes += tail_mla_bytes + new_ckpt_bytes;
        self.stats.checkpoints_saved += 1;
    }

    pub fn hibernate_active_cache(&mut self, cache: &Glm5NextCache) -> Result<HibernatedSlot> {
        let seqlen = cache.seqlen;
        if seqlen == 0 {
            return Ok(HibernatedSlot {
                seqlen: 0,
                host_bytes: 0,
                full_blocks: Vec::new(),
                tail_mla: None,
                ckpt: None,
            });
        }

        let full_count = seqlen / BLOCK_TOKENS;
        let tail_start = full_count * BLOCK_TOKENS;
        let tail_len = seqlen - tail_start;
        let est_bytes = full_count * self.profile.hibernate_mla_block_host_bytes()
            + self.profile.mla_span_gpu_bytes(tail_len)
            + self.profile.checkpoint_bytes(false);
        if self.host_bytes + self.swap_host_bytes + est_bytes > self.host_budget {
            let keep = self
                .host_budget
                .saturating_sub(self.swap_host_bytes.saturating_add(est_bytes));
            self.evict_host_to(keep);
        }

        #[cfg(feature = "v100")]
        if self.device.is_cuda()
            && self.profile.latent_mode
            && cache.layers.iter().all(|l| match l {
                Glm5NextLayerCache::Mla(m) => m.uses_latent_store(),
                Glm5NextLayerCache::Kda(_) => true,
            })
        {
            if let Some(hib) = self.hibernate_active_cache_direct_cuda(
                cache, seqlen, full_count, tail_start, tail_len,
            )? {
                return Ok(hib);
            }
        }

        let mut total_bytes = 0usize;
        let mut full_blocks = Vec::with_capacity(full_count);
        for b in 0..full_count {
            let start = b * BLOCK_TOKENS;
            let gpu_blk = self
                .capture_gpu_mla_span(cache, start, BLOCK_TOKENS)?
                .ok_or_else(|| {
                    candle_core::Error::Msg("failed to capture full MLA block for hibernate".into())
                })?;
            let host_blk = self.mla_block_to_host(&gpu_blk, true, true)?;
            total_bytes += host_blk.accounted_bytes;
            full_blocks.push(host_blk);
        }

        let tail_mla = if tail_len > 0 {
            let gpu_tail = self
                .capture_gpu_mla_span(cache, tail_start, tail_len)?
                .ok_or_else(|| {
                    candle_core::Error::Msg("failed to capture tail MLA span for hibernate".into())
                })?;
            let host_tail = self.mla_block_to_host(&gpu_tail, false, true)?;
            total_bytes += host_tail.accounted_bytes;
            Some(host_tail)
        } else {
            None
        };

        let gpu_ckpt = self
            .capture_gpu_checkpoint(cache, None, false, KdaCaptureSource::Live)?
            .ok_or_else(|| {
                candle_core::Error::Msg("failed to capture layer checkpoint for hibernate".into())
            })?;
        let host_ckpt = self.checkpoint_to_host(&gpu_ckpt)?;
        total_bytes += self.profile.checkpoint_bytes(false);

        if self.host_bytes + self.swap_host_bytes + total_bytes > self.host_budget {
            let keep = self
                .host_budget
                .saturating_sub(self.swap_host_bytes.saturating_add(total_bytes));
            self.evict_host_to(keep);
        }
        self.swap_host_bytes += total_bytes;

        Ok(HibernatedSlot {
            seqlen,
            host_bytes: total_bytes,
            full_blocks,
            tail_mla,
            ckpt: Some(host_ckpt),
        })
    }

    #[cfg(feature = "v100")]
    fn hibernate_active_cache_direct_cuda(
        &mut self,
        cache: &Glm5NextCache,
        seqlen: usize,
        full_count: usize,
        tail_start: usize,
        tail_len: usize,
    ) -> Result<Option<HibernatedSlot>> {
        let mut total_bytes = 0usize;
        let mut full_blocks = Vec::with_capacity(full_count);
        let mut queued_dtoh = false;
        let finish_wait = |this: &Self, queued: bool| {
            if queued {
                let _ = this.xfer.with_cuda(&this.device, |state| {
                    state.dma.make_compute_wait(&this.device)
                });
            }
        };
        for b in 0..full_count {
            let res = self.capture_host_mla_span_direct_cuda(
                cache,
                HostMlaSpanCapture {
                    start: b * BLOCK_TOKENS,
                    len: BLOCK_TOKENS,
                    allow_shard: true,
                    for_hibernate: true,
                },
            );
            let host_blk = match res {
                Ok(Some(h)) => {
                    queued_dtoh = true;
                    h
                }
                Ok(None) => {
                    finish_wait(self, queued_dtoh);
                    return Ok(None);
                }
                Err(err) => {
                    finish_wait(self, queued_dtoh);
                    return Err(err);
                }
            };
            total_bytes += host_blk.accounted_bytes;
            full_blocks.push(host_blk);
        }
        let tail_mla = if tail_len > 0 {
            let res = self.capture_host_mla_span_direct_cuda(
                cache,
                HostMlaSpanCapture {
                    start: tail_start,
                    len: tail_len,
                    allow_shard: false,
                    for_hibernate: true,
                },
            );
            let host_tail = match res {
                Ok(Some(h)) => {
                    queued_dtoh = true;
                    h
                }
                Ok(None) => {
                    finish_wait(self, queued_dtoh);
                    return Ok(None);
                }
                Err(err) => {
                    finish_wait(self, queued_dtoh);
                    return Err(err);
                }
            };
            total_bytes += host_tail.accounted_bytes;
            Some(host_tail)
        } else {
            None
        };
        let host_ckpt = match self.capture_host_checkpoint_direct_cuda(
            cache,
            None,
            false,
            KdaCaptureSource::Live,
        ) {
            Ok(Some(c)) => c,
            Ok(None) => {
                finish_wait(self, queued_dtoh);
                return Ok(None);
            }
            Err(err) => {
                finish_wait(self, queued_dtoh);
                return Err(err);
            }
        };
        total_bytes += self.profile.checkpoint_bytes(false);

        // Ensure compute_stream will not overwrite cache buffers for a new slot until all hibernate DtoH copies finish.
        self.xfer.with_cuda(&self.device, |state| {
            state.dma.make_compute_wait(&self.device)
        })?;

        if self.host_bytes + self.swap_host_bytes + total_bytes > self.host_budget {
            let keep = self
                .host_budget
                .saturating_sub(self.swap_host_bytes.saturating_add(total_bytes));
            self.evict_host_to(keep);
        }
        self.swap_host_bytes += total_bytes;

        Ok(Some(HibernatedSlot {
            seqlen,
            host_bytes: total_bytes,
            full_blocks,
            tail_mla,
            ckpt: Some(host_ckpt),
        }))
    }

    pub fn resume_hibernated_cache(
        &mut self,
        hib: HibernatedSlot,
        target_capacity: usize,
        cache: &mut Glm5NextCache,
    ) -> Result<()> {
        self.swap_host_bytes = self.swap_host_bytes.saturating_sub(hib.host_bytes);
        if hib.seqlen == 0 {
            let buffers = cache.state_buffers();
            cache.recycle()?;
            if target_capacity > cache.mla_capacity() {
                cache.grow(target_capacity)?;
            }
            let in_place = cache.state_buffers() == buffers;
            return cache.on_state_restored(in_place);
        }

        let buffers = cache.state_buffers();
        let need = target_capacity.max(hib.seqlen);
        if need > cache.mla_capacity() {
            cache.recycle()?;
            cache.grow(need)?;
        }

        let host_ckpt = hib.ckpt.as_ref().ok_or_else(|| {
            candle_core::Error::Msg("hibernated slot missing layer checkpoint".into())
        })?;

        #[cfg(feature = "cuda")]
        if self.device.is_cuda() {
            let _ = self
                .restore_host_checkpoint_inplace_cuda(host_ckpt, hib.seqlen, need, false, cache)?;
        } else {
            let gpu_ckpt = self.checkpoint_from_host(host_ckpt)?;
            self.prepare_cache_restore(cache, &gpu_ckpt, hib.seqlen, need)?;
        }
        #[cfg(not(feature = "cuda"))]
        {
            let gpu_ckpt = self.checkpoint_from_host(host_ckpt)?;
            self.prepare_cache_restore(cache, &gpu_ckpt, hib.seqlen, need)?;
        }

        #[cfg(feature = "v100")]
        if self.device.is_cuda()
            && self.profile.latent_mode
            && hib
                .full_blocks
                .iter()
                .all(HostMlaBlock::is_unsharded_latent)
            && hib
                .tail_mla
                .as_ref()
                .is_none_or(HostMlaBlock::is_unsharded_latent)
            && cache.layers.iter().all(|l| match l {
                Glm5NextLayerCache::Mla(m) => m.uses_latent_store(),
                Glm5NextLayerCache::Kda(_) => true,
            })
        {
            self.resume_hibernated_mla_direct_cuda(&hib, cache)?;
            let in_place = cache.state_buffers() == buffers;
            return cache.on_state_restored(in_place);
        }

        let mut offset = 0usize;
        for window in hib.full_blocks.chunks(RESTORE_STREAM_WINDOW_BLOCKS) {
            let mut at = 0usize;
            while at < window.len() {
                let run = Self::slice_host_run_len(&window[at..]);
                if run >= HOST_RUN_MIN_BLOCKS {
                    let hosts = window[at..at + run].iter().collect::<Vec<_>>();
                    let temp_blk = self.mla_run_from_host(&hosts)?;
                    self.write_mla_block_at(cache, offset, run * BLOCK_TOKENS, &temp_blk)?;
                    offset += run * BLOCK_TOKENS;
                    at += run;
                } else {
                    let temp_blk = self.mla_block_from_host(&window[at])?;
                    self.write_mla_block_at(cache, offset, BLOCK_TOKENS, &temp_blk)?;
                    offset += BLOCK_TOKENS;
                    at += 1;
                }
            }
        }

        if let Some(host_tail) = &hib.tail_mla {
            let tail_len = hib.seqlen - offset;
            let temp_tail = self.mla_block_from_host(host_tail)?;
            self.write_mla_block_at(cache, offset, tail_len, &temp_tail)?;
            offset += tail_len;
        }
        if offset != hib.seqlen {
            candle_core::bail!(
                "resumed hibernated length {offset} does not match slot seqlen {}",
                hib.seqlen
            );
        }

        self.finish_cache_restore(cache, hib.seqlen)?;
        let in_place = cache.state_buffers() == buffers;
        cache.on_state_restored(in_place)
    }

    #[cfg(feature = "v100")]
    fn resume_hibernated_mla_direct_cuda(
        &self,
        hib: &HibernatedSlot,
        cache: &mut Glm5NextCache,
    ) -> Result<()> {
        let num_mla_layers = cache
            .layers
            .iter()
            .filter(|l| matches!(l, Glm5NextLayerCache::Mla(_)))
            .count();
        let mut block_meta_offsets: Vec<Vec<usize>> = Vec::with_capacity(hib.full_blocks.len());
        for host_blk in &hib.full_blocks {
            block_meta_offsets.push(host_blk.parse_layout(Some(num_mla_layers))?);
        }
        let tail_meta_offsets: Vec<usize> = match &hib.tail_mla {
            Some(host_tail) => host_tail.parse_layout(Some(num_mla_layers))?,
            None => Vec::new(),
        };

        self.xfer.with_cuda(&self.device, |state| {
            state.dma.wait_compute(&self.device)?;
            let kpool_step = crate::v100::glm5_mla::KPOOL;
            let mut mla_idx = 0usize;

            for layer in &mut cache.layers {
                let Glm5NextLayerCache::Mla(mla) = layer else {
                    continue;
                };
                let store = mla
                    .latent_store_mut()
                    .ok_or_else(|| candle_core::Error::Msg("missing MLA latent store".into()))?;
                if store.batch() != 1 || store.capacity() < hib.seqlen {
                    candle_core::bail!(
                        "direct hibernate MLA store capacity {} < required {} (batch={})",
                        store.capacity(),
                        hib.seqlen,
                        store.batch()
                    );
                }
                let dst_lat_base = tensor_device_ptr(store.latent())?;
                let dst_kp_base = tensor_device_ptr(store.kpool())?;
                let lat_row_bytes = store.latent().dim(2)? * store.latent().dtype().size_in_bytes();
                let kp_row_bytes = store.kpool().dim(2)? * store.kpool().dtype().size_in_bytes();

                let mut tok_offset = 0usize;
                for (b_idx, host_blk) in hib.full_blocks.iter().enumerate() {
                    let meta_base = block_meta_offsets[b_idx][mla_idx];
                    Self::enqueue_host_mla_layer_dma(
                        &mut state.dma,
                        host_blk,
                        mla_idx,
                        meta_base,
                        BLOCK_TOKENS,
                        dst_lat_base + (tok_offset * lat_row_bytes) as u64,
                        lat_row_bytes,
                        dst_kp_base + ((tok_offset / kpool_step) * kp_row_bytes) as u64,
                        kp_row_bytes,
                    )?;
                    tok_offset += BLOCK_TOKENS;
                }
                if let Some(host_tail) = &hib.tail_mla {
                    let tail_len = hib.seqlen - tok_offset;
                    let meta_base = tail_meta_offsets[mla_idx];
                    Self::enqueue_host_mla_layer_dma(
                        &mut state.dma,
                        host_tail,
                        mla_idx,
                        meta_base,
                        tail_len,
                        dst_lat_base + (tok_offset * lat_row_bytes) as u64,
                        lat_row_bytes,
                        dst_kp_base + ((tok_offset / kpool_step) * kp_row_bytes) as u64,
                        kp_row_bytes,
                    )?;
                    tok_offset += tail_len;
                }
                if tok_offset != hib.seqlen {
                    candle_core::bail!(
                        "direct hibernate resume length {tok_offset} != {}",
                        hib.seqlen
                    );
                }
                mla_idx += 1;
            }
            state.dma.make_compute_wait(&self.device)
        })?;

        self.finish_cache_restore(cache, hib.seqlen)
    }

    pub fn drop_hibernated_slot(&mut self, hib: HibernatedSlot) {
        self.swap_host_bytes = self.swap_host_bytes.saturating_sub(hib.host_bytes);
        drop(hib);
    }

    fn alloc_node(&mut self, node: BlockNode) -> usize {
        if let Some((idx, slot)) = self
            .nodes
            .iter_mut()
            .enumerate()
            .skip(1)
            .find(|(_, s)| s.is_none())
        {
            *slot = Some(node);
            return idx;
        }
        let idx = self.nodes.len();
        self.nodes.push(Some(node));
        idx
    }

    fn can_capture_cache(&self, cache: &Glm5NextCache, pos: usize) -> bool {
        cache.layers.iter().all(|layer| match layer {
            Glm5NextLayerCache::Kda(k) => {
                k.conv_q.as_ref().is_some_and(|t| t.dim(0).ok() == Some(1))
                    && k.conv_k.is_some()
                    && k.conv_v.is_some()
                    && k.recurrent_state
                        .as_ref()
                        .is_some_and(|t| t.dim(0).ok() == Some(1))
            }
            Glm5NextLayerCache::Mla(m) => m.seqlen() >= pos && m.can_capture(),
        })
    }

    fn capture_gpu_mla_span(
        &self,
        cache: &Glm5NextCache,
        start: usize,
        len: usize,
    ) -> Result<Option<GpuMlaBlock>> {
        let mut spans = Vec::new();
        for layer in &cache.layers {
            if let Glm5NextLayerCache::Mla(mla) = layer {
                let Some(span) = mla.capture_span(start, len)? else {
                    return Ok(None);
                };
                spans.push(span);
            }
        }
        Ok(Some(GpuMlaBlock { spans }))
    }

    fn capture_gpu_checkpoint(
        &self,
        cache: &Glm5NextCache,
        exact_logits: Option<&Tensor>,
        has_exact_logits: bool,
        kda_source: KdaCaptureSource,
    ) -> Result<Option<GpuCheckpoint>> {
        let mut kda = Vec::new();
        let mut rings = Vec::new();
        let mut mid_iter = match kda_source {
            KdaCaptureSource::Mid(snaps) => Some(snaps.into_iter()),
            KdaCaptureSource::Live => None,
        };
        let is_mid = mid_iter.is_some();
        for layer in &cache.layers {
            match layer {
                Glm5NextLayerCache::Kda(k) => {
                    let snap = if let Some(iter) = &mut mid_iter {
                        let Some(s) = iter.next() else {
                            return Ok(None);
                        };
                        s
                    } else {
                        let Some(s) = k.capture_snapshot_with_codec(self.cfg.kda_ckpt)? else {
                            return Ok(None);
                        };
                        s
                    };
                    kda.push(snap);
                }
                Glm5NextLayerCache::Mla(m) => {
                    let ring = if is_mid {
                        m.capture_zero_ring()?
                    } else {
                        m.capture_ring()?
                    };
                    let Some(ring) = ring else {
                        return Ok(None);
                    };
                    rings.push(ring);
                }
            }
        }
        let stored_logits = match (has_exact_logits, exact_logits) {
            (true, Some(l)) => {
                let dt = if self.device.is_cuda() {
                    DType::F16
                } else {
                    DType::F32
                };
                Some(l.to_dtype(dt)?.contiguous()?.copy()?)
            }
            _ => None,
        };
        Ok(Some(GpuCheckpoint {
            kda,
            rings,
            exact_logits: stored_logits,
            has_exact_logits,
        }))
    }

    fn prepare_cache_restore(
        &self,
        cache: &mut Glm5NextCache,
        ckpt: &GpuCheckpoint,
        pos: usize,
        target_capacity: usize,
    ) -> Result<()> {
        let mut kda_idx = 0usize;
        let mut mla_idx = 0usize;
        for layer in &mut cache.layers {
            match layer {
                Glm5NextLayerCache::Kda(k) => {
                    let snap = ckpt.kda.get(kda_idx).ok_or_else(|| {
                        candle_core::Error::Msg("missing KDA layer snapshot".into())
                    })?;
                    k.restore_snapshot_with_codec(snap, self.cfg.kda_state)?;
                    kda_idx += 1;
                }
                Glm5NextLayerCache::Mla(m) => {
                    let ring = ckpt.rings.get(mla_idx).ok_or_else(|| {
                        candle_core::Error::Msg("missing MLA ring snapshot".into())
                    })?;
                    m.prepare_restore(pos, target_capacity, ring)?;
                    mla_idx += 1;
                }
            }
        }
        Ok(())
    }

    fn write_mla_block_at(
        &self,
        cache: &mut Glm5NextCache,
        offset: usize,
        expected_tokens: usize,
        block: &GpuMlaBlock,
    ) -> Result<()> {
        let mut mla_idx = 0usize;
        for layer in &mut cache.layers {
            if let Glm5NextLayerCache::Mla(m) = layer {
                let span = block.spans.get(mla_idx).ok_or_else(|| {
                    candle_core::Error::Msg("missing MLA layer span during restore".into())
                })?;
                let written = m.restore_span_at(offset, span)?;
                if written != expected_tokens {
                    candle_core::bail!(
                        "MLA span wrote {written} tokens at {offset}, expected {expected_tokens}"
                    );
                }
                mla_idx += 1;
            }
        }
        Ok(())
    }

    fn finish_cache_restore(&self, cache: &mut Glm5NextCache, pos: usize) -> Result<()> {
        for layer in &mut cache.layers {
            if let Glm5NextLayerCache::Mla(m) = layer {
                m.finish_restore(pos)?;
            }
        }
        cache.seqlen = pos;
        Ok(())
    }

    fn mla_block_to_host(
        &self,
        block: &GpuMlaBlock,
        allow_shard: bool,
        for_hibernate: bool,
    ) -> Result<HostMlaBlock> {
        let sharded = allow_shard
            && self.profile.should_shard_latent(for_hibernate)
            && block.spans.iter().all(|span| self.can_shard_span(span));
        let tp = self.profile.tp_size;
        let rank = self.cfg.rank;
        let mut kinds = Vec::with_capacity(block.spans.len());
        let mut tensors = Vec::with_capacity(block.spans.len() * 3);
        let span_tokens = block
            .spans
            .first()
            .and_then(|s| match s {
                #[cfg(feature = "v100")]
                MlaSpan::Latent { latent, .. } => latent.dim(1).ok(),
                MlaSpan::Reference { latent, .. } => latent.dim(1).ok(),
            })
            .unwrap_or(0);

        for span in &block.spans {
            match span {
                #[cfg(feature = "v100")]
                MlaSpan::Latent {
                    format,
                    latent,
                    kpool,
                } => {
                    let lat = if sharded {
                        let part = latent.dim(1)? / tp;
                        latent.narrow(1, rank * part, part)?.contiguous()?
                    } else {
                        latent.contiguous()?
                    };
                    let (lat_pack, u8_as_u32_width) = if sharded && lat.dtype() == DType::U8 {
                        let rows = lat.dim(1)?;
                        let row_bytes = lat.dim(2)?;
                        let words = row_bytes / U32_BYTES;
                        (
                            self.reinterpret_u8_to_u32(&lat, rows, words)?,
                            Some(row_bytes),
                        )
                    } else {
                        (lat, None)
                    };
                    tensors.push(lat_pack);
                    if let Some(kp) = kpool {
                        let kp_slice = if sharded {
                            let part = kp.dim(1)? / tp;
                            kp.narrow(1, rank * part, part)?.contiguous()?
                        } else {
                            kp.contiguous()?
                        };
                        tensors.push(kp_slice);
                    }
                    kinds.push(HostSpanKind::Latent {
                        format: *format,
                        has_kpool: kpool.is_some(),
                        u8_as_u32_width,
                    });
                }
                MlaSpan::Reference {
                    latent,
                    k_idx,
                    gate,
                } => {
                    if sharded {
                        let part = latent.dim(1)? / tp;
                        let off = rank * part;
                        tensors.push(latent.narrow(1, off, part)?.contiguous()?);
                        tensors.push(k_idx.narrow(1, off, part)?.contiguous()?);
                        tensors.push(gate.narrow(1, off, part)?.contiguous()?);
                    } else {
                        tensors.push(latent.contiguous()?);
                        tensors.push(k_idx.contiguous()?);
                        tensors.push(gate.contiguous()?);
                    }
                    kinds.push(HostSpanKind::Reference);
                }
            }
        }

        let blob = self.xfer.pack(&tensors)?;
        let raw_gpu = self.profile.mla_span_gpu_bytes(span_tokens);
        let accounted_bytes = if sharded { raw_gpu / tp } else { raw_gpu };
        Ok(HostMlaBlock {
            kinds,
            sharded,
            accounted_bytes,
            blob,
        })
    }

    fn can_shard_span(&self, span: &MlaSpan) -> bool {
        let tp = self.profile.tp_size;
        match span {
            #[cfg(feature = "v100")]
            MlaSpan::Latent { latent, kpool, .. } => {
                let lat_ok = latent.dims().len() == 3
                    && latent.dim(1).is_ok_and(|n| n.is_multiple_of(tp))
                    && (latent.dtype() != DType::U8
                        || latent.dim(2).is_ok_and(|w| w.is_multiple_of(U32_BYTES)));
                let kp_ok = kpool
                    .as_ref()
                    .is_none_or(|kp| kp.dim(1).is_ok_and(|p| p.is_multiple_of(tp)));
                lat_ok && kp_ok
            }
            MlaSpan::Reference { latent, .. } => latent.dim(1).is_ok_and(|n| n.is_multiple_of(tp)),
        }
    }

    #[cfg(feature = "v100")]
    fn reinterpret_u8_to_u32(&self, src_u8: &Tensor, rows: usize, words: usize) -> Result<Tensor> {
        let src = src_u8.contiguous()?;
        if src.device().is_cuda() {
            let stream = compute_cu_stream(src.device())?;
            // Safety: destination has identical byte length `rows * words * 4` and is filled by stream-ordered D2D copy.
            let dst = unsafe { Tensor::empty((rows, words), DType::U32, src.device())? };
            unsafe {
                RawDmaStream::dtod_async(
                    tensor_device_ptr(&dst)?,
                    tensor_device_ptr(&src)?,
                    rows * words * U32_BYTES,
                    stream,
                )?;
            }
            return Ok(dst);
        }
        let raw = src.flatten_all()?.to_vec1::<u8>()?;
        Tensor::from_raw_buffer(&raw, DType::U32, &[rows, words], src.device())
    }

    #[cfg(feature = "v100")]
    fn reinterpret_u32_to_u8(
        &self,
        src_u32: &Tensor,
        rows: usize,
        row_bytes: usize,
    ) -> Result<Tensor> {
        let src = src_u32.contiguous()?;
        if src.device().is_cuda() {
            let stream = compute_cu_stream(src.device())?;
            // Safety: destination has identical byte length `rows * row_bytes` and is filled by stream-ordered D2D copy.
            let dst = unsafe { Tensor::empty((1, rows, row_bytes), DType::U8, src.device())? };
            unsafe {
                RawDmaStream::dtod_async(
                    tensor_device_ptr(&dst)?,
                    tensor_device_ptr(&src)?,
                    rows * row_bytes,
                    stream,
                )?;
            }
            return Ok(dst);
        }
        let raw: Vec<u8> = bytemuck::cast_slice(&src.flatten_all()?.to_vec1::<u32>()?).to_vec();
        Tensor::from_raw_buffer(&raw, DType::U8, &[1, rows, row_bytes], src.device())
    }

    fn gather_seq_tensor(&self, local: Tensor) -> Result<Tensor> {
        let gather =
            self.cfg.gather.as_ref().ok_or_else(|| {
                candle_core::Error::Msg("sharded MLA block needs TP gather".into())
            })?;
        let (_, local_rows, width) = local.dims3()?;
        let gathered = gather.gather_dim0(&local.reshape((local_rows, width))?)?;
        let total_rows = gathered.dim(0)?;
        gathered.reshape((1, total_rows, width))
    }

    fn mla_block_from_host(&self, host: &HostMlaBlock) -> Result<GpuMlaBlock> {
        let _ = host.parse_layout(None)?;
        let mut unpacked = self.xfer.unpack(&host.blob, &self.device)?.into_iter();
        let mut spans = Vec::with_capacity(host.kinds.len());
        for kind in &host.kinds {
            match kind {
                #[cfg(feature = "v100")]
                HostSpanKind::Latent {
                    format,
                    has_kpool,
                    u8_as_u32_width,
                } => {
                    let raw_lat = unpacked.next().ok_or_else(|| {
                        candle_core::Error::Msg("truncated host MLA latent".into())
                    })?;
                    let latent = match (host.sharded, *u8_as_u32_width) {
                        (true, Some(row_bytes)) => {
                            let gather = self.cfg.gather.as_ref().ok_or_else(|| {
                                candle_core::Error::Msg(
                                    "sharded U8 MLA block needs TP gather".into(),
                                )
                            })?;
                            let gathered = gather.gather_dim0(&raw_lat)?;
                            let total_rows = gathered.dim(0)?;
                            self.reinterpret_u32_to_u8(&gathered, total_rows, row_bytes)?
                        }
                        (true, None) => self.gather_seq_tensor(raw_lat)?,
                        (false, _) => raw_lat,
                    };
                    let kpool = if *has_kpool {
                        let raw_kp = unpacked.next().ok_or_else(|| {
                            candle_core::Error::Msg("truncated host MLA kpool".into())
                        })?;
                        Some(if host.sharded {
                            self.gather_seq_tensor(raw_kp)?
                        } else {
                            raw_kp
                        })
                    } else {
                        None
                    };
                    spans.push(MlaSpan::Latent {
                        format: *format,
                        latent,
                        kpool,
                    });
                }
                HostSpanKind::Reference => {
                    let lat = unpacked.next().ok_or_else(|| {
                        candle_core::Error::Msg("truncated host ref latent".into())
                    })?;
                    let ki = unpacked.next().ok_or_else(|| {
                        candle_core::Error::Msg("truncated host ref k_idx".into())
                    })?;
                    let g = unpacked
                        .next()
                        .ok_or_else(|| candle_core::Error::Msg("truncated host ref gate".into()))?;
                    if host.sharded {
                        spans.push(MlaSpan::Reference {
                            latent: self.gather_seq_tensor(lat)?,
                            k_idx: self.gather_seq_tensor(ki)?,
                            gate: self.gather_seq_tensor(g)?,
                        });
                    } else {
                        spans.push(MlaSpan::Reference {
                            latent: lat,
                            k_idx: ki,
                            gate: g,
                        });
                    }
                }
            }
        }
        Ok(GpuMlaBlock { spans })
    }

    fn join_host_run(
        &self,
        stacked: Tensor,
        sharded: bool,
        clock: &mut PhaseClock,
        timing: &mut HostRunTiming,
    ) -> Result<Tensor> {
        let dims = stacked.dims().to_vec();
        let &[blocks, .., rows, width] = dims.as_slice() else {
            candle_core::bail!("host MLA run tensor has too few dimensions");
        };
        let local = stacked.reshape((blocks * rows, width))?;
        if !sharded {
            return Ok(local);
        }
        let gather =
            self.cfg.gather.as_ref().ok_or_else(|| {
                candle_core::Error::Msg("sharded MLA block needs TP gather".into())
            })?;
        let gathered = gather.gather_dim0(&local)?;
        timing.gather_ms += clock.lap_ms()?;
        let ranks = gathered.dim(0)? / (blocks * rows);
        let run = gathered
            .reshape((ranks, blocks, rows, width))?
            .transpose(0, 1)?
            .contiguous()?
            .reshape((blocks * ranks * rows, width))?;
        timing.reorder_ms += clock.lap_ms()?;
        Ok(run)
    }

    fn mla_run_from_host(&self, hosts: &[&HostMlaBlock]) -> Result<GpuMlaBlock> {
        let first = hosts
            .first()
            .copied()
            .ok_or_else(|| candle_core::Error::Msg("empty host MLA run".into()))?;
        for host in hosts {
            let _ = host.parse_layout(Some(first.kinds.len()))?;
        }
        let blobs = hosts.iter().map(|h| &h.blob).collect::<Vec<_>>();
        let mut clock = PhaseClock::start(&self.device);
        let mut timing = HostRunTiming::default();
        let mut stacked = self.xfer.unpack_stacked(&blobs, &self.device)?.into_iter();
        timing.upload_ms = clock.lap_ms()?;
        let mut joined = |what: &str| -> Result<Tensor> {
            let t = stacked
                .next()
                .ok_or_else(|| candle_core::Error::Msg(format!("truncated host MLA {what}")))?;
            self.join_host_run(t, first.sharded, &mut clock, &mut timing)
        };
        let mut spans = Vec::with_capacity(first.kinds.len());
        for kind in &first.kinds {
            match kind {
                #[cfg(feature = "v100")]
                HostSpanKind::Latent {
                    format,
                    has_kpool,
                    u8_as_u32_width,
                } => {
                    let lat = joined("latent")?;
                    let latent = match *u8_as_u32_width {
                        Some(row_bytes) => {
                            self.reinterpret_u32_to_u8(&lat, lat.dim(0)?, row_bytes)?
                        }
                        None => lat.unsqueeze(0)?,
                    };
                    let kpool = if *has_kpool {
                        Some(joined("kpool")?.unsqueeze(0)?)
                    } else {
                        None
                    };
                    spans.push(MlaSpan::Latent {
                        format: *format,
                        latent,
                        kpool,
                    });
                }
                HostSpanKind::Reference => spans.push(MlaSpan::Reference {
                    latent: joined("ref latent")?.unsqueeze(0)?,
                    k_idx: joined("ref k_idx")?.unsqueeze(0)?,
                    gate: joined("ref gate")?.unsqueeze(0)?,
                }),
            }
        }
        let finish_ms = clock.lap_ms()?;
        tracing::debug!(
            target: TRACE_TARGET,
            blocks = hosts.len(),
            host_bytes = blobs.iter().map(|b| b.len_bytes()).sum::<usize>(),
            upload_ms = timing.upload_ms,
            gather_ms = timing.gather_ms,
            reorder_ms = timing.reorder_ms,
            finish_ms,
            rank = self.cfg.rank,
            "GLM-5.3 prefix cache host run"
        );
        Ok(GpuMlaBlock { spans })
    }

    fn gpu_block_arc(&self, node_id: usize) -> Option<Arc<GpuMlaBlock>> {
        match self.nodes[node_id].as_ref()?.mla.as_ref()? {
            Resident::Gpu(g) => Some(Arc::clone(g)),
            Resident::Host(_) => None,
        }
    }

    fn host_block(&self, node_id: usize) -> Option<&HostMlaBlock> {
        match self.nodes[node_id].as_ref()?.mla.as_ref()? {
            Resident::Host(h) => Some(h),
            Resident::Gpu(_) => None,
        }
    }

    fn host_run_len(&self, block_ids: &[usize]) -> usize {
        let Some(first) = block_ids.first().and_then(|&id| self.host_block(id)) else {
            return 0;
        };
        block_ids
            .iter()
            .take(HOST_RUN_MAX_BLOCKS)
            .take_while(|&&id| self.host_block(id).is_some_and(|h| h.same_layout(first)))
            .count()
    }

    fn slice_host_run_len(blocks: &[HostMlaBlock]) -> usize {
        let Some(first) = blocks.first() else {
            return 0;
        };
        blocks
            .iter()
            .take(HOST_RUN_MAX_BLOCKS)
            .take_while(|b| b.same_layout(first))
            .count()
    }

    fn checkpoint_to_host(&self, ckpt: &GpuCheckpoint) -> Result<HostCheckpoint> {
        let mut tensors = Vec::with_capacity(ckpt.kda.len() * 4 + ckpt.rings.len() + 1);
        let mut kda_heads = Vec::with_capacity(ckpt.kda.len());
        for k in &ckpt.kda {
            kda_heads.push(k.heads);
            tensors.push(k.conv_q.clone());
            tensors.push(k.conv_k.clone());
            tensors.push(k.conv_v.clone());
            tensors.push(k.recurrent_state.clone());
        }
        let mut ring_kinds = Vec::with_capacity(ckpt.rings.len());
        for r in &ckpt.rings {
            match r {
                #[cfg(feature = "v100")]
                MlaRing::Latent(t) => {
                    tensors.push(t.clone());
                    ring_kinds.push(HostRingKind::Latent);
                }
                MlaRing::Reference => ring_kinds.push(HostRingKind::Reference),
            }
        }
        let stored_logits = ckpt.exact_logits.is_some();
        if let Some(logits) = &ckpt.exact_logits {
            tensors.push(logits.clone());
        }
        let blob = self.xfer.pack(&tensors)?;
        Ok(HostCheckpoint {
            kda_heads,
            ring_kinds,
            stored_logits,
            has_exact_logits: ckpt.has_exact_logits,
            blob,
        })
    }

    fn checkpoint_from_host(&self, host: &HostCheckpoint) -> Result<GpuCheckpoint> {
        let _ = host.parse_layout()?;
        let mut unpacked = self.xfer.unpack(&host.blob, &self.device)?.into_iter();
        let mut kda = Vec::with_capacity(host.kda_heads.len());
        for &heads in &host.kda_heads {
            let conv_q = unpacked
                .next()
                .ok_or_else(|| candle_core::Error::Msg("truncated host KDA conv_q".into()))?;
            let conv_k = unpacked
                .next()
                .ok_or_else(|| candle_core::Error::Msg("truncated host KDA conv_k".into()))?;
            let conv_v = unpacked
                .next()
                .ok_or_else(|| candle_core::Error::Msg("truncated host KDA conv_v".into()))?;
            let recurrent_state = unpacked
                .next()
                .ok_or_else(|| candle_core::Error::Msg("truncated host KDA recurrent".into()))?;
            kda.push(KdaSnapshot {
                conv_q,
                conv_k,
                conv_v,
                recurrent_state,
                heads,
            });
        }
        let mut rings = Vec::with_capacity(host.ring_kinds.len());
        for kind in &host.ring_kinds {
            match kind {
                #[cfg(feature = "v100")]
                HostRingKind::Latent => {
                    let t = unpacked
                        .next()
                        .ok_or_else(|| candle_core::Error::Msg("truncated host MLA ring".into()))?;
                    rings.push(MlaRing::Latent(t));
                }
                HostRingKind::Reference => rings.push(MlaRing::Reference),
            }
        }
        let exact_logits = if host.stored_logits {
            Some(
                unpacked
                    .next()
                    .ok_or_else(|| candle_core::Error::Msg("truncated host exact logits".into()))?,
            )
        } else {
            None
        };
        Ok(GpuCheckpoint {
            kda,
            rings,
            exact_logits,
            has_exact_logits: host.has_exact_logits,
        })
    }

    fn promote_or_load_node_block(
        &mut self,
        node_id: usize,
        promote: bool,
        touched_host: &mut bool,
    ) -> Result<Arc<GpuMlaBlock>> {
        let (restored, host_accounted) = {
            let node = self.nodes[node_id]
                .as_ref()
                .ok_or_else(|| candle_core::Error::Msg("missing block node".into()))?;
            match node.mla.as_ref() {
                Some(Resident::Gpu(g)) => return Ok(Arc::clone(g)),
                Some(Resident::Host(h)) => {
                    *touched_host = true;
                    (Arc::new(self.mla_block_from_host(h)?), h.accounted_bytes)
                }
                None => candle_core::bail!("block node carries no MLA state"),
            }
        };
        if promote {
            let block_gpu = self.profile.mla_block_gpu_bytes();
            let node = self.nodes[node_id].as_mut().expect("verified node");
            node.mla = Some(Resident::Gpu(Arc::clone(&restored)));
            self.host_bytes = self.host_bytes.saturating_sub(host_accounted);
            self.gpu_bytes += block_gpu;
            self.stats.promotions += 1;
        }
        Ok(restored)
    }

    fn materialize_tail_block(
        &mut self,
        node_id: usize,
        tail_idx: usize,
        protected_tick: u64,
        touched_host: &mut bool,
    ) -> Result<Arc<GpuMlaBlock>> {
        let bytes = {
            let tail = &self.nodes[node_id]
                .as_ref()
                .ok_or_else(|| candle_core::Error::Msg("missing tail parent".into()))?
                .tails[tail_idx];
            if let Resident::Gpu(g) = &tail.mla {
                return Ok(Arc::clone(g));
            }
            self.profile.mla_span_gpu_bytes(tail.tokens.len())
        };
        let can_promote = self.make_gpu_room(bytes, protected_tick)?;
        let (restored, host_accounted) = {
            let tail = &self.nodes[node_id]
                .as_ref()
                .ok_or_else(|| candle_core::Error::Msg("missing tail parent".into()))?
                .tails[tail_idx];
            match &tail.mla {
                Resident::Gpu(g) => return Ok(Arc::clone(g)),
                Resident::Host(h) => {
                    *touched_host = true;
                    (Arc::new(self.mla_block_from_host(h)?), h.accounted_bytes)
                }
            }
        };
        if can_promote {
            let tail = &mut self.nodes[node_id].as_mut().expect("verified node").tails[tail_idx];
            tail.mla = Resident::Gpu(Arc::clone(&restored));
            self.host_bytes = self.host_bytes.saturating_sub(host_accounted);
            self.gpu_bytes += bytes;
            self.stats.promotions += 1;
        }
        Ok(restored)
    }

    fn materialize_checkpoint(
        &mut self,
        node_id: usize,
        tail_idx: Option<usize>,
        protected_tick: u64,
        touched_host: &mut bool,
    ) -> Result<Arc<GpuCheckpoint>> {
        let bytes = {
            let node = self.nodes[node_id]
                .as_ref()
                .ok_or_else(|| candle_core::Error::Msg("missing checkpoint node".into()))?;
            let entry = match tail_idx {
                Some(idx) => &node.tails[idx].ckpt,
                None => node
                    .boundary
                    .as_ref()
                    .ok_or_else(|| candle_core::Error::Msg("missing boundary checkpoint".into()))?,
            };
            if let Resident::Gpu(g) = &entry.state {
                return Ok(Arc::clone(g));
            }
            self.profile.checkpoint_bytes(entry.has_exact_logits)
        };
        let can_promote = self.make_gpu_room(bytes, protected_tick)?;
        let restored = {
            let node = self.nodes[node_id]
                .as_ref()
                .ok_or_else(|| candle_core::Error::Msg("missing checkpoint node".into()))?;
            let entry = match tail_idx {
                Some(idx) => &node.tails[idx].ckpt,
                None => node
                    .boundary
                    .as_ref()
                    .ok_or_else(|| candle_core::Error::Msg("missing boundary checkpoint".into()))?,
            };
            match &entry.state {
                Resident::Gpu(g) => return Ok(Arc::clone(g)),
                Resident::Host(h) => {
                    *touched_host = true;
                    Arc::new(self.checkpoint_from_host(h)?)
                }
            }
        };
        if can_promote {
            let node = self.nodes[node_id].as_mut().expect("verified node");
            let entry = match tail_idx {
                Some(idx) => &mut node.tails[idx].ckpt,
                None => node.boundary.as_mut().expect("verified boundary"),
            };
            entry.state = Resident::Gpu(Arc::clone(&restored));
            self.host_bytes = self.host_bytes.saturating_sub(bytes);
            self.gpu_bytes += bytes;
            self.stats.promotions += 1;
        }
        Ok(restored)
    }

    fn make_gpu_room(&mut self, need_bytes: usize, protected_tick: u64) -> Result<bool> {
        let budget = self.effective_gpu_budget();
        if need_bytes > budget {
            return Ok(false);
        }
        while self.gpu_bytes + need_bytes > budget {
            let Some(victim) = self.pick_gpu_victim_before(protected_tick) else {
                return Ok(false);
            };
            self.evict_gpu_one(victim)?;
        }
        self.evict_host_to(self.effective_host_budget());
        Ok(true)
    }

    fn evict_gpu_to(&mut self, target_bytes: usize) -> Result<()> {
        while self.gpu_bytes > target_bytes {
            let Some(victim) = self.pick_gpu_victim_before(u64::MAX) else {
                break;
            };
            self.evict_gpu_one(victim)?;
            self.evict_host_to(self.effective_host_budget());
        }
        Ok(())
    }

    fn evict_gpu_one(&mut self, victim: EvictTarget) -> Result<()> {
        let host_budget = self.effective_host_budget();
        match victim {
            EvictTarget::Tail { node_id, tail_idx } => {
                let tail_len = self.nodes[node_id].as_ref().expect("node").tails[tail_idx]
                    .tokens
                    .len();
                let mla_bytes = self.profile.mla_span_gpu_bytes(tail_len);
                let has_logits = self.nodes[node_id].as_ref().expect("node").tails[tail_idx]
                    .ckpt
                    .has_exact_logits;
                let ckpt_bytes = self.profile.checkpoint_bytes(has_logits);
                let need_host = {
                    let tail = &self.nodes[node_id].as_ref().expect("node").tails[tail_idx];
                    (if tail.mla.is_gpu() { mla_bytes } else { 0 })
                        + (if tail.ckpt.state.is_gpu() {
                            ckpt_bytes
                        } else {
                            0
                        })
                };
                if host_budget >= need_host && need_host > 0 {
                    let new_mla =
                        match &self.nodes[node_id].as_ref().expect("node").tails[tail_idx].mla {
                            Resident::Gpu(g) => Some(self.mla_block_to_host(g, false, false)?),
                            Resident::Host(_) => None,
                        };
                    let new_ckpt = match &self.nodes[node_id].as_ref().expect("node").tails
                        [tail_idx]
                        .ckpt
                        .state
                    {
                        Resident::Gpu(g) => Some(self.checkpoint_to_host(g)?),
                        Resident::Host(_) => None,
                    };
                    let tail = &mut self.nodes[node_id].as_mut().expect("node").tails[tail_idx];
                    if let Some(h) = new_mla {
                        let accounted = h.accounted_bytes;
                        tail.mla = Resident::Host(h);
                        self.gpu_bytes = self.gpu_bytes.saturating_sub(mla_bytes);
                        self.host_bytes += accounted;
                    }
                    if let Some(h) = new_ckpt {
                        tail.ckpt.state = Resident::Host(h);
                        self.gpu_bytes = self.gpu_bytes.saturating_sub(ckpt_bytes);
                        self.host_bytes += ckpt_bytes;
                    }
                    self.stats.demotions += 1;
                } else {
                    self.remove_tail(node_id, tail_idx);
                    self.prune_empty_ancestors(node_id);
                }
            }
            EvictTarget::Boundary { node_id } => {
                let has_logits = self.nodes[node_id]
                    .as_ref()
                    .expect("node")
                    .boundary
                    .as_ref()
                    .expect("boundary")
                    .has_exact_logits;
                let bytes = self.profile.checkpoint_bytes(has_logits);
                if host_budget >= bytes {
                    let host_ckpt = {
                        let Resident::Gpu(g) = &self.nodes[node_id]
                            .as_ref()
                            .expect("node")
                            .boundary
                            .as_ref()
                            .expect("boundary")
                            .state
                        else {
                            unreachable!("victim is on GPU");
                        };
                        self.checkpoint_to_host(g)?
                    };
                    self.nodes[node_id]
                        .as_mut()
                        .expect("node")
                        .boundary
                        .as_mut()
                        .expect("boundary")
                        .state = Resident::Host(host_ckpt);
                    self.gpu_bytes = self.gpu_bytes.saturating_sub(bytes);
                    self.host_bytes += bytes;
                    self.stats.demotions += 1;
                } else {
                    self.remove_boundary(node_id);
                    self.prune_empty_ancestors(node_id);
                }
            }
            EvictTarget::Block { node_id } => {
                let gpu_b = self.profile.mla_block_gpu_bytes();
                let host_b = self.profile.prefix_mla_block_host_bytes();
                if host_budget >= host_b {
                    let host_blk = {
                        let Some(Resident::Gpu(g)) =
                            &self.nodes[node_id].as_ref().expect("node").mla
                        else {
                            unreachable!("block victim is on GPU");
                        };
                        self.mla_block_to_host(g, true, false)?
                    };
                    let accounted = host_blk.accounted_bytes;
                    self.nodes[node_id].as_mut().expect("node").mla =
                        Some(Resident::Host(host_blk));
                    self.gpu_bytes = self.gpu_bytes.saturating_sub(gpu_b);
                    self.host_bytes += accounted;
                    self.stats.demotions += 1;
                } else {
                    self.prune_empty_ancestors(node_id);
                }
            }
        }
        Ok(())
    }

    fn pick_gpu_victim_before(&self, max_tick: u64) -> Option<EvictTarget> {
        let mut best_key: Option<(u64, u8, Reverse<usize>, usize, usize)> = None;
        let mut best_target = None;
        let host_budget = self.effective_host_budget();
        let can_demote_blocks = host_budget >= self.profile.prefix_mla_block_host_bytes();

        for (nid, slot) in self.nodes.iter().enumerate() {
            let Some(node) = slot else { continue };
            let base = node.depth * BLOCK_TOKENS;
            let is_pinned = self.pinned_node == Some(nid);
            for (t_idx, tail) in node.tails.iter().enumerate() {
                if tail.ckpt.last_access >= max_tick {
                    continue;
                }
                if tail.mla.is_gpu() || tail.ckpt.state.is_gpu() {
                    let mla_bytes = self.profile.mla_span_gpu_bytes(tail.tokens.len());
                    let ckpt_bytes = self.profile.checkpoint_bytes(tail.ckpt.has_exact_logits);
                    let need_host = (if tail.mla.is_gpu() { mla_bytes } else { 0 })
                        + (if tail.ckpt.state.is_gpu() {
                            ckpt_bytes
                        } else {
                            0
                        });
                    if is_pinned && host_budget < need_host {
                        continue;
                    }
                    let key = (
                        tail.ckpt.last_access,
                        0u8,
                        Reverse(base + tail.tokens.len()),
                        nid,
                        t_idx,
                    );
                    if best_key.is_none_or(|b| key < b) {
                        best_key = Some(key);
                        best_target = Some(EvictTarget::Tail {
                            node_id: nid,
                            tail_idx: t_idx,
                        });
                    }
                }
            }
            if let Some(ckpt) = &node.boundary {
                if ckpt.last_access < max_tick && ckpt.state.is_gpu() {
                    let bytes = self.profile.checkpoint_bytes(ckpt.has_exact_logits);
                    if !is_pinned || host_budget >= bytes {
                        let key = (ckpt.last_access, 1u8, Reverse(base), nid, 0);
                        if best_key.is_none_or(|b| key < b) {
                            best_key = Some(key);
                            best_target = Some(EvictTarget::Boundary { node_id: nid });
                        }
                    }
                }
            }
            if node.depth > 0
                && node.last_access < max_tick
                && node.mla.as_ref().is_some_and(Resident::is_gpu)
                && (can_demote_blocks || self.is_node_prunable(nid, node))
            {
                let key = (node.last_access, 2u8, Reverse(base), nid, 0);
                if best_key.is_none_or(|b| key < b) {
                    best_key = Some(key);
                    best_target = Some(EvictTarget::Block { node_id: nid });
                }
            }
        }
        best_target
    }

    fn evict_host_to(&mut self, target_bytes: usize) {
        while self.host_bytes > target_bytes {
            let Some(victim) = self.pick_host_victim() else {
                break;
            };
            match victim {
                EvictTarget::Tail { node_id, tail_idx } => {
                    self.remove_tail(node_id, tail_idx);
                    self.prune_empty_ancestors(node_id);
                    self.stats.host_evictions += 1;
                }
                EvictTarget::Boundary { node_id } => {
                    self.remove_boundary(node_id);
                    self.prune_empty_ancestors(node_id);
                    self.stats.host_evictions += 1;
                }
                EvictTarget::Block { node_id } => {
                    self.prune_empty_ancestors(node_id);
                    self.stats.host_evictions += 1;
                }
            }
        }
    }

    fn has_unpinned_host_ancestor(&self, mut nid: usize) -> bool {
        while nid > 0 {
            let Some(node) = self.nodes[nid].as_ref() else {
                break;
            };
            if self.pinned_node != Some(nid) && node.mla.as_ref().is_some_and(|m| !m.is_gpu()) {
                return true;
            }
            match node.parent {
                Some((parent_id, _)) => nid = parent_id,
                None => break,
            }
        }
        false
    }

    fn pick_host_victim(&self) -> Option<EvictTarget> {
        let mut best_key: Option<(u8, u64, Reverse<usize>, usize, usize)> = None;
        let mut best_target = None;

        for (nid, slot) in self.nodes.iter().enumerate() {
            if self.pinned_node == Some(nid) {
                continue;
            }
            let Some(node) = slot else { continue };
            let base = node.depth * BLOCK_TOKENS;
            if self.is_node_prunable(nid, node) && node.mla.as_ref().is_some_and(|m| !m.is_gpu()) {
                let key = (0u8, node.last_access, Reverse(base), nid, 0);
                if best_key.is_none_or(|b| key < b) {
                    best_key = Some(key);
                    best_target = Some(EvictTarget::Block { node_id: nid });
                }
            }
            let unpinned_host_anc = self.has_unpinned_host_ancestor(nid);
            for (t_idx, tail) in node.tails.iter().enumerate() {
                let tier_rank = if !tail.mla.is_gpu() || !tail.ckpt.state.is_gpu() {
                    1u8
                } else if unpinned_host_anc {
                    2u8
                } else {
                    continue;
                };
                let key = (
                    tier_rank,
                    tail.ckpt.last_access,
                    Reverse(base + tail.tokens.len()),
                    nid,
                    t_idx,
                );
                if best_key.is_none_or(|b| key < b) {
                    best_key = Some(key);
                    best_target = Some(EvictTarget::Tail {
                        node_id: nid,
                        tail_idx: t_idx,
                    });
                }
            }
            if let Some(ckpt) = &node.boundary {
                let tier_rank = if !ckpt.state.is_gpu() {
                    1u8
                } else if unpinned_host_anc {
                    2u8
                } else {
                    continue;
                };
                let key = (tier_rank, ckpt.last_access, Reverse(base), nid, 0);
                if best_key.is_none_or(|b| key < b) {
                    best_key = Some(key);
                    best_target = Some(EvictTarget::Boundary { node_id: nid });
                }
            }
        }
        best_target
    }

    fn remove_tail(&mut self, node_id: usize, tail_idx: usize) {
        let tail = self.nodes[node_id]
            .as_mut()
            .expect("node")
            .tails
            .remove(tail_idx);
        let mla_bytes = self.profile.mla_span_gpu_bytes(tail.tokens.len());
        match tail.mla {
            Resident::Gpu(_) => self.gpu_bytes = self.gpu_bytes.saturating_sub(mla_bytes),
            Resident::Host(h) => {
                self.host_bytes = self.host_bytes.saturating_sub(h.accounted_bytes)
            }
        }
        let ckpt_bytes = self.profile.checkpoint_bytes(tail.ckpt.has_exact_logits);
        match tail.ckpt.state {
            Resident::Gpu(_) => self.gpu_bytes = self.gpu_bytes.saturating_sub(ckpt_bytes),
            Resident::Host(_) => self.host_bytes = self.host_bytes.saturating_sub(ckpt_bytes),
        }
    }

    fn remove_boundary(&mut self, node_id: usize) {
        if let Some(ckpt) = self.nodes[node_id].as_mut().expect("node").boundary.take() {
            let bytes = self.profile.checkpoint_bytes(ckpt.has_exact_logits);
            match ckpt.state {
                Resident::Gpu(_) => self.gpu_bytes = self.gpu_bytes.saturating_sub(bytes),
                Resident::Host(_) => self.host_bytes = self.host_bytes.saturating_sub(bytes),
            }
        }
    }

    fn prune_empty_ancestors(&mut self, mut node_id: usize) {
        while node_id > 0 {
            let prunable = self.nodes[node_id]
                .as_ref()
                .is_some_and(|n| self.is_node_prunable(node_id, n));
            if !prunable {
                break;
            }
            let removed = self.nodes[node_id].take().expect("prunable node");
            if let Some(mla) = removed.mla {
                match mla {
                    Resident::Gpu(_) => {
                        self.gpu_bytes = self
                            .gpu_bytes
                            .saturating_sub(self.profile.mla_block_gpu_bytes());
                    }
                    Resident::Host(h) => {
                        self.host_bytes = self.host_bytes.saturating_sub(h.accounted_bytes);
                    }
                }
            }
            let Some((parent_id, edge_hash)) = removed.parent else {
                break;
            };
            if let Some(parent) = self.nodes[parent_id].as_mut() {
                if let Some(list) = parent.children.get_mut(&edge_hash) {
                    list.retain(|&cid| cid != node_id);
                    if list.is_empty() {
                        parent.children.remove(&edge_hash);
                    }
                }
            }
            node_id = parent_id;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Barrier, Mutex as StdMutex};

    use super::*;
    use crate::models::glm5_next::{
        config::Glm5NextLayerType,
        model::{
            tests::{tiny_comm, tiny_config, tiny_tensors, TinyWeights},
            Glm5NextModel,
        },
    };

    const TEST_MAX_POS: usize = 2048;

    fn build_test_model() -> Result<(Glm5NextConfig, Glm5NextModel)> {
        build_test_model_with(TEST_MAX_POS)
    }

    fn build_test_model_with(max_pos: usize) -> Result<(Glm5NextConfig, Glm5NextModel)> {
        let dev = Device::Cpu;
        let mut cfg = tiny_config(vec![
            Glm5NextLayerType::LinearAttention,
            Glm5NextLayerType::MlaAttention,
        ]);
        cfg.max_position_embeddings = max_pos;
        let tensors = tiny_tensors(&cfg, &dev, TinyWeights::Random)?;
        let vb = mistralrs_quant::ShardedSafeTensors::wrap(tensors, DType::F32, dev.clone());
        let comm = tiny_comm(&dev)?;
        let model = Glm5NextModel::new(&cfg, vb, &comm, DType::F32)?;
        Ok((cfg, model))
    }

    fn max_abs_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
        (a.to_dtype(DType::F32)? - b.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()
    }

    #[cfg(feature = "v100")]
    fn count_non_finite(t: &Tensor) -> Result<usize> {
        let vals = t
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        Ok(vals.iter().filter(|v| !v.is_finite()).count())
    }

    #[cfg(feature = "v100")]
    fn kda_recurrent_non_finite(cache: &Glm5NextCache) -> Result<usize> {
        let mut bad = 0usize;
        for layer in &cache.layers {
            if let Glm5NextLayerCache::Kda(k) = layer {
                if let Some(rec) = &k.recurrent_state {
                    bad += count_non_finite(rec)?;
                }
            }
        }
        Ok(bad)
    }

    fn token_stream(len: usize, seed: u32) -> Vec<u32> {
        (0..len)
            .map(|i| (seed.wrapping_add((i as u32).wrapping_mul(7))) % 32)
            .collect()
    }

    struct BarrierGatherShared {
        slots: StdMutex<Vec<Option<Tensor>>>,
        ready: StdMutex<Option<Tensor>>,
        barrier: Barrier,
    }

    struct BarrierGatherRank {
        rank: usize,
        shared: Arc<BarrierGatherShared>,
    }

    impl MlaShardGather for BarrierGatherRank {
        fn gather_dim0(&self, local: &Tensor) -> Result<Tensor> {
            // Device::new_cuda uses CU_STREAM_PER_THREAD; sync across thread handoffs and give each rank its own buffer.
            local.device().synchronize()?;
            self.shared.slots.lock().unwrap()[self.rank] = Some(local.clone());
            let wait = self.shared.barrier.wait();
            if wait.is_leader() {
                let mut slots = self.shared.slots.lock().unwrap();
                let parts = slots
                    .iter_mut()
                    .map(|s| s.take().expect("all ranks populated gather slot"))
                    .collect::<Vec<_>>();
                let gathered = Tensor::cat(&parts, 0)?;
                gathered.device().synchronize()?;
                *self.shared.ready.lock().unwrap() = Some(gathered);
            }
            self.shared.barrier.wait();
            let out = self
                .shared
                .ready
                .lock()
                .unwrap()
                .as_ref()
                .expect("leader published gathered tensor")
                .copy()?;
            out.device().synchronize()?;
            let clear = self.shared.barrier.wait();
            if clear.is_leader() {
                *self.shared.ready.lock().unwrap() = None;
            }
            Ok(out)
        }
    }

    #[test]
    fn coalesced_prefill_checkpoint_cadence_and_preflight_contracts() -> Result<()> {
        assert!(!should_checkpoint_prefill_step(0));
        assert!(!should_checkpoint_prefill_step(2_048));
        assert!(!should_checkpoint_prefill_step(4_096));
        assert!(should_checkpoint_prefill_step(16_384));
        assert!(should_checkpoint_prefill_step(32_768));

        let (cfg, model) = build_test_model()?;
        let dev = Device::Cpu;
        let mut p_cache = Glm5PrefixCache::new(
            &cfg,
            &(0..cfg.num_hidden_layers),
            dev.clone(),
            Glm5PrefixCacheConfig {
                gpu_pool_mib: Some(16),
                host_ram_mib: 16,
                ..Glm5PrefixCacheConfig::default()
            },
        );
        let prompt = token_stream(1040, 12);
        let mut seed_cache = model.new_cache_with_capacity(TEST_MAX_POS, Glm5NextKvFormat::F16)?;
        let ids = Tensor::from_slice(&prompt[..1030], (1, 1030), &dev)?;
        let logits = model.forward(&ids, &mut seed_cache)?;
        p_cache.save_checkpoint(&prompt[..1030], &seed_cache, Some(&logits), true)?;
        assert!(p_cache.gpu_bytes() > 0);

        let mut small_cache = model.new_cache_with_capacity(64, Glm5NextKvFormat::F16)?;
        let matched = p_cache.ensure_lookup_capacity(&prompt, &mut small_cache, &dev)?;
        assert_eq!(matched, 1030);
        assert!(small_cache.mla_capacity() >= prompt.len());

        let released = p_cache.evict_all_gpu_resident();
        assert!(released > 0);
        assert_eq!(p_cache.gpu_bytes(), 0);
        assert!(p_cache.host_bytes() > 0);

        let (hits_before, lookups_before) = global_prefix_cache_stats();
        let PrefixMatch::Partial { len } =
            p_cache.lookup(&prompt, TEST_MAX_POS, &mut small_cache)?
        else {
            panic!("expected partial hit after demotion");
        };
        assert_eq!(len, 1030);
        let (hits_after, lookups_after) = global_prefix_cache_stats();
        assert!(hits_after >= hits_before + 1030);
        assert!(lookups_after >= lookups_before + prompt.len() as u64);
        Ok(())
    }

    #[test]
    fn captured_span_keeps_only_its_own_tokens() -> Result<()> {
        let (_cfg, model) = build_test_model()?;
        let dev = Device::Cpu;
        let prompt = token_stream(2 * BLOCK_TOKENS, 5);
        let mut cache = model.new_cache_with_capacity(TEST_MAX_POS, Glm5NextKvFormat::F16)?;
        let ids = Tensor::from_slice(&prompt, (1, prompt.len()), &dev)?;
        model.advance_prefill(&ids, &mut cache)?;
        let mla = cache
            .layers
            .iter()
            .find_map(|layer| match layer {
                Glm5NextLayerCache::Mla(mla) => Some(mla),
                Glm5NextLayerCache::Kda(_) => None,
            })
            .expect("the test model has an MLA layer");
        let Some(MlaSpan::Reference { latent, .. }) =
            mla.capture_span(BLOCK_TOKENS, BLOCK_TOKENS)?
        else {
            panic!("expected a reference span");
        };
        let (storage, layout) = latent.storage_and_layout();
        let Storage::Cpu(cpu) = &*storage else {
            panic!("expected CPU storage");
        };
        assert_eq!(layout.start_offset(), 0);
        assert_eq!(cpu.as_slice::<f32>()?.len(), latent.elem_count());
        Ok(())
    }

    #[test]
    fn tier1_gpu_exact_block_boundary_and_unaligned_partial_hits_match_cold() -> Result<()> {
        let (cfg, model) = build_test_model()?;
        let dev = Device::Cpu;
        let mut p_cache = Glm5PrefixCache::new(
            &cfg,
            &(0..cfg.num_hidden_layers),
            dev.clone(),
            Glm5PrefixCacheConfig {
                gpu_pool_mib: Some(16),
                host_ram_mib: 0,
                ..Glm5PrefixCacheConfig::default()
            },
        );

        let prompt_1035 = token_stream(1035, 3);
        let mut build_cache = model.new_cache_with_capacity(TEST_MAX_POS, Glm5NextKvFormat::F16)?;
        let ids_1024 = Tensor::from_slice(&prompt_1035[..1024], (1, 1024), &dev)?;
        model.advance_prefill(&ids_1024, &mut build_cache)?;
        p_cache.save_checkpoint(&prompt_1035[..1024], &build_cache, None, false)?;

        // 1027 % 4 != 0 exercises unaligned tail + KDA conv state + MLA ring/store snapshot.
        let ids_1027_tail = Tensor::from_slice(&prompt_1035[1024..1027], (1, 3), &dev)?;
        let logits_1027 = model.forward(&ids_1027_tail, &mut build_cache)?;
        p_cache.save_checkpoint(&prompt_1035[..1027], &build_cache, Some(&logits_1027), true)?;

        let mut exact_cache = model.new_cache_with_capacity(TEST_MAX_POS, Glm5NextKvFormat::F16)?;
        let PrefixMatch::Exact {
            logits: Some(hit_logits),
        } = p_cache.lookup(&prompt_1035[..1027], TEST_MAX_POS, &mut exact_cache)?
        else {
            panic!("expected exact hit at 1027");
        };
        assert_eq!(exact_cache.seqlen, 1027);
        assert_eq!(max_abs_diff(&hit_logits, &logits_1027)?, 0.0);

        let mut cold_1035_cache =
            model.new_cache_with_capacity(TEST_MAX_POS, Glm5NextKvFormat::F16)?;
        let cold_1035_ids = Tensor::from_slice(&prompt_1035, (1, 1035), &dev)?;
        let cold_1035_logits = model.forward(&cold_1035_ids, &mut cold_1035_cache)?;
        let dec1 = Tensor::from_slice(&[11u32], (1, 1), &dev)?;
        let dec2 = Tensor::from_slice(&[19u32], (1, 1), &dev)?;
        let cold_dec1 = model.forward(&dec1, &mut cold_1035_cache)?;
        let cold_dec2 = model.forward(&dec2, &mut cold_1035_cache)?;

        let mut warm_1035_cache =
            model.new_cache_with_capacity(TEST_MAX_POS, Glm5NextKvFormat::F16)?;
        let PrefixMatch::Partial { len: hit_len } =
            p_cache.lookup(&prompt_1035, TEST_MAX_POS, &mut warm_1035_cache)?
        else {
            panic!("expected partial hit at 1027");
        };
        assert_eq!(hit_len, 1027);
        let rem_ids = Tensor::from_slice(&prompt_1035[1027..], (1, 8), &dev)?;
        let warm_1035_logits = model.forward(&rem_ids, &mut warm_1035_cache)?;
        let warm_dec1 = model.forward(&dec1, &mut warm_1035_cache)?;
        let warm_dec2 = model.forward(&dec2, &mut warm_1035_cache)?;
        assert!(max_abs_diff(&warm_1035_logits, &cold_1035_logits)? < 1e-5);
        assert!(max_abs_diff(&warm_dec1, &cold_dec1)? < 1e-5);
        assert!(max_abs_diff(&warm_dec2, &cold_dec2)? < 1e-5);

        let mut branch_1032 = prompt_1035[..1024].to_vec();
        branch_1032.extend_from_slice(&[29, 28, 27, 26, 25, 24, 23, 22]);
        let mut cold_branch_cache =
            model.new_cache_with_capacity(TEST_MAX_POS, Glm5NextKvFormat::F16)?;
        let cold_branch_ids = Tensor::from_slice(&branch_1032, (1, 1032), &dev)?;
        let cold_branch_logits = model.forward(&cold_branch_ids, &mut cold_branch_cache)?;

        let mut warm_branch_cache =
            model.new_cache_with_capacity(TEST_MAX_POS, Glm5NextKvFormat::F16)?;
        let PrefixMatch::Partial { len: boundary_len } =
            p_cache.lookup(&branch_1032, TEST_MAX_POS, &mut warm_branch_cache)?
        else {
            panic!("expected boundary partial hit at 1024");
        };
        assert_eq!(boundary_len, 1024);
        let branch_rem = Tensor::from_slice(&branch_1032[1024..], (1, 8), &dev)?;
        let warm_branch_logits = model.forward(&branch_rem, &mut warm_branch_cache)?;
        assert!(max_abs_diff(&warm_branch_logits, &cold_branch_logits)? < 1e-5);
        assert_eq!(p_cache.stats().exact_hits, 1);
        assert_eq!(p_cache.stats().gpu_hits, 3);
        Ok(())
    }

    #[test]
    fn tier2_host_ram_demotion_promotion_and_tp4_sharded_mla_gather() -> Result<()> {
        let (cfg, model) = build_test_model()?;
        let dev = Device::Cpu;
        let prompt_1036 = token_stream(1036, 5);

        let mut cold_cache = model.new_cache_with_capacity(TEST_MAX_POS, Glm5NextKvFormat::F16)?;
        let cold_ids = Tensor::from_slice(&prompt_1036, (1, 1036), &dev)?;
        let cold_logits = model.forward(&cold_ids, &mut cold_cache)?;

        let mut seed_cache = model.new_cache_with_capacity(TEST_MAX_POS, Glm5NextKvFormat::F16)?;
        let seed_ids = Tensor::from_slice(&prompt_1036[..1030], (1, 1030), &dev)?;
        let seed_logits = model.forward(&seed_ids, &mut seed_cache)?;

        let tp = 4usize;
        let shared = Arc::new(BarrierGatherShared {
            slots: StdMutex::new((0..tp).map(|_| None).collect()),
            ready: StdMutex::new(None),
            barrier: Barrier::new(tp),
        });

        std::thread::scope(|scope| -> Result<()> {
            let mut handles = Vec::with_capacity(tp);
            for rank in 0..tp {
                let cfg = &cfg;
                let model = &model;
                let seed_cache = &seed_cache;
                let seed_logits = &seed_logits;
                let cold_logits = &cold_logits;
                let prompt_1036 = &prompt_1036;
                let shared = shared.clone();
                handles.push(scope.spawn(move || -> Result<()> {
                    let dev = Device::Cpu;
                    let gather = Arc::new(BarrierGatherRank { rank, shared });
                    let mut p_cache = Glm5PrefixCache::new(
                        cfg,
                        &(0..cfg.num_hidden_layers),
                        dev.clone(),
                        Glm5PrefixCacheConfig {
                            gpu_pool_mib: Some(1),
                            host_ram_mib: 16,
                            rank,
                            tp_size: tp,
                            gather: Some(gather),
                            ..Glm5PrefixCacheConfig::default()
                        },
                    );
                    p_cache.save_checkpoint(
                        &prompt_1036[..1030],
                        seed_cache,
                        Some(seed_logits),
                        true,
                    )?;
                    let gpu_before_demote = p_cache.gpu_bytes();
                    assert!(gpu_before_demote > 0);
                    assert_eq!(p_cache.host_bytes(), 0);

                    p_cache.set_active_tokens(500_000, 1)?;
                    assert_eq!(p_cache.gpu_bytes(), 0);
                    assert!(p_cache.host_bytes() < gpu_before_demote);
                    assert!(p_cache.stats().demotions >= 2);

                    p_cache.set_active_tokens(0, 0)?;
                    let mut warm_cache =
                        model.new_cache_with_capacity(TEST_MAX_POS, Glm5NextKvFormat::F16)?;
                    let PrefixMatch::Partial { len } =
                        p_cache.lookup(prompt_1036, TEST_MAX_POS, &mut warm_cache)?
                    else {
                        panic!("expected host-promoted partial hit at 1030 on rank {rank}");
                    };
                    assert_eq!(len, 1030);
                    assert_eq!(p_cache.stats().host_hits, 1);
                    assert!(p_cache.stats().promotions >= 2);
                    assert!(p_cache.gpu_bytes() > 0);
                    assert_eq!(p_cache.host_bytes(), 0);

                    let rem_ids = Tensor::from_slice(&prompt_1036[1030..], (1, 6), &dev)?;
                    let warm_logits = model.forward(&rem_ids, &mut warm_cache)?;
                    assert!(max_abs_diff(&warm_logits, cold_logits)? < 1e-5);
                    Ok(())
                }));
            }
            for h in handles {
                h.join().expect("rank thread panicked")?;
            }
            Ok(())
        })
    }

    #[test]
    fn host_run_of_tp4_sharded_blocks_restores_as_one_span() -> Result<()> {
        const MAX_POS: usize = 4096;
        const SEED_LEN: usize = 3 * BLOCK_TOKENS + 6;
        let (cfg, model) = build_test_model_with(MAX_POS)?;
        let dev = Device::Cpu;
        let prompt = token_stream(SEED_LEN + 6, 13);

        let mut cold_cache = model.new_cache_with_capacity(MAX_POS, Glm5NextKvFormat::F16)?;
        let cold_ids = Tensor::from_slice(&prompt, (1, prompt.len()), &dev)?;
        let cold_logits = model.forward(&cold_ids, &mut cold_cache)?;

        let mut seed_cache = model.new_cache_with_capacity(MAX_POS, Glm5NextKvFormat::F16)?;
        let seed_ids = Tensor::from_slice(&prompt[..SEED_LEN], (1, SEED_LEN), &dev)?;
        let seed_logits = model.forward(&seed_ids, &mut seed_cache)?;

        let tp = 4usize;
        let shared = Arc::new(BarrierGatherShared {
            slots: StdMutex::new((0..tp).map(|_| None).collect()),
            ready: StdMutex::new(None),
            barrier: Barrier::new(tp),
        });

        std::thread::scope(|scope| -> Result<()> {
            let mut handles = Vec::with_capacity(tp);
            for rank in 0..tp {
                let cfg = &cfg;
                let model = &model;
                let seed_cache = &seed_cache;
                let seed_logits = &seed_logits;
                let cold_logits = &cold_logits;
                let prompt = &prompt;
                let shared = shared.clone();
                handles.push(scope.spawn(move || -> Result<()> {
                    let dev = Device::Cpu;
                    let gather = Arc::new(BarrierGatherRank { rank, shared });
                    let mut p_cache = Glm5PrefixCache::new(
                        cfg,
                        &(0..cfg.num_hidden_layers),
                        dev.clone(),
                        Glm5PrefixCacheConfig {
                            gpu_pool_mib: Some(0),
                            host_ram_mib: 64,
                            rank,
                            tp_size: tp,
                            gather: Some(gather),
                            ..Glm5PrefixCacheConfig::default()
                        },
                    );
                    p_cache.save_checkpoint(
                        &prompt[..SEED_LEN],
                        seed_cache,
                        Some(seed_logits),
                        true,
                    )?;
                    assert_eq!(p_cache.gpu_bytes(), 0);
                    let host_before = p_cache.host_bytes();
                    assert!(host_before > 0);

                    let mut warm_cache =
                        model.new_cache_with_capacity(MAX_POS, Glm5NextKvFormat::F16)?;
                    let PrefixMatch::Partial { len } =
                        p_cache.lookup(prompt, MAX_POS, &mut warm_cache)?
                    else {
                        panic!("expected host-run partial hit at {SEED_LEN} on rank {rank}");
                    };
                    assert_eq!(len, SEED_LEN);
                    assert_eq!(p_cache.stats().host_run_blocks, 3);
                    assert_eq!(p_cache.stats().promotions, 0);
                    assert_eq!(p_cache.gpu_bytes(), 0);
                    assert_eq!(p_cache.host_bytes(), host_before);

                    let rem_ids = Tensor::from_slice(&prompt[SEED_LEN..], (1, 6), &dev)?;
                    let warm_logits = model.forward(&rem_ids, &mut warm_cache)?;
                    assert!(max_abs_diff(&warm_logits, cold_logits)? < 1e-5);
                    Ok(())
                }));
            }
            for h in handles {
                h.join().expect("rank thread panicked")?;
            }
            Ok(())
        })
    }

    #[test]
    fn pure_host_ram_offload_mode_restores_with_zero_gpu_pool() -> Result<()> {
        let (cfg, model) = build_test_model()?;
        let dev = Device::Cpu;
        let mut p_cache = Glm5PrefixCache::new(
            &cfg,
            &(0..cfg.num_hidden_layers),
            dev.clone(),
            Glm5PrefixCacheConfig {
                gpu_pool_mib: Some(0),
                host_ram_mib: 16,
                ..Glm5PrefixCacheConfig::default()
            },
        );

        let prompt_1033 = token_stream(1033, 9);
        let mut build_cache = model.new_cache_with_capacity(TEST_MAX_POS, Glm5NextKvFormat::F16)?;
        let ids_1028 = Tensor::from_slice(&prompt_1033[..1028], (1, 1028), &dev)?;
        let logits_1028 = model.forward(&ids_1028, &mut build_cache)?;
        p_cache.save_checkpoint(&prompt_1033[..1028], &build_cache, Some(&logits_1028), true)?;
        assert_eq!(p_cache.gpu_bytes(), 0);
        assert!(p_cache.host_bytes() > 0);

        let mut exact_cache = model.new_cache_with_capacity(TEST_MAX_POS, Glm5NextKvFormat::F16)?;
        let PrefixMatch::Exact {
            logits: Some(hit_logits),
        } = p_cache.lookup(&prompt_1033[..1028], TEST_MAX_POS, &mut exact_cache)?
        else {
            panic!("expected pure-host exact hit at 1028");
        };
        assert_eq!(p_cache.gpu_bytes(), 0);
        assert_eq!(max_abs_diff(&hit_logits, &logits_1028)?, 0.0);

        let mut cold_cache = model.new_cache_with_capacity(TEST_MAX_POS, Glm5NextKvFormat::F16)?;
        let cold_ids = Tensor::from_slice(&prompt_1033, (1, 1033), &dev)?;
        let cold_logits = model.forward(&cold_ids, &mut cold_cache)?;

        let mut warm_cache = model.new_cache_with_capacity(TEST_MAX_POS, Glm5NextKvFormat::F16)?;
        let PrefixMatch::Partial { len } =
            p_cache.lookup(&prompt_1033, TEST_MAX_POS, &mut warm_cache)?
        else {
            panic!("expected pure-host partial hit at 1028");
        };
        assert_eq!(len, 1028);
        assert_eq!(p_cache.gpu_bytes(), 0);
        let rem_ids = Tensor::from_slice(&prompt_1033[1028..], (1, 5), &dev)?;
        let warm_logits = model.forward(&rem_ids, &mut warm_cache)?;
        assert!(max_abs_diff(&warm_logits, &cold_logits)? < 1e-5);
        assert_eq!(p_cache.stats().host_hits, 2);
        Ok(())
    }

    #[cfg(feature = "v100")]
    #[test]
    fn v100_cuda_latent_i8g64_pinned_async_offload_and_tp4_u32_gather() -> Result<()> {
        v100_cuda_host_offload_case_with(
            TEST_MAX_POS,
            1027,
            KdaCkptCodec::F32,
            KdaStateCodec::F32,
            0.0,
        )
    }

    #[cfg(feature = "v100")]
    #[test]
    fn v100_cuda_host_run_of_tp4_u32_blocks_restores_as_one_span() -> Result<()> {
        v100_cuda_host_offload_case_with(
            2 * TEST_MAX_POS,
            3 * BLOCK_TOKENS + 3,
            KdaCkptCodec::F32,
            KdaStateCodec::F32,
            0.0,
        )
    }

    #[cfg(feature = "v100")]
    #[test]
    fn v100_cuda_tp4_host_offload_r4i8_leapquant_roundtrip() -> Result<()> {
        v100_cuda_host_offload_case_with(
            TEST_MAX_POS,
            1027,
            KdaCkptCodec::R4i8,
            KdaStateCodec::Leapquant,
            5e-2,
        )
    }

    #[cfg(feature = "v100")]
    fn v100_cuda_host_offload_case_with(
        max_pos: usize,
        seed_len: usize,
        kda_ckpt: KdaCkptCodec,
        kda_state: KdaStateCodec,
        exact_tol: f32,
    ) -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let prompt_len = seed_len + 8;
        let run_blocks = match seed_len / BLOCK_TOKENS {
            blocks if blocks >= HOST_RUN_MIN_BLOCKS => blocks as u64,
            _ => 0,
        };
        let mut cfg = tiny_config(vec![
            Glm5NextLayerType::LinearAttention,
            Glm5NextLayerType::MlaAttention,
        ]);
        cfg.vocab_size = 64;
        cfg.hidden_size = 512;
        cfg.intermediate_size = 64;
        cfg.first_k_dense_replace = 2;
        cfg.num_attention_heads = 16;
        cfg.linear_num_heads = 8;
        cfg.linear_head_dim = 128;
        cfg.q_lora_rank = 1536;
        cfg.kv_lora_rank = 512;
        cfg.qk_nope_head_dim = 256;
        cfg.qk_rope_head_dim = 0;
        cfg.v_head_dim = 256;
        cfg.index_n_heads = 32;
        cfg.index_head_dim = 128;
        cfg.kpool_size = 4;
        cfg.index_topk = 2048;
        cfg.max_position_embeddings = max_pos;
        assert!(latent_kernels_fit(&cfg, cfg.num_attention_heads));

        let tensors = tiny_tensors(&cfg, &dev, TinyWeights::Random)?;
        let vb = mistralrs_quant::ShardedSafeTensors::wrap(tensors, DType::F16, dev.clone());
        let comm = tiny_comm(&dev)?;
        let model = Glm5NextModel::new(&cfg, vb, &comm, DType::F16)?;

        let prompt = token_stream(prompt_len, 11);
        let mut cold_cache = model.new_cache_with_capacity(max_pos, Glm5NextKvFormat::I8G64)?;
        let cold_ids = Tensor::from_slice(&prompt, (1, prompt_len), &dev)?;
        let cold_logits = model.forward(&cold_ids, &mut cold_cache)?;
        let dec_id = Tensor::from_slice(&[21u32], (1, 1), &dev)?;
        let cold_dec = model.forward(&dec_id, &mut cold_cache)?;

        let mut seed_cache = model.new_cache_with_capacity(max_pos, Glm5NextKvFormat::I8G64)?;
        let seed_ids = Tensor::from_slice(&prompt[..seed_len], (1, seed_len), &dev)?;
        let seed_logits = model.forward(&seed_ids, &mut seed_cache)?;

        let mut ref_chunked_cache =
            model.new_cache_with_capacity(max_pos, Glm5NextKvFormat::I8G64)?;
        let _ = model.forward(&seed_ids, &mut ref_chunked_cache)?;
        let rem_ref_ids = Tensor::from_slice(&prompt[seed_len..], (1, 8), &dev)?;
        let ref_chunked_logits = model.forward(&rem_ref_ids, &mut ref_chunked_cache)?;
        let ref_chunked_dec = model.forward(&dec_id, &mut ref_chunked_cache)?;

        let tp = 4usize;
        let shared = Arc::new(BarrierGatherShared {
            slots: StdMutex::new((0..tp).map(|_| None).collect()),
            ready: StdMutex::new(None),
            barrier: Barrier::new(tp),
        });
        dev.synchronize()?;
        let fwd_lock = StdMutex::new(());

        std::thread::scope(|scope| -> Result<()> {
            let mut handles = Vec::with_capacity(tp);
            for rank in 0..tp {
                let cfg = &cfg;
                let model = &model;
                let dev = &dev;
                let seed_cache = &seed_cache;
                let seed_logits = &seed_logits;
                let ref_chunked_logits = &ref_chunked_logits;
                let ref_chunked_dec = &ref_chunked_dec;
                let cold_logits = &cold_logits;
                let cold_dec = &cold_dec;
                let dec_id = &dec_id;
                let prompt = &prompt;
                let shared = shared.clone();
                let fwd_lock = &fwd_lock;
                handles.push(scope.spawn(move || -> Result<()> {
                    let gather = Arc::new(BarrierGatherRank { rank, shared });
                    let mut p_cache = Glm5PrefixCache::new(
                        cfg,
                        &(0..cfg.num_hidden_layers),
                        dev.clone(),
                        Glm5PrefixCacheConfig {
                            gpu_pool_mib: Some(0),
                            host_ram_mib: 32,
                            kv_format: Glm5NextKvFormat::I8G64,
                            kda_ckpt,
                            kda_state,
                            rank,
                            tp_size: tp,
                            gather: Some(gather),
                            ..Glm5PrefixCacheConfig::default()
                        },
                    );
                    p_cache.save_checkpoint(
                        &prompt[..seed_len],
                        seed_cache,
                        Some(seed_logits),
                        true,
                    )?;
                    assert_eq!(p_cache.gpu_bytes(), 0);
                    assert!(p_cache.host_bytes() > 0);

                    let mut exact_cache =
                        model.new_cache_with_capacity(max_pos, Glm5NextKvFormat::I8G64)?;
                    let PrefixMatch::Exact {
                        logits: Some(exact_hit),
                    } = p_cache.lookup(&prompt[..seed_len], max_pos, &mut exact_cache)?
                    else {
                        panic!(
                            "expected CUDA host-offloaded exact hit at {seed_len} on rank {rank}"
                        );
                    };
                    assert_eq!(max_abs_diff(&exact_hit, seed_logits)?, 0.0);

                    let mut warm_cache =
                        model.new_cache_with_capacity(max_pos, Glm5NextKvFormat::I8G64)?;
                    let PrefixMatch::Partial { len } =
                        p_cache.lookup(prompt, max_pos, &mut warm_cache)?
                    else {
                        panic!(
                            "expected CUDA host-offloaded partial hit at {seed_len} on rank {rank}"
                        );
                    };
                    assert_eq!(len, seed_len);
                    assert_eq!(p_cache.stats().host_hits, 2);
                    assert_eq!(p_cache.stats().host_run_blocks, 2 * run_blocks);

                    let (warm_logits, warm_dec) = {
                        let _guard = fwd_lock.lock().unwrap_or_else(|e| e.into_inner());
                        let rem_ids = Tensor::from_slice(&prompt[seed_len..], (1, 8), dev)?;
                        let wl = model.forward(&rem_ids, &mut warm_cache)?;
                        let wd = model.forward(dec_id, &mut warm_cache)?;
                        dev.synchronize()?;
                        (wl, wd)
                    };
                    let warm_diff = max_abs_diff(&warm_logits, ref_chunked_logits)?;
                    let dec_diff = max_abs_diff(&warm_dec, ref_chunked_dec)?;
                    let match_ok = warm_diff.is_finite()
                        && dec_diff.is_finite()
                        && if exact_tol == 0.0 {
                            warm_diff == 0.0 && dec_diff == 0.0
                        } else {
                            warm_diff <= exact_tol && dec_diff <= exact_tol
                        };
                    if !match_ok {
                        let ref_bad = count_non_finite(ref_chunked_logits)?;
                        let warm_bad = count_non_finite(&warm_logits)?;
                        let ref_dec_bad = count_non_finite(ref_chunked_dec)?;
                        let warm_dec_bad = count_non_finite(&warm_dec)?;
                        let warm_rec_bad = kda_recurrent_non_finite(&warm_cache)?;
                        panic!(
                            "CUDA offload mismatch rank={rank} seed_len={seed_len} kda_ckpt={kda_ckpt:?} kda_state={kda_state:?} warm_diff={warm_diff:?} dec_diff={dec_diff:?} tol={exact_tol} ref_bad={ref_bad} warm_bad={warm_bad} ref_dec_bad={ref_dec_bad} warm_dec_bad={warm_dec_bad} warm_rec_bad={warm_rec_bad}"
                        );
                    }
                    assert!(max_abs_diff(&warm_logits, cold_logits)? < 5e-2);
                    assert!(max_abs_diff(&warm_dec, cold_dec)? < 5e-2);
                    Ok(())
                }));
            }
            for h in handles {
                h.join().expect("CUDA rank thread panicked")?;
            }
            Ok(())
        })
    }

    fn synthesize_long_cache(
        model: &Glm5NextModel,
        max_pos: usize,
        num_blocks: usize,
        tail_len: usize,
    ) -> Result<(Glm5NextCache, Tensor)> {
        let dev = Device::Cpu;
        let base_len = BLOCK_TOKENS + tail_len;
        let base_tokens = token_stream(base_len, 17);
        let mut base_cache = model.new_cache_with_capacity(max_pos, Glm5NextKvFormat::F16)?;
        let base_ids = Tensor::from_slice(&base_tokens, (1, base_len), &dev)?;
        let base_logits = model.forward(&base_ids, &mut base_cache)?;

        let total_len = num_blocks * BLOCK_TOKENS + tail_len;
        let mut out_cache = model.new_cache_with_capacity(max_pos, Glm5NextKvFormat::F16)?;
        for (src_layer, dst_layer) in base_cache.layers.iter().zip(out_cache.layers.iter_mut()) {
            match (src_layer, dst_layer) {
                (Glm5NextLayerCache::Kda(src_k), Glm5NextLayerCache::Kda(dst_k)) => {
                    let snap = src_k.capture_snapshot()?.expect("populated KDA state");
                    dst_k.restore_snapshot(&snap)?;
                }
                (Glm5NextLayerCache::Mla(src_m), Glm5NextLayerCache::Mla(dst_m)) => {
                    let base_span = src_m
                        .capture_span(0, BLOCK_TOKENS)?
                        .expect("populated base MLA block");
                    let tail_span = if tail_len > 0 {
                        Some(
                            src_m
                                .capture_span(BLOCK_TOKENS, tail_len)?
                                .expect("populated tail MLA span"),
                        )
                    } else {
                        None
                    };
                    dst_m.prepare_restore(total_len, max_pos, &MlaRing::Reference)?;
                    for b in 0..num_blocks {
                        let delta = (b as f64 + 1.0) * 0.015625;
                        let perturbed = match &base_span {
                            MlaSpan::Reference {
                                latent,
                                k_idx,
                                gate,
                            } => MlaSpan::Reference {
                                latent: (latent + delta)?,
                                k_idx: (k_idx + delta)?,
                                gate: gate.clone(),
                            },
                            #[cfg(feature = "v100")]
                            MlaSpan::Latent { .. } => unreachable!("CPU uses reference MLA store"),
                        };
                        dst_m.restore_span_at(b * BLOCK_TOKENS, &perturbed)?;
                    }
                    if let Some(tail) = &tail_span {
                        dst_m.restore_span_at(num_blocks * BLOCK_TOKENS, tail)?;
                    }
                    dst_m.finish_restore(total_len)?;
                }
                _ => unreachable!("matching layer order"),
            }
        }
        out_cache.seqlen = total_len;
        Ok((out_cache, base_logits))
    }

    #[test]
    fn windowed_streaming_restore_over_20_blocks_matches_uninterrupted_cache() -> Result<()> {
        const STREAM_BLOCKS: usize = 21;
        const STREAM_TAIL: usize = 19;
        const SEED_LEN: usize = STREAM_BLOCKS * BLOCK_TOKENS + STREAM_TAIL;
        const REM_LEN: usize = 8;
        const MAX_POS: usize = 24 * BLOCK_TOKENS;

        let (cfg, model) = build_test_model_with(MAX_POS)?;
        let dev = Device::Cpu;
        let prompt = token_stream(SEED_LEN + REM_LEN, 23);
        let cold_other = token_stream(2 * BLOCK_TOKENS, 41);

        let (seed_cache, seed_logits) =
            synthesize_long_cache(&model, MAX_POS, STREAM_BLOCKS, STREAM_TAIL)?;
        let (cold_other_cache, _) = synthesize_long_cache(&model, MAX_POS, 2, 0)?;

        let mut uninterrupted = model.new_cache_with_capacity(MAX_POS, Glm5NextKvFormat::F16)?;
        {
            let mut tmp_pc = Glm5PrefixCache::new(
                &cfg,
                &(0..cfg.num_hidden_layers),
                dev.clone(),
                Glm5PrefixCacheConfig {
                    gpu_pool_mib: Some(64),
                    host_ram_mib: 0,
                    ..Glm5PrefixCacheConfig::default()
                },
            );
            tmp_pc.save_checkpoint(&prompt[..SEED_LEN], &seed_cache, Some(&seed_logits), true)?;
            let PrefixMatch::Partial { len } =
                tmp_pc.lookup(&prompt, MAX_POS, &mut uninterrupted)?
            else {
                panic!("expected reference partial hit");
            };
            assert_eq!(len, SEED_LEN);
        }
        let rem_ids = Tensor::from_slice(&prompt[SEED_LEN..], (1, REM_LEN), &dev)?;
        let dec_id = Tensor::from_slice(&[14u32], (1, 1), &dev)?;
        let expected_logits = model.forward(&rem_ids, &mut uninterrupted)?;
        let expected_dec = model.forward(&dec_id, &mut uninterrupted)?;

        let tp = 4usize;
        let shared = Arc::new(BarrierGatherShared {
            slots: StdMutex::new((0..tp).map(|_| None).collect()),
            ready: StdMutex::new(None),
            barrier: Barrier::new(tp),
        });

        std::thread::scope(|scope| -> Result<()> {
            let mut handles = Vec::with_capacity(tp);
            for rank in 0..tp {
                let cfg = &cfg;
                let model = &model;
                let seed_cache = &seed_cache;
                let seed_logits = &seed_logits;
                let cold_other_cache = &cold_other_cache;
                let cold_other = &cold_other;
                let prompt = &prompt;
                let rem_ids = &rem_ids;
                let dec_id = &dec_id;
                let expected_logits = &expected_logits;
                let expected_dec = &expected_dec;
                let shared = shared.clone();
                handles.push(scope.spawn(move || -> Result<()> {
                    let dev = Device::Cpu;
                    let gather = Arc::new(BarrierGatherRank { rank, shared });
                    let mut p_cache = Glm5PrefixCache::new(
                        cfg,
                        &(0..cfg.num_hidden_layers),
                        dev,
                        Glm5PrefixCacheConfig {
                            gpu_pool_mib: Some(0),
                            host_ram_mib: 64,
                            rank,
                            tp_size: tp,
                            gather: Some(gather),
                            ..Glm5PrefixCacheConfig::default()
                        },
                    );
                    p_cache.save_checkpoint(cold_other, cold_other_cache, None, false)?;
                    p_cache.save_checkpoint(
                        &prompt[..SEED_LEN],
                        seed_cache,
                        Some(seed_logits),
                        true,
                    )?;
                    assert_eq!(p_cache.gpu_bytes(), 0);
                    assert!(p_cache.host_bytes() > 0);
                    assert!(p_cache.stats().demotions >= (STREAM_BLOCKS + 1) as u64);

                    let mut streamed =
                        model.new_cache_with_capacity(MAX_POS, Glm5NextKvFormat::F16)?;
                    let PrefixMatch::Partial { len } =
                        p_cache.lookup(prompt, MAX_POS, &mut streamed)?
                    else {
                        panic!("expected streamed host partial hit at {SEED_LEN} on rank {rank}");
                    };
                    assert_eq!(len, SEED_LEN);
                    assert_eq!(p_cache.stats().host_run_blocks, STREAM_BLOCKS as u64);
                    assert_eq!(p_cache.stats().promotions, 0);
                    assert_eq!(p_cache.gpu_bytes(), 0);

                    let got_logits = model.forward(rem_ids, &mut streamed)?;
                    let got_dec = model.forward(dec_id, &mut streamed)?;
                    assert_eq!(max_abs_diff(&got_logits, expected_logits)?, 0.0);
                    assert_eq!(max_abs_diff(&got_dec, expected_dec)?, 0.0);
                    Ok(())
                }));
            }
            for h in handles {
                h.join().expect("rank thread panicked")?;
            }
            Ok(())
        })
    }

    #[test]
    fn save_checkpoint_incrementally_demotes_blocks_under_zero_gpu_pool() -> Result<()> {
        const BOUNDARY_BLOCKS: usize = 4;
        const BOUNDARY_LEN: usize = BOUNDARY_BLOCKS * BLOCK_TOKENS;
        const TAIL_BLOCKS: usize = 5;
        const TAIL_REM: usize = 13;
        const TAIL_LEN: usize = TAIL_BLOCKS * BLOCK_TOKENS + TAIL_REM;
        const MAX_POS: usize = 7 * BLOCK_TOKENS;

        let (cfg, model) = build_test_model_with(MAX_POS)?;
        let dev = Device::Cpu;
        let prompt = token_stream(TAIL_LEN + 6, 31);
        let (boundary_cache, _) = synthesize_long_cache(&model, MAX_POS, BOUNDARY_BLOCKS, 0)?;
        let (tail_cache, tail_logits) =
            synthesize_long_cache(&model, MAX_POS, TAIL_BLOCKS, TAIL_REM)?;

        let mut p_cache = Glm5PrefixCache::new(
            &cfg,
            &(0..cfg.num_hidden_layers),
            dev.clone(),
            Glm5PrefixCacheConfig {
                gpu_pool_mib: Some(0),
                host_ram_mib: 32,
                ..Glm5PrefixCacheConfig::default()
            },
        );

        p_cache.save_checkpoint(&prompt[..BOUNDARY_LEN], &boundary_cache, None, false)?;
        assert_eq!(p_cache.gpu_bytes(), 0);
        assert!(p_cache.host_bytes() > 0);
        assert_eq!(p_cache.stats().demotions, (BOUNDARY_BLOCKS + 1) as u64);

        p_cache.save_checkpoint(&prompt[..TAIL_LEN], &tail_cache, Some(&tail_logits), true)?;
        assert_eq!(p_cache.gpu_bytes(), 0);
        assert!(p_cache.host_bytes() > 0);
        assert_eq!(
            p_cache.stats().demotions,
            (BOUNDARY_BLOCKS + 1 + 1 + 1) as u64
        );

        let mut hit_exact = model.new_cache_with_capacity(MAX_POS, Glm5NextKvFormat::F16)?;
        let PrefixMatch::Exact {
            logits: Some(restored_logits),
        } = p_cache.lookup(&prompt[..TAIL_LEN], MAX_POS, &mut hit_exact)?
        else {
            panic!("expected exact hit on incrementally demoted tail checkpoint");
        };
        assert_eq!(hit_exact.seqlen, TAIL_LEN);
        assert_eq!(p_cache.gpu_bytes(), 0);
        assert_eq!(max_abs_diff(&restored_logits, &tail_logits)?, 0.0);

        let mut branch_prompt = prompt[..BOUNDARY_LEN].to_vec();
        branch_prompt.extend_from_slice(&[3, 1, 4, 1, 5]);
        let mut hit_boundary = model.new_cache_with_capacity(MAX_POS, Glm5NextKvFormat::F16)?;
        let PrefixMatch::Partial { len } =
            p_cache.lookup(&branch_prompt, MAX_POS, &mut hit_boundary)?
        else {
            panic!("expected partial hit at incrementally demoted boundary");
        };
        assert_eq!(len, BOUNDARY_LEN);
        assert_eq!(p_cache.gpu_bytes(), 0);
        Ok(())
    }

    #[test]
    fn hibernate_and_resume_active_cache_preserves_exact_logits_and_swap_accounting() -> Result<()>
    {
        const ALIGNED_LEN: usize = 2 * BLOCK_TOKENS;
        const UNALIGNED_LEN: usize = 2 * BLOCK_TOKENS + 37;
        const SHORT_LEN: usize = 37;
        const MULTI_WINDOW_BLOCKS: usize = 10;
        const MULTI_WINDOW_TAIL: usize = 29;
        const MULTI_WINDOW_LEN: usize = MULTI_WINDOW_BLOCKS * BLOCK_TOKENS + MULTI_WINDOW_TAIL;
        const MAX_POS: usize = 12 * BLOCK_TOKENS;

        let (cfg, model) = build_test_model_with(MAX_POS)?;
        let dev = Device::Cpu;
        let mut p_cache = Glm5PrefixCache::new(
            &cfg,
            &(0..cfg.num_hidden_layers),
            dev.clone(),
            Glm5PrefixCacheConfig {
                gpu_pool_mib: Some(0),
                host_ram_mib: 1,
                ..Glm5PrefixCacheConfig::default()
            },
        );

        let empty_cache = model.new_cache_with_capacity(64, Glm5NextKvFormat::F16)?;
        let hib_zero = p_cache.hibernate_active_cache(&empty_cache)?;
        assert_eq!(hib_zero.seqlen(), 0);
        assert_eq!(hib_zero.host_bytes(), 0);
        assert_eq!(p_cache.swap_host_bytes(), 0);
        let mut resumed_zero = model.new_cache_with_capacity(64, Glm5NextKvFormat::F16)?;
        p_cache.resume_hibernated_cache(hib_zero, MAX_POS, &mut resumed_zero)?;
        assert_eq!(resumed_zero.seqlen, 0);
        assert_eq!(resumed_zero.mla_capacity(), MAX_POS);

        let next_chunk = Tensor::from_slice(&[7u32, 13, 21, 5, 18], (1, 5), &dev)?;
        let dec_tok = Tensor::from_slice(&[27u32], (1, 1), &dev)?;

        let short_tokens = token_stream(SHORT_LEN, 7);
        let mut short_cache = model.new_cache_with_capacity(MAX_POS, Glm5NextKvFormat::F16)?;
        let short_ids = Tensor::from_slice(&short_tokens, (1, SHORT_LEN), &dev)?;
        model.forward(&short_ids, &mut short_cache)?;
        let hib_short = p_cache.hibernate_active_cache(&short_cache)?;
        assert_eq!(hib_short.seqlen(), SHORT_LEN);
        assert!(hib_short.host_bytes() > 0);
        assert_eq!(p_cache.swap_host_bytes(), hib_short.host_bytes());
        let short_ref_logits = model.forward(&next_chunk, &mut short_cache)?;
        let short_ref_dec = model.forward(&dec_tok, &mut short_cache)?;
        p_cache.resume_hibernated_cache(hib_short, MAX_POS, &mut short_cache)?;
        assert_eq!(p_cache.swap_host_bytes(), 0);
        assert_eq!(short_cache.seqlen, SHORT_LEN);
        let short_got_logits = model.forward(&next_chunk, &mut short_cache)?;
        let short_got_dec = model.forward(&dec_tok, &mut short_cache)?;
        assert_eq!(max_abs_diff(&short_got_logits, &short_ref_logits)?, 0.0);
        assert_eq!(max_abs_diff(&short_got_dec, &short_ref_dec)?, 0.0);

        for (blocks, tail) in [(2usize, 0usize), (2usize, UNALIGNED_LEN - ALIGNED_LEN)] {
            let expected_seqlen = blocks * BLOCK_TOKENS + tail;
            let (mut active, _) = synthesize_long_cache(&model, MAX_POS, blocks, tail)?;
            let hib = p_cache.hibernate_active_cache(&active)?;
            assert_eq!(hib.seqlen(), expected_seqlen);
            assert!(hib.host_bytes() > 0);
            assert_eq!(p_cache.swap_host_bytes(), hib.host_bytes());

            let ref_logits = model.forward(&next_chunk, &mut active)?;
            let ref_dec = model.forward(&dec_tok, &mut active)?;

            p_cache.resume_hibernated_cache(hib, MAX_POS, &mut active)?;
            assert_eq!(p_cache.swap_host_bytes(), 0);
            assert_eq!(active.seqlen, expected_seqlen);

            let got_logits = model.forward(&next_chunk, &mut active)?;
            let got_dec = model.forward(&dec_tok, &mut active)?;
            assert_eq!(max_abs_diff(&got_logits, &ref_logits)?, 0.0);
            assert_eq!(max_abs_diff(&got_dec, &ref_dec)?, 0.0);
        }

        let cold_prompt = token_stream(12 * BLOCK_TOKENS, 53);
        let (cold_cache, _) = synthesize_long_cache(&model, MAX_POS, 12, 0)?;
        p_cache.save_checkpoint(&cold_prompt, &cold_cache, None, false)?;
        assert!(p_cache.host_bytes() > 0);

        let (mut long_active, _) =
            synthesize_long_cache(&model, MAX_POS, MULTI_WINDOW_BLOCKS, MULTI_WINDOW_TAIL)?;
        let hib_drop = p_cache.hibernate_active_cache(&long_active)?;
        assert_eq!(hib_drop.seqlen(), MULTI_WINDOW_LEN);
        assert_eq!(p_cache.swap_host_bytes(), hib_drop.host_bytes());
        assert!(p_cache.stats().host_evictions > 0);
        p_cache.drop_hibernated_slot(hib_drop);
        assert_eq!(p_cache.swap_host_bytes(), 0);

        let tp = 4usize;
        let shared = Arc::new(BarrierGatherShared {
            slots: StdMutex::new((0..tp).map(|_| None).collect()),
            ready: StdMutex::new(None),
            barrier: Barrier::new(tp),
        });
        let hib_single = p_cache.hibernate_active_cache(&long_active)?;
        let single_rank_bytes = hib_single.host_bytes();
        p_cache.drop_hibernated_slot(hib_single);
        let long_ref_logits = model.forward(&next_chunk, &mut long_active)?;
        let long_ref_dec = model.forward(&dec_tok, &mut long_active)?;
        let (long_seed, _) =
            synthesize_long_cache(&model, MAX_POS, MULTI_WINDOW_BLOCKS, MULTI_WINDOW_TAIL)?;

        std::thread::scope(|scope| -> Result<()> {
            let mut handles = Vec::with_capacity(tp);
            for rank in 0..tp {
                let cfg = &cfg;
                let model = &model;
                let long_seed = &long_seed;
                let next_chunk = &next_chunk;
                let dec_tok = &dec_tok;
                let long_ref_logits = &long_ref_logits;
                let long_ref_dec = &long_ref_dec;
                let shared = shared.clone();
                handles.push(scope.spawn(move || -> Result<()> {
                    let gather = Arc::new(BarrierGatherRank { rank, shared });
                    let mut tp_pc = Glm5PrefixCache::new(
                        cfg,
                        &(0..cfg.num_hidden_layers),
                        Device::Cpu,
                        Glm5PrefixCacheConfig {
                            gpu_pool_mib: Some(0),
                            host_ram_mib: 16,
                            rank,
                            tp_size: tp,
                            gather: Some(gather),
                            ..Glm5PrefixCacheConfig::default()
                        },
                    );
                    let hib = tp_pc.hibernate_active_cache(long_seed)?;
                    assert!(hib.host_bytes() < single_rank_bytes);
                    assert_eq!(tp_pc.swap_host_bytes(), hib.host_bytes());

                    let mut resumed =
                        model.new_cache_with_capacity(MAX_POS, Glm5NextKvFormat::F16)?;
                    tp_pc.resume_hibernated_cache(hib, MAX_POS, &mut resumed)?;
                    assert_eq!(tp_pc.swap_host_bytes(), 0);
                    assert_eq!(resumed.seqlen, MULTI_WINDOW_LEN);

                    let got_logits = model.forward(next_chunk, &mut resumed)?;
                    let got_dec = model.forward(dec_tok, &mut resumed)?;
                    assert_eq!(max_abs_diff(&got_logits, long_ref_logits)?, 0.0);
                    assert_eq!(max_abs_diff(&got_dec, long_ref_dec)?, 0.0);
                    Ok(())
                }));
            }
            for h in handles {
                h.join().expect("TP hibernate rank panicked")?;
            }
            Ok(())
        })
    }

    #[cfg(feature = "v100")]
    #[test]
    fn v100_cuda_hibernate_and_resume_unaligned_latent_cache() -> Result<()> {
        const SEED_LEN: usize = 2 * BLOCK_TOKENS + 37;
        const MAX_POS: usize = 3 * BLOCK_TOKENS;
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let mut cfg = tiny_config(vec![
            Glm5NextLayerType::LinearAttention,
            Glm5NextLayerType::MlaAttention,
        ]);
        cfg.vocab_size = 64;
        cfg.hidden_size = 512;
        cfg.intermediate_size = 64;
        cfg.first_k_dense_replace = 2;
        cfg.num_attention_heads = 16;
        cfg.linear_num_heads = 8;
        cfg.linear_head_dim = 128;
        cfg.q_lora_rank = 1536;
        cfg.kv_lora_rank = 512;
        cfg.qk_nope_head_dim = 256;
        cfg.qk_rope_head_dim = 0;
        cfg.v_head_dim = 256;
        cfg.index_n_heads = 32;
        cfg.index_head_dim = 128;
        cfg.kpool_size = 4;
        cfg.index_topk = 2048;
        cfg.max_position_embeddings = MAX_POS;

        let tensors = tiny_tensors(&cfg, &dev, TinyWeights::Random)?;
        let vb = mistralrs_quant::ShardedSafeTensors::wrap(tensors, DType::F16, dev.clone());
        let comm = tiny_comm(&dev)?;
        let model = Glm5NextModel::new(&cfg, vb, &comm, DType::F16)?;

        let prompt = token_stream(SEED_LEN, 19);
        let mut active = model.new_cache_with_capacity(MAX_POS, Glm5NextKvFormat::I8G64)?;
        let seed_ids = Tensor::from_slice(&prompt, (1, SEED_LEN), &dev)?;
        model.forward(&seed_ids, &mut active)?;

        let mut p_cache = Glm5PrefixCache::new(
            &cfg,
            &(0..cfg.num_hidden_layers),
            dev.clone(),
            Glm5PrefixCacheConfig {
                gpu_pool_mib: Some(0),
                host_ram_mib: 32,
                kv_format: Glm5NextKvFormat::I8G64,
                kda_ckpt: KdaCkptCodec::F32,
                kda_state: KdaStateCodec::F32,
                ..Glm5PrefixCacheConfig::default()
            },
        );
        let hib = p_cache.hibernate_active_cache(&active)?;
        assert_eq!(hib.seqlen(), SEED_LEN);
        assert_eq!(p_cache.swap_host_bytes(), hib.host_bytes());

        let next_ids = Tensor::from_slice(&[9u32, 15, 22, 4, 11], (1, 5), &dev)?;
        let dec_id = Tensor::from_slice(&[17u32], (1, 1), &dev)?;
        let ref_logits = model.forward(&next_ids, &mut active)?;
        let ref_dec = model.forward(&dec_id, &mut active)?;

        p_cache.resume_hibernated_cache(hib, MAX_POS, &mut active)?;
        assert_eq!(p_cache.swap_host_bytes(), 0);
        assert_eq!(active.seqlen, SEED_LEN);

        let got_logits = model.forward(&next_ids, &mut active)?;
        let got_dec = model.forward(&dec_id, &mut active)?;
        assert_eq!(max_abs_diff(&got_logits, &ref_logits)?, 0.0);
        assert_eq!(max_abs_diff(&got_dec, &ref_dec)?, 0.0);
        Ok(())
    }

    fn full_scale_glm5_cfg() -> Glm5NextConfig {
        let mut layer_types = Vec::with_capacity(45);
        for idx in 0..45 {
            if idx % 5 == 4 {
                layer_types.push(Glm5NextLayerType::MlaAttention);
            } else {
                layer_types.push(Glm5NextLayerType::LinearAttention);
            }
        }
        let mut cfg = tiny_config(layer_types);
        cfg.vocab_size = 151_552;
        cfg.hidden_size = 4_096;
        cfg.num_attention_heads = 32;
        cfg.linear_num_heads = 32;
        cfg.linear_head_dim = 128;
        cfg.linear_conv_kernel_dim = 4;
        cfg.kv_lora_rank = 512;
        cfg.index_head_dim = 128;
        cfg.kpool_size = 4;
        cfg
    }

    #[test]
    fn proc_meminfo_parser_reads_mem_available() {
        let sample = "MemTotal:       263848192 kB\nMemFree:         12345678 kB\nMemAvailable:   201326592 kB\nBuffers:          1048576 kB\n";
        assert_eq!(
            parse_proc_mem_available_bytes(sample),
            Some(201_326_592 * 1024)
        );
        assert_eq!(parse_proc_mem_available_bytes("MemTotal: 1024 kB\n"), None);
    }

    #[test]
    fn auto_host_ram_scales_up_to_min_512k_tokens_and_55pct_mem_available() {
        let cfg = full_scale_glm5_cfg();
        let spec_pp2 = 0..23;
        let base_ctx = AutoHostRamCtx {
            model_cfg: &cfg,
            spec_layers: &spec_pp2,
            kv_format: Glm5NextKvFormat::I8G64,
            tp_size: 4,
            num_stages: 2,
            is_cuda: true,
            mem_available_bytes: None,
        };
        assert_eq!(
            RamCacheCap::Auto.resolve_mib(base_ctx),
            DEFAULT_HOST_RAM_MIB
        );
        assert_eq!(RamCacheCap::Mib(131_072).resolve_mib(base_ctx), 131_072);

        let small_host = AutoHostRamCtx {
            tp_size: 1,
            num_stages: 1,
            mem_available_bytes: Some(64 * GIB_U64),
            ..base_ctx
        };
        assert_eq!(auto_host_ram_mib(small_host), DEFAULT_HOST_RAM_MIB);

        let mem_96g = AutoHostRamCtx {
            mem_available_bytes: Some(96 * GIB_U64),
            ..base_ctx
        };
        assert_eq!(auto_host_ram_mib(mem_96g), 6_758);

        let mem_156g = AutoHostRamCtx {
            mem_available_bytes: Some(156 * GIB_U64),
            ..base_ctx
        };
        assert_eq!(auto_host_ram_mib(mem_156g), 10_982);

        let mem_160g = AutoHostRamCtx {
            mem_available_bytes: Some(160 * GIB_U64),
            ..base_ctx
        };
        assert_eq!(auto_host_ram_mib(mem_160g), 11_264);

        let mem_512g = AutoHostRamCtx {
            mem_available_bytes: Some(512 * GIB_U64),
            ..base_ctx
        };
        let large_mib = auto_host_ram_mib(mem_512g);
        assert!(large_mib > DEFAULT_HOST_RAM_MIB);
        assert!(large_mib <= 16_384);
        assert_eq!(
            auto_host_ram_mib(AutoHostRamCtx {
                mem_available_bytes: Some(1024 * GIB_U64),
                ..base_ctx
            }),
            large_mib
        );
    }

    #[test]
    fn memory_profile_shards_tp8_prefix_blocks_instead_of_replicating() {
        let cfg = full_scale_glm5_cfg();
        let shared = Arc::new(BarrierGatherShared {
            slots: StdMutex::new((0..8).map(|_| None).collect()),
            ready: StdMutex::new(None),
            barrier: Barrier::new(8),
        });
        let gather = Arc::new(BarrierGatherRank { rank: 0, shared });
        let cache_cfg = Glm5PrefixCacheConfig {
            host_ram_mib: 10_982,
            kv_format: Glm5NextKvFormat::I8G64,
            tp_size: 8,
            gather: Some(gather),
            ..Glm5PrefixCacheConfig::default()
        };
        let profile = MemoryProfile::new(&cfg, &(0..cfg.num_hidden_layers), &cache_cfg, true);
        assert!(profile.should_shard_latent(false));
        assert!(profile.should_shard_latent(true));
        assert_eq!(
            profile.prefix_mla_block_host_bytes(),
            profile.mla_block_gpu_bytes() / 8
        );
    }

    #[test]
    fn legacy_ram_cache_startup_advisory_triggers_only_on_small_explicit_caps() {
        assert!(should_advise_legacy_ram_cache(
            RamCacheCap::Mib(16_384),
            262_400,
            Some(128 * GIB_U64),
        ));
        assert!(should_advise_legacy_ram_cache(
            RamCacheCap::Mib(4_096),
            65_536,
            Some(64 * GIB_U64),
        ));
        assert!(!should_advise_legacy_ram_cache(
            RamCacheCap::Auto,
            262_400,
            Some(256 * GIB_U64),
        ));
        assert!(!should_advise_legacy_ram_cache(
            RamCacheCap::Mib(131_072),
            262_400,
            Some(256 * GIB_U64),
        ));
        assert!(!should_advise_legacy_ram_cache(
            RamCacheCap::Mib(16_384),
            32_768,
            Some(256 * GIB_U64),
        ));
        assert!(!should_advise_legacy_ram_cache(
            RamCacheCap::Mib(16_384),
            262_400,
            Some(32 * GIB_U64),
        ));
    }

    #[test]
    fn should_checkpoint_prefill_span_fires_on_both_whole_and_pipelined_chunks() {
        let mut whole_hits = Vec::new();
        for k in 0..5 {
            let start = k * 4096;
            let end = start + 4096;
            if should_checkpoint_prefill_span(start, end) {
                whole_hits.push(end);
            }
        }
        assert_eq!(whole_hits, vec![16_384]);

        let mut pp_hits = Vec::new();
        let mut cur = 0usize;
        for step in [2048usize]
            .into_iter()
            .chain(std::iter::repeat_n(4096usize, 17))
        {
            let next = cur + step;
            if should_checkpoint_prefill_span(cur, next) {
                pp_hits.push(next);
            }
            cur = next;
        }
        assert_eq!(pp_hits, vec![18_432, 34_816, 51_200, 67_584]);
        assert!(!should_checkpoint_prefill_span(16_000, 16_500));
    }

    #[test]
    fn r4i8_kda_checkpoint_shrinks_3_37x_and_preserves_state_buffers() -> Result<()> {
        let mut full_cfg = full_scale_glm5_cfg();
        full_cfg.linear_num_heads = 64;
        let tp4_f32 = MemoryProfile::new(
            &full_cfg,
            &(0..23),
            &Glm5PrefixCacheConfig {
                tp_size: 4,
                kda_ckpt: KdaCkptCodec::F32,
                ..Glm5PrefixCacheConfig::default()
            },
            true,
        );
        let tp4_r4i8 = MemoryProfile::new(
            &full_cfg,
            &(0..23),
            &Glm5PrefixCacheConfig {
                tp_size: 4,
                kda_ckpt: KdaCkptCodec::R4i8,
                ..Glm5PrefixCacheConfig::default()
            },
            true,
        );
        let conv_tp4_bytes = 3 * (16 * 128) * 3 * 4;
        assert_eq!(tp4_f32.kda_ckpt_layer_bytes - conv_tp4_bytes, 1_048_576);
        assert_eq!(tp4_r4i8.kda_ckpt_layer_bytes - conv_tp4_bytes, 311_296);
        assert_eq!(tp4_r4i8.kda_live_layer_bytes, tp4_f32.kda_live_layer_bytes);
        let tp1_18_f32_rec = 18 * 64 * 128 * 128 * 4;
        let tp1_18_r4i8_rec = 18 * 64 * LEAPQUANT_HEAD_BYTES;
        assert_eq!(tp1_18_f32_rec, 72 * MIB);
        assert_eq!(tp1_18_r4i8_rec * 8, 171 * MIB);

        let dev = Device::Cpu;
        let mut cfg = tiny_config(vec![
            Glm5NextLayerType::LinearAttention,
            Glm5NextLayerType::MlaAttention,
        ]);
        cfg.hidden_size = 64;
        cfg.linear_num_heads = 2;
        cfg.linear_head_dim = LEAPQUANT_DIM;
        cfg.max_position_embeddings = 128;
        let tensors = tiny_tensors(&cfg, &dev, TinyWeights::Random)?;
        let vb = mistralrs_quant::ShardedSafeTensors::wrap(tensors, DType::F32, dev.clone());
        let comm = tiny_comm(&dev)?;
        let model = Glm5NextModel::new(&cfg, vb, &comm, DType::F32)?;

        let prompt = token_stream(36, 5);
        let mut seed_cache = model.new_cache_with_capacity(128, Glm5NextKvFormat::F16)?;
        let seed_ids = Tensor::from_slice(&prompt[..24], (1, 24), &dev)?;
        let seed_logits = model.forward(&seed_ids, &mut seed_cache)?;

        let mut pc_f32 = Glm5PrefixCache::new(
            &cfg,
            &(0..cfg.num_hidden_layers),
            dev.clone(),
            Glm5PrefixCacheConfig {
                gpu_pool_mib: Some(0),
                host_ram_mib: 16,
                kda_ckpt: KdaCkptCodec::F32,
                ..Glm5PrefixCacheConfig::default()
            },
        );
        let mut pc_r4i8 = Glm5PrefixCache::new(
            &cfg,
            &(0..cfg.num_hidden_layers),
            dev.clone(),
            Glm5PrefixCacheConfig {
                gpu_pool_mib: Some(0),
                host_ram_mib: 16,
                kda_ckpt: KdaCkptCodec::R4i8,
                ..Glm5PrefixCacheConfig::default()
            },
        );
        pc_f32.save_checkpoint(&prompt[..24], &seed_cache, Some(&seed_logits), true)?;
        pc_r4i8.save_checkpoint(&prompt[..24], &seed_cache, Some(&seed_logits), true)?;
        let expected_saving = 2 * (LEAPQUANT_DIM * LEAPQUANT_DIM * 4 - LEAPQUANT_HEAD_BYTES);
        assert_eq!(pc_f32.host_bytes() - pc_r4i8.host_bytes(), expected_saving);

        let mut cold_cache = model.new_cache_with_capacity(128, Glm5NextKvFormat::F16)?;
        let cold_ids = Tensor::from_slice(&prompt, (1, 36), &dev)?;
        let cold_logits = model.forward(&cold_ids, &mut cold_cache)?;

        let mut warm_cache = model.new_cache_with_capacity(128, Glm5NextKvFormat::F16)?;
        let _ = model.forward(&seed_ids, &mut warm_cache)?;
        let before_ids = warm_cache.state_buffers();
        let PrefixMatch::Partial { len } = pc_r4i8.lookup(&prompt, 128, &mut warm_cache)? else {
            panic!("expected R4i8 partial hit");
        };
        assert_eq!(len, 24);
        assert_eq!(warm_cache.state_buffers(), before_ids);

        let rem_ids = Tensor::from_slice(&prompt[24..], (1, 12), &dev)?;
        let warm_logits = model.forward(&rem_ids, &mut warm_cache)?;
        assert!(max_abs_diff(&warm_logits, &cold_logits)? < 5e-3);

        let before_resume_ids = warm_cache.state_buffers();
        let hib = pc_r4i8.hibernate_active_cache(&warm_cache)?;
        let hib_f32 = pc_f32.hibernate_active_cache(&warm_cache)?;
        assert_eq!(hib_f32.host_bytes() - hib.host_bytes(), expected_saving);
        pc_r4i8.resume_hibernated_cache(hib, 128, &mut warm_cache)?;
        assert_eq!(warm_cache.state_buffers(), before_resume_ids);
        pc_f32.drop_hibernated_slot(hib_f32);
        Ok(())
    }

    #[test]
    fn mid_boundary_checkpoint_restores_exact_prefix_after_single_pass() -> Result<()> {
        let (cfg, model) = build_test_model()?;
        let dev = Device::Cpu;
        let total_a = BLOCK_TOKENS + 37;
        let tokens_a = token_stream(total_a, 11);
        let mut tokens_b = tokens_a[..BLOCK_TOKENS].to_vec();
        tokens_b.extend(token_stream(16, 23).into_iter().map(|t| (t + 3) % 32));

        let mut pc = Glm5PrefixCache::new(
            &cfg,
            &(0..cfg.num_hidden_layers),
            dev.clone(),
            Glm5PrefixCacheConfig {
                gpu_pool_mib: Some(64),
                host_ram_mib: 0,
                kda_ckpt: KdaCkptCodec::F32,
                ..Glm5PrefixCacheConfig::default()
            },
        );

        let mut seed_cache = model.new_cache_with_capacity(TEST_MAX_POS, Glm5NextKvFormat::F16)?;
        seed_cache.prepare_mid_chunk_kda_checkpoint(BLOCK_TOKENS, pc.kda_ckpt_codec());
        let a_ids = Tensor::from_slice(&tokens_a, (1, total_a), &dev)?;
        let a_logits = model.forward(&a_ids, &mut seed_cache)?;
        pc.save_mid_boundary_checkpoint(&tokens_a[..BLOCK_TOKENS], &mut seed_cache)?;
        pc.save_checkpoint(&tokens_a, &seed_cache, Some(&a_logits), true)?;

        let mut cold_cache = model.new_cache_with_capacity(TEST_MAX_POS, Glm5NextKvFormat::F16)?;
        let cold_ids = Tensor::from_slice(&tokens_b, (1, tokens_b.len()), &dev)?;
        let cold_logits = model.forward(&cold_ids, &mut cold_cache)?;

        let mut warm_cache = model.new_cache_with_capacity(TEST_MAX_POS, Glm5NextKvFormat::F16)?;
        let PrefixMatch::Partial { len } = pc.lookup(&tokens_b, TEST_MAX_POS, &mut warm_cache)?
        else {
            panic!("expected boundary hit from mid-chunk KDA checkpoint");
        };
        assert_eq!(len, BLOCK_TOKENS);
        let rem_ids = Tensor::from_slice(&tokens_b[BLOCK_TOKENS..], (1, 16), &dev)?;
        let warm_logits = model.forward(&rem_ids, &mut warm_cache)?;
        assert!(max_abs_diff(&warm_logits, &cold_logits)? < 1e-4);
        Ok(())
    }

    #[test]
    fn host_checkpoint_grouped_layout_interleaved_layers_and_rejects_interleaved_metas(
    ) -> Result<()> {
        const PROMPT_LEN: usize = 36;
        const PREFIX_LEN: usize = 24;
        const MAX_POS: usize = 128;

        let dev = Device::Cpu;
        let mut cfg = tiny_config(vec![
            Glm5NextLayerType::LinearAttention,
            Glm5NextLayerType::MlaAttention,
            Glm5NextLayerType::LinearAttention,
            Glm5NextLayerType::MlaAttention,
        ]);
        cfg.hidden_size = 64;
        cfg.linear_num_heads = 2;
        cfg.linear_head_dim = LEAPQUANT_DIM;
        cfg.max_position_embeddings = MAX_POS;
        let tensors = tiny_tensors(&cfg, &dev, TinyWeights::Random)?;
        let vb = mistralrs_quant::ShardedSafeTensors::wrap(tensors, DType::F32, dev.clone());
        let comm = tiny_comm(&dev)?;
        let model = Glm5NextModel::new(&cfg, vb, &comm, DType::F32)?;

        let prompt = token_stream(PROMPT_LEN, 9);
        let mut cold_cache = model.new_cache_with_capacity(MAX_POS, Glm5NextKvFormat::F16)?;
        let cold_ids = Tensor::from_slice(&prompt, (1, PROMPT_LEN), &dev)?;
        let cold_logits = model.forward(&cold_ids, &mut cold_cache)?;

        let mut seed_cache = model.new_cache_with_capacity(MAX_POS, Glm5NextKvFormat::F16)?;
        let seed_ids = Tensor::from_slice(&prompt[..PREFIX_LEN], (1, PREFIX_LEN), &dev)?;
        let seed_logits = model.forward(&seed_ids, &mut seed_cache)?;
        let rem_ids =
            Tensor::from_slice(&prompt[PREFIX_LEN..], (1, PROMPT_LEN - PREFIX_LEN), &dev)?;

        let mut f32_host_ckpt = None;
        let mut f32_warm_logits = None;
        for (codec, tol) in [(KdaCkptCodec::F32, 1e-5f32), (KdaCkptCodec::R4i8, 5e-3f32)] {
            let mut pc = Glm5PrefixCache::new(
                &cfg,
                &(0..cfg.num_hidden_layers),
                dev.clone(),
                Glm5PrefixCacheConfig {
                    gpu_pool_mib: Some(64),
                    host_ram_mib: 16,
                    kda_ckpt: codec,
                    ..Glm5PrefixCacheConfig::default()
                },
            );
            assert!(pc.effective_gpu_budget() > 0);
            pc.save_checkpoint(&prompt[..PREFIX_LEN], &seed_cache, Some(&seed_logits), true)?;
            assert!(pc.gpu_bytes() > 0);

            pc.set_active_tokens(1_500_000, 4)?;
            assert_eq!(pc.effective_gpu_budget(), 0);
            assert_eq!(pc.gpu_bytes(), 0);
            assert!(pc.host_bytes() > 0);

            let host_ckpt = {
                let tail = &pc.nodes[0].as_ref().expect("root node").tails[0];
                match &tail.ckpt.state {
                    Resident::Host(h) => h.clone(),
                    Resident::Gpu(_) => panic!("expected demoted host checkpoint for {codec:?}"),
                }
            };
            let layout = host_ckpt.parse_layout()?;
            assert_eq!(layout.kda.len(), 2);
            assert_eq!(layout.mla_rings.len(), 2);
            assert!(layout.exact_logits.is_some());
            if codec == KdaCkptCodec::F32 {
                f32_host_ckpt = Some(host_ckpt);
            }

            let mut warm_zero = model.new_cache_with_capacity(MAX_POS, Glm5NextKvFormat::F16)?;
            let PrefixMatch::Partial { len } = pc.lookup(&prompt, MAX_POS, &mut warm_zero)? else {
                panic!("expected host partial hit at budget 0 for {codec:?}");
            };
            assert_eq!(len, PREFIX_LEN);
            let warm_zero_logits = model.forward(&rem_ids, &mut warm_zero)?;
            assert!(max_abs_diff(&warm_zero_logits, &cold_logits)? < tol);
            if codec == KdaCkptCodec::F32 {
                f32_warm_logits = Some(warm_zero_logits);
            }

            pc.set_active_tokens(0, 0)?;
            assert!(pc.effective_gpu_budget() > 0);
            let mut warm_pos = model.new_cache_with_capacity(MAX_POS, Glm5NextKvFormat::F16)?;
            let PrefixMatch::Partial { len: len_pos } =
                pc.lookup(&prompt, MAX_POS, &mut warm_pos)?
            else {
                panic!("expected host/promoted partial hit at positive budget for {codec:?}");
            };
            assert_eq!(len_pos, PREFIX_LEN);
            let warm_pos_logits = model.forward(&rem_ids, &mut warm_pos)?;
            assert!(max_abs_diff(&warm_pos_logits, &cold_logits)? < tol);
        }
        let ref_chunked_logits = model.forward(&rem_ids, &mut seed_cache)?;
        assert_eq!(
            max_abs_diff(
                &f32_warm_logits.expect("f32 warm logits"),
                &ref_chunked_logits
            )?,
            0.0
        );

        let mut interleaved = f32_host_ckpt.expect("f32 host checkpoint");
        interleaved.blob.metas.insert(
            4,
            TensorMeta {
                offset: 0,
                len_bytes: 4096,
                dtype: DType::F16,
                dims: vec![1, 4, 512],
            },
        );
        let err = interleaved
            .parse_layout()
            .err()
            .expect("interleaved MLA ring meta between KDA layers must fail");
        assert!(
            err.to_string().contains("invalid host KDA conv dtype"),
            "unexpected layout error: {err}"
        );
        Ok(())
    }

    #[test]
    fn host_checkpoint_rec_dims_mla_layout_and_corrupt_lookup_invalidation() -> Result<()> {
        const PROMPT_LEN: usize = 36;
        const PREFIX_LEN: usize = 24;
        const MAX_POS: usize = 128;

        let dev = Device::Cpu;
        let mut cfg = tiny_config(vec![
            Glm5NextLayerType::LinearAttention,
            Glm5NextLayerType::MlaAttention,
        ]);
        cfg.hidden_size = 64;
        cfg.linear_num_heads = 2;
        cfg.linear_head_dim = LEAPQUANT_DIM;
        cfg.max_position_embeddings = MAX_POS;
        let tensors = tiny_tensors(&cfg, &dev, TinyWeights::Random)?;
        let vb = mistralrs_quant::ShardedSafeTensors::wrap(tensors, DType::F32, dev.clone());
        let comm = tiny_comm(&dev)?;
        let model = Glm5NextModel::new(&cfg, vb, &comm, DType::F32)?;
        let prompt = token_stream(PROMPT_LEN, 13);
        let mut seed_cache = model.new_cache_with_capacity(MAX_POS, Glm5NextKvFormat::F16)?;
        let seed_ids = Tensor::from_slice(&prompt[..PREFIX_LEN], (1, PREFIX_LEN), &dev)?;
        let seed_logits = model.forward(&seed_ids, &mut seed_cache)?;

        let mut pc = Glm5PrefixCache::new(
            &cfg,
            &(0..cfg.num_hidden_layers),
            dev,
            Glm5PrefixCacheConfig {
                gpu_pool_mib: Some(64),
                host_ram_mib: 16,
                ..Glm5PrefixCacheConfig::default()
            },
        );
        pc.save_checkpoint(&prompt[..PREFIX_LEN], &seed_cache, Some(&seed_logits), true)?;
        pc.set_active_tokens(1_500_000, 4)?;

        let mut wrong_rec = match &pc.nodes[0].as_ref().expect("root").tails[0].ckpt.state {
            Resident::Host(h) => h.clone(),
            Resident::Gpu(_) => panic!("expected host checkpoint"),
        };
        let rec_dims_elems = 4 * 512;
        let rec_bytes = rec_dims_elems * DType::F32.size_in_bytes();
        wrong_rec.blob = HostBlob {
            storage: HostStorage::Cpu(Arc::new(vec![0u8; rec_bytes])),
            total_bytes: rec_bytes,
            metas: {
                let mut m = wrong_rec.blob.metas.clone();
                for c in &mut m[..3] {
                    c.offset = 0;
                    c.len_bytes = c.dims.iter().product::<usize>() * DType::F32.size_in_bytes();
                }
                m[3] = TensorMeta {
                    offset: 0,
                    len_bytes: rec_bytes,
                    dtype: DType::F32,
                    dims: vec![1, 4, 512],
                };
                if m.len() > 4 {
                    for tail_meta in &mut m[4..] {
                        tail_meta.offset = 0;
                        tail_meta.len_bytes = tail_meta.dims.iter().product::<usize>()
                            * tail_meta.dtype.size_in_bytes();
                    }
                }
                m
            },
        };
        let rec_err = wrong_rec
            .parse_layout()
            .err()
            .expect("3D KDA rec dims must fail");
        assert!(
            rec_err
                .to_string()
                .contains("invalid host KDA recurrent dims"),
            "unexpected error: {rec_err}"
        );

        let truncated_mla = HostMlaBlock {
            kinds: vec![HostSpanKind::Reference],
            sharded: false,
            accounted_bytes: 0,
            blob: HostBlob {
                storage: HostStorage::Cpu(Arc::new(vec![0u8; 64])),
                total_bytes: 64,
                metas: vec![
                    TensorMeta {
                        offset: 0,
                        len_bytes: 16,
                        dtype: DType::F32,
                        dims: vec![4],
                    },
                    TensorMeta {
                        offset: 16,
                        len_bytes: 16,
                        dtype: DType::F32,
                        dims: vec![4],
                    },
                ],
            },
        };
        assert!(truncated_mla.parse_layout(Some(1)).is_err());

        let oob_mla = HostMlaBlock {
            kinds: vec![HostSpanKind::Reference],
            sharded: false,
            accounted_bytes: 0,
            blob: HostBlob {
                storage: HostStorage::Cpu(Arc::new(vec![0u8; 32])),
                total_bytes: 32,
                metas: vec![
                    TensorMeta {
                        offset: 0,
                        len_bytes: 16,
                        dtype: DType::F32,
                        dims: vec![4],
                    },
                    TensorMeta {
                        offset: 16,
                        len_bytes: 16,
                        dtype: DType::F32,
                        dims: vec![4],
                    },
                    TensorMeta {
                        offset: 24,
                        len_bytes: 16,
                        dtype: DType::F32,
                        dims: vec![4],
                    },
                ],
            },
        };
        assert!(oob_mla
            .parse_layout(Some(1))
            .unwrap_err()
            .to_string()
            .contains("out of bounds"));

        {
            let tail = &mut pc.nodes[0].as_mut().expect("root").tails[0];
            let Resident::Host(ref mut h) = tail.ckpt.state else {
                panic!("expected host checkpoint");
            };
            h.blob.metas.pop();
        }
        let mut warm = model.new_cache_with_capacity(MAX_POS, Glm5NextKvFormat::F16)?;
        assert!(pc.lookup(&prompt, MAX_POS, &mut warm).is_err());
        assert!(matches!(
            pc.lookup(&prompt, MAX_POS, &mut warm)?,
            PrefixMatch::Miss
        ));
        Ok(())
    }

    #[cfg(feature = "v100")]
    #[test]
    fn v100_cuda_interleaved_layers_gpu_demote_and_direct_host_roundtrip() -> Result<()> {
        const SEED_LEN: usize = 32;
        const CONT_LEN: usize = 8;
        const MAX_POS: usize = 3 * BLOCK_TOKENS;

        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let mut cfg = tiny_config(vec![
            Glm5NextLayerType::LinearAttention,
            Glm5NextLayerType::MlaAttention,
            Glm5NextLayerType::LinearAttention,
            Glm5NextLayerType::MlaAttention,
        ]);
        cfg.vocab_size = 64;
        cfg.hidden_size = 512;
        cfg.intermediate_size = 64;
        cfg.first_k_dense_replace = 4;
        cfg.num_attention_heads = 16;
        cfg.linear_num_heads = 8;
        cfg.linear_head_dim = 128;
        cfg.q_lora_rank = 1536;
        cfg.kv_lora_rank = 512;
        cfg.qk_nope_head_dim = 256;
        cfg.qk_rope_head_dim = 0;
        cfg.v_head_dim = 256;
        cfg.index_n_heads = 32;
        cfg.index_head_dim = 128;
        cfg.kpool_size = 4;
        cfg.index_topk = 2048;
        cfg.max_position_embeddings = MAX_POS;
        assert!(latent_kernels_fit(&cfg, cfg.num_attention_heads));

        let tensors = tiny_tensors(&cfg, &dev, TinyWeights::Random)?;
        let vb = mistralrs_quant::ShardedSafeTensors::wrap(tensors, DType::F16, dev.clone());
        let comm = tiny_comm(&dev)?;
        let model = Glm5NextModel::new(&cfg, vb, &comm, DType::F16)?;
        let dec_tok = Tensor::from_slice(&[17u32], (1, 1), &dev)?;

        let prompt_a = token_stream(SEED_LEN + CONT_LEN, 11);
        let mut seed_a_cache = model.new_cache_with_capacity(MAX_POS, Glm5NextKvFormat::I8G64)?;
        let seed_a_ids = Tensor::from_slice(&prompt_a[..SEED_LEN], (1, SEED_LEN), &dev)?;
        let seed_a_logits = model.forward(&seed_a_ids, &mut seed_a_cache)?;

        let mut p_cache = Glm5PrefixCache::new(
            &cfg,
            &(0..cfg.num_hidden_layers),
            dev.clone(),
            Glm5PrefixCacheConfig {
                gpu_pool_mib: Some(64),
                host_ram_mib: 64,
                kv_format: Glm5NextKvFormat::I8G64,
                kda_ckpt: KdaCkptCodec::F32,
                kda_state: KdaStateCodec::F32,
                ..Glm5PrefixCacheConfig::default()
            },
        );
        assert!(p_cache.effective_gpu_budget() > 0);
        p_cache.save_checkpoint(
            &prompt_a[..SEED_LEN],
            &seed_a_cache,
            Some(&seed_a_logits),
            true,
        )?;
        let rem_a_ids = Tensor::from_slice(&prompt_a[SEED_LEN..], (1, CONT_LEN), &dev)?;
        let ref_a_cont = model.forward(&rem_a_ids, &mut seed_a_cache)?;
        let ref_a_dec = model.forward(&dec_tok, &mut seed_a_cache)?;

        // Drop GPU budget to 0 so prompt A demotes via checkpoint_to_host and restores inplace.
        p_cache.set_active_tokens(200_000, 4)?;
        assert_eq!(p_cache.effective_gpu_budget(), 0);
        assert_eq!(p_cache.gpu_bytes(), 0);
        assert!(p_cache.host_bytes() > 0);

        let mut exact_a_cache = model.new_cache_with_capacity(MAX_POS, Glm5NextKvFormat::I8G64)?;
        let PrefixMatch::Exact {
            logits: Some(got_a_exact),
        } = p_cache.lookup(&prompt_a[..SEED_LEN], MAX_POS, &mut exact_a_cache)?
        else {
            panic!("expected exact hit after GPU->Host checkpoint demotion");
        };
        assert_eq!(max_abs_diff(&got_a_exact, &seed_a_logits)?, 0.0);

        let mut warm_a_cache = model.new_cache_with_capacity(MAX_POS, Glm5NextKvFormat::I8G64)?;
        let PrefixMatch::Partial { len: hit_a } =
            p_cache.lookup(&prompt_a, MAX_POS, &mut warm_a_cache)?
        else {
            panic!("expected partial hit after GPU->Host checkpoint demotion");
        };
        assert_eq!(hit_a, SEED_LEN);
        let warm_a_cont = model.forward(&rem_a_ids, &mut warm_a_cache)?;
        let warm_a_dec = model.forward(&dec_tok, &mut warm_a_cache)?;
        assert_eq!(max_abs_diff(&warm_a_cont, &ref_a_cont)?, 0.0);
        assert_eq!(max_abs_diff(&warm_a_dec, &ref_a_dec)?, 0.0);

        // Save prompt B at budget 0 via direct CUDA capture, then restore at positive budget.
        let prompt_b: Vec<u32> = token_stream(SEED_LEN + CONT_LEN, 19)
            .into_iter()
            .map(|t| t + 32)
            .collect();
        let mut seed_b_cache = model.new_cache_with_capacity(MAX_POS, Glm5NextKvFormat::I8G64)?;
        let seed_b_ids = Tensor::from_slice(&prompt_b[..SEED_LEN], (1, SEED_LEN), &dev)?;
        let seed_b_logits = model.forward(&seed_b_ids, &mut seed_b_cache)?;
        p_cache.save_checkpoint(
            &prompt_b[..SEED_LEN],
            &seed_b_cache,
            Some(&seed_b_logits),
            true,
        )?;
        let rem_b_ids = Tensor::from_slice(&prompt_b[SEED_LEN..], (1, CONT_LEN), &dev)?;
        let ref_b_cont = model.forward(&rem_b_ids, &mut seed_b_cache)?;
        let ref_b_dec = model.forward(&dec_tok, &mut seed_b_cache)?;

        p_cache.set_active_tokens(0, 0)?;
        assert!(p_cache.effective_gpu_budget() > 0);
        let mut exact_b_cache = model.new_cache_with_capacity(MAX_POS, Glm5NextKvFormat::I8G64)?;
        let PrefixMatch::Exact {
            logits: Some(got_b_exact),
        } = p_cache.lookup(&prompt_b[..SEED_LEN], MAX_POS, &mut exact_b_cache)?
        else {
            panic!("expected exact hit restoring direct host checkpoint");
        };
        assert_eq!(max_abs_diff(&got_b_exact, &seed_b_logits)?, 0.0);

        let mut warm_b_cache = model.new_cache_with_capacity(MAX_POS, Glm5NextKvFormat::I8G64)?;
        let PrefixMatch::Partial { len: hit_b } =
            p_cache.lookup(&prompt_b, MAX_POS, &mut warm_b_cache)?
        else {
            panic!("expected partial hit restoring direct host checkpoint");
        };
        assert_eq!(hit_b, SEED_LEN);
        let warm_b_cont = model.forward(&rem_b_ids, &mut warm_b_cache)?;
        let warm_b_dec = model.forward(&dec_tok, &mut warm_b_cache)?;
        assert_eq!(max_abs_diff(&warm_b_cont, &ref_b_cont)?, 0.0);
        assert_eq!(max_abs_diff(&warm_b_dec, &ref_b_dec)?, 0.0);

        // Also cover active cache hibernate + resume across the 4-layer interleaved schedule.
        let hib = p_cache.hibernate_active_cache(&warm_b_cache)?;
        let hib_next = Tensor::from_slice(&[33u32, 39, 44, 51, 58], (1, 5), &dev)?;
        let hib_ref_logits = model.forward(&hib_next, &mut warm_b_cache)?;
        let hib_ref_dec = model.forward(&dec_tok, &mut warm_b_cache)?;
        p_cache.resume_hibernated_cache(hib, MAX_POS, &mut warm_b_cache)?;
        let hib_got_logits = model.forward(&hib_next, &mut warm_b_cache)?;
        let hib_got_dec = model.forward(&dec_tok, &mut warm_b_cache)?;
        assert_eq!(max_abs_diff(&hib_got_logits, &hib_ref_logits)?, 0.0);
        assert_eq!(max_abs_diff(&hib_got_dec, &hib_ref_dec)?, 0.0);
        Ok(())
    }
}
