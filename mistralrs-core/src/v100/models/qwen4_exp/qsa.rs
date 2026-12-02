#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::sync::{Arc, Mutex, OnceLock};

use candle_core::{DType, Device, IndexOp, Result, Tensor, D};
use mistralrs_quant::{
    ColumnParallelLayer, QuantMethod, ReplicatedLayer, RowParallelLayer, ShardedVarBuilder,
};

use super::config::{QsaConfig, TextConfig};
#[cfg(all(feature = "v100", feature = "nccl"))]
use super::hyper::V100Rows;
use crate::paged_attention::session_snapshot::{
    qsa::{HostQsaLayerSnapshot, QsaSessionBuffers},
    HostSessionContext,
};
use crate::v100::qsa_backend::{ChunkCosts, ChunkRoute, IndexerBackend};
use crate::{
    attention::{AttentionMask, SdpaParams},
    layers::{GemmaRmsNorm, Qwen3VLRotaryEmbedding, Sdpa},
    paged_attention::{load_fp8_attention_scales, PagedAttention},
    pipeline::{
        text_models_inputs_processor::{FlashParams, PagedAttentionInputMetadata},
        KvCache,
    },
};

#[cfg(feature = "cuda")]
const QSA_GROUPED_LOCAL_MIN_ROWS: usize = 16;
#[cfg(feature = "v100")]
const QSA_DECODE_TC_MIN_BLOCKS: usize = 32_768;

/// Per-token aux cache row: `[indexer key | cos | sin]`.
pub(super) fn aux_dim(qsa: &QsaConfig, half_rot: usize) -> usize {
    qsa.head_dim + 2 * half_rot
}

/// `[b, seq, heads * head_dim]` from cached paged attention, which is head-major under a mask and already
/// token-major without one (prefill chunks after the first, and decode).
#[cfg(feature = "cuda")]
fn paged_output_rows(
    y: Tensor,
    attention_mask: &AttentionMask,
    b_sz: usize,
    seq_len: usize,
) -> Result<Tensor> {
    if matches!(attention_mask, AttentionMask::None) {
        y.reshape((b_sz, seq_len, ()))
    } else {
        y.transpose(1, 2)?.reshape((b_sz, seq_len, ()))
    }
}

/// How a forward runs its QSA layers, decided once per step on the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum QsaMode {
    /// Every query sees at most budget + ratio - 1 tokens: the selection keeps them all.
    Dense,
    /// Block-sparse attention; `max_blocks` bounds the complete blocks of any query.
    Sparse { max_blocks: usize },
}

impl QsaMode {
    pub(super) fn for_max_kv_len(qsa: &QsaConfig, max_kv_len: usize) -> Self {
        if max_kv_len <= qsa.max_selected_tokens() {
            Self::Dense
        } else {
            Self::Sparse {
                max_blocks: max_kv_len / qsa.compress_ratio,
            }
        }
    }
}

/// Per-forward state shared by every QSA layer.
pub(super) struct QsaStep<'a> {
    pub mode: QsaMode,
    /// Absolute kv position of every flattened token, host side (non-paged path only).
    pub positions: &'a [Option<usize>],
    #[cfg(feature = "cuda")]
    pub layout: Option<&'a crate::cuda::qwen4_exp::TokenLayout>,
    pub single_kv_len: Option<usize>,
    /// Set when the block output stays un-reduced; the caller reduce-scatters it onto the token rows.
    #[cfg(all(feature = "v100", feature = "nccl"))]
    pub rows: Option<V100Rows<'a>>,
}

#[derive(Clone)]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
struct QsaAuxCache {
    raw: Option<Tensor>,
    block_keys: Tensor,
}

#[cfg(feature = "v100")]
const RAW_TAIL_VERIFY_MAX_TOKENS: usize = 8;
#[cfg(feature = "v100")]
const RAW_TAIL_VERIFY_META_STRIDE: usize = 3;

#[cfg(feature = "v100")]
mod raw_tail_spec_ffi {
    use core::ffi::c_void;

    use crate::cuda::qwen4_exp::{Q4Paged, Q4Tokens};

    #[repr(C)]
    pub(super) struct RawTailSpecParams {
        pub raw_key: *const c_void,
        pub cos: *const c_void,
        pub sin: *const c_void,
        pub tail_raw: *mut c_void,
        pub tail_rope: *mut c_void,
        pub verify_raw: *mut c_void,
        pub verify_rope: *mut c_void,
        pub verify_meta: *mut u32,
        pub commit_state: *const u32,
        pub slots: *const u32,
        pub slot_mapping: *const i64,
        pub block_keys: *mut c_void,
        pub norm_weight: *const f32,
        pub layout: Q4Tokens,
        pub paged: Q4Paged,
        pub half_rot: i32,
        pub max_verify_tokens: i32,
        pub is_verify: i32,
        pub dtype: i32,
        pub eps: f32,
    }

    extern "C" {
        pub(super) fn mistralrs_v100_qsa_raw_tail_spec(
            params: *const RawTailSpecParams,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_qsa_raw_tail_spec_i8(
            params: *const RawTailSpecParams,
            stream: i64,
        ) -> i32;
    }
}

struct QsaRawTailCache {
    raw: Tensor,
    rope: Tensor,
    #[cfg(feature = "v100")]
    verify_raw: Option<Tensor>,
    #[cfg(feature = "v100")]
    verify_rope: Option<Tensor>,
    #[cfg(feature = "v100")]
    verify_meta: Option<Tensor>,
    #[cfg(feature = "v100")]
    commit_state: Option<Tensor>,
    progress: Vec<Option<super::qsa_tail::Progress>>,
}

impl QsaRawTailCache {
    fn validate_host_session_owner(
        &self,
        context: &HostSessionContext,
        ratio: usize,
    ) -> Result<()> {
        let progress = self.progress.get(context.slot_idx).ok_or_else(|| {
            candle_core::Error::msg("QSA host session slot exceeds raw tail capacity")
        })?;
        match progress {
            Some(progress) if progress.owner != context.sequence_id => {
                candle_core::bail!("QSA host session raw tail belongs to another sequence");
            }
            Some(progress) if progress.next_pos != context.kv.computed_tokens => {
                candle_core::bail!(
                    "QSA host session raw tail is not at the committed eager position"
                );
            }
            None if !context.kv.computed_tokens.is_multiple_of(ratio) => {
                candle_core::bail!("QSA host session has no owner for an unfinished raw tail");
            }
            _ => Ok(()),
        }
    }

    fn grow(&mut self, capacity: usize) -> Result<()> {
        let old_capacity = self.progress.len();
        if capacity <= old_capacity {
            return Ok(());
        }
        let delta = capacity - old_capacity;
        let dev = self.raw.device().clone();
        let raw = Tensor::zeros(
            (
                delta,
                crate::cuda::qwen4_exp::QSA_RAW_TAIL_TOKENS,
                self.raw.dim(2)?,
            ),
            self.raw.dtype(),
            &dev,
        )?;
        let rope = Tensor::zeros((delta, self.rope.dim(1)?), self.rope.dtype(), &dev)?;
        self.raw = Tensor::cat(&[&self.raw, &raw], 0)?;
        self.rope = Tensor::cat(&[&self.rope, &rope], 0)?;
        #[cfg(feature = "v100")]
        if let Some(v_raw) = &self.verify_raw {
            let extra = Tensor::zeros(
                (delta, v_raw.dim(1)?, v_raw.dim(2)?),
                v_raw.dtype(),
                v_raw.device(),
            )?;
            self.verify_raw = Some(Tensor::cat(&[v_raw, &extra], 0)?);
        }
        #[cfg(feature = "v100")]
        if let Some(v_rope) = &self.verify_rope {
            let extra = Tensor::zeros((delta, v_rope.dim(1)?), v_rope.dtype(), v_rope.device())?;
            self.verify_rope = Some(Tensor::cat(&[v_rope, &extra], 0)?);
        }
        #[cfg(feature = "v100")]
        if let Some(v_meta) = &self.verify_meta {
            let extra = Tensor::zeros((delta, v_meta.dim(1)?), v_meta.dtype(), v_meta.device())?;
            self.verify_meta = Some(Tensor::cat(&[v_meta, &extra], 0)?);
        }
        self.progress.resize(capacity, None);
        Ok(())
    }
}

pub(super) struct QsaAttention {
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    v_proj: Arc<dyn QuantMethod>,
    o_proj: Arc<dyn QuantMethod>,
    pub(super) q_norm: GemmaRmsNorm,
    pub(super) k_norm: GemmaRmsNorm,
    index_qk_proj: Arc<dyn QuantMethod>,
    pub(super) index_q_norm: GemmaRmsNorm,
    pub(super) index_k_norm: GemmaRmsNorm,
    // (1 + w) in f32 for the fused block finalize
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    index_k_norm_f32: Tensor,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    half_rot: usize,
    qsa: QsaConfig,
    pub(super) rotary_emb: Arc<Qwen3VLRotaryEmbedding>,
    paged_attn: Option<PagedAttention>,
    sdpa_params: SdpaParams,
    eps: f64,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    aux_cache: Arc<Mutex<Option<QsaAuxCache>>>,
    raw_tail: Arc<Mutex<Option<QsaRawTailCache>>>,
    /// Dense rows of the sequence being prefilled, so later chunks skip the per-chunk page gather.
    #[cfg_attr(not(feature = "v100"), allow(dead_code))]
    staging: Arc<crate::v100::qsa_grouped::QsaStaging>,
    // q (with gate), k, v and the indexer projection over one weight; the four layers above are its views
    #[cfg(feature = "v100")]
    v100_proj: Option<V100QsaProjection>,
    #[cfg(feature = "v100")]
    layer_idx: usize,
    #[cfg(feature = "v100")]
    qsa_ordinal: usize,
    #[cfg(feature = "v100")]
    dump_rank: usize,
    #[cfg(feature = "v100")]
    index_share: Option<crate::v100::qsa_indexer::RowShare>,
    #[cfg(feature = "v100")]
    dcp_comm: Option<Arc<QsaDcpPairComm>>,
    #[cfg(feature = "v100")]
    cold_tier: OnceLock<Arc<crate::v100::qsa_cold_tier::ColdQsaTier>>,
}

#[cfg(feature = "v100")]
const QSA_DCP_WORLD_TP8: usize = 8;
#[cfg(feature = "v100")]
const QSA_DCP_ISLAND_LANES: usize = 4;
#[cfg(all(feature = "v100", feature = "nccl"))]
const QSA_DCP_RECORD_BYTES: usize = 32;
#[cfg(feature = "v100")]
const QSA_DCP_HEAD_DIM: usize = 256;
#[cfg(feature = "v100")]
const QSA_DCP_DMA_CHUNK_ROWS: usize = 1024;
#[cfg(all(feature = "v100", feature = "nccl", unix))]
const QSA_DCP_RING_SLOTS: usize = 4;
#[cfg(all(feature = "v100", feature = "nccl", unix))]
const QSA_DCP_DMA_HEADER_BYTES: usize = 512;
#[cfg(all(feature = "v100", feature = "nccl", unix))]
const QSA_DCP_SPIN_BEFORE_YIELD: u32 = 4096;
#[cfg(all(feature = "v100", feature = "nccl", unix))]
const QSA_DCP_ZC_IDLE_SPINS: u32 = 60_000;
#[cfg(all(feature = "v100", feature = "nccl", unix))]
const QSA_DCP_ZC_IDLE_SLEEP_US: u64 = 50;

#[cfg(feature = "v100")]
mod qsa_dcp_ffi {
    use core::ffi::c_void;

    extern "C" {
        pub(super) fn mistralrs_v100_qsa_dcp_bridge_bytes() -> usize;
        #[cfg_attr(not(unix), allow(dead_code))]
        pub(super) fn mistralrs_v100_qsa_dcp_bridge_ptrs(
            host_bridge: *mut c_void,
            ready_out: *mut *mut u32,
            row_counts_out: *mut *mut u32,
            payload_out: *mut *mut u8,
            slot_stride_out: *mut usize,
        );
        pub(super) fn mistralrs_v100_qsa_dcp_max_rows() -> i32;
        #[cfg_attr(not(unix), allow(dead_code))]
        pub(super) fn mistralrs_v100_qsa_dcp_merge_lse(
            o_local: *const c_void,
            lse_local: *const f32,
            o_remote: *const c_void,
            lse_remote: *const f32,
            o_out: *mut c_void,
            rows: i32,
            island: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_qsa_dcp_bridge_exchange_merge(
            bridge: *mut c_void,
            o_local: *const c_void,
            lse_local: *const f32,
            o_out: *mut c_void,
            rows: i32,
            island: i32,
            stream: i64,
        ) -> i32;
    }
}

#[cfg(all(feature = "v100", feature = "nccl", unix))]
fn qsa_dcp_shm_flag(
    shm_ptr: *mut u8,
    island: usize,
    slot: usize,
) -> &'static std::sync::atomic::AtomicU32 {
    let idx = island * QSA_DCP_RING_SLOTS + slot;
    unsafe { &*(shm_ptr.add(idx * 64).cast::<std::sync::atomic::AtomicU32>()) }
}

#[cfg(all(feature = "v100", feature = "nccl", unix))]
fn qsa_dcp_wait_cuda_event(ev: candle_core::cuda::cudarc::driver::sys::CUevent) -> Result<()> {
    use candle_core::cuda::cudarc::driver::sys;
    let mut spin = 0u32;
    loop {
        let st = unsafe { sys::cuEventQuery(ev) };
        if st == sys::CUresult::CUDA_SUCCESS {
            return Ok(());
        }
        if st != sys::CUresult::CUDA_ERROR_NOT_READY {
            candle_core::bail!("QSA DCP cuEventQuery failed: {st:?}");
        }
        spin = spin.wrapping_add(1);
        if spin >= QSA_DCP_SPIN_BEFORE_YIELD {
            spin = 0;
            std::thread::yield_now();
        } else {
            std::hint::spin_loop();
        }
    }
}

#[cfg(all(feature = "v100", feature = "nccl", unix))]
unsafe fn qsa_dcp_host_step(
    shm_ptr: *mut u8,
    tx_host: *const u8,
    rx_host: *mut u8,
    seq: u32,
    slot_bytes: usize,
    total_bytes: usize,
    island: usize,
) {
    let slot = ((seq - 1) as usize) & (QSA_DCP_RING_SLOTS - 1);
    let my_slot =
        shm_ptr.add(QSA_DCP_DMA_HEADER_BYTES + (island * QSA_DCP_RING_SLOTS + slot) * slot_bytes);
    let peer_slot = shm_ptr
        .add(QSA_DCP_DMA_HEADER_BYTES + ((island ^ 1) * QSA_DCP_RING_SLOTS + slot) * slot_bytes);
    std::ptr::copy_nonoverlapping(tx_host, my_slot, total_bytes);
    qsa_dcp_shm_flag(shm_ptr, island, slot).store(seq, std::sync::atomic::Ordering::Release);
    let peer_flag = qsa_dcp_shm_flag(shm_ptr, island ^ 1, slot);
    let mut spin = 0u32;
    while peer_flag.load(std::sync::atomic::Ordering::Acquire) < seq {
        spin = spin.wrapping_add(1);
        if spin >= QSA_DCP_SPIN_BEFORE_YIELD {
            spin = 0;
            std::thread::yield_now();
        } else {
            std::hint::spin_loop();
        }
    }
    std::ptr::copy_nonoverlapping(peer_slot, rx_host, total_bytes);
}

#[cfg(all(feature = "v100", feature = "nccl", unix))]
struct QsaDcpPipe {
    st_d2h: candle_core::cuda::cudarc::driver::sys::CUstream,
    st_h2d: candle_core::cuda::cudarc::driver::sys::CUstream,
    ev_in: candle_core::cuda::cudarc::driver::sys::CUevent,
    ev_d2h: [candle_core::cuda::cudarc::driver::sys::CUevent; 2],
    ev_h2d: [candle_core::cuda::cudarc::driver::sys::CUevent; 2],
    ev_done: candle_core::cuda::cudarc::driver::sys::CUevent,
    h2d_in_flight: [bool; 2],
    seq: u32,
}

#[cfg(all(feature = "v100", feature = "nccl", unix))]
impl Drop for QsaDcpPipe {
    fn drop(&mut self) {
        use candle_core::cuda::cudarc::driver::sys;
        unsafe {
            let _ = sys::cuEventDestroy_v2(self.ev_in);
            let _ = sys::cuEventDestroy_v2(self.ev_done);
            for ev in self.ev_d2h.into_iter().chain(self.ev_h2d.into_iter()) {
                if !ev.is_null() {
                    let _ = sys::cuEventDestroy_v2(ev);
                }
            }
            if !self.st_d2h.is_null() {
                let _ = sys::cuStreamDestroy_v2(self.st_d2h);
            }
            if !self.st_h2d.is_null() {
                let _ = sys::cuStreamDestroy_v2(self.st_h2d);
            }
        }
    }
}

#[cfg(all(feature = "v100", feature = "nccl", unix))]
struct QsaDcpShmDma {
    shm_ptr: *mut u8,
    shm_bytes: usize,
    slot_bytes: usize,
    tx_host: [*mut u8; 2],
    rx_host: [*mut u8; 2],
    o_remote: [Tensor; 2],
    lse_remote: [Tensor; 2],
    unlink_name: Option<Vec<u8>>,
    context: Arc<candle_core::cuda::cudarc::driver::CudaContext>,
    pipe: Mutex<QsaDcpPipe>,
    zc_host: *mut core::ffi::c_void,
    zc_dev: *mut core::ffi::c_void,
    zc_stop: Arc<std::sync::atomic::AtomicBool>,
    zc_worker: Option<std::thread::JoinHandle<()>>,
}

#[cfg(all(feature = "v100", feature = "nccl", unix))]
unsafe impl Send for QsaDcpShmDma {}
#[cfg(all(feature = "v100", feature = "nccl", unix))]
unsafe impl Sync for QsaDcpShmDma {}

#[cfg(all(feature = "v100", feature = "nccl", unix))]
impl Drop for QsaDcpShmDma {
    fn drop(&mut self) {
        self.zc_stop
            .store(true, std::sync::atomic::Ordering::Release);
        if let Some(worker) = self.zc_worker.take() {
            let _ = worker.join();
        }
        let _ = self.context.synchronize();
        let _ = self.context.bind_to_thread();
        if !self.zc_host.is_null() {
            unsafe {
                let _ = candle_core::cuda::cudarc::driver::sys::cuMemFreeHost(self.zc_host);
            }
        }
        for p in self.tx_host.into_iter().chain(self.rx_host.into_iter()) {
            if !p.is_null() {
                unsafe {
                    let _ = candle_core::cuda::cudarc::driver::sys::cuMemFreeHost(p.cast());
                }
            }
        }
        if !self.shm_ptr.is_null() {
            unsafe {
                let _ = libc::munmap(self.shm_ptr.cast(), self.shm_bytes);
            }
        }
        if let Some(name) = &self.unlink_name {
            unsafe {
                let _ = libc::shm_unlink(name.as_ptr().cast());
            }
        }
    }
}

#[cfg(feature = "v100")]
struct QsaDcpInProcHost {
    id: u64,
    host_ptr: *mut core::ffi::c_void,
}

#[cfg(feature = "v100")]
unsafe impl Send for QsaDcpInProcHost {}
#[cfg(feature = "v100")]
unsafe impl Sync for QsaDcpInProcHost {}

#[cfg(feature = "v100")]
impl Drop for QsaDcpInProcHost {
    fn drop(&mut self) {
        if !self.host_ptr.is_null() {
            unsafe {
                let _ = candle_core::cuda::cudarc::driver::sys::cuMemFreeHost(self.host_ptr);
            }
        }
    }
}

#[cfg(feature = "v100")]
static QSA_DCP_INPROC_REGISTRY: std::sync::OnceLock<
    Mutex<Vec<(u64, std::sync::Weak<QsaDcpInProcHost>)>>,
> = std::sync::OnceLock::new();

#[cfg(feature = "v100")]
impl QsaDcpInProcHost {
    fn alloc(device: &Device) -> Result<Arc<Self>> {
        static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let cuda = device.as_cuda_device()?;
        let _ = cuda.cuda_stream().context().bind_to_thread();
        let bytes = unsafe { qsa_dcp_ffi::mistralrs_v100_qsa_dcp_bridge_bytes() };
        let mut host_ptr: *mut core::ffi::c_void = std::ptr::null_mut();
        let flags = candle_core::cuda::cudarc::driver::sys::CU_MEMHOSTALLOC_PORTABLE
            | candle_core::cuda::cudarc::driver::sys::CU_MEMHOSTALLOC_DEVICEMAP;
        let st = unsafe {
            candle_core::cuda::cudarc::driver::sys::cuMemHostAlloc(&mut host_ptr, bytes, flags)
        };
        if st != candle_core::cuda::cudarc::driver::sys::CUresult::CUDA_SUCCESS
            || host_ptr.is_null()
        {
            candle_core::bail!("QSA DCP in-process host bridge alloc failed: {st:?}");
        }
        unsafe {
            std::ptr::write_bytes(host_ptr.cast::<u8>(), 0, bytes);
        }
        let id = NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let arc = Arc::new(Self { id, host_ptr });
        let reg = QSA_DCP_INPROC_REGISTRY.get_or_init(|| Mutex::new(Vec::new()));
        let mut guard = reg.lock().expect("qsa dcp registry poisoned");
        guard.retain(|(_, w)| w.strong_count() > 0);
        guard.push((id, Arc::downgrade(&arc)));
        Ok(arc)
    }

    fn find(id: u64) -> Option<Arc<Self>> {
        let reg = QSA_DCP_INPROC_REGISTRY.get_or_init(|| Mutex::new(Vec::new()));
        let guard = reg.lock().expect("qsa dcp registry poisoned");
        guard
            .iter()
            .find_map(|(k, w)| (*k == id).then(|| w.upgrade()).flatten())
    }

    fn dev_ptr(&self, device: &Device) -> Result<*mut core::ffi::c_void> {
        let cuda = device.as_cuda_device()?;
        let _ = cuda.cuda_stream().context().bind_to_thread();
        let mut dev_ptr: candle_core::cuda::cudarc::driver::sys::CUdeviceptr = 0;
        let st = unsafe {
            candle_core::cuda::cudarc::driver::sys::cuMemHostGetDevicePointer_v2(
                &mut dev_ptr,
                self.host_ptr,
                0,
            )
        };
        if st != candle_core::cuda::cudarc::driver::sys::CUresult::CUDA_SUCCESS || dev_ptr == 0 {
            candle_core::bail!("QSA DCP cuMemHostGetDevicePointer failed: {st:?}");
        }
        Ok(dev_ptr as *mut core::ffi::c_void)
    }
}

#[cfg(feature = "v100")]
enum QsaDcpTransport {
    MappedBridge {
        _inproc: Option<Arc<QsaDcpInProcHost>>,
        bridge_dev: *mut core::ffi::c_void,
    },
    #[cfg(all(feature = "nccl", unix))]
    ShmDma(QsaDcpShmDma),
}

#[cfg(feature = "v100")]
unsafe impl Send for QsaDcpTransport {}
#[cfg(feature = "v100")]
unsafe impl Sync for QsaDcpTransport {}

/// Strict-IOMMU-safe cross-island `(r, r ^ 4)` exchange and exact LSE merge for `DCP=2` QSA.
#[cfg(feature = "v100")]
pub(super) struct QsaDcpPairComm {
    island: usize,
    max_mapped_rows: usize,
    transport: QsaDcpTransport,
}

#[cfg(all(feature = "v100", feature = "nccl"))]
struct CachedQsaDcpComm {
    comm: std::sync::Weak<mistralrs_quant::Comm>,
    ordinal: usize,
    pair: Option<Arc<QsaDcpPairComm>>,
}

#[cfg(all(feature = "v100", feature = "nccl"))]
static QSA_DCP_CACHE: std::sync::OnceLock<Mutex<Vec<CachedQsaDcpComm>>> =
    std::sync::OnceLock::new();

#[cfg(feature = "v100")]
impl QsaDcpPairComm {
    pub(super) fn dcp_rank(&self) -> usize {
        self.island
    }

    pub(super) fn for_comm(
        comm: &Arc<mistralrs_quant::Comm>,
        device: &Device,
    ) -> Result<Option<Arc<Self>>> {
        #[cfg(not(feature = "nccl"))]
        {
            let _ = (comm, device);
            Ok(None)
        }
        #[cfg(feature = "nccl")]
        {
            if !crate::v100::enabled()
                || !device.is_cuda()
                || comm.world_size() != QSA_DCP_WORLD_TP8
            {
                return Ok(None);
            }
            let mistralrs_quant::Comm::Nccl(nccl_comm) = comm.as_ref() else {
                return Ok(None);
            };
            let ordinal = device.as_cuda_device()?.cuda_stream().context().ordinal();
            let cache = QSA_DCP_CACHE.get_or_init(|| Mutex::new(Vec::new()));
            {
                let mut entries = cache.lock().expect("qsa dcp cache poisoned");
                entries.retain(|e| e.comm.strong_count() > 0);
                if let Some(hit) = entries.iter().find(|e| {
                    e.ordinal == ordinal
                        && e.comm
                            .upgrade()
                            .is_some_and(|existing| Arc::ptr_eq(&existing, comm))
                }) {
                    return Ok(hit.pair.clone());
                }
            }
            let built = Self::init_nccl(nccl_comm.inner(), device)?.map(Arc::new);
            {
                let mut entries = cache.lock().expect("qsa dcp cache poisoned");
                entries.push(CachedQsaDcpComm {
                    comm: Arc::downgrade(comm),
                    ordinal,
                    pair: built.clone(),
                });
            }
            Ok(built)
        }
    }

    #[cfg(feature = "nccl")]
    fn gather_records(
        comm: &candle_core::cuda_backend::cudarc::nccl::Comm,
        device: &Device,
        record: &[u8; QSA_DCP_RECORD_BYTES],
    ) -> Result<Vec<[u8; QSA_DCP_RECORD_BYTES]>> {
        let s = device.as_cuda_device()?.cuda_stream();
        let send = s
            .clone_htod(record.as_slice())
            .map_err(candle_core::Error::wrap)?;
        let mut recv = s
            .alloc_zeros::<u8>(QSA_DCP_RECORD_BYTES * comm.world_size())
            .map_err(candle_core::Error::wrap)?;
        comm.all_gather(&send, &mut recv)
            .map_err(|e| candle_core::Error::debug(e.0))?;
        let all = s.clone_dtoh(&recv).map_err(candle_core::Error::wrap)?;
        Ok(all
            .chunks_exact(QSA_DCP_RECORD_BYTES)
            .map(|c| {
                let mut arr = [0u8; QSA_DCP_RECORD_BYTES];
                arr.copy_from_slice(c);
                arr
            })
            .collect())
    }

    #[cfg(feature = "nccl")]
    fn init_nccl(
        comm: &candle_core::cuda_backend::cudarc::nccl::Comm,
        device: &Device,
    ) -> Result<Option<Self>> {
        let rank = comm.rank();
        let island = rank / QSA_DCP_ISLAND_LANES;
        let lane = rank & (QSA_DCP_ISLAND_LANES - 1);
        let peer_rank = rank ^ QSA_DCP_ISLAND_LANES;
        let pid = std::process::id();
        let mut probe = [0u8; QSA_DCP_RECORD_BYTES];
        probe[0..4].copy_from_slice(&pid.to_le_bytes());
        probe[4..8].copy_from_slice(&(lane as u32).to_le_bytes());
        probe[8..12].copy_from_slice(&(island as u32).to_le_bytes());
        let peers = Self::gather_records(comm, device, &probe)?;
        let peer_pid = u32::from_le_bytes(peers[peer_rank][0..4].try_into().unwrap());
        let max_mapped_rows = unsafe { qsa_dcp_ffi::mistralrs_v100_qsa_dcp_max_rows() } as usize;

        if peer_pid == pid {
            let own_host = if island == 0 {
                Some(QsaDcpInProcHost::alloc(device)?)
            } else {
                None
            };
            let mut msg = probe;
            if let Some(h) = &own_host {
                msg[16..24].copy_from_slice(&h.id.to_le_bytes());
            }
            let msgs = Self::gather_records(comm, device, &msg)?;
            let bridge_id = if island == 0 {
                own_host.as_ref().expect("island 0 host").id
            } else {
                u64::from_le_bytes(msgs[peer_rank][16..24].try_into().unwrap())
            };
            let shared_host = match own_host {
                Some(h) => h,
                None => QsaDcpInProcHost::find(bridge_id).ok_or_else(|| {
                    candle_core::Error::Msg("missing in-process QSA DCP bridge".into())
                })?,
            };
            let bridge_dev = shared_host.dev_ptr(device)?;
            let _ = Self::gather_records(comm, device, &probe)?;
            return Ok(Some(Self {
                island,
                max_mapped_rows,
                transport: QsaDcpTransport::MappedBridge {
                    _inproc: Some(shared_host),
                    bridge_dev,
                },
            }));
        }

        #[cfg(not(unix))]
        {
            candle_core::bail!("multi-process QSA DCP=2 requires Unix /dev/shm");
        }
        #[cfg(unix)]
        {
            use candle_core::cuda::cudarc::driver::sys;
            static SHM_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
            let slot_bytes = QSA_DCP_DMA_CHUNK_ROWS * (QSA_DCP_HEAD_DIM * 2 + 8);
            let large_shm_bytes = QSA_DCP_DMA_HEADER_BYTES + 2 * QSA_DCP_RING_SLOTS * slot_bytes;
            let context = device.as_cuda_device()?.cuda_stream().context().clone();
            context.bind_to_thread().map_err(candle_core::Error::wrap)?;

            let zc_bytes = unsafe { qsa_dcp_ffi::mistralrs_v100_qsa_dcp_bridge_bytes() };
            let mut zc_host: *mut core::ffi::c_void = std::ptr::null_mut();
            let flags = sys::CU_MEMHOSTALLOC_PORTABLE | sys::CU_MEMHOSTALLOC_DEVICEMAP;
            let st_zc = unsafe { sys::cuMemHostAlloc(&mut zc_host, zc_bytes, flags) };
            if st_zc != sys::CUresult::CUDA_SUCCESS || zc_host.is_null() {
                candle_core::bail!("QSA DCP ZC host bridge alloc failed: {st_zc:?}");
            }
            unsafe {
                std::ptr::write_bytes(zc_host.cast::<u8>(), 0, zc_bytes);
            }
            let mut zc_dev_raw: sys::CUdeviceptr = 0;
            let st_zdp = unsafe { sys::cuMemHostGetDevicePointer_v2(&mut zc_dev_raw, zc_host, 0) };
            if st_zdp != sys::CUresult::CUDA_SUCCESS || zc_dev_raw == 0 {
                unsafe {
                    let _ = sys::cuMemFreeHost(zc_host);
                }
                candle_core::bail!("QSA DCP ZC device ptr lookup failed: {st_zdp:?}");
            }
            let zc_dev = zc_dev_raw as *mut core::ffi::c_void;
            let mut zc_ready: *mut u32 = std::ptr::null_mut();
            let mut zc_row_counts: *mut u32 = std::ptr::null_mut();
            let mut zc_payload: *mut u8 = std::ptr::null_mut();
            let mut zc_slot_stride = 0usize;
            unsafe {
                qsa_dcp_ffi::mistralrs_v100_qsa_dcp_bridge_ptrs(
                    zc_host,
                    &mut zc_ready,
                    &mut zc_row_counts,
                    &mut zc_payload,
                    &mut zc_slot_stride,
                );
            }
            let zc_shm_bytes = QSA_DCP_DMA_HEADER_BYTES + 2 * QSA_DCP_RING_SLOTS * zc_slot_stride;
            let shm_bytes = large_shm_bytes + zc_shm_bytes;

            let token = if island == 0 {
                let seq = SHM_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let ns = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos() as u64)
                    .unwrap_or(0);
                ns ^ seq.wrapping_mul(0x9e3779b97f4a7c15) ^ ((pid as u64) << 32)
            } else {
                0
            };
            let mut shm_name_c = Vec::new();
            let creator_ptr = if island == 0 {
                let name = format!("/mistralrs_qsa_dcp_{pid}_{lane}_{token:016x}\0");
                shm_name_c = name.into_bytes();
                let fd = unsafe {
                    libc::shm_open(
                        shm_name_c.as_ptr().cast(),
                        libc::O_CREAT | libc::O_EXCL | libc::O_RDWR,
                        0o600,
                    )
                };
                if fd < 0 {
                    unsafe {
                        let _ = sys::cuMemFreeHost(zc_host);
                    }
                    candle_core::bail!("QSA DCP shm_open create failed");
                }
                if unsafe { libc::ftruncate(fd, shm_bytes as libc::off_t) } != 0 {
                    unsafe {
                        let _ = libc::close(fd);
                        let _ = libc::shm_unlink(shm_name_c.as_ptr().cast());
                        let _ = sys::cuMemFreeHost(zc_host);
                    }
                    candle_core::bail!("QSA DCP ftruncate failed");
                }
                let ptr = unsafe {
                    libc::mmap(
                        std::ptr::null_mut(),
                        shm_bytes,
                        libc::PROT_READ | libc::PROT_WRITE,
                        libc::MAP_SHARED,
                        fd,
                        0,
                    )
                };
                unsafe {
                    let _ = libc::close(fd);
                }
                if ptr == libc::MAP_FAILED || ptr.is_null() {
                    unsafe {
                        let _ = libc::shm_unlink(shm_name_c.as_ptr().cast());
                        let _ = sys::cuMemFreeHost(zc_host);
                    }
                    candle_core::bail!("QSA DCP creator mmap failed");
                }
                unsafe {
                    std::ptr::write_bytes(ptr.cast::<u8>(), 0, shm_bytes);
                }
                ptr.cast::<u8>()
            } else {
                std::ptr::null_mut()
            };
            let mut msg = probe;
            msg[16..24].copy_from_slice(&token.to_le_bytes());
            let msgs = Self::gather_records(comm, device, &msg)?;
            let shm_ptr = if island == 0 {
                creator_ptr
            } else {
                let owner_pid = u32::from_le_bytes(msgs[peer_rank][0..4].try_into().unwrap());
                let owner_tok = u64::from_le_bytes(msgs[peer_rank][16..24].try_into().unwrap());
                let name = format!("/mistralrs_qsa_dcp_{owner_pid}_{lane}_{owner_tok:016x}\0");
                let fd = unsafe { libc::shm_open(name.as_ptr().cast(), libc::O_RDWR, 0o600) };
                if fd < 0 {
                    unsafe {
                        let _ = sys::cuMemFreeHost(zc_host);
                    }
                    candle_core::bail!("QSA DCP peer shm_open failed");
                }
                let ptr = unsafe {
                    libc::mmap(
                        std::ptr::null_mut(),
                        shm_bytes,
                        libc::PROT_READ | libc::PROT_WRITE,
                        libc::MAP_SHARED,
                        fd,
                        0,
                    )
                };
                unsafe {
                    let _ = libc::close(fd);
                }
                if ptr == libc::MAP_FAILED || ptr.is_null() {
                    unsafe {
                        let _ = sys::cuMemFreeHost(zc_host);
                    }
                    candle_core::bail!("QSA DCP peer mmap failed");
                }
                ptr.cast::<u8>()
            };
            let _ = Self::gather_records(comm, device, &probe)?;

            let mut tx_raw = [std::ptr::null_mut(); 2];
            let mut rx_raw = [std::ptr::null_mut(); 2];
            for i in 0..2 {
                let st_tx = unsafe { sys::cuMemAllocHost_v2(&mut tx_raw[i], slot_bytes) };
                let st_rx = unsafe { sys::cuMemAllocHost_v2(&mut rx_raw[i], slot_bytes) };
                if st_tx != sys::CUresult::CUDA_SUCCESS || st_rx != sys::CUresult::CUDA_SUCCESS {
                    for p in tx_raw.into_iter().chain(rx_raw.into_iter()) {
                        if !p.is_null() {
                            unsafe {
                                let _ = sys::cuMemFreeHost(p);
                            }
                        }
                    }
                    unsafe {
                        let _ = sys::cuMemFreeHost(zc_host);
                        let _ = libc::munmap(shm_ptr.cast(), shm_bytes);
                        if island == 0 {
                            let _ = libc::shm_unlink(shm_name_c.as_ptr().cast());
                        }
                    }
                    candle_core::bail!("QSA DCP pinned host alloc failed: {st_tx:?} {st_rx:?}");
                }
            }
            let make_stream = || -> Result<sys::CUstream> {
                let mut st = std::ptr::null_mut();
                let rc = unsafe {
                    sys::cuStreamCreate(
                        &mut st,
                        sys::CUstream_flags_enum::CU_STREAM_NON_BLOCKING as u32,
                    )
                };
                if rc != sys::CUresult::CUDA_SUCCESS {
                    candle_core::bail!("QSA DCP cuStreamCreate failed: {rc:?}");
                }
                Ok(st)
            };
            let make_event = || -> Result<sys::CUevent> {
                let mut ev = std::ptr::null_mut();
                let rc = unsafe {
                    sys::cuEventCreate(
                        &mut ev,
                        sys::CUevent_flags_enum::CU_EVENT_DISABLE_TIMING as u32,
                    )
                };
                if rc != sys::CUresult::CUDA_SUCCESS {
                    candle_core::bail!("QSA DCP cuEventCreate failed: {rc:?}");
                }
                Ok(ev)
            };
            let pipe = QsaDcpPipe {
                st_d2h: make_stream()?,
                st_h2d: make_stream()?,
                ev_in: make_event()?,
                ev_d2h: [make_event()?, make_event()?],
                ev_h2d: [make_event()?, make_event()?],
                ev_done: make_event()?,
                h2d_in_flight: [false; 2],
                seq: 0,
            };
            let o_remote = [
                unsafe {
                    Tensor::empty(
                        (QSA_DCP_DMA_CHUNK_ROWS, QSA_DCP_HEAD_DIM),
                        DType::F16,
                        device,
                    )?
                },
                unsafe {
                    Tensor::empty(
                        (QSA_DCP_DMA_CHUNK_ROWS, QSA_DCP_HEAD_DIM),
                        DType::F16,
                        device,
                    )?
                },
            ];
            let lse_remote = [
                unsafe { Tensor::empty((QSA_DCP_DMA_CHUNK_ROWS, 2), DType::F32, device)? },
                unsafe { Tensor::empty((QSA_DCP_DMA_CHUNK_ROWS, 2), DType::F32, device)? },
            ];

            let zc_stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let stop_w = Arc::clone(&zc_stop);
            let zc_shm_u = unsafe { shm_ptr.add(large_shm_bytes) } as usize;
            let ready_u = zc_ready as usize;
            let rows_u = zc_row_counts as usize;
            let payload_u = zc_payload as usize;
            let zc_worker = std::thread::Builder::new()
                .name(format!("v100-qsa-dcp-zc-r{rank}"))
                .spawn(move || unsafe {
                    let zc_shm = zc_shm_u as *mut u8;
                    let ready_p = ready_u as *mut u32;
                    let rows_p = rows_u as *mut u32;
                    let payload_p = payload_u as *mut u8;
                    let peer = island ^ 1;
                    let mut expected = 1u32;
                    let mut idle_spins = 0u32;
                    while !stop_w.load(std::sync::atomic::Ordering::Relaxed) {
                        let slot = ((expected - 1) as usize) & (QSA_DCP_RING_SLOTS - 1);
                        let my_idx = island * QSA_DCP_RING_SLOTS + slot;
                        let peer_idx = peer * QSA_DCP_RING_SLOTS + slot;
                        let seen = std::sync::atomic::AtomicU32::from_ptr(ready_p.add(my_idx))
                            .load(std::sync::atomic::Ordering::Acquire);
                        if seen == expected {
                            idle_spins = 0;
                            let rows = (std::sync::atomic::AtomicU32::from_ptr(rows_p.add(my_idx))
                                .load(std::sync::atomic::Ordering::Relaxed)
                                as usize)
                                .min(max_mapped_rows);
                            let bytes = rows * (QSA_DCP_HEAD_DIM * 2 + 8);
                            let src_local = payload_p.add(my_idx * zc_slot_stride);
                            let my_shm =
                                zc_shm.add(QSA_DCP_DMA_HEADER_BYTES + my_idx * zc_slot_stride);
                            std::ptr::copy_nonoverlapping(src_local, my_shm, bytes);
                            qsa_dcp_shm_flag(zc_shm, island, slot)
                                .store(expected, std::sync::atomic::Ordering::Release);
                            let peer_flag = qsa_dcp_shm_flag(zc_shm, peer, slot);
                            let mut spin = 0u32;
                            while peer_flag.load(std::sync::atomic::Ordering::Acquire) != expected {
                                if stop_w.load(std::sync::atomic::Ordering::Relaxed) {
                                    return;
                                }
                                spin = spin.wrapping_add(1);
                                if spin >= QSA_DCP_SPIN_BEFORE_YIELD {
                                    spin = 0;
                                    std::thread::yield_now();
                                } else {
                                    std::hint::spin_loop();
                                }
                            }
                            let rem_shm =
                                zc_shm.add(QSA_DCP_DMA_HEADER_BYTES + peer_idx * zc_slot_stride);
                            let dst_peer = payload_p.add(peer_idx * zc_slot_stride);
                            std::ptr::copy_nonoverlapping(rem_shm, dst_peer, bytes);
                            std::sync::atomic::AtomicU32::from_ptr(ready_p.add(peer_idx))
                                .store(expected, std::sync::atomic::Ordering::Release);
                            expected = expected.wrapping_add(1);
                            if expected == 0 {
                                expected = QSA_DCP_RING_SLOTS as u32;
                            }
                        } else {
                            idle_spins = idle_spins.saturating_add(1);
                            if idle_spins < QSA_DCP_ZC_IDLE_SPINS {
                                std::hint::spin_loop();
                            } else {
                                std::thread::sleep(std::time::Duration::from_micros(
                                    QSA_DCP_ZC_IDLE_SLEEP_US,
                                ));
                            }
                        }
                    }
                })
                .map_err(|e| candle_core::Error::Msg(format!("spawn qsa dcp zc worker: {e}")))?;

            Ok(Some(Self {
                island,
                max_mapped_rows,
                transport: QsaDcpTransport::ShmDma(QsaDcpShmDma {
                    shm_ptr,
                    shm_bytes,
                    slot_bytes,
                    tx_host: [tx_raw[0].cast::<u8>(), tx_raw[1].cast::<u8>()],
                    rx_host: [rx_raw[0].cast::<u8>(), rx_raw[1].cast::<u8>()],
                    o_remote,
                    lse_remote,
                    unlink_name: (island == 0).then_some(shm_name_c),
                    context,
                    pipe: Mutex::new(pipe),
                    zc_host,
                    zc_dev,
                    zc_stop,
                    zc_worker: Some(zc_worker),
                }),
            }))
        }
    }

    pub(super) fn exchange_and_merge(
        &self,
        o_local: &Tensor,
        lse_local: &Tensor,
    ) -> Result<Tensor> {
        let (tokens, q_heads, head_dim) = o_local.dims3()?;
        if head_dim != QSA_DCP_HEAD_DIM {
            candle_core::bail!("QSA DCP expects head_dim={QSA_DCP_HEAD_DIM}, got {head_dim}");
        }
        let rows = tokens * q_heads;
        let o_local = o_local.contiguous()?;
        let lse_local = lse_local.contiguous()?;
        let device = o_local.device();
        let stream = device.as_cuda_device()?.cuda_stream().cu_stream() as i64;
        let out = unsafe { Tensor::empty((tokens, q_heads, head_dim), DType::F16, device)? };
        match &self.transport {
            QsaDcpTransport::MappedBridge { bridge_dev, .. } if rows <= self.max_mapped_rows => {
                let st = unsafe {
                    qsa_dcp_ffi::mistralrs_v100_qsa_dcp_bridge_exchange_merge(
                        *bridge_dev,
                        crate::cuda::qwen4_exp::dev_ptr(&o_local)? as *const _,
                        crate::cuda::qwen4_exp::dev_ptr(&lse_local)? as *const f32,
                        crate::cuda::qwen4_exp::dev_ptr(&out)? as *mut _,
                        rows as i32,
                        self.island as i32,
                        stream,
                    )
                };
                if st != 0 {
                    candle_core::bail!(
                        "QSA DCP mapped exchange_merge failed with CUDA status {st}"
                    );
                }
                Ok(out)
            }
            #[cfg(all(feature = "nccl", unix))]
            QsaDcpTransport::ShmDma(dma) => {
                use candle_core::cuda::cudarc::driver::sys;
                let cu_stream = device.as_cuda_device()?.cuda_stream().cu_stream();
                let mut cap_status = sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
                let cap_ok = unsafe { sys::cuStreamIsCapturing(cu_stream, &mut cap_status) };
                let is_capturing = cap_ok == sys::CUresult::CUDA_SUCCESS
                    && cap_status != sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
                if rows <= self.max_mapped_rows {
                    let st = unsafe {
                        qsa_dcp_ffi::mistralrs_v100_qsa_dcp_bridge_exchange_merge(
                            dma.zc_dev,
                            crate::cuda::qwen4_exp::dev_ptr(&o_local)? as *const _,
                            crate::cuda::qwen4_exp::dev_ptr(&lse_local)? as *const f32,
                            crate::cuda::qwen4_exp::dev_ptr(&out)? as *mut _,
                            rows as i32,
                            self.island as i32,
                            stream,
                        )
                    };
                    if st != 0 {
                        candle_core::bail!(
                            "QSA DCP ZC exchange_merge failed with CUDA status {st}"
                        );
                    }
                    if is_capturing {
                        mistralrs_quant::v100_retain_capture_tensors([&o_local, &lse_local, &out])?;
                    }
                    return Ok(out);
                }
                if is_capturing {
                    candle_core::bail!(
                        "QSA DCP ShmDma cannot capture > {} rows (got {rows})",
                        self.max_mapped_rows
                    );
                }
                dma.context
                    .bind_to_thread()
                    .map_err(candle_core::Error::wrap)?;
                let mut pipe = dma.pipe.lock().expect("qsa dcp pipe poisoned");
                let o_local_base = crate::cuda::qwen4_exp::dev_ptr(&o_local)?;
                let lse_local_base = crate::cuda::qwen4_exp::dev_ptr(&lse_local)?;
                let out_base = crate::cuda::qwen4_exp::dev_ptr(&out)?;
                let o_remote_ptrs = [
                    crate::cuda::qwen4_exp::dev_ptr(&dma.o_remote[0])?,
                    crate::cuda::qwen4_exp::dev_ptr(&dma.o_remote[1])?,
                ];
                let lse_remote_ptrs = [
                    crate::cuda::qwen4_exp::dev_ptr(&dma.lse_remote[0])?,
                    crate::cuda::qwen4_exp::dev_ptr(&dma.lse_remote[1])?,
                ];

                unsafe {
                    let st = sys::cuEventRecord(pipe.ev_in, cu_stream);
                    if st != sys::CUresult::CUDA_SUCCESS {
                        candle_core::bail!("QSA DCP cuEventRecord ev_in failed: {st:?}");
                    }
                    let st = sys::cuStreamWaitEvent(pipe.st_d2h, pipe.ev_in, 0);
                    if st != sys::CUresult::CUDA_SUCCESS {
                        candle_core::bail!("QSA DCP cuStreamWaitEvent st_d2h failed: {st:?}");
                    }
                }
                let enqueue_d2h = |slot: usize,
                                   chunk_idx: usize,
                                   st_d2h: sys::CUstream,
                                   ev: sys::CUevent|
                 -> Result<()> {
                    let off = chunk_idx * QSA_DCP_DMA_CHUNK_ROWS;
                    let chunk = (rows - off).min(QSA_DCP_DMA_CHUNK_ROWS);
                    let o_bytes = chunk * QSA_DCP_HEAD_DIM * 2;
                    let lse_bytes = chunk * 8;
                    let o_off = (off * QSA_DCP_HEAD_DIM * 2) as u64;
                    let lse_off = (off * 8) as u64;
                    unsafe {
                        let s1 = sys::cuMemcpyDtoHAsync_v2(
                            dma.tx_host[slot].cast(),
                            o_local_base + o_off,
                            o_bytes,
                            st_d2h,
                        );
                        let s2 = sys::cuMemcpyDtoHAsync_v2(
                            dma.tx_host[slot].add(o_bytes).cast(),
                            lse_local_base + lse_off,
                            lse_bytes,
                            st_d2h,
                        );
                        let s3 = sys::cuEventRecord(ev, st_d2h);
                        if s1 != sys::CUresult::CUDA_SUCCESS
                            || s2 != sys::CUresult::CUDA_SUCCESS
                            || s3 != sys::CUresult::CUDA_SUCCESS
                        {
                            candle_core::bail!("QSA DCP DMA D2H failed: {s1:?} {s2:?} {s3:?}");
                        }
                    }
                    Ok(())
                };

                let n_chunks = rows.div_ceil(QSA_DCP_DMA_CHUNK_ROWS);
                enqueue_d2h(0, 0, pipe.st_d2h, pipe.ev_d2h[0])?;
                for s in 0..n_chunks {
                    let cur = s & 1;
                    if s + 1 < n_chunks {
                        enqueue_d2h(cur ^ 1, s + 1, pipe.st_d2h, pipe.ev_d2h[cur ^ 1])?;
                    }
                    qsa_dcp_wait_cuda_event(pipe.ev_d2h[cur])?;
                    let off = s * QSA_DCP_DMA_CHUNK_ROWS;
                    let chunk = (rows - off).min(QSA_DCP_DMA_CHUNK_ROWS);
                    let o_bytes = chunk * QSA_DCP_HEAD_DIM * 2;
                    let lse_bytes = chunk * 8;
                    let total_bytes = o_bytes + lse_bytes;
                    if pipe.h2d_in_flight[cur] {
                        qsa_dcp_wait_cuda_event(pipe.ev_h2d[cur])?;
                        pipe.h2d_in_flight[cur] = false;
                    }
                    pipe.seq = pipe.seq.wrapping_add(1);
                    if pipe.seq == 0 {
                        pipe.seq = QSA_DCP_RING_SLOTS as u32;
                    }
                    let seq = pipe.seq;
                    unsafe {
                        qsa_dcp_host_step(
                            dma.shm_ptr,
                            dma.tx_host[cur],
                            dma.rx_host[cur],
                            seq,
                            dma.slot_bytes,
                            total_bytes,
                            self.island,
                        );
                        let o_off = (off * QSA_DCP_HEAD_DIM * 2) as u64;
                        let lse_off = (off * 8) as u64;
                        let o_loc_p = o_local_base + o_off;
                        let lse_loc_p = lse_local_base + lse_off;
                        let out_p = out_base + o_off;
                        let s4 = sys::cuMemcpyHtoDAsync_v2(
                            o_remote_ptrs[cur],
                            dma.rx_host[cur].cast(),
                            o_bytes,
                            pipe.st_h2d,
                        );
                        let s5 = sys::cuMemcpyHtoDAsync_v2(
                            lse_remote_ptrs[cur],
                            dma.rx_host[cur].add(o_bytes).cast(),
                            lse_bytes,
                            pipe.st_h2d,
                        );
                        if s4 != sys::CUresult::CUDA_SUCCESS || s5 != sys::CUresult::CUDA_SUCCESS {
                            candle_core::bail!("QSA DCP DMA H2D failed: {s4:?} {s5:?}");
                        }
                        let st = qsa_dcp_ffi::mistralrs_v100_qsa_dcp_merge_lse(
                            o_loc_p as *const _,
                            lse_loc_p as *const f32,
                            o_remote_ptrs[cur] as *const _,
                            lse_remote_ptrs[cur] as *const f32,
                            out_p as *mut _,
                            chunk as i32,
                            self.island as i32,
                            pipe.st_h2d as i64,
                        );
                        if st != 0 {
                            candle_core::bail!(
                                "QSA DCP DMA merge_lse failed with CUDA status {st}"
                            );
                        }
                        let s6 = sys::cuEventRecord(pipe.ev_h2d[cur], pipe.st_h2d);
                        if s6 != sys::CUresult::CUDA_SUCCESS {
                            candle_core::bail!("QSA DCP cuEventRecord ev_h2d failed: {s6:?}");
                        }
                    }
                    pipe.h2d_in_flight[cur] = true;
                }
                unsafe {
                    let s7 = sys::cuEventRecord(pipe.ev_done, pipe.st_h2d);
                    let s8 = sys::cuStreamWaitEvent(cu_stream, pipe.ev_done, 0);
                    if s7 != sys::CUresult::CUDA_SUCCESS || s8 != sys::CUresult::CUDA_SUCCESS {
                        candle_core::bail!("QSA DCP stream join failed: {s7:?} {s8:?}");
                    }
                }
                Ok(out)
            }
            QsaDcpTransport::MappedBridge { .. } => {
                candle_core::bail!(
                    "QSA DCP mapped bridge supports up to {} rows, got {rows}",
                    self.max_mapped_rows
                );
            }
        }
    }
}

/// Set to `0` to keep sparse prompts on the per-query QSA kernel.
#[cfg(feature = "v100")]
const V100_FLASH_PREFILL_ENV: &str = "MISTRALRS_V100_QSA_FLASH_PREFILL";

#[cfg(feature = "v100")]
fn v100_flash_prefill_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var(V100_FLASH_PREFILL_ENV).as_deref() != Ok("0"))
}

/// Set to `0` to keep later prompt chunks on the per-query QSA kernel.
#[cfg(feature = "v100")]
const V100_CHUNK_FLASH_ENV: &str = "MISTRALRS_V100_QSA_CHUNK_FLASH";

#[cfg(feature = "v100")]
fn v100_chunk_flash_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var(V100_CHUNK_FLASH_ENV).as_deref() != Ok("0"))
}

/// Kv length of a later prompt chunk of one sequence, whose queries are the sequence tail and whose keys all sit
/// in the paged cache.
#[cfg(feature = "v100")]
fn later_chunk_kv_len(
    attention_mask: &AttentionMask,
    metadata: &PagedAttentionInputMetadata,
    seq_len: usize,
) -> Option<usize> {
    if !matches!(attention_mask, AttentionMask::None)
        || metadata.query_lens.is_none()
        || metadata.has_noncausal_mm_context
    {
        return None;
    }
    match metadata.full_paged_context_lens_cpu.as_deref() {
        Some(&[kv_len]) if kv_len >= seq_len => Some(kv_len),
        _ => None,
    }
}

/// A QSA layer that is not one of the text stack's (the MTP head); it never matches a dump filter.
pub(super) const QSA_ORDINAL_NONE: usize = usize::MAX;

#[cfg(feature = "v100")]
const V100_QSA_DUMP_ENV: &str = "MISTRALRS_V100_QSA_DUMP";
#[cfg(feature = "v100")]
const V100_QSA_DUMP_LAYER_ENV: &str = "MISTRALRS_V100_QSA_DUMP_LAYER";
#[cfg(feature = "v100")]
const V100_QSA_DUMP_RANK_ENV: &str = "MISTRALRS_V100_QSA_DUMP_RANK";
/// Comma list of `full`, `last`, `first` or chunk start positions.
#[cfg(feature = "v100")]
const V100_QSA_DUMP_CHUNK_ENV: &str = "MISTRALRS_V100_QSA_DUMP_CHUNK";
/// Dumps decode-step selections of every QSA layer instead of prompt chunks.
#[cfg(feature = "v100")]
const V100_QSA_DUMP_DECODE_ENV: &str = "MISTRALRS_V100_QSA_DUMP_DECODE";
// Hybrid prompts end in a short block-alignment tail, too few rows for the 32-query flash tile windows.
#[cfg(feature = "v100")]
const QSA_DUMP_MIN_ROWS: usize = 1024;
// npy v1: magic (6) + version (2) + header length (2), and the header pads to this alignment.
#[cfg(feature = "v100")]
const NPY_PREAMBLE_BYTES: usize = 10;
#[cfg(feature = "v100")]
const NPY_HEADER_ALIGN: usize = 64;

#[cfg(feature = "v100")]
struct QsaDumpCfg {
    dir: std::path::PathBuf,
    layer: Option<usize>,
    chunks: Vec<QsaDumpChunk>,
    rank: usize,
    decode: bool,
}

#[cfg(feature = "v100")]
#[derive(Clone, Copy)]
enum QsaDumpChunk {
    Full,
    Last,
    First,
    Start(usize),
}

/// Decode dumps carry no usable kv length, so each layer numbers its own steps.
#[cfg(feature = "v100")]
fn next_decode_dump_step(layer_idx: usize) -> usize {
    static STEPS: OnceLock<std::sync::Mutex<std::collections::HashMap<usize, usize>>> =
        OnceLock::new();
    let mut steps = STEPS
        .get_or_init(Default::default)
        .lock()
        .expect("decode dump counter poisoned");
    let step = steps.entry(layer_idx).or_insert(0);
    let current = *step;
    *step += 1;
    current
}

#[cfg(feature = "v100")]
fn qsa_dump_cfg() -> Option<&'static QsaDumpCfg> {
    static CFG: OnceLock<Option<QsaDumpCfg>> = OnceLock::new();
    CFG.get_or_init(|| {
        let dir = std::env::var(V100_QSA_DUMP_ENV).ok()?;
        if dir.is_empty() {
            return None;
        }
        let layer = std::env::var(V100_QSA_DUMP_LAYER_ENV)
            .ok()
            .and_then(|s| s.parse().ok());
        let rank = std::env::var(V100_QSA_DUMP_RANK_ENV)
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let raw = std::env::var(V100_QSA_DUMP_CHUNK_ENV).unwrap_or_default();
        let chunks = raw
            .split(',')
            .filter_map(|p| match p.trim() {
                "" => None,
                "full" => Some(QsaDumpChunk::Full),
                "last" => Some(QsaDumpChunk::Last),
                "first" => Some(QsaDumpChunk::First),
                p => p.parse().ok().map(QsaDumpChunk::Start),
            })
            .collect::<Vec<_>>();
        let decode = std::env::var(V100_QSA_DUMP_DECODE_ENV).is_ok_and(|s| s == "1");
        Some(QsaDumpCfg {
            dir: std::path::PathBuf::from(dir),
            layer,
            chunks: if chunks.is_empty() {
                vec![QsaDumpChunk::Full]
            } else {
                chunks
            },
            rank,
            decode,
        })
    })
    .as_ref()
}

#[cfg(feature = "v100")]
fn write_npy_i32(path: &std::path::Path, shape: &[usize], data: &[i32]) -> std::io::Result<()> {
    use std::io::Write;
    let shape_s = match shape {
        [n] => format!("({n},)"),
        _ => format!(
            "({})",
            shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ),
    };
    let mut header = format!("{{'descr': '<i4', 'fortran_order': False, 'shape': {shape_s}, }}");
    while (NPY_PREAMBLE_BYTES + header.len() + 1) % NPY_HEADER_ALIGN != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    f.write_all(b"\x93NUMPY")?;
    f.write_all(&[1u8, 0])?;
    f.write_all(&(header.len() as u16).to_le_bytes())?;
    f.write_all(header.as_bytes())?;
    for x in data {
        f.write_all(&x.to_le_bytes())?;
    }
    f.flush()?;
    Ok(())
}

/// The merged QSA input projection and the widths of the five blocks decode cuts it into.
#[cfg(feature = "v100")]
struct V100QsaProjection {
    merged: crate::ops::MergedDenseProjection,
    /// q with gate, k, v, indexer q, indexer k.
    parts: [usize; 5],
}

#[cfg(feature = "v100")]
fn merge_input_projections(
    layers: [&Arc<dyn QuantMethod>; 4],
    index_q_dim: usize,
) -> Result<Option<V100QsaProjection>> {
    let mut weights = Vec::with_capacity(layers.len());
    for layer in layers {
        match layer.unquant_weight_bias() {
            Some((w, None)) if w.dtype() == DType::F16 => weights.push(w),
            _ => return Ok(None),
        }
    }
    let dims = weights
        .iter()
        .map(|w| w.dim(0))
        .collect::<Result<Vec<_>>>()?;
    let [q_gate, k, v, index_qk] = dims[..] else {
        candle_core::bail!("QSA input projections are four layers");
    };
    let Some(index_k) = index_qk.checked_sub(index_q_dim).filter(|rows| *rows > 0) else {
        candle_core::bail!(
            "indexer projection of {index_qk} rows cannot hold {index_q_dim} query rows"
        );
    };
    let merged = crate::ops::MergedDenseProjection::from_weight(Tensor::cat(&weights, 0)?, dims)?;
    Ok(Some(V100QsaProjection {
        merged,
        parts: [q_gate, k, v, index_q_dim, index_k],
    }))
}

impl QsaAttention {
    #[cfg(feature = "host-session-validation")]
    pub(super) fn host_session_validation_tensors(
        &self,
        context: &HostSessionContext,
        prefix: &str,
    ) -> Result<Vec<crate::paged_attention::session_snapshot::validation::ValidationTensor>> {
        let tail = self.raw_tail.lock().expect("QSA raw-tail poisoned");
        let aux = self.aux_cache.lock().expect("QSA aux cache poisoned");
        let aux = aux
            .as_ref()
            .ok_or_else(|| candle_core::Error::msg("QSA auxiliary cache missing"))?;
        if let Some(tail) = tail.as_ref() {
            tail.validate_host_session_owner(context, self.qsa.compress_ratio)?;
        }
        self.host_session_buffers(aux, tail.as_ref())
            .validation_tensors(context, prefix)
    }

    #[cfg(feature = "host-session-validation")]
    pub(super) fn host_session_validation_metadata(
        &self,
        context: &HostSessionContext,
    ) -> Result<serde_json::Value> {
        let tail = self.raw_tail.lock().expect("QSA raw-tail poisoned");
        let progress = match tail.as_ref() {
            Some(tail) => {
                tail.validate_host_session_owner(context, self.qsa.compress_ratio)?;
                tail.progress[context.slot_idx].map(|progress| {
                    serde_json::json!({
                        "owner": progress.owner, "next_pos": progress.next_pos,
                    })
                })
            }
            None => None,
        };
        Ok(serde_json::json!({
            "sequence_id": context.sequence_id, "slot_idx": context.slot_idx,
            "computed_tokens": context.kv.computed_tokens,
            "raw_tail": tail.is_some(), "progress": progress,
        }))
    }

    fn host_session_buffers<'a>(
        &self,
        aux: &'a QsaAuxCache,
        tail: Option<&'a QsaRawTailCache>,
    ) -> QsaSessionBuffers<'a> {
        QsaSessionBuffers {
            block_keys: &aux.block_keys,
            raw: aux.raw.as_ref(),
            tail: tail.map(|tail| (&tail.raw, &tail.rope)),
            ratio: self.qsa.compress_ratio,
        }
    }

    pub(super) fn capture_host_session(
        &self,
        context: &HostSessionContext,
    ) -> Result<HostQsaLayerSnapshot> {
        let tail = self.raw_tail.lock().expect("QSA raw-tail poisoned");
        let aux = self.aux_cache.lock().expect("QSA aux cache poisoned");
        let aux = aux.as_ref().ok_or_else(|| {
            candle_core::Error::msg("QSA host session auxiliary cache is not initialized")
        })?;
        if let Some(tail) = tail.as_ref() {
            tail.validate_host_session_owner(context, self.qsa.compress_ratio)?;
        }
        self.host_session_buffers(aux, tail.as_ref())
            .capture(context)
    }

    pub(super) fn validate_host_session_restore(
        &self,
        context: &HostSessionContext,
        snapshot: &HostQsaLayerSnapshot,
    ) -> Result<()> {
        let tail = self.raw_tail.lock().expect("QSA raw-tail poisoned");
        let aux = self.aux_cache.lock().expect("QSA aux cache poisoned");
        let aux = aux.as_ref().ok_or_else(|| {
            candle_core::Error::msg("QSA host session auxiliary cache is not initialized")
        })?;
        if let Some(tail) = tail.as_ref() {
            tail.validate_host_session_owner(context, self.qsa.compress_ratio)?;
        }
        self.host_session_buffers(aux, tail.as_ref())
            .validate_restore(context, snapshot)
    }

    pub(super) fn restore_host_session_in_place(
        &self,
        context: &HostSessionContext,
        snapshot: &HostQsaLayerSnapshot,
    ) -> Result<()> {
        let mut tail = self.raw_tail.lock().expect("QSA raw-tail poisoned");
        let aux = self.aux_cache.lock().expect("QSA aux cache poisoned");
        let aux = aux.as_ref().ok_or_else(|| {
            candle_core::Error::msg("QSA host session auxiliary cache is not initialized")
        })?;
        if let Some(tail) = tail.as_ref() {
            tail.validate_host_session_owner(context, self.qsa.compress_ratio)?;
        }
        self.host_session_buffers(aux, tail.as_ref())
            .restore_in_place(context, snapshot)?;
        if let Some(tail) = tail.as_mut() {
            tail.progress[context.slot_idx] = Some(super::qsa_tail::Progress {
                owner: context.sequence_id,
                next_pos: context.kv.computed_tokens,
            });
        }
        Ok(())
    }

    /// `vb_sa` and `vb_norms` are the `self_attn` builders already placed on the layer device, the
    /// former with ISQ applied.
    pub(super) fn load(
        vb_sa: ShardedVarBuilder,
        vb_norms: ShardedVarBuilder,
        cfg: &TextConfig,
        qsa: QsaConfig,
        rotary_emb: Arc<Qwen3VLRotaryEmbedding>,
        use_paged_attention: bool,
        comm: &Arc<mistralrs_quant::Comm>,
        #[cfg_attr(not(feature = "v100"), allow(unused_variables))] layer_idx: usize,
        #[cfg_attr(not(feature = "v100"), allow(unused_variables))] qsa_ordinal: usize,
    ) -> Result<Self> {
        #[cfg(not(feature = "v100"))]
        if comm.world_size() != 1 {
            candle_core::bail!("Qwen4-Exp QSA attention does not support tensor parallelism yet");
        }
        let num_heads = cfg.num_attention_heads;
        let num_kv_heads = cfg.num_key_value_heads;
        let head_dim = cfg.head_dim;
        // q_proj interleaves each head's query and gate rows, so an even row split keeps whole heads
        let q_proj = ColumnParallelLayer::new(
            cfg.hidden_size,
            num_heads * head_dim * 2,
            &cfg.quantization_config,
            false,
            comm,
            vb_sa.pp("q_proj"),
        )?;
        #[cfg(feature = "v100")]
        let (k_proj, v_proj) = {
            let kv_shard = mistralrs_quant::compute_kv_shard(num_kv_heads, head_dim, comm)?;
            let kv = |name: &str| {
                ColumnParallelLayer::new_with_shard(
                    cfg.hidden_size,
                    num_kv_heads * head_dim,
                    &cfg.quantization_config,
                    false,
                    comm,
                    kv_shard,
                    vb_sa.pp(name),
                )
            };
            (kv("k_proj")?, kv("v_proj")?)
        };
        #[cfg(not(feature = "v100"))]
        let k_proj = ColumnParallelLayer::new(
            cfg.hidden_size,
            num_kv_heads * head_dim,
            &cfg.quantization_config,
            false,
            comm,
            vb_sa.pp("k_proj"),
        )?;
        #[cfg(not(feature = "v100"))]
        let v_proj = ColumnParallelLayer::new(
            cfg.hidden_size,
            num_kv_heads * head_dim,
            &cfg.quantization_config,
            false,
            comm,
            vb_sa.pp("v_proj"),
        )?;
        #[cfg(feature = "v100")]
        let o_vb = vb_sa.pp("o_proj");
        #[cfg(feature = "v100")]
        let o_unquantized = match &cfg.quantization_config {
            Some(q) => q.resolve_checkpoint(&o_vb.prefix())?.is_none(),
            None => true,
        };
        #[cfg(feature = "v100")]
        let o_proj = if o_unquantized
            && vb_sa.device().is_cuda()
            && mistralrs_quant::get_immediate_isq().is_none()
            && mistralrs_quant::v100_w8_enabled()
            && o_vb.contains_tensor("weight")
        {
            let w = o_vb.get_with_hints(
                (cfg.hidden_size, num_heads * head_dim),
                "weight",
                mistralrs_quant::Shard::Simple {
                    dim: 1,
                    rank: comm.rank(),
                    world_size: comm.world_size(),
                },
            )?;
            let lin = Arc::new(<mistralrs_quant::UnquantLinear as QuantMethod>::new(
                mistralrs_quant::QuantMethodConfig::Unquantized(candle_nn::Linear::new(w, None)),
            )?) as Arc<dyn QuantMethod>;
            RowParallelLayer::from_rank_weight(mistralrs_quant::v100_quantize_linear_w8(lin)?, comm)
        } else {
            RowParallelLayer::new(
                num_heads * head_dim,
                cfg.hidden_size,
                &cfg.quantization_config,
                false,
                comm,
                o_vb,
            )?
        };
        #[cfg(not(feature = "v100"))]
        let o_proj = RowParallelLayer::new(
            num_heads * head_dim,
            cfg.hidden_size,
            &cfg.quantization_config,
            false,
            comm,
            vb_sa.pp("o_proj"),
        )?;
        let index_qk_proj = ReplicatedLayer::new(
            cfg.hidden_size,
            (qsa.n_heads + 1) * qsa.head_dim,
            &cfg.quantization_config,
            false,
            vb_sa.pp("indexer").pp("index_qk_proj"),
        )?;
        #[cfg(feature = "v100")]
        let v100_proj = merge_input_projections(
            [&q_proj, &k_proj, &v_proj, &index_qk_proj],
            qsa.n_heads * qsa.head_dim,
        )?;
        #[cfg(feature = "v100")]
        let (q_proj, k_proj, v_proj, index_qk_proj) = match &v100_proj {
            Some(proj) => (
                proj.merged.constituent(0),
                proj.merged.constituent(1),
                proj.merged.constituent(2),
                proj.merged.constituent(3),
            ),
            None => (q_proj, k_proj, v_proj, index_qk_proj),
        };
        #[cfg(feature = "cutile")]
        if use_paged_attention {
            mistralrs_quant::cutile::register_qsa_shape(mistralrs_quant::cutile::QsaWarmShape {
                ratio: qsa.compress_ratio,
                topk: qsa.block_topk(),
                n_q_heads: num_heads,
                n_kv_heads: num_kv_heads,
                block_size: crate::paged_attention::DEFAULT_PAGED_ATTENTION_BLOCK_SIZE,
            });
        }
        let paged_attn = if use_paged_attention {
            Some(PagedAttention::new_with_fp8_attention_scales(
                head_dim,
                vb_norms.device(),
                None,
                load_fp8_attention_scales(&vb_norms)?,
            )?)
        } else {
            None
        };
        let index_k_norm = GemmaRmsNorm::new(
            qsa.head_dim,
            cfg.rms_norm_eps,
            vb_norms.pp("indexer").pp("k_layernorm"),
        )?;
        let index_k_norm_f32 = (index_k_norm.original_weight().to_dtype(DType::F32)? + 1.0)?;
        #[cfg(feature = "v100")]
        let (num_heads, num_kv_heads, n_kv_groups) = (
            num_heads / comm.world_size(),
            (num_kv_heads / comm.world_size()).max(1),
            mistralrs_quant::compute_n_kv_groups(num_kv_heads, num_heads, comm)?,
        );
        #[cfg(not(feature = "v100"))]
        let n_kv_groups = num_heads / num_kv_heads;
        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm: GemmaRmsNorm::new(head_dim, cfg.rms_norm_eps, vb_norms.pp("q_norm"))?,
            k_norm: GemmaRmsNorm::new(head_dim, cfg.rms_norm_eps, vb_norms.pp("k_norm"))?,
            index_qk_proj,
            index_q_norm: GemmaRmsNorm::new(
                qsa.head_dim,
                cfg.rms_norm_eps,
                vb_norms.pp("indexer").pp("q_layernorm"),
            )?,
            index_k_norm,
            index_k_norm_f32,
            num_heads,
            num_kv_heads,
            head_dim,
            half_rot: cfg.rot_dim() / 2,
            qsa,
            rotary_emb,
            paged_attn,
            sdpa_params: SdpaParams {
                n_kv_groups,
                softcap: None,
                softmax_scale: 1.0 / (head_dim as f32).sqrt(),
                sliding_window: None,
                sinks: None,
            },
            eps: cfg.rms_norm_eps,
            aux_cache: Arc::new(Mutex::new(None)),
            raw_tail: Arc::new(Mutex::new(None)),
            staging: Arc::new(crate::v100::qsa_grouped::QsaStaging::empty()),
            #[cfg(feature = "v100")]
            v100_proj,
            #[cfg(feature = "v100")]
            layer_idx,
            #[cfg(feature = "v100")]
            qsa_ordinal,
            #[cfg(feature = "v100")]
            dump_rank: comm.rank(),
            #[cfg(feature = "v100")]
            index_share: crate::v100::qsa_indexer::RowShare::for_comm(comm),
            #[cfg(feature = "v100")]
            dcp_comm: None,
            #[cfg(feature = "v100")]
            cold_tier: OnceLock::new(),
        })
    }

    #[cfg(feature = "v100")]
    pub(super) fn set_cold_tier(&self, tier: Arc<crate::v100::qsa_cold_tier::ColdQsaTier>) {
        let _ = self.cold_tier.set(tier);
    }

    #[cfg(feature = "v100")]
    pub(super) fn has_cold_tier(&self) -> bool {
        self.cold_tier.get().is_some()
    }

    #[cfg(feature = "v100")]
    fn host_only_kv(&self, key_cache: &Tensor) -> bool {
        self.cold_tier.get().is_some()
            && (key_cache.dims().first().copied().unwrap_or(0) == 0 || key_cache.elem_count() == 0)
    }

    /// Loads QSA on the 4-GPU intra-island communicator (`H_q_local=6, H_kv=1`, full 48-row tiles,
    /// island-local `RowShare`, intra-island NV2 `o_proj` ONLY) with cross-island `DCP=2` LSE merge.
    #[cfg(feature = "v100")]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn load_hierarchical(
        vb_sa: ShardedVarBuilder,
        vb_norms: ShardedVarBuilder,
        cfg: &TextConfig,
        qsa: QsaConfig,
        rotary_emb: Arc<Qwen3VLRotaryEmbedding>,
        use_paged_attention: bool,
        island_comm: &Arc<mistralrs_quant::Comm>,
        dcp_comm: Arc<QsaDcpPairComm>,
        layer_idx: usize,
        qsa_ordinal: usize,
    ) -> Result<Self> {
        let mut attn = Self::load(
            vb_sa,
            vb_norms,
            cfg,
            qsa,
            rotary_emb,
            use_paged_attention,
            island_comm,
            layer_idx,
            qsa_ordinal,
        )?;
        attn.dcp_comm = Some(dcp_comm);
        Ok(attn)
    }

    pub(super) fn paged_aux_layer(&self, dtype: DType) -> QsaPagedAuxLayer {
        QsaPagedAuxLayer {
            aux_cache: Arc::clone(&self.aux_cache),
            raw_tail: Arc::clone(&self.raw_tail),
            staging: Arc::clone(&self.staging),
            compress_ratio: self.qsa.compress_ratio,
            head_dim: self.qsa.head_dim,
            aux_width: self.qsa.aux_raw_elements_per_token(2 * self.half_rot),
            dtype,
            device: self.index_k_norm_f32.device().clone(),
        }
    }

    /// `(q with gate, k, v, indexer q, indexer k)` projections of the block input.
    fn input_projections(&self, x: &Tensor) -> Result<(Tensor, Tensor, Tensor, Tensor, Tensor)> {
        #[cfg(feature = "v100")]
        if let Some(proj) = &self.v100_proj {
            let [q_gate, k, v, index_q, raw_key]: [Tensor; 5] = proj
                .merged
                .forward_split(x, &proj.parts)?
                .try_into()
                .map_err(|_| {
                    candle_core::Error::msg("merged QSA projection returned the wrong output count")
                })?;
            return Ok((q_gate, k, v, index_q, raw_key));
        }
        let (q_gate, k, v) =
            crate::ops::qkv_projections(x, &*self.q_proj, &*self.k_proj, &*self.v_proj)?;
        let index_qk = self.index_qk_proj.forward(x)?;
        let index_q_dim = self.qsa.n_heads * self.qsa.head_dim;
        let index_q = index_qk.narrow(D::Minus1, 0, index_q_dim)?;
        let raw_key = index_qk.narrow(D::Minus1, index_q_dim, self.qsa.head_dim)?;
        Ok((q_gate, k, v, index_q, raw_key))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward(
        &self,
        x: &Tensor,
        attention_mask: &AttentionMask,
        cos_sin: &(Tensor, Tensor),
        kv_cache: Option<&mut KvCache>,
        metadata: Option<((Tensor, Tensor), &PagedAttentionInputMetadata)>,
        flash_params: &FlashParams,
        step: &QsaStep<'_>,
    ) -> Result<Tensor> {
        self.forward_ext(
            x,
            attention_mask,
            cos_sin,
            kv_cache,
            metadata,
            flash_params,
            step,
            false,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_ext(
        &self,
        x: &Tensor,
        attention_mask: &AttentionMask,
        cos_sin: &(Tensor, Tensor),
        kv_cache: Option<&mut KvCache>,
        metadata: Option<((Tensor, Tensor), &PagedAttentionInputMetadata)>,
        flash_params: &FlashParams,
        step: &QsaStep<'_>,
        #[cfg_attr(not(feature = "v100"), allow(unused_variables))] defer_output_reduce: bool,
        #[cfg_attr(not(feature = "cuda"), allow(unused_variables))] is_verify: bool,
    ) -> Result<Tensor> {
        let (b_sz, seq_len, _) = x.dims3()?;
        let (q_gate, k, v, index_q, raw_key) = self.input_projections(x)?;
        let q_gate = q_gate.reshape((b_sz, seq_len, self.num_heads, self.head_dim * 2))?;
        let q = q_gate.narrow(D::Minus1, 0, self.head_dim)?;
        // Left as a view: the fused gate kernel reads it in place, and the fallback flattens it.
        let gate = q_gate.narrow(D::Minus1, self.head_dim, self.head_dim)?;
        let k = k.reshape((b_sz, seq_len, self.num_kv_heads, self.head_dim))?;
        let v = v.reshape((b_sz, seq_len, self.num_kv_heads, self.head_dim))?;
        let cos_sin = (
            crate::v100::ordered_to_device(&cos_sin.0, x.device())?,
            crate::v100::ordered_to_device(&cos_sin.1, x.device())?,
        );
        let (q, k) = self.rotary_emb.forward_qk_norm(
            &cos_sin,
            &q.transpose(1, 2)?,
            &k.transpose(1, 2)?,
            self.q_norm.weight(),
            self.k_norm.weight(),
            self.q_norm.eps(),
            self.k_norm.eps(),
        )?;

        let index_q = index_q.reshape((b_sz, seq_len, self.qsa.n_heads, self.qsa.head_dim))?;
        let index_q = self.index_query(&index_q, &cos_sin)?;

        let y = match (&self.paged_attn, metadata) {
            (Some(paged_attn), Some(((key_cache, value_cache), input_metadata))) => self
                .forward_paged(PagedQsaInputs {
                    paged_attn,
                    q: &q,
                    k: &k,
                    v: &v,
                    index_q: &index_q,
                    raw_key: &raw_key,
                    cos_sin: &cos_sin,
                    attention_mask,
                    key_cache,
                    value_cache,
                    metadata: input_metadata,
                    flash_params,
                    step,
                    is_verify,
                })?,
            (Some(paged_attn), None) => {
                let input_metadata = PagedAttentionInputMetadata::dummy(q.device())?;
                let y = paged_attn.forward(
                    &q,
                    &k,
                    &v.transpose(1, 2)?.contiguous()?,
                    attention_mask,
                    None,
                    None,
                    &input_metadata,
                    &self.sdpa_params,
                    Some(flash_params),
                )?;
                y.transpose(1, 2)?.reshape((b_sz, seq_len, ()))?
            }
            (None, _) => self.forward_unpaged(UnpagedQsaInputs {
                q: &q,
                k: &k,
                v: &v,
                index_q: &index_q,
                raw_key: &raw_key,
                cos_sin: &cos_sin,
                attention_mask,
                kv_cache: kv_cache.ok_or_else(|| {
                    candle_core::Error::msg("unpaged Qwen4-Exp QSA requires a KV cache")
                })?,
                flash_params,
                step,
            })?,
        };

        #[cfg(feature = "v100")]
        let fused = crate::v100::qsa_gate::gate_mul(&y, &gate)?;
        #[cfg(not(feature = "v100"))]
        let fused: Option<Tensor> = None;
        let y = match fused {
            Some(y) => y,
            None => y.broadcast_mul(&candle_nn::ops::sigmoid(
                &gate.reshape((b_sz, seq_len, ()))?.to_dtype(y.dtype())?,
            )?)?,
        };
        #[cfg(all(feature = "v100", feature = "nccl"))]
        if step.rows.is_some() {
            return self.o_proj.forward_no_reduce(&y);
        }
        #[cfg(feature = "v100")]
        if defer_output_reduce {
            return self.o_proj.forward_no_reduce(&y);
        }
        self.o_proj.forward(&y)
    }

    pub(super) fn prefill_write_kv_only(
        &self,
        x: &Tensor,
        attention_mask: &AttentionMask,
        cos_sin: &(Tensor, Tensor),
        metadata: Option<((Tensor, Tensor), &PagedAttentionInputMetadata)>,
        flash_params: &FlashParams,
        step: &QsaStep<'_>,
    ) -> Result<()> {
        self.staging.invalidate();
        #[cfg(feature = "cuda")]
        if x.device().is_cuda() {
            if let (Some(paged_attn), Some(((key_cache, value_cache), input_metadata))) =
                (&self.paged_attn, metadata.as_ref())
            {
                let mut key_cache = key_cache.clone();
                let mut value_cache = value_cache.clone();
                let input_metadata = *input_metadata;
                let (b_sz, seq_len, _) = x.dims3()?;
                let k = self.k_proj.forward(x)?.reshape((
                    b_sz,
                    seq_len,
                    self.num_kv_heads,
                    self.head_dim,
                ))?;
                let v = self.v_proj.forward(x)?.reshape((
                    b_sz,
                    seq_len,
                    self.num_kv_heads,
                    self.head_dim,
                ))?;
                let index_q_dim = self.qsa.n_heads * self.qsa.head_dim;
                let raw_key = match self.index_qk_proj.unquant_weight_bias() {
                    Some((w, None)) => {
                        let wk = w.narrow(0, index_q_dim, self.qsa.head_dim)?;
                        candle_nn::Module::forward(&candle_nn::Linear::new(wk, None), x)?
                    }
                    _ => self.index_qk_proj.forward(x)?.narrow(
                        D::Minus1,
                        index_q_dim,
                        self.qsa.head_dim,
                    )?,
                };
                let cos_sin = (
                    crate::v100::ordered_to_device(&cos_sin.0, x.device())?,
                    crate::v100::ordered_to_device(&cos_sin.1, x.device())?,
                );
                let k_transposed = k.transpose(1, 2)?;
                let (_q, k) = self.rotary_emb.forward_qk_norm(
                    &cos_sin,
                    &k_transposed.narrow(1, 0, 1)?,
                    &k_transposed,
                    self.q_norm.weight(),
                    self.k_norm.weight(),
                    self.q_norm.eps(),
                    self.k_norm.eps(),
                )?;
                let prepared = self.write_paged_aux(PagedAuxWrite {
                    k: &k,
                    raw_key: &raw_key,
                    cos_sin: &cos_sin,
                    attention_mask,
                    key_cache: &key_cache,
                    value_cache: &value_cache,
                    metadata: input_metadata,
                    flash_params,
                    step,
                    is_verify: false,
                })?;
                if !prepared.host_only_kv {
                    paged_attn.write_cache(
                        &k.transpose(1, 2)?.contiguous()?,
                        &v.contiguous()?,
                        &mut key_cache,
                        &mut value_cache,
                        prepared.slot_mapping,
                    )?;
                }
                #[cfg(feature = "v100")]
                if let Some(cold) = self.cold_tier.get() {
                    cold.ingest_kv(
                        self.qsa_ordinal,
                        &k.transpose(1, 2)?,
                        &v,
                        prepared.slot_mapping,
                        prepared.block_size,
                    )?;
                }
                return Ok(());
            }
        }
        let _ = self.forward(
            x,
            attention_mask,
            cos_sin,
            None,
            metadata,
            flash_params,
            step,
        )?;
        Ok(())
    }

    /// Normalized, rotated indexer queries `[b, s, heads, head_dim]`.
    fn index_query(&self, index_q: &Tensor, (cos, sin): &(Tensor, Tensor)) -> Result<Tensor> {
        #[cfg(feature = "v100")]
        if let Some(q) = crate::v100::qsa_index::index_query(
            index_q,
            self.index_q_norm.weight(),
            cos,
            sin,
            self.eps,
        )? {
            return Ok(q);
        }
        let q = candle_nn::ops::rms_norm(
            &index_q.contiguous()?,
            self.index_q_norm.weight(),
            self.eps as f32,
        )?;
        rope_partial_neox(&q, cos, sin)
    }

    #[cfg(feature = "cuda")]
    pub(super) fn supports_raw_tail(&self) -> bool {
        self.paged_attn.is_some()
            && self.index_k_norm_f32.device().is_cuda()
            && self.qsa.compress_ratio == crate::cuda::qwen4_exp::QSA_RAW_TAIL_RATIO
            && self.qsa.head_dim == crate::cuda::qwen4_exp::QSA_HEAD_DIM
            && self.half_rot != 0
            && self.half_rot <= self.qsa.head_dim / 2
            && self.half_rot.is_multiple_of(4)
    }

    #[cfg(feature = "cuda")]
    pub(super) fn configure_raw_tail(&self, capacity: usize, dtype: DType) -> Result<()> {
        if !self.supports_raw_tail() {
            candle_core::bail!(
                "QSA raw-tail requires head_dim128 and a supported partial RoPE dimension"
            );
        }
        if self
            .aux_cache
            .lock()
            .expect("QSA aux cache poisoned")
            .is_some()
        {
            candle_core::bail!("QSA raw-tail must be configured before auxiliary cache allocation");
        }
        let mut tail = self.raw_tail.lock().expect("QSA raw-tail poisoned");
        if let Some(tail) = tail.as_mut() {
            return tail.grow(capacity);
        }
        let dev = self.index_k_norm_f32.device();
        *tail = Some(QsaRawTailCache {
            raw: Tensor::zeros(
                (
                    capacity,
                    crate::cuda::qwen4_exp::QSA_RAW_TAIL_TOKENS,
                    self.qsa.head_dim,
                ),
                dtype,
                dev,
            )?,
            rope: Tensor::zeros((capacity, 2 * self.half_rot), dtype, dev)?,
            #[cfg(feature = "v100")]
            verify_raw: Some(Tensor::zeros(
                (capacity, RAW_TAIL_VERIFY_MAX_TOKENS, self.qsa.head_dim),
                dtype,
                dev,
            )?),
            #[cfg(feature = "v100")]
            verify_rope: Some(Tensor::zeros(
                (capacity, RAW_TAIL_VERIFY_MAX_TOKENS * 2 * self.half_rot),
                dtype,
                dev,
            )?),
            #[cfg(feature = "v100")]
            verify_meta: Some(Tensor::zeros(
                (capacity, RAW_TAIL_VERIFY_META_STRIDE),
                DType::U32,
                dev,
            )?),
            #[cfg(feature = "v100")]
            commit_state: None,
            progress: vec![None; capacity],
        });
        Ok(())
    }

    #[cfg(feature = "v100")]
    pub(super) fn set_raw_tail_commit_state(&self, commit_state: Tensor) {
        if let Some(tail) = self
            .raw_tail
            .lock()
            .expect("QSA raw-tail poisoned")
            .as_mut()
        {
            tail.commit_state = Some(commit_state);
        }
    }

    #[cfg(feature = "cuda")]
    pub(super) fn advance_raw_tail_progress(&self, commits: &[(u32, usize)]) {
        if let Some(tail) = self
            .raw_tail
            .lock()
            .expect("QSA raw-tail poisoned")
            .as_mut()
        {
            for &(slot, keep_rows) in commits {
                if let Some(Some(p)) = tail.progress.get_mut(slot as usize) {
                    p.next_pos += keep_rows;
                }
            }
        }
    }

    #[cfg(feature = "v100")]
    fn use_i8_block_keys(&self, raw_tail: bool, dtype: DType) -> bool {
        raw_tail
            && crate::v100::enabled()
            && crate::v100::qsa_indexer::index_i8_enabled()
            && dtype == DType::F16
            && self.qsa.head_dim == crate::cuda::qwen4_exp::QSA_HEAD_DIM
            && self.qsa.compress_ratio == crate::cuda::qwen4_exp::QSA_RAW_TAIL_RATIO
            && self.index_k_norm_f32.device().is_cuda()
    }

    #[cfg(feature = "cuda")]
    fn aux_cache(
        &self,
        key_cache: &Tensor,
        block_size: usize,
        dtype: DType,
    ) -> Result<QsaAuxCache> {
        if !block_size.is_multiple_of(self.qsa.compress_ratio) {
            candle_core::bail!(
                "Qwen4-Exp QSA paged block size {block_size} must be divisible by compression ratio {}",
                self.qsa.compress_ratio
            );
        }
        let half_rot = self.rotary_emb_half_dim();
        let aux_width = self.qsa.aux_raw_elements_per_token(2 * half_rot);
        let raw_tail = self
            .raw_tail
            .lock()
            .expect("QSA raw-tail poisoned")
            .is_some();
        #[cfg(feature = "v100")]
        let (bk_cols, bk_dtype) = if self.use_i8_block_keys(raw_tail, dtype) {
            (crate::v100::qsa_indexer::BLOCK_KEY_I8_ROW_BYTES, DType::U8)
        } else {
            (self.qsa.head_dim, dtype)
        };
        #[cfg(not(feature = "v100"))]
        let (bk_cols, bk_dtype) = (self.qsa.head_dim, dtype);
        let mut aux = self.aux_cache.lock().expect("QSA aux cache poisoned");
        #[cfg(feature = "v100")]
        let num_blocks = if key_cache.dim(0)? == 0 {
            self.cold_tier.get().map_or(0, |cold| cold.capacity_pages())
        } else {
            key_cache.dim(0)?
        };
        #[cfg(not(feature = "v100"))]
        let num_blocks = key_cache.dim(0)?;
        if let Some(existing) = aux.as_ref() {
            if existing.block_keys.dim(0)? == num_blocks * block_size / self.qsa.compress_ratio
                && existing.block_keys.dim(1)? == bk_cols
                && existing.block_keys.dtype() == bk_dtype
                && existing.block_keys.device().same_device(key_cache.device())
                && match &existing.raw {
                    Some(raw) => !raw_tail && raw.dim(1)? == aux_width,
                    None => raw_tail,
                }
            {
                return Ok(existing.clone());
            }
        }
        let cache = QsaAuxCache {
            raw: (!raw_tail)
                .then(|| {
                    Tensor::zeros(
                        (num_blocks * block_size, aux_width),
                        dtype,
                        key_cache.device(),
                    )
                })
                .transpose()?,
            block_keys: Tensor::zeros(
                (num_blocks * block_size / self.qsa.compress_ratio, bk_cols),
                bk_dtype,
                key_cache.device(),
            )?,
        };
        *aux = Some(cache.clone());
        Ok(cache)
    }

    fn rotary_emb_half_dim(&self) -> usize {
        self.half_rot
    }

    #[cfg(feature = "v100")]
    fn maybe_dump_selection(
        &self,
        selected: &Tensor,
        n_selected: &Tensor,
        metadata: &PagedAttentionInputMetadata,
        seq_len: usize,
        b_sz: usize,
        n_seqs: usize,
    ) {
        let Some(cfg) = qsa_dump_cfg() else {
            return;
        };
        if self.dump_rank != cfg.rank
            || b_sz != 1
            || n_seqs != 1
            || self.qsa_ordinal == QSA_ORDINAL_NONE
        {
            return;
        }
        if cfg.decode {
            if seq_len != 1 {
                return;
            }
        } else if seq_len <= 1 || metadata.query_lens.is_none() {
            return;
        }
        let layer_ok = cfg.decode
            || match cfg.layer {
                Some(idx) => self.layer_idx == idx,
                None => self.qsa_ordinal == 0,
            };
        if !layer_ok {
            return;
        }
        let kv_len = metadata
            .full_paged_context_lens_cpu
            .as_ref()
            .and_then(|lens| lens.first().copied())
            .unwrap_or(seq_len);
        let start = kv_len.saturating_sub(seq_len);
        let chunk_ok = cfg.decode
            || cfg.chunks.iter().any(|c| match c {
                QsaDumpChunk::Full => seq_len >= QSA_DUMP_MIN_ROWS,
                QsaDumpChunk::Last => metadata.is_final_prompt_chunk,
                QsaDumpChunk::First => metadata.is_first_prompt_chunk,
                QsaDumpChunk::Start(s) => start == *s,
            });
        if !chunk_ok {
            return;
        }
        let dir = if cfg.decode {
            cfg.dir.join(format!(
                "decode{:06}_L{}",
                next_decode_dump_step(self.layer_idx),
                self.layer_idx
            ))
        } else {
            cfg.dir.join(format!(
                "kv{kv_len}_L{}_qsa{}_start{start}",
                self.layer_idx, self.qsa_ordinal
            ))
        };
        if let Err(err) = (|| -> candle_core::Result<()> {
            std::fs::create_dir_all(&dir).map_err(candle_core::Error::wrap)?;
            let selected = selected.contiguous()?.to_device(&Device::Cpu)?;
            let n_selected = n_selected.contiguous()?.to_device(&Device::Cpu)?;
            let (tokens, topk) = selected.dims2()?;
            let sel = selected.flatten_all()?.to_vec1::<i32>()?;
            let nsel = n_selected.flatten_all()?.to_vec1::<i32>()?;
            write_npy_i32(&dir.join("selected.npy"), &[tokens, topk], &sel)
                .map_err(candle_core::Error::wrap)?;
            write_npy_i32(&dir.join("n_selected.npy"), &[tokens], &nsel)
                .map_err(candle_core::Error::wrap)?;
            tracing::info!(
                "[v100] QSA dump {} tokens={tokens} topk={topk} kv_len={kv_len} start={start}",
                dir.display()
            );
            Ok(())
        })() {
            tracing::warn!("[v100] QSA dump failed: {err}");
        }
    }

    /// Sparse prompt attention on tensor cores: the flash prefill over `q: [b, heads, seq, d]` against the
    /// prompt's own `k: [b, kv_heads, seq, d]` and `v: [b, seq, kv_heads, d]`, masked to each query's selected
    /// blocks. Returns `[b, seq, heads * d]`, or `None` when the selection is too wide for the bitmask.
    #[cfg(feature = "v100")]
    fn v100_block_sparse_prefill(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        selected: &Tensor,
        n_selected: &Tensor,
    ) -> Result<Option<Tensor>> {
        let (b_sz, _, seq_len, _) = q.dims4()?;
        let ratio = self.qsa.compress_ratio;
        let Some(bits) =
            crate::v100::qsa_index::select_bits(selected, n_selected, seq_len.div_ceil(ratio))?
        else {
            return Ok(None);
        };
        let y = mistralrs_paged_attn::v100_flash_prefill_block_sparse(
            q,
            k,
            &v.transpose(1, 2)?,
            self.sdpa_params.softmax_scale,
            &mistralrs_paged_attn::V100BlockSelect { bits: &bits, ratio },
        )?;
        Ok(Some(y.transpose(1, 2)?.reshape((b_sz, seq_len, ()))?))
    }

    /// Tensor-core prefill for a later prompt chunk: its queries sit at the end of the sequence, so the
    /// whole kv (paged cache + this chunk) is gathered and masked to each query's selected blocks.
    #[allow(clippy::too_many_arguments)]
    #[cfg(feature = "v100")]
    fn v100_block_sparse_prefill_paged(
        &self,
        q: &Tensor,
        key_cache: &Tensor,
        value_cache: &Tensor,
        block_tables: &Tensor,
        kv_len: usize,
        selected: &Tensor,
        n_selected: &Tensor,
    ) -> Result<Option<Tensor>> {
        let (b_sz, _, seq_len, _) = q.dims4()?;
        let ratio = self.qsa.compress_ratio;
        let Some(bits) =
            crate::v100::qsa_index::select_bits(selected, n_selected, kv_len.div_ceil(ratio))?
        else {
            return Ok(None);
        };
        let cu_kv = Tensor::from_vec(
            vec![
                0u32,
                u32::try_from(kv_len).map_err(candle_core::Error::wrap)?,
            ],
            (2usize,),
            q.device(),
        )?;
        let (k, v) = mistralrs_paged_attn::gather_kv_cache(
            key_cache,
            value_cache,
            None,
            None,
            block_tables,
            &cu_kv,
            kv_len,
            q.dtype(),
        )?;
        let (k, v) = (
            k.unsqueeze(0)?.transpose(1, 2)?,
            v.unsqueeze(0)?.transpose(1, 2)?,
        );
        let y = mistralrs_paged_attn::v100_flash_prefill_block_sparse(
            q,
            &k,
            &v,
            self.sdpa_params.softmax_scale,
            &mistralrs_paged_attn::V100BlockSelect { bits: &bits, ratio },
        )?;
        Ok(Some(y.transpose(1, 2)?.reshape((b_sz, seq_len, ()))?))
    }

    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
    fn forward_paged(&self, inputs: PagedQsaInputs<'_>) -> Result<Tensor> {
        self.staging.begin_call();
        let out = self.forward_paged_impl(inputs);
        // The rows that were staged survive only when this same call staged them and the call succeeded;
        // every other outcome — a decode step, a first chunk, another sequence, an error — drops them, so a
        // later chunk that happens to fill the same positions can never read a different sequence's rows.
        self.staging.finish_call(out.is_ok());
        out
    }

    #[cfg(all(feature = "v100", target_family = "unix"))]
    fn validate_int8_cache(&self, inputs: &PagedAuxWrite<'_, '_>) -> Result<()> {
        use mistralrs_paged_attn::int8_kv::{
            PackedInt8KvLayout, INT8_KV_BLOCK_SIZE, INT8_KV_HEAD_DIM,
        };

        let layout = PackedInt8KvLayout::validate(inputs.key_cache, inputs.value_cache)?;
        let causal = match inputs.attention_mask {
            AttentionMask::CausalFlash => true,
            AttentionMask::None => inputs.metadata.is_decode_step() || inputs.flash_params.causal,
            AttentionMask::Custom(mask) => {
                crate::v100::flash_prefill::is_registered_full_causal_mask(mask)
            }
        };
        if inputs.k.dtype() != DType::F16
            || self.head_dim != INT8_KV_HEAD_DIM
            || layout.heads != self.num_kv_heads
            || inputs.metadata.block_size != Some(INT8_KV_BLOCK_SIZE)
            || self.qsa.compress_ratio != crate::cuda::qwen4_exp::QSA_RAW_TAIL_RATIO
            || inputs.step.layout.is_none()
            || !causal
            || self.sdpa_params.sliding_window.is_some()
            || self.sdpa_params.softcap.is_some()
            || self.sdpa_params.sinks.is_some()
            || inputs.metadata.has_noncausal_mm_context
            || inputs.metadata.mm_prefix_ranges.is_some()
            || inputs.metadata.full_mm_prefix_ranges.is_some()
        {
            candle_core::bail!(
                "I8G64 QSA requires f16 D256 causal queries, ratio4 and no prefix/MM/window"
            );
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn write_paged_aux<'m>(&self, args: PagedAuxWrite<'_, 'm>) -> Result<PreparedPagedQsa<'m>> {
        use crate::cuda::qwen4_exp as kernels;
        #[cfg(feature = "v100")]
        let host_only_kv = self.host_only_kv(args.key_cache);
        #[cfg(not(feature = "v100"))]
        let host_only_kv = false;
        #[cfg(all(feature = "v100", target_family = "unix"))]
        let int8 = if host_only_kv {
            if args.k.dtype() != DType::F16
                || self.head_dim != crate::v100::qsa_cold_tier::COLD_HEAD_DIM
                || self.qsa.compress_ratio != crate::v100::qsa_cold_tier::COLD_POOL_TOKENS
            {
                candle_core::bail!(
                    "ColdQsaTier host-only KV requires f16 D256 queries and ratio 4"
                );
            }
            true
        } else if args.key_cache.dtype() == DType::U8 || args.value_cache.dtype() == DType::U8 {
            self.validate_int8_cache(&args)?;
            true
        } else {
            false
        };
        #[cfg(not(all(feature = "v100", target_family = "unix")))]
        let int8 = host_only_kv;

        let (b_sz, _, seq_len, _) = args.k.dims4()?;
        let block_size = args
            .metadata
            .block_size
            .ok_or_else(|| candle_core::Error::msg("QSA requires a paged block size"))?;
        let location = args.k.device().location();
        let block_tables = args
            .metadata
            .block_tables
            .as_ref()
            .and_then(|tables| tables.get(&location))
            .ok_or_else(|| candle_core::Error::msg("QSA requires paged block tables"))?;
        let layout = args
            .step
            .layout
            .ok_or_else(|| candle_core::Error::msg("QSA requires a token layout"))?;
        // Multi-token decode metadata carries one block table per query row; QSA wants one per sequence
        let block_tables = per_sequence_block_tables(block_tables, layout.n_seqs)?;
        // Prompt metadata carries per-token positions in `context_lens`; only decode has lengths
        // Decode-row lengths are per query row; the last row of each sequence holds its kv length
        let kv_lens = match &layout.kv_lens {
            Some(kv_lens) => kv_lens.clone(),
            None => last_row_per_sequence(
                args.metadata
                    .context_lens
                    .as_ref()
                    .and_then(|lens| lens.get(&location))
                    .ok_or_else(|| candle_core::Error::msg("QSA requires paged context lengths"))?,
                layout.n_seqs,
            )?,
        };
        let slot_mapping = args
            .metadata
            .slot_mappings
            .get(&location)
            .ok_or_else(|| candle_core::Error::msg("QSA requires paged slot mappings"))?;
        if !int8 && args.key_cache.dtype() != args.k.dtype() {
            candle_core::bail!(
                "Qwen4-Exp QSA needs a {:?} KV cache, got {:?} (FP8 KV cache is unsupported)",
                args.k.dtype(),
                args.key_cache.dtype()
            );
        }
        if !matches!(block_tables.dtype(), DType::U32 | DType::I32)
            || !matches!(kv_lens.dtype(), DType::U32 | DType::I32)
        {
            candle_core::bail!("QSA expects 32-bit paged block tables and context lengths");
        }
        let paged = kernels::PagedView {
            block_tables: &block_tables,
            kv_lens: &kv_lens,
            block_size,
        };
        let shape = kernels::QsaShape {
            ratio: self.qsa.compress_ratio,
            topk: self.qsa.block_topk(),
            half_rot: self.rotary_emb_half_dim(),
            n_index_heads: self.qsa.n_heads,
        };
        let n_tokens = b_sz * seq_len;
        let aux = self.aux_cache(args.key_cache, block_size, args.k.dtype())?;
        if let Some(raw) = &aux.raw {
            kernels::qsa_aux_write(
                &args.raw_key.reshape((n_tokens, self.qsa.head_dim))?,
                &args.cos_sin.0.reshape((n_tokens, shape.half_rot))?,
                &args.cos_sin.1.reshape((n_tokens, shape.half_rot))?,
                slot_mapping,
                raw,
            )?;
            kernels::qsa_finalize(kernels::QsaFinalizeArgs {
                aux: raw,
                block_keys: &aux.block_keys,
                layout,
                paged: &paged,
                norm_weight: &self.index_k_norm_f32,
                shape: &shape,
                eps: self.eps,
            })?;
        } else {
            let host = layout.raw_tail.as_ref().ok_or_else(|| {
                candle_core::Error::msg("QSA raw-tail sequence identities are missing")
            })?;
            let mut tails = self.raw_tail.lock().expect("QSA raw-tail poisoned");
            let tail = tails.as_mut().expect("configured QSA raw-tail");
            tail.grow(host.capacity)?;
            let mut next = Vec::with_capacity(host.owners.len());
            for (seq, &(owner, slot)) in host.owners.iter().enumerate() {
                if owner == crate::kv_cache::HybridCache::GRAPH_PAD_OWNER {
                    continue;
                }
                let (_, len) = host.spans[seq];
                let start = host.kv_lens[seq].checked_sub(len).ok_or_else(|| {
                    candle_core::Error::msg("QSA raw-tail KV length is shorter than its query")
                })?;
                let prior = tail
                    .progress
                    .get(slot as usize)
                    .ok_or_else(|| candle_core::Error::msg("QSA raw-tail slot exceeds capacity"))?;
                // Replayed graph steps never reach this host code, so a decode step cannot be checked against it.
                let progress = if args.is_verify {
                    super::qsa_tail::Progress {
                        owner,
                        next_pos: start,
                    }
                } else if args.metadata.is_decode_step() {
                    super::qsa_tail::Progress {
                        owner,
                        next_pos: start + len,
                    }
                } else {
                    super::qsa_tail::append_progress(
                        *prior,
                        owner,
                        start,
                        len,
                        crate::cuda::qwen4_exp::QSA_RAW_TAIL_RATIO,
                    )
                    .map_err(candle_core::Error::msg)?
                };
                next.push((slot as usize, progress));
            }
            let raw_key_flat = args.raw_key.reshape((n_tokens, self.qsa.head_dim))?;
            let cos_flat = args.cos_sin.0.reshape((n_tokens, shape.half_rot))?;
            let sin_flat = args.cos_sin.1.reshape((n_tokens, shape.half_rot))?;
            #[cfg(feature = "v100")]
            let block_keys_i8 = aux.block_keys.dtype() == DType::U8;
            #[cfg(feature = "v100")]
            let spec_launched = if crate::v100::enabled()
                && (block_keys_i8 || args.is_verify || tail.commit_state.is_some())
            {
                if let (Some(v_raw), Some(v_rope), Some(v_meta)) =
                    (&tail.verify_raw, &tail.verify_rope, &tail.verify_meta)
                {
                    let raw_c = raw_key_flat.contiguous()?;
                    let cos_c = cos_flat.contiguous()?;
                    let sin_c = sin_flat.contiguous()?;
                    let slots_c = host.slots.contiguous()?;
                    let smap_c = slot_mapping.contiguous()?;
                    let dtype_code = match raw_c.dtype() {
                        DType::F16 => 0,
                        DType::BF16 => 1,
                        other => {
                            candle_core::bail!("QSA raw-tail spec requires f16/bf16, got {other:?}")
                        }
                    };
                    let commit_ptr = match &tail.commit_state {
                        Some(cs) => kernels::dev_ptr(cs)? as *const u32,
                        None => core::ptr::null(),
                    };
                    let params = raw_tail_spec_ffi::RawTailSpecParams {
                        raw_key: kernels::dev_ptr(&raw_c)? as *const _,
                        cos: kernels::dev_ptr(&cos_c)? as *const _,
                        sin: kernels::dev_ptr(&sin_c)? as *const _,
                        tail_raw: kernels::dev_ptr(&tail.raw)? as *mut _,
                        tail_rope: kernels::dev_ptr(&tail.rope)? as *mut _,
                        verify_raw: kernels::dev_ptr(v_raw)? as *mut _,
                        verify_rope: kernels::dev_ptr(v_rope)? as *mut _,
                        verify_meta: kernels::dev_ptr(v_meta)? as *mut u32,
                        commit_state: commit_ptr,
                        slots: kernels::dev_ptr(&slots_c)? as *const u32,
                        slot_mapping: kernels::dev_ptr(&smap_c)? as *const i64,
                        block_keys: kernels::dev_ptr(&aux.block_keys)? as *mut _,
                        norm_weight: kernels::dev_ptr(&self.index_k_norm_f32)? as *const f32,
                        layout: layout.ffi()?,
                        paged: paged.ffi()?,
                        half_rot: shape.half_rot as i32,
                        max_verify_tokens: RAW_TAIL_VERIFY_MAX_TOKENS as i32,
                        is_verify: i32::from(args.is_verify),
                        dtype: dtype_code,
                        eps: self.eps as f32,
                    };
                    let stream = raw_c.device().as_cuda_device()?.cuda_stream().cu_stream() as i64;
                    let status = unsafe {
                        if block_keys_i8 {
                            raw_tail_spec_ffi::mistralrs_v100_qsa_raw_tail_spec_i8(&params, stream)
                        } else {
                            raw_tail_spec_ffi::mistralrs_v100_qsa_raw_tail_spec(&params, stream)
                        }
                    };
                    if status != 0 {
                        candle_core::bail!(
                            "mistralrs_v100_qsa_raw_tail_spec{} failed with CUDA status {status}",
                            if block_keys_i8 { "_i8" } else { "" }
                        );
                    }
                    mistralrs_quant::v100_retain_capture_tensors([
                        &raw_c,
                        &cos_c,
                        &sin_c,
                        &tail.raw,
                        &tail.rope,
                        v_raw,
                        v_rope,
                        v_meta,
                        &slots_c,
                        &smap_c,
                        &aux.block_keys,
                        &self.index_k_norm_f32,
                        paged.block_tables,
                        paged.kv_lens,
                    ])?;
                    if let Some(cs) = &tail.commit_state {
                        mistralrs_quant::v100_retain_capture_tensors([cs])?;
                    }
                    for opt in [
                        &layout.tok_seq,
                        &layout.tok_local,
                        &layout.seq_start,
                        &layout.seq_len,
                    ] {
                        if let Some(t) = opt {
                            mistralrs_quant::v100_retain_capture_tensors([t])?;
                        }
                    }
                    true
                } else {
                    false
                }
            } else {
                false
            };
            #[cfg(not(feature = "v100"))]
            let spec_launched = false;
            if !spec_launched {
                kernels::qsa_raw_tail(kernels::QsaRawTailArgs {
                    raw_key: &raw_key_flat,
                    cos: &cos_flat,
                    sin: &sin_flat,
                    tail_raw: &tail.raw,
                    tail_rope: &tail.rope,
                    slots: &host.slots,
                    slot_mapping: Some(slot_mapping),
                    block_keys: &aux.block_keys,
                    layout,
                    paged: &paged,
                    norm_weight: &self.index_k_norm_f32,
                    shape: &shape,
                    eps: self.eps,
                })?;
            }
            for (slot, progress) in next {
                tail.progress[slot] = Some(progress);
            }
        }
        Ok(PreparedPagedQsa {
            int8,
            host_only_kv,
            block_size,
            block_tables,
            kv_lens,
            slot_mapping,
            layout,
            shape,
            aux,
        })
    }

    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
    fn forward_paged_impl(&self, inputs: PagedQsaInputs<'_>) -> Result<Tensor> {
        let PagedQsaInputs {
            paged_attn,
            q,
            k,
            v,
            index_q,
            raw_key,
            cos_sin,
            attention_mask,
            key_cache,
            value_cache,
            metadata,
            flash_params,
            step,
            is_verify,
        } = inputs;
        let (b_sz, _, seq_len, _) = q.dims4()?;
        #[cfg(feature = "cuda")]
        if q.device().is_cuda() {
            use crate::cuda::qwen4_exp as kernels;
            let PreparedPagedQsa {
                int8,
                host_only_kv,
                block_size,
                block_tables,
                kv_lens,
                slot_mapping,
                layout,
                shape,
                aux,
            } = self.write_paged_aux(PagedAuxWrite {
                k,
                raw_key,
                cos_sin,
                attention_mask,
                key_cache: &key_cache,
                value_cache: &value_cache,
                metadata,
                flash_params,
                step,
                is_verify,
            })?;
            let block_tables = &block_tables;
            let paged = kernels::PagedView {
                block_tables,
                kv_lens: &kv_lens,
                block_size,
            };
            let n_tokens = b_sz * seq_len;
            #[cfg(feature = "v100")]
            let cold = self.cold_tier.get();
            #[cfg(not(feature = "v100"))]
            let cold: Option<()> = None;
            let max_blocks = match step.mode {
                QsaMode::Sparse { max_blocks } => max_blocks,
                QsaMode::Dense if int8 || cold.is_some() => shape.topk,
                QsaMode::Dense => {
                    let y = paged_attn.forward(
                        q,
                        k,
                        &v.transpose(1, 2)?.contiguous()?,
                        attention_mask,
                        Some(key_cache.clone()),
                        Some(value_cache.clone()),
                        metadata,
                        &self.sdpa_params,
                        Some(flash_params),
                    )?;
                    return paged_output_rows(y, attention_mask, b_sz, seq_len);
                }
            };
            let mut key_cache = key_cache.clone();
            let mut value_cache = value_cache.clone();
            if !host_only_kv {
                paged_attn.write_cache(
                    &k.transpose(1, 2)?.contiguous()?,
                    &v.contiguous()?,
                    &mut key_cache,
                    &mut value_cache,
                    slot_mapping,
                )?;
            }
            #[cfg(feature = "v100")]
            if let Some(cold) = cold {
                cold.ingest_kv(
                    self.qsa_ordinal,
                    &k.transpose(1, 2)?,
                    v,
                    slot_mapping,
                    block_size,
                )?;
                let causal_first_chunk = b_sz == 1
                    && seq_len > 1
                    && layout.n_seqs == 1
                    && !metadata.has_noncausal_mm_context
                    && step.single_kv_len == Some(seq_len)
                    && match attention_mask {
                        AttentionMask::CausalFlash => true,
                        AttentionMask::Custom(mask) => {
                            #[cfg(target_family = "unix")]
                            {
                                crate::v100::flash_prefill::is_registered_full_causal_mask(mask)
                            }
                            #[cfg(not(target_family = "unix"))]
                            {
                                let _ = mask;
                                false
                            }
                        }
                        AttentionMask::None => false,
                    };
                if causal_first_chunk && matches!(step.mode, QsaMode::Dense) {
                    let y = Sdpa.run_attention(
                        q,
                        k,
                        &v.transpose(1, 2)?.contiguous()?,
                        attention_mask,
                        Some(flash_params),
                        &self.sdpa_params,
                    )?;
                    return y.transpose(1, 2)?.reshape((b_sz, seq_len, ()));
                }
            }
            let index_q = index_q.reshape((n_tokens, self.qsa.n_heads, self.qsa.head_dim))?;
            #[cfg(feature = "v100")]
            let shared_prefix_blocks = if cold.is_some()
                && layout.n_seqs > 1
                && metadata.is_decode_step()
                && max_blocks >= self.qsa.block_topk()
            {
                let host_tables = match block_tables.dtype() {
                    DType::U32 => block_tables.to_vec2::<u32>().ok(),
                    DType::I32 => block_tables.to_vec2::<i32>().ok().map(|rows| {
                        rows.into_iter()
                            .map(|r| r.into_iter().map(|v| v as u32).collect::<Vec<_>>())
                            .collect::<Vec<_>>()
                    }),
                    _ => None,
                };
                let host_lens = layout.raw_tail.as_ref().map(|h| h.kv_lens.clone());
                match (host_tables, host_lens) {
                    (Some(tbls), Some(lens)) => {
                        crate::v100::qsa_indexer::detect_shared_prefix_blocks(
                            &tbls,
                            &lens,
                            block_size,
                            shape.ratio,
                        )
                    }
                    _ => 0,
                }
            } else {
                0
            };
            #[cfg(feature = "v100")]
            let tc_selection = match (metadata.query_lens.is_some(), IndexerBackend::from_env()) {
                (true, IndexerBackend::TensorCore) => {
                    crate::v100::qsa_indexer::qsa_select_with_prefix(
                        &index_q,
                        &aux.block_keys,
                        layout,
                        &paged,
                        &shape,
                        max_blocks,
                        shared_prefix_blocks,
                        self.index_share.as_ref(),
                    )?
                }
                (true, IndexerBackend::Gemm) if aux.block_keys.dtype() == DType::F16 => {
                    crate::v100::qsa_indexer_gemm::qsa_select(
                        &index_q,
                        &aux.block_keys,
                        layout,
                        &paged,
                        &shape,
                        max_blocks,
                    )?
                }
                (true, IndexerBackend::Gemm) => crate::v100::qsa_indexer::qsa_select_with_prefix(
                    &index_q,
                    &aux.block_keys,
                    layout,
                    &paged,
                    &shape,
                    max_blocks,
                    shared_prefix_blocks,
                    self.index_share.as_ref(),
                )?,
                (false, _)
                    if max_blocks > QSA_DECODE_TC_MIN_BLOCKS
                        || aux.block_keys.dtype() == DType::U8
                        || shared_prefix_blocks > 0 =>
                {
                    crate::v100::qsa_indexer::qsa_select_with_prefix(
                        &index_q,
                        &aux.block_keys,
                        layout,
                        &paged,
                        &shape,
                        max_blocks,
                        shared_prefix_blocks,
                        None,
                    )?
                }
                (true, IndexerBackend::PerQuery) if aux.block_keys.dtype() == DType::U8 => {
                    crate::v100::qsa_indexer::qsa_select_with_prefix(
                        &index_q,
                        &aux.block_keys,
                        layout,
                        &paged,
                        &shape,
                        max_blocks,
                        shared_prefix_blocks,
                        self.index_share.as_ref(),
                    )?
                }
                (false, _) | (true, IndexerBackend::PerQuery) => None,
            };
            #[cfg(not(feature = "v100"))]
            let tc_selection = None;
            let (selected, n_selected) = match tc_selection {
                Some(selection) => selection,
                None => match kernels::qsa_select_cutile(
                    &index_q,
                    &aux.block_keys,
                    layout,
                    &paged,
                    &shape,
                    max_blocks,
                )? {
                    Some(selection) => selection,
                    None => kernels::qsa_select(
                        &index_q,
                        &aux.block_keys,
                        layout,
                        &paged,
                        &shape,
                        max_blocks,
                    )?,
                },
            };
            #[cfg(feature = "v100")]
            self.maybe_dump_selection(
                &selected,
                &n_selected,
                metadata,
                seq_len,
                b_sz,
                layout.n_seqs,
            );
            #[cfg(feature = "v100")]
            if let Some(cold) = cold {
                let sparse_first_chunk = b_sz == 1
                    && seq_len > 1
                    && layout.n_seqs == 1
                    && !metadata.has_noncausal_mm_context
                    && step.single_kv_len == Some(seq_len)
                    && seq_len > self.qsa.budget
                    && match attention_mask {
                        AttentionMask::CausalFlash => true,
                        AttentionMask::Custom(mask) => {
                            #[cfg(target_family = "unix")]
                            {
                                crate::v100::flash_prefill::is_registered_full_causal_mask(mask)
                            }
                            #[cfg(not(target_family = "unix"))]
                            {
                                let _ = mask;
                                false
                            }
                        }
                        AttentionMask::None => false,
                    };
                if sparse_first_chunk && v100_flash_prefill_enabled() {
                    if let Some(y) =
                        self.v100_block_sparse_prefill(q, k, v, &selected, &n_selected)?
                    {
                        return Ok(y);
                    }
                }
                let q_tokens = if seq_len == 1 {
                    q.contiguous()?
                        .reshape((n_tokens, self.num_heads, self.head_dim))?
                } else {
                    q.transpose(1, 2)?.contiguous()?.reshape((
                        n_tokens,
                        self.num_heads,
                        self.head_dim,
                    ))?
                };
                let active_owners: Vec<u64> = layout
                    .raw_tail
                    .as_ref()
                    .map(|h| h.owners.iter().map(|&(owner, _)| owner as u64).collect())
                    .unwrap_or_else(|| (0..layout.n_seqs as u64).collect());
                return cold
                    .sparse_attention(&crate::v100::qsa_cold_tier::ColdQsaAttnCall {
                        qsa_ordinal: self.qsa_ordinal,
                        q: &q_tokens,
                        block_tables,
                        kv_lens: &kv_lens,
                        selected: &selected,
                        n_selected: &n_selected,
                        layout,
                        n_q_heads: self.num_heads,
                        n_kv_heads: self.num_kv_heads,
                        block_size,
                        topk: shape.topk,
                        scale: self.sdpa_params.softmax_scale,
                        active_owners: &active_owners,
                    })?
                    .reshape((b_sz, seq_len, ()));
            }
            #[cfg(all(feature = "v100", target_family = "unix"))]
            if int8 {
                if (2..=8).contains(&seq_len)
                    && layout.tok_seq.is_none()
                    && layout.seq_len.is_none()
                    && layout.n_seqs == b_sz
                    && layout.q_len == seq_len
                    && shape.ratio == crate::cuda::qwen4_exp::QSA_RAW_TAIL_RATIO
                {
                    if let Some(output) = crate::v100::qsa_grouped::verify_attention_tc(
                        &crate::v100::qsa_grouped::VerifyQsaTcArgs {
                            q,
                            key_cache: &key_cache,
                            value_cache: &value_cache,
                            block_tables,
                            kv_lens: &kv_lens,
                            selected: &selected,
                            n_selected: &n_selected,
                            n_seqs: b_sz,
                            q_len: seq_len,
                            n_kv_heads: self.num_kv_heads,
                            block_size,
                            ratio: shape.ratio,
                            max_blocks,
                            packed_int8: true,
                            scale: self.sdpa_params.softmax_scale,
                        },
                    )? {
                        return output.reshape((b_sz, seq_len, ()));
                    }
                }
                let q_tokens = if seq_len == 1 {
                    q.contiguous()?
                        .reshape((n_tokens, self.num_heads, self.head_dim))?
                } else {
                    q.transpose(1, 2)?.contiguous()?.reshape((
                        n_tokens,
                        self.num_heads,
                        self.head_dim,
                    ))?
                };
                let grouped_kv_len = layout
                    .raw_tail
                    .as_ref()
                    .filter(|host| {
                        b_sz == 1
                            && seq_len > 1
                            && layout.n_seqs == 1
                            && host.spans[0] == (0, n_tokens)
                    })
                    .map(|host| host.kv_lens[0])
                    .or_else(|| {
                        (b_sz == 1 && seq_len > 8 && layout.n_seqs == 1)
                            .then_some(step.single_kv_len)
                            .flatten()
                    });
                if let Some(kv_len) = grouped_kv_len {
                    let grouped_args = crate::v100::qsa_grouped::GroupedQsaArgs {
                        q: &q_tokens,
                        key_cache: &key_cache,
                        value_cache: &value_cache,
                        block_table: block_tables,
                        kv_len,
                        selected: &selected,
                        n_selected: &n_selected,
                        ratio: shape.ratio,
                        scale: self.sdpa_params.softmax_scale,
                        staging: None,
                    };
                    if let Some((output, lse)) = crate::v100::qsa_backend::pairfast384_i8g64(
                        &grouped_args,
                        self.dcp_comm.as_ref().map(|d| d.dcp_rank()),
                    )? {
                        let merged = match (&self.dcp_comm, lse) {
                            (Some(dcp), Some(lse)) => dcp.exchange_and_merge(&output, &lse)?,
                            _ => output,
                        };
                        return merged.reshape((b_sz, seq_len, ()));
                    }
                    if self.dcp_comm.is_none() {
                        if let Some(output) =
                            crate::v100::qsa_grouped::attention_int8(&grouped_args)?
                        {
                            return output.reshape((b_sz, seq_len, ()));
                        }
                    }
                }
                if seq_len > 1 && layout.n_seqs > 1 {
                    let min_grouped_rows = if self.dcp_comm.is_some() {
                        crate::v100::qsa_backend::QSA_PAIRFAST_MIN_ROWS
                    } else {
                        QSA_GROUPED_LOCAL_MIN_ROWS
                    };
                    if let Some(host) = layout.raw_tail.as_ref().filter(|h| {
                        let mut cursor = 0usize;
                        h.spans.len() == layout.n_seqs
                            && h.kv_lens.len() == layout.n_seqs
                            && h.spans.iter().any(|&(_, len)| len >= min_grouped_rows)
                            && h.spans.iter().all(|&(start, len)| {
                                let ok = start == cursor && len > 0;
                                cursor += len;
                                ok
                            })
                            && cursor == n_tokens
                    }) {
                        let dcp_parity = self.dcp_comm.as_ref().map(|d| d.dcp_rank());
                        let mut seq_outs = Vec::with_capacity(layout.n_seqs);
                        for (seq_idx, (&(start, len), &seq_kv_len)) in
                            host.spans.iter().zip(&host.kv_lens).enumerate()
                        {
                            let seq_q = q_tokens.narrow(0, start, len)?;
                            let seq_tables = block_tables.narrow(0, seq_idx, 1)?;
                            let seq_selected = selected.narrow(0, start, len)?;
                            let seq_n_selected = n_selected.narrow(0, start, len)?;
                            let seq_grouped = crate::v100::qsa_grouped::GroupedQsaArgs {
                                q: &seq_q,
                                key_cache: &key_cache,
                                value_cache: &value_cache,
                                block_table: &seq_tables,
                                kv_len: seq_kv_len,
                                selected: &seq_selected,
                                n_selected: &seq_n_selected,
                                ratio: shape.ratio,
                                scale: self.sdpa_params.softmax_scale,
                                staging: None,
                            };
                            if let Some((output, lse)) =
                                crate::v100::qsa_backend::pairfast384_i8g64(
                                    &seq_grouped,
                                    dcp_parity,
                                )?
                            {
                                let merged = match (&self.dcp_comm, lse) {
                                    (Some(dcp), Some(lse)) => {
                                        dcp.exchange_and_merge(&output, &lse)?
                                    }
                                    _ => output,
                                };
                                seq_outs.push(merged);
                                continue;
                            }
                            if self.dcp_comm.is_none() {
                                if let Some(output) =
                                    crate::v100::qsa_grouped::attention_int8(&seq_grouped)?
                                {
                                    seq_outs.push(output);
                                    continue;
                                }
                            }
                            let seq_kv_lens = kv_lens.narrow(0, seq_idx, 1)?;
                            let seq_layout =
                                crate::cuda::qwen4_exp::TokenLayout::rectangular(1, len);
                            let seq_paged = kernels::PagedView {
                                block_tables: &seq_tables,
                                kv_lens: &seq_kv_lens,
                                block_size,
                            };
                            seq_outs.push(crate::v100::qsa_decode_attn::attention_int8(
                                &kernels::QsaAttentionArgs {
                                    q: &seq_q,
                                    key_cache: &key_cache,
                                    value_cache: &value_cache,
                                    layout: &seq_layout,
                                    paged: &seq_paged,
                                    selected: &seq_selected,
                                    n_selected: &seq_n_selected,
                                    shape: &shape,
                                    n_kv_heads: self.num_kv_heads,
                                    scale: self.sdpa_params.softmax_scale,
                                },
                            )?);
                        }
                        return Tensor::cat(&seq_outs, 0)?.reshape((b_sz, seq_len, ()));
                    }
                }
                return crate::v100::qsa_decode_attn::attention_int8(&kernels::QsaAttentionArgs {
                    q: &q_tokens,
                    key_cache: &key_cache,
                    value_cache: &value_cache,
                    layout,
                    paged: &paged,
                    selected: &selected,
                    n_selected: &n_selected,
                    shape: &shape,
                    n_kv_heads: self.num_kv_heads,
                    scale: self.sdpa_params.softmax_scale,
                })?
                .reshape((b_sz, seq_len, ()));
            }
            #[cfg(feature = "v100")]
            if (2..=8).contains(&seq_len)
                && layout.tok_seq.is_none()
                && layout.seq_len.is_none()
                && layout.n_seqs == b_sz
                && layout.q_len == seq_len
                && shape.ratio == crate::cuda::qwen4_exp::QSA_RAW_TAIL_RATIO
            {
                if let Some(output) = crate::v100::qsa_grouped::verify_attention_tc(
                    &crate::v100::qsa_grouped::VerifyQsaTcArgs {
                        q,
                        key_cache: &key_cache,
                        value_cache: &value_cache,
                        block_tables,
                        kv_lens: &kv_lens,
                        selected: &selected,
                        n_selected: &n_selected,
                        n_seqs: b_sz,
                        q_len: seq_len,
                        n_kv_heads: self.num_kv_heads,
                        block_size,
                        ratio: shape.ratio,
                        max_blocks,
                        packed_int8: false,
                        scale: self.sdpa_params.softmax_scale,
                    },
                )? {
                    return output.reshape((b_sz, seq_len, ()));
                }
            }
            // A first prompt chunk (it carries the causal mask) is its whole context, so its own k/v serve
            // the tensor-core prefill; a later chunk's queries are the sequence tail, so its keys come from
            // the paged cache.
            #[cfg(feature = "v100")]
            if b_sz == 1 && seq_len > 1 && layout.n_seqs == 1 {
                let chunk_kv_len = later_chunk_kv_len(attention_mask, metadata, seq_len);
                let first_chunk_sparse = chunk_kv_len.is_none()
                    && !metadata.has_noncausal_mm_context
                    && step.single_kv_len == Some(seq_len)
                    && seq_len > self.qsa.budget
                    && match attention_mask {
                        AttentionMask::CausalFlash => true,
                        AttentionMask::Custom(mask) => {
                            crate::v100::flash_prefill::is_registered_full_causal_mask(mask)
                        }
                        AttentionMask::None => false,
                    };
                let route = ChunkRoute::from_env();
                let grouped_kv_len = chunk_kv_len.or_else(|| first_chunk_sparse.then_some(seq_len));
                if let Some(kv_len) = grouped_kv_len.filter(|_| route.is_grouped()) {
                    let q_tokens = q.transpose(1, 2)?.contiguous()?.reshape((
                        n_tokens,
                        self.num_heads,
                        self.head_dim,
                    ))?;
                    let chunk_k = k.transpose(1, 2)?.contiguous()?.reshape((
                        seq_len,
                        self.num_kv_heads,
                        self.head_dim,
                    ))?;
                    let chunk_v =
                        v.contiguous()?
                            .reshape((seq_len, self.num_kv_heads, self.head_dim))?;
                    let proof = if crate::v100::qsa_grouped::sg_staging_usable() {
                        crate::v100::qsa_grouped::StagingProof::new(
                            &slot_mapping,
                            block_tables,
                            block_size,
                            kv_len - seq_len,
                            seq_len,
                        )?
                    } else {
                        None
                    };
                    let staged = match proof {
                        Some(proof) => {
                            if self.staging.stage_chunk(
                                &chunk_k,
                                &chunk_v,
                                kv_len,
                                &key_cache,
                                &value_cache,
                                block_tables,
                                &proof,
                            )? {
                                Some(&self.staging)
                            } else {
                                None
                            }
                        }
                        None => None,
                    };
                    let grouped_args = crate::v100::qsa_grouped::GroupedQsaArgs {
                        q: &q_tokens,
                        key_cache: &key_cache,
                        value_cache: &value_cache,
                        block_table: block_tables,
                        kv_len,
                        selected: &selected,
                        n_selected: &n_selected,
                        ratio: self.qsa.compress_ratio,
                        scale: self.sdpa_params.softmax_scale,
                        staging: staged.map(Arc::as_ref),
                    };
                    let grouped = if first_chunk_sparse {
                        route.grouped_attention_dense(&grouped_args, &chunk_k, &chunk_v)?
                    } else {
                        route.grouped_attention(&grouped_args)?
                    };
                    if let Some(y) = grouped {
                        return y.reshape((b_sz, seq_len, ()));
                    }
                    self.staging.invalidate();
                    mistralrs_quant::v100_warn_fallback_once("qsa grouped route", seq_len, || {
                        format!("{route:?} declined a {seq_len}-row chunk over {kv_len} keys")
                    });
                } else {
                    self.staging.invalidate();
                }
                let prefill = match attention_mask {
                    _ if !v100_flash_prefill_enabled() => None,
                    AttentionMask::Custom(_) | AttentionMask::CausalFlash => {
                        self.v100_block_sparse_prefill(q, k, v, &selected, &n_selected)?
                    }
                    AttentionMask::None if v100_chunk_flash_enabled() => match chunk_kv_len {
                        Some(kv_len)
                            if route.prefers_flash(
                                ChunkCosts::SM70,
                                seq_len,
                                kv_len,
                                self.num_heads,
                            ) =>
                        {
                            self.v100_block_sparse_prefill_paged(
                                q,
                                &key_cache,
                                &value_cache,
                                block_tables,
                                kv_len,
                                &selected,
                                &n_selected,
                            )?
                        }
                        _ => None,
                    },
                    _ => None,
                };
                if let Some(y) = prefill {
                    return Ok(y);
                }
            }
            #[cfg(feature = "v100")]
            if b_sz == 1 && seq_len > 1 && layout.n_seqs > 1 {
                let route = ChunkRoute::from_env();
                if route.is_grouped() {
                    if let Some(host) = layout.raw_tail.as_ref().filter(|h| {
                        let mut cursor = 0usize;
                        h.spans.len() == layout.n_seqs
                            && h.kv_lens.len() == layout.n_seqs
                            && h.spans.iter().all(|&(start, len)| {
                                let ok = start == cursor && len > 0;
                                cursor += len;
                                ok
                            })
                            && cursor == n_tokens
                    }) {
                        self.staging.invalidate();
                        let q_tokens = q.transpose(1, 2)?.contiguous()?.reshape((
                            n_tokens,
                            self.num_heads,
                            self.head_dim,
                        ))?;
                        let dense_batch_kv = if !metadata.has_noncausal_mm_context
                            && host
                                .spans
                                .iter()
                                .zip(&host.kv_lens)
                                .any(|(&(_, len), &seq_kv_len)| seq_kv_len == len)
                        {
                            Some((
                                k.transpose(1, 2)?.contiguous()?.reshape((
                                    n_tokens,
                                    self.num_kv_heads,
                                    self.head_dim,
                                ))?,
                                v.contiguous()?.reshape((
                                    n_tokens,
                                    self.num_kv_heads,
                                    self.head_dim,
                                ))?,
                            ))
                        } else {
                            None
                        };
                        let mut seq_outs = Vec::with_capacity(layout.n_seqs);
                        let mut all_ok = true;
                        for (seq_idx, (&(start, len), &seq_kv_len)) in
                            host.spans.iter().zip(&host.kv_lens).enumerate()
                        {
                            let seq_q = q_tokens.narrow(0, start, len)?;
                            let seq_tables = block_tables.narrow(0, seq_idx, 1)?;
                            let seq_selected = selected.narrow(0, start, len)?;
                            let seq_n_selected = n_selected.narrow(0, start, len)?;
                            let seq_args = crate::v100::qsa_grouped::GroupedQsaArgs {
                                q: &seq_q,
                                key_cache: &key_cache,
                                value_cache: &value_cache,
                                block_table: &seq_tables,
                                kv_len: seq_kv_len,
                                selected: &seq_selected,
                                n_selected: &seq_n_selected,
                                ratio: self.qsa.compress_ratio,
                                scale: self.sdpa_params.softmax_scale,
                                staging: None,
                            };
                            let maybe_y = match (&dense_batch_kv, seq_kv_len == len) {
                                (Some((bk, bv)), true) => {
                                    let seq_k = bk.narrow(0, start, len)?;
                                    let seq_v = bv.narrow(0, start, len)?;
                                    route.grouped_attention_dense(&seq_args, &seq_k, &seq_v)?
                                }
                                _ => route.grouped_attention(&seq_args)?,
                            };
                            if let Some(y) = maybe_y {
                                seq_outs.push(y);
                            } else {
                                all_ok = false;
                                break;
                            }
                        }
                        if all_ok {
                            return Tensor::cat(&seq_outs, 0)?.reshape((b_sz, seq_len, ()));
                        }
                    }
                }
            }
            let q_tokens = q.transpose(1, 2)?.contiguous()?.reshape((
                n_tokens,
                self.num_heads,
                self.head_dim,
            ))?;
            let attn_args = kernels::QsaAttentionArgs {
                q: &q_tokens,
                key_cache: &key_cache,
                value_cache: &value_cache,
                layout,
                paged: &paged,
                selected: &selected,
                n_selected: &n_selected,
                shape: &shape,
                n_kv_heads: self.num_kv_heads,
                scale: self.sdpa_params.softmax_scale,
            };
            let y = match kernels::qsa_attention_cutile(&attn_args)? {
                Some(y) => y,
                None => kernels::qsa_attention(attn_args)?,
            };
            return y.reshape((b_sz, seq_len, ()));
        }
        candle_core::bail!(
            "Qwen4-Exp paged attention requires CUDA; run with paged attention disabled on this device"
        )
    }

    fn forward_unpaged(&self, inputs: UnpagedQsaInputs<'_>) -> Result<Tensor> {
        let UnpagedQsaInputs {
            q,
            k,
            v,
            index_q,
            raw_key,
            cos_sin,
            attention_mask,
            kv_cache,
            flash_params,
            step,
        } = inputs;
        let (b_sz, _, seq_len, _) = q.dims4()?;
        let half_rot = self.rotary_emb_half_dim();
        let aux_width = aux_dim(&self.qsa, half_rot);
        // The indexer state rides along as an extra key head so it batches and truncates with the cache
        let aux = Tensor::cat(
            &[
                raw_key.contiguous()?,
                cos_sin.0.to_dtype(k.dtype())?,
                cos_sin.1.to_dtype(k.dtype())?,
            ],
            D::Minus1,
        )?
        .pad_with_zeros(D::Minus1, 0, self.head_dim - aux_width)?
        .unsqueeze(1)?;
        let k_all = Tensor::cat(&[k.clone(), aux], 1)?.contiguous()?;
        let v = v.transpose(1, 2)?.contiguous()?;
        let (cache_k, cache_v) = kv_cache.append(&k_all, &v)?;
        let keys = cache_k.narrow(1, 0, self.num_kv_heads)?.contiguous()?;
        let aux = cache_k
            .i((.., self.num_kv_heads, .., ..aux_width))?
            .contiguous()?;

        let y = match step.mode {
            QsaMode::Dense => Sdpa.run_attention(
                q,
                &keys,
                &cache_v,
                attention_mask,
                Some(flash_params),
                &self.sdpa_params,
            )?,
            QsaMode::Sparse { .. } => {
                let mask = self.selection_mask(index_q, &aux, step, b_sz, seq_len, q.dtype())?;
                Sdpa.run_attention_noflash(
                    q,
                    &keys,
                    &cache_v,
                    Some(&mask),
                    &self.sdpa_params,
                    false,
                )?
            }
        };
        y.transpose(1, 2)?.reshape((b_sz, seq_len, ()))
    }

    /// Additive `[b, 1, s, kv]` mask admitting each query's selected blocks and incomplete tail.
    fn selection_mask(
        &self,
        index_q: &Tensor,
        aux: &Tensor,
        step: &QsaStep<'_>,
        b_sz: usize,
        seq_len: usize,
        dtype: DType,
    ) -> Result<Tensor> {
        let ratio = self.qsa.compress_ratio;
        let topk = self.qsa.block_topk();
        let half_rot = self.rotary_emb_half_dim();
        let kv_len = aux.dim(1)?;
        let n_blocks = kv_len / ratio;
        let d = self.qsa.head_dim;
        let block_starts = aux.narrow(1, 0, n_blocks * ratio)?;
        let pooled = block_starts
            .narrow(D::Minus1, 0, d)?
            .contiguous()?
            .reshape((b_sz, n_blocks, ratio, d))?
            .to_dtype(DType::F32)?
            .mean(2)?
            .to_dtype(aux.dtype())?;
        let pooled = candle_nn::ops::rms_norm(
            &pooled.contiguous()?,
            self.index_k_norm.weight(),
            self.eps as f32,
        )?;
        let starts = block_starts
            .reshape((b_sz, n_blocks, ratio, aux.dim(D::Minus1)?))?
            .i((.., .., 0, ..))?;
        let cos = starts.narrow(D::Minus1, d, half_rot)?.contiguous()?;
        let sin = starts
            .narrow(D::Minus1, d + half_rot, half_rot)?
            .contiguous()?;
        let block_keys = rope_partial_neox(&pooled.unsqueeze(2)?, &cos, &sin)?.squeeze(2)?;
        // [b, s, heads, d] x [b, blocks, d] -> [b, s, heads, blocks]
        let scores = index_q
            .to_dtype(DType::F32)?
            .reshape((b_sz, seq_len * self.qsa.n_heads, d))?
            .matmul(&block_keys.to_dtype(DType::F32)?.transpose(1, 2)?)?
            .relu()?
            .reshape((b_sz, seq_len, self.qsa.n_heads, n_blocks))?
            .sum(2)?;
        let scores = (scores / (d as f64).sqrt())?
            .to_device(&Device::Cpu)?
            .to_vec3::<f32>()?;
        let mut mask = vec![f32::NEG_INFINITY; b_sz * seq_len * kv_len];
        for b in 0..b_sz {
            for i in 0..seq_len {
                let Some(pos) = step.positions[b * seq_len + i] else {
                    continue;
                };
                let row = &mut mask[(b * seq_len + i) * kv_len..(b * seq_len + i + 1) * kv_len];
                let nb = (pos + 1) / ratio;
                let mut blocks = (0..nb).collect::<Vec<_>>();
                if nb > topk {
                    let s = &scores[b][i];
                    blocks.select_nth_unstable_by(topk, |x, y| s[*y].total_cmp(&s[*x]));
                    blocks.truncate(topk);
                }
                for block in blocks {
                    row[block * ratio..(block + 1) * ratio].fill(0.0);
                }
                row[nb * ratio..=pos].fill(0.0);
            }
        }
        Tensor::from_vec(mask, (b_sz, 1, seq_len, kv_len), index_q.device())?.to_dtype(dtype)
    }
}

#[cfg(feature = "cuda")]
struct PagedAuxWrite<'a, 'm> {
    k: &'a Tensor,
    raw_key: &'a Tensor,
    cos_sin: &'a (Tensor, Tensor),
    #[cfg_attr(not(all(feature = "v100", target_family = "unix")), allow(dead_code))]
    attention_mask: &'a AttentionMask,
    key_cache: &'a Tensor,
    #[cfg_attr(not(all(feature = "v100", target_family = "unix")), allow(dead_code))]
    value_cache: &'a Tensor,
    metadata: &'m PagedAttentionInputMetadata,
    #[cfg_attr(not(all(feature = "v100", target_family = "unix")), allow(dead_code))]
    flash_params: &'a FlashParams,
    step: &'a QsaStep<'m>,
    is_verify: bool,
}

#[cfg(feature = "cuda")]
struct PreparedPagedQsa<'m> {
    int8: bool,
    host_only_kv: bool,
    block_size: usize,
    block_tables: Tensor,
    kv_lens: Tensor,
    slot_mapping: &'m Tensor,
    layout: &'m crate::cuda::qwen4_exp::TokenLayout,
    shape: crate::cuda::qwen4_exp::QsaShape,
    aux: QsaAuxCache,
}

struct PagedQsaInputs<'a> {
    paged_attn: &'a PagedAttention,
    q: &'a Tensor,
    k: &'a Tensor,
    v: &'a Tensor,
    index_q: &'a Tensor,
    raw_key: &'a Tensor,
    cos_sin: &'a (Tensor, Tensor),
    attention_mask: &'a AttentionMask,
    key_cache: Tensor,
    value_cache: Tensor,
    metadata: &'a PagedAttentionInputMetadata,
    flash_params: &'a FlashParams,
    step: &'a QsaStep<'a>,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    is_verify: bool,
}

struct UnpagedQsaInputs<'a> {
    q: &'a Tensor,
    k: &'a Tensor,
    v: &'a Tensor,
    index_q: &'a Tensor,
    raw_key: &'a Tensor,
    cos_sin: &'a (Tensor, Tensor),
    attention_mask: &'a AttentionMask,
    kv_cache: &'a mut KvCache,
    flash_params: &'a FlashParams,
    step: &'a QsaStep<'a>,
}

#[cfg(feature = "cuda")]
fn per_sequence_block_tables(block_tables: &Tensor, n_seqs: usize) -> Result<Tensor> {
    let (rows, width) = block_tables.dims2()?;
    if rows == n_seqs {
        return Ok(block_tables.clone());
    }
    if n_seqs == 0 || !rows.is_multiple_of(n_seqs) {
        candle_core::bail!("QSA block tables have {rows} rows for {n_seqs} sequences");
    }
    block_tables
        .reshape((n_seqs, rows / n_seqs, width))?
        .i((.., 0, ..))?
        .contiguous()
}

#[cfg(feature = "cuda")]
fn last_row_per_sequence(lens: &Tensor, n_seqs: usize) -> Result<Tensor> {
    let rows = lens.dim(0)?;
    if rows == n_seqs {
        return Ok(lens.clone());
    }
    if n_seqs == 0 || !rows.is_multiple_of(n_seqs) {
        candle_core::bail!("QSA context lengths have {rows} rows for {n_seqs} sequences");
    }
    let q_len = rows / n_seqs;
    lens.reshape((n_seqs, q_len))?
        .i((.., q_len - 1))?
        .contiguous()
}

/// NeoX RoPE over the first `2 * half` dims of `x: [b, s, heads, d]`; `cos`/`sin` are `[b, s, half]`.
pub(super) fn rope_partial_neox(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let half = cos.dim(D::Minus1)?;
    let d = x.dim(D::Minus1)?;
    let cos = cos.to_dtype(DType::F32)?.unsqueeze(2)?;
    let sin = sin.to_dtype(DType::F32)?.unsqueeze(2)?;
    let xf = x.to_dtype(DType::F32)?;
    let x1 = xf.narrow(D::Minus1, 0, half)?;
    let x2 = xf.narrow(D::Minus1, half, half)?;
    let r1 = (x1.broadcast_mul(&cos)? - x2.broadcast_mul(&sin)?)?;
    let r2 = (x2.broadcast_mul(&cos)? + x1.broadcast_mul(&sin)?)?;
    let mut parts = vec![r1, r2];
    if d > 2 * half {
        parts.push(xf.narrow(D::Minus1, 2 * half, d - 2 * half)?);
    }
    Tensor::cat(&parts, D::Minus1)?.to_dtype(x.dtype())
}

pub(super) struct QsaPagedAuxLayer {
    aux_cache: Arc<Mutex<Option<QsaAuxCache>>>,
    raw_tail: Arc<Mutex<Option<QsaRawTailCache>>>,
    staging: Arc<crate::v100::qsa_grouped::QsaStaging>,
    compress_ratio: usize,
    head_dim: usize,
    aux_width: usize,
    dtype: DType,
    device: Device,
}

impl QsaPagedAuxLayer {
    fn is_raw_tail(&self) -> bool {
        self.raw_tail
            .lock()
            .expect("QSA raw-tail poisoned")
            .is_some()
    }

    fn block_key_row_dims(&self, raw_tail: bool) -> (usize, DType) {
        #[cfg(feature = "v100")]
        if raw_tail
            && crate::v100::enabled()
            && crate::v100::qsa_indexer::index_i8_enabled()
            && self.dtype == DType::F16
            && self.head_dim == crate::cuda::qwen4_exp::QSA_HEAD_DIM
            && self.compress_ratio == crate::cuda::qwen4_exp::QSA_RAW_TAIL_RATIO
            && self.device.is_cuda()
        {
            return (crate::v100::qsa_indexer::BLOCK_KEY_I8_ROW_BYTES, DType::U8);
        }
        #[cfg(not(feature = "v100"))]
        let _ = raw_tail;
        (self.head_dim, self.dtype)
    }

    fn ensure_aux_cache(&self, num_blocks: usize, block_size: usize) -> Result<QsaAuxCache> {
        let raw_tail = self.is_raw_tail();
        let (bk_cols, bk_dtype) = self.block_key_row_dims(raw_tail);
        let blocks_per_kv = block_size / self.compress_ratio;
        let mut guard = self.aux_cache.lock().expect("QSA aux cache poisoned");
        if let Some(existing) = guard.as_ref() {
            if existing.block_keys.dim(0)? == num_blocks * blocks_per_kv
                && existing.block_keys.dim(1)? == bk_cols
                && existing.block_keys.dtype() == bk_dtype
                && existing.block_keys.device().same_device(&self.device)
                && match &existing.raw {
                    Some(raw) => !raw_tail && raw.dim(1)? == self.aux_width,
                    None => raw_tail,
                }
            {
                return Ok(existing.clone());
            }
        }
        let created = QsaAuxCache {
            raw: (!raw_tail)
                .then(|| {
                    Tensor::zeros(
                        (num_blocks * block_size, self.aux_width),
                        self.dtype,
                        &self.device,
                    )
                })
                .transpose()?,
            block_keys: Tensor::zeros(
                (num_blocks * blocks_per_kv, bk_cols),
                bk_dtype,
                &self.device,
            )?,
        };
        *guard = Some(created.clone());
        Ok(created)
    }
}

pub(super) struct Qwen4PagedAuxStore {
    layers: Vec<QsaPagedAuxLayer>,
    pool_config: Mutex<Option<(usize, usize)>>,
}

impl Qwen4PagedAuxStore {
    pub(super) fn new(layers: Vec<QsaPagedAuxLayer>) -> Self {
        Self {
            layers,
            pool_config: Mutex::new(None),
        }
    }

    fn pool_dimensions(&self) -> Result<(usize, usize)> {
        self.pool_config
            .lock()
            .expect("QSA paged aux pool config poisoned")
            .ok_or_else(|| candle_core::Error::msg("QSA paged auxiliary pool is not configured"))
    }

    fn build_layout(
        &self,
        block_size: usize,
    ) -> Result<Arc<crate::paged_attention::CompactAuxLayout>> {
        if block_size == 0 {
            candle_core::bail!("QSA auxiliary block size must be nonzero");
        }
        let mut specs = Vec::with_capacity(self.layers.len());
        let mut total_block_bytes = 0usize;
        for layer in &self.layers {
            if layer.compress_ratio == 0 || !block_size.is_multiple_of(layer.compress_ratio) {
                candle_core::bail!(
                    "QSA paged block size {block_size} is not divisible by ratio {}",
                    layer.compress_ratio
                );
            }
            let blocks_per_kv = block_size / layer.compress_ratio;
            let raw_tail = layer.is_raw_tail();
            let (bk_cols, bk_dtype) = layer.block_key_row_dims(raw_tail);
            let elem_bytes = layer.dtype.size_in_bytes();
            let block_keys_bytes = blocks_per_kv
                .checked_mul(bk_cols)
                .and_then(|n| n.checked_mul(bk_dtype.size_in_bytes()))
                .ok_or_else(|| candle_core::Error::msg("QSA block_keys byte size overflow"))?;
            let raw_bytes = if raw_tail {
                0
            } else {
                block_size
                    .checked_mul(layer.aux_width)
                    .and_then(|n| n.checked_mul(elem_bytes))
                    .ok_or_else(|| candle_core::Error::msg("QSA raw aux byte size overflow"))?
            };
            let block_keys_offset = total_block_bytes;
            let raw_offset = block_keys_offset
                .checked_add(block_keys_bytes)
                .ok_or_else(|| candle_core::Error::msg("QSA aux layout offset overflow"))?;
            total_block_bytes = raw_offset
                .checked_add(raw_bytes)
                .ok_or_else(|| candle_core::Error::msg("QSA aux layout size overflow"))?;
            specs.push(crate::paged_attention::CompactAuxLayerSpec {
                block_keys_bytes,
                raw_bytes,
                dtype: bk_dtype,
                block_keys_offset,
                raw_offset,
            });
        }
        Ok(Arc::new(crate::paged_attention::CompactAuxLayout {
            layers: specs,
            total_block_bytes,
        }))
    }
}

fn device_block_indices(
    device: &Device,
    block_ids_u32: &[u32],
    cache: &mut Vec<(Device, Tensor)>,
) -> Result<Tensor> {
    if let Some((_, existing)) = cache.iter().find(|(d, _)| d.same_device(device)) {
        return Ok(existing.clone());
    }
    let indices = Tensor::from_vec(block_ids_u32.to_vec(), (block_ids_u32.len(),), device)?;
    cache.push((device.clone(), indices.clone()));
    Ok(indices)
}

fn scatter_rows_2d(
    src: &Tensor,
    dst_2d: &Tensor,
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))] ids_gpu: &Tensor,
    runs: &[(usize, usize, usize)],
) -> Result<()> {
    #[cfg(feature = "cuda")]
    if dst_2d.device().is_cuda() && matches!(dst_2d.dtype(), DType::F16 | DType::BF16 | DType::F32)
    {
        return crate::cuda::indexed_copy::copy_rows(&src.contiguous()?, dst_2d, ids_gpu);
    }
    for &(logical_start, phys_start, run_len) in runs {
        let chunk = src.narrow(0, logical_start, run_len)?.contiguous()?;
        dst_2d.slice_set(&chunk, 0, phys_start)?;
    }
    Ok(())
}

impl crate::paged_attention::PagedKvAuxiliaryBlockStore for Qwen4PagedAuxStore {
    fn configure_pool(&self, num_gpu_blocks: usize, block_size: usize) {
        *self
            .pool_config
            .lock()
            .expect("QSA paged aux pool config poisoned") = Some((num_gpu_blocks, block_size));
    }

    fn export_blocks(
        &self,
        block_ids: &[usize],
    ) -> Result<Vec<crate::paged_attention::CompactAuxBlockPayload>> {
        if block_ids.is_empty() {
            return Ok(Vec::new());
        }
        let (num_gpu_blocks, block_size) = self.pool_dimensions()?;
        let mut block_ids_u32 = Vec::with_capacity(block_ids.len());
        for &block_id in block_ids {
            if block_id >= num_gpu_blocks {
                candle_core::bail!(
                    "QSA auxiliary export block {block_id} exceeds capacity {num_gpu_blocks}"
                );
            }
            block_ids_u32.push(
                u32::try_from(block_id)
                    .map_err(|_| candle_core::Error::msg("QSA block ID exceeds u32"))?,
            );
        }

        let layout = self.build_layout(block_size)?;
        let mut buffers: Vec<Vec<u8>> = (0..block_ids.len())
            .map(|_| vec![0u8; layout.total_block_bytes])
            .collect();
        let mut device_indices: Vec<(Device, Tensor)> = Vec::new();
        let mut host_span = Vec::new();

        for (layer, spec) in self.layers.iter().zip(&layout.layers) {
            let aux_guard = layer.aux_cache.lock().expect("QSA aux cache poisoned");
            let Some(aux) = aux_guard.as_ref() else {
                candle_core::bail!("QSA auxiliary cache is not initialized");
            };
            let ids_gpu = device_block_indices(&layer.device, &block_ids_u32, &mut device_indices)?;
            let (bk_cols, _) = layer.block_key_row_dims(layer.is_raw_tail());
            let bk_row_elems = (block_size / layer.compress_ratio) * bk_cols;
            let bk_2d = aux.block_keys.reshape((num_gpu_blocks, bk_row_elems))?;
            let bk_gathered = bk_2d
                .index_select(&ids_gpu, 0)?
                .contiguous()?
                .to_device(&Device::Cpu)?;
            host_span.resize(block_ids.len() * spec.block_keys_bytes, 0);
            crate::paged_attention::copy_tensor_to_le_bytes(&bk_gathered, &mut host_span)?;
            for (idx, dst) in buffers.iter_mut().enumerate() {
                let start = idx * spec.block_keys_bytes;
                dst[spec.block_keys_offset..spec.block_keys_offset + spec.block_keys_bytes]
                    .copy_from_slice(&host_span[start..start + spec.block_keys_bytes]);
            }

            if spec.raw_bytes > 0 {
                let raw = aux.raw.as_ref().ok_or_else(|| {
                    candle_core::Error::msg("QSA auxiliary raw history tensor missing")
                })?;
                let raw_row_elems = block_size * layer.aux_width;
                let raw_2d = raw.reshape((num_gpu_blocks, raw_row_elems))?;
                let raw_gathered = raw_2d
                    .index_select(&ids_gpu, 0)?
                    .contiguous()?
                    .to_device(&Device::Cpu)?;
                host_span.resize(block_ids.len() * spec.raw_bytes, 0);
                crate::paged_attention::copy_tensor_to_le_bytes(&raw_gathered, &mut host_span)?;
                for (idx, dst) in buffers.iter_mut().enumerate() {
                    let start = idx * spec.raw_bytes;
                    dst[spec.raw_offset..spec.raw_offset + spec.raw_bytes]
                        .copy_from_slice(&host_span[start..start + spec.raw_bytes]);
                }
            }
        }

        Ok(buffers
            .into_iter()
            .map(|buf| crate::paged_attention::CompactAuxBlockPayload {
                layout: Arc::clone(&layout),
                data: Arc::from(buf),
            })
            .collect())
    }

    fn import_blocks(
        &self,
        block_ids: &[usize],
        payloads: &[&crate::paged_attention::CompactAuxBlockPayload],
    ) -> Result<()> {
        if block_ids.len() != payloads.len() {
            candle_core::bail!(
                "QSA auxiliary import count mismatch: got {}, expected {}",
                block_ids.len(),
                payloads.len()
            );
        }
        if block_ids.is_empty() {
            return Ok(());
        }
        let (num_gpu_blocks, block_size) = self.pool_dimensions()?;
        let mut block_ids_u32 = Vec::with_capacity(block_ids.len());
        for &block_id in block_ids {
            if block_id >= num_gpu_blocks {
                candle_core::bail!(
                    "QSA auxiliary import block {block_id} exceeds capacity {num_gpu_blocks}"
                );
            }
            block_ids_u32.push(
                u32::try_from(block_id)
                    .map_err(|_| candle_core::Error::msg("QSA block ID exceeds u32"))?,
            );
        }
        let expected_layout = self.build_layout(block_size)?;
        for payload in payloads {
            if payload.data.len() != expected_layout.total_block_bytes
                || (!Arc::ptr_eq(&payload.layout, &expected_layout)
                    && *payload.layout != *expected_layout)
            {
                candle_core::bail!("QSA auxiliary payload layout mismatch");
            }
        }

        let runs = crate::paged_attention::coalesce_block_runs(block_ids);
        let mut device_indices: Vec<(Device, Tensor)> = Vec::new();
        let mut packed_host = Vec::new();

        for (layer, spec) in self.layers.iter().zip(&expected_layout.layers) {
            layer.staging.invalidate();
            let aux = layer.ensure_aux_cache(num_gpu_blocks, block_size)?;
            let ids_gpu = device_block_indices(&layer.device, &block_ids_u32, &mut device_indices)?;

            let (bk_cols, _) = layer.block_key_row_dims(layer.is_raw_tail());
            let bk_row_elems = (block_size / layer.compress_ratio) * bk_cols;
            packed_host.clear();
            packed_host.reserve(block_ids.len() * spec.block_keys_bytes);
            for payload in payloads {
                packed_host.extend_from_slice(
                    &payload.data
                        [spec.block_keys_offset..spec.block_keys_offset + spec.block_keys_bytes],
                );
            }
            let bk_src = crate::paged_attention::tensor_from_le_bytes(
                &packed_host,
                spec.dtype,
                &[block_ids.len(), bk_row_elems],
                &layer.device,
            )?;
            debug_assert!(aux.block_keys.is_contiguous());
            let bk_dst = aux.block_keys.reshape((num_gpu_blocks, bk_row_elems))?;
            scatter_rows_2d(&bk_src, &bk_dst, &ids_gpu, &runs)?;

            if spec.raw_bytes > 0 {
                let raw = aux.raw.as_ref().ok_or_else(|| {
                    candle_core::Error::msg("QSA auxiliary destination raw tensor missing")
                })?;
                let raw_row_elems = block_size * layer.aux_width;
                packed_host.clear();
                packed_host.reserve(block_ids.len() * spec.raw_bytes);
                for payload in payloads {
                    packed_host.extend_from_slice(
                        &payload.data[spec.raw_offset..spec.raw_offset + spec.raw_bytes],
                    );
                }
                let raw_src = crate::paged_attention::tensor_from_le_bytes(
                    &packed_host,
                    spec.dtype,
                    &[block_ids.len(), raw_row_elems],
                    &layer.device,
                )?;
                debug_assert!(raw.is_contiguous());
                let raw_dst = raw.reshape((num_gpu_blocks, raw_row_elems))?;
                scatter_rows_2d(&raw_src, &raw_dst, &ids_gpu, &runs)?;
            }
        }
        Ok(())
    }

    fn export_slot_tail(
        &self,
        sequence_id: usize,
        slot_idx: usize,
        computed_tokens: usize,
    ) -> Result<Option<crate::paged_attention::SwappedAuxTailState>> {
        let mut layers = Vec::with_capacity(self.layers.len());
        let mut has_any = false;
        let mut total_bytes = 0usize;
        for layer in &self.layers {
            let guard = layer.raw_tail.lock().expect("QSA raw-tail poisoned");
            let Some(tail) = guard.as_ref() else {
                layers.push(None);
                continue;
            };
            if slot_idx >= tail.progress.len() {
                candle_core::bail!(
                    "QSA swap slot {slot_idx} exceeds raw-tail capacity {}",
                    tail.progress.len()
                );
            }
            if let Some(progress) = tail.progress[slot_idx] {
                if progress.owner != sequence_id {
                    candle_core::bail!("QSA raw-tail slot belongs to another sequence");
                }
                if progress.next_pos != computed_tokens {
                    candle_core::bail!(
                        "QSA raw-tail is at position {}, expected {computed_tokens}",
                        progress.next_pos
                    );
                }
            } else if !computed_tokens.is_multiple_of(layer.compress_ratio) {
                candle_core::bail!("QSA raw-tail slot has no owner for an unfinished raw tail");
            } else {
                layers.push(None);
                continue;
            }
            let raw = tail
                .raw
                .i(slot_idx)?
                .contiguous()?
                .to_device(&Device::Cpu)?;
            let rope = tail
                .rope
                .i(slot_idx)?
                .contiguous()?
                .to_device(&Device::Cpu)?;
            let layer_bytes = raw
                .elem_count()
                .saturating_mul(raw.dtype().size_in_bytes())
                .saturating_add(
                    rope.elem_count()
                        .saturating_mul(rope.dtype().size_in_bytes()),
                );
            total_bytes = total_bytes.saturating_add(layer_bytes);
            has_any = true;
            layers.push(Some(crate::paged_attention::SwappedAuxTailLayer {
                raw,
                rope,
            }));
        }
        Ok(
            has_any.then_some(crate::paged_attention::SwappedAuxTailState {
                layers,
                bytes: total_bytes,
            }),
        )
    }

    fn import_slot_tail(
        &self,
        sequence_id: usize,
        slot_idx: usize,
        computed_tokens: usize,
        state: Option<&crate::paged_attention::SwappedAuxTailState>,
    ) -> Result<()> {
        if let Some(st) = state {
            if st.layers.len() != self.layers.len() {
                candle_core::bail!(
                    "QSA raw-tail layer count mismatch: got {}, expected {}",
                    st.layers.len(),
                    self.layers.len()
                );
            }
        }
        for (idx, layer) in self.layers.iter().enumerate() {
            layer.staging.invalidate();
            let mut guard = layer.raw_tail.lock().expect("QSA raw-tail poisoned");
            let layer_state = state.and_then(|st| st.layers[idx].as_ref());
            let Some(tail) = guard.as_mut() else {
                if layer_state.is_some() {
                    candle_core::bail!("QSA raw-tail destination cache is not configured");
                }
                continue;
            };
            tail.grow(slot_idx + 1)?;
            if let Some(layer_tail) = layer_state {
                let raw_src = layer_tail
                    .raw
                    .to_device(tail.raw.device())?
                    .contiguous()?
                    .unsqueeze(0)?;
                let rope_src = layer_tail
                    .rope
                    .to_device(tail.rope.device())?
                    .contiguous()?
                    .unsqueeze(0)?;
                tail.raw.slice_set(&raw_src, 0, slot_idx)?;
                tail.rope.slice_set(&rope_src, 0, slot_idx)?;
                tail.progress[slot_idx] = Some(super::qsa_tail::Progress {
                    owner: sequence_id,
                    next_pos: computed_tokens,
                });
            } else {
                tail.progress[slot_idx] = None;
            }
        }
        Ok(())
    }

    fn release_slot_tail(&self, sequence_id: usize, slot_idx: usize) {
        for layer in &self.layers {
            let mut guard = layer.raw_tail.lock().expect("QSA raw-tail poisoned");
            if let Some(tail) = guard.as_mut() {
                if let Some(slot) = tail.progress.get_mut(slot_idx) {
                    if slot.is_some_and(|p| p.owner == sequence_id) {
                        *slot = None;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_session_raw_tail_requires_the_eager_commit_position_and_owner() -> Result<()> {
        let mut context = HostSessionContext {
            sequence_id: 7,
            slot_idx: 1,
            kv: crate::paged_attention::KvSessionPlan {
                block_size: 32,
                computed_tokens: 35,
                block_ids: vec![2, 1],
                layers: vec![],
            },
        };
        let mut tail = QsaRawTailCache {
            raw: Tensor::zeros((2, 3, 128), DType::F16, &Device::Cpu)?,
            rope: Tensor::zeros((2, 64), DType::F16, &Device::Cpu)?,
            #[cfg(feature = "v100")]
            verify_raw: None,
            #[cfg(feature = "v100")]
            verify_rope: None,
            #[cfg(feature = "v100")]
            verify_meta: None,
            #[cfg(feature = "v100")]
            commit_state: None,
            progress: vec![
                None,
                Some(super::super::qsa_tail::Progress {
                    owner: 7,
                    next_pos: 35,
                }),
            ],
        };
        tail.validate_host_session_owner(&context, 4)?;
        for next_pos in [3, 36] {
            tail.progress[1] = Some(super::super::qsa_tail::Progress { owner: 7, next_pos });
            assert!(tail.validate_host_session_owner(&context, 4).is_err());
        }
        tail.progress[1] = Some(super::super::qsa_tail::Progress {
            owner: 8,
            next_pos: 35,
        });
        assert!(tail.validate_host_session_owner(&context, 4).is_err());
        tail.progress[1] = None;
        assert!(tail.validate_host_session_owner(&context, 4).is_err());
        context.kv.computed_tokens = 32;
        tail.validate_host_session_owner(&context, 4)?;
        context.slot_idx = 2;
        assert!(tail.validate_host_session_owner(&context, 4).is_err());
        Ok(())
    }

    #[cfg(feature = "v100")]
    #[test]
    fn fused_index_query_matches_norm_then_rope() -> Result<()> {
        const HEADS: usize = 8;
        const HEAD_DIM: usize = 128;
        const HALF: usize = 32;
        const EPS: f64 = 1e-6;
        let device = Device::new_cuda(0)?;
        let weight = (Tensor::randn(0f32, 0.1, HEAD_DIM, &device)? + 1.0)?.to_dtype(DType::F16)?;
        for tokens in [1usize, 5] {
            // Indexer queries come out of a wider projection row.
            let proj = Tensor::randn(0f32, 1.0, (1, tokens, HEADS * HEAD_DIM + HEAD_DIM), &device)?
                .to_dtype(DType::F16)?;
            let x = proj
                .narrow(D::Minus1, 0, HEADS * HEAD_DIM)?
                .reshape((1, tokens, HEADS, HEAD_DIM))?;
            let angles = Tensor::randn(0f32, 1.0, (1, tokens, HALF), &device)?;
            let cos = angles.cos()?.to_dtype(DType::F16)?;
            let sin = angles.sin()?.to_dtype(DType::F16)?;
            let normed = candle_nn::ops::rms_norm(&x.contiguous()?, &weight, EPS as f32)?;
            let want = rope_partial_neox(&normed, &cos, &sin)?;
            let got = crate::v100::qsa_index::index_query(&x, &weight, &cos, &sin, EPS)?
                .expect("supported");
            let diff = (got.to_dtype(DType::F32)? - want.to_dtype(DType::F32)?)?
                .abs()?
                .flatten_all()?
                .max(0)?
                .to_scalar::<f32>()?;
            assert!(diff < 1e-2, "tokens={tokens}: {diff}");
        }
        Ok(())
    }

    #[test]
    fn partial_rope_rotates_leading_dims_only() -> Result<()> {
        let device = Device::Cpu;
        let x = Tensor::arange(0f32, 8., &device)?.reshape((1, 1, 1, 8))?;
        let cos = Tensor::new(&[[[0f32, 1.0]]], &device)?;
        let sin = Tensor::new(&[[[1f32, 0.0]]], &device)?;
        let out = rope_partial_neox(&x, &cos, &sin)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        // pairs (0, 2) rotate by 90 degrees, (1, 3) stay, dims 4.. pass through
        assert_eq!(out, [-2.0, 1.0, 0.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
        Ok(())
    }

    #[test]
    fn mode_is_dense_until_the_budget_is_exceeded() {
        let qsa = QsaConfig {
            n_heads: 4,
            head_dim: 128,
            budget: 2048,
            compress_ratio: 4,
        };
        assert_eq!(QsaMode::for_max_kv_len(&qsa, 2051), QsaMode::Dense);
        assert_eq!(
            QsaMode::for_max_kv_len(&qsa, 2052),
            QsaMode::Sparse { max_blocks: 513 }
        );
    }

    #[test]
    fn paged_aux_store_roundtrips_raw_tail_and_full_history_blocks() -> Result<()> {
        use crate::paged_attention::PagedKvAuxiliaryBlockStore;

        const NUM_BLOCKS: usize = 6;
        const BLOCK_SIZE: usize = 8;
        const RATIO: usize = 4;
        const HEAD_DIM: usize = 8;
        const AUX_WIDTH: usize = 12;
        const BLOCKS_PER_KV: usize = BLOCK_SIZE / RATIO;

        let bk_0_vals: Vec<half::f16> = (0..NUM_BLOCKS * BLOCKS_PER_KV * HEAD_DIM)
            .map(|i| half::f16::from_f32(i as f32 * 0.25))
            .collect();
        let bk_0 = Tensor::from_vec(
            bk_0_vals.clone(),
            (NUM_BLOCKS * BLOCKS_PER_KV, HEAD_DIM),
            &Device::Cpu,
        )?;
        let tail_0 = QsaRawTailCache {
            raw: Tensor::zeros((2, RATIO - 1, HEAD_DIM), DType::F16, &Device::Cpu)?,
            rope: Tensor::zeros((2, 4), DType::F16, &Device::Cpu)?,
            #[cfg(feature = "v100")]
            verify_raw: None,
            #[cfg(feature = "v100")]
            verify_rope: None,
            #[cfg(feature = "v100")]
            verify_meta: None,
            #[cfg(feature = "v100")]
            commit_state: None,
            progress: vec![None; 2],
        };
        let layer_text = QsaPagedAuxLayer {
            aux_cache: Arc::new(Mutex::new(Some(QsaAuxCache {
                raw: None,
                block_keys: bk_0.clone(),
            }))),
            raw_tail: Arc::new(Mutex::new(Some(tail_0))),
            staging: Arc::new(crate::v100::qsa_grouped::QsaStaging::empty()),
            compress_ratio: RATIO,
            head_dim: HEAD_DIM,
            aux_width: AUX_WIDTH,
            dtype: DType::F16,
            device: Device::Cpu,
        };

        let bk_mtp_vals: Vec<half::f16> = (0..NUM_BLOCKS * BLOCKS_PER_KV * HEAD_DIM)
            .map(|i| half::f16::from_f32(500.0 + i as f32 * 0.5))
            .collect();
        let raw_mtp_vals: Vec<half::f16> = (0..NUM_BLOCKS * BLOCK_SIZE * AUX_WIDTH)
            .map(|i| half::f16::from_f32(-200.0 + i as f32 * 0.125))
            .collect();
        let bk_mtp = Tensor::from_vec(
            bk_mtp_vals.clone(),
            (NUM_BLOCKS * BLOCKS_PER_KV, HEAD_DIM),
            &Device::Cpu,
        )?;
        let raw_mtp = Tensor::from_vec(
            raw_mtp_vals.clone(),
            (NUM_BLOCKS * BLOCK_SIZE, AUX_WIDTH),
            &Device::Cpu,
        )?;
        let layer_mtp = QsaPagedAuxLayer {
            aux_cache: Arc::new(Mutex::new(Some(QsaAuxCache {
                raw: Some(raw_mtp.clone()),
                block_keys: bk_mtp.clone(),
            }))),
            raw_tail: Arc::new(Mutex::new(None)),
            staging: Arc::new(crate::v100::qsa_grouped::QsaStaging::empty()),
            compress_ratio: RATIO,
            head_dim: HEAD_DIM,
            aux_width: AUX_WIDTH,
            dtype: DType::F16,
            device: Device::Cpu,
        };

        let store = Qwen4PagedAuxStore::new(vec![layer_text, layer_mtp]);
        store.configure_pool(NUM_BLOCKS, BLOCK_SIZE);

        let exported = store.export_blocks(&[4, 1, 5])?;
        assert_eq!(exported.len(), 3);

        bk_0.zero_set()?;
        bk_mtp.zero_set()?;
        raw_mtp.zero_set()?;

        store.import_blocks(&[2, 0], &[&exported[2], &exported[1]])?;

        let check_slice = |t: &Tensor,
                           row_start: usize,
                           rows: usize,
                           width: usize,
                           src: &[half::f16],
                           src_block: usize|
         -> Result<()> {
            let got: Vec<u16> = t
                .narrow(0, row_start, rows)?
                .flatten_all()?
                .to_vec1::<half::f16>()?
                .into_iter()
                .map(half::f16::to_bits)
                .collect();
            let exp_offset = src_block * rows * width;
            let exp: Vec<u16> = src[exp_offset..exp_offset + rows * width]
                .iter()
                .copied()
                .map(half::f16::to_bits)
                .collect();
            assert_eq!(got, exp);
            Ok(())
        };

        check_slice(
            &bk_0,
            2 * BLOCKS_PER_KV,
            BLOCKS_PER_KV,
            HEAD_DIM,
            &bk_0_vals,
            5,
        )?;
        check_slice(&bk_0, 0, BLOCKS_PER_KV, HEAD_DIM, &bk_0_vals, 1)?;
        check_slice(
            &bk_mtp,
            2 * BLOCKS_PER_KV,
            BLOCKS_PER_KV,
            HEAD_DIM,
            &bk_mtp_vals,
            5,
        )?;
        check_slice(&bk_mtp, 0, BLOCKS_PER_KV, HEAD_DIM, &bk_mtp_vals, 1)?;
        check_slice(
            &raw_mtp,
            2 * BLOCK_SIZE,
            BLOCK_SIZE,
            AUX_WIDTH,
            &raw_mtp_vals,
            5,
        )?;
        check_slice(&raw_mtp, 0, BLOCK_SIZE, AUX_WIDTH, &raw_mtp_vals, 1)?;
        Ok(())
    }
}
