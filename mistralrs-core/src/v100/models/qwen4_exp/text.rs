#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

#[cfg(feature = "v100")]
use std::sync::atomic::AtomicUsize;
use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
};

use candle_core::{DType, Device, Module, Result, Tensor};
use candle_nn::Linear;
use mistralrs_quant::{QuantMethod, QuantizedConfig, ReplicatedLayer, ShardedVarBuilder};

#[cfg(feature = "v100")]
use super::config::{
    hierarchical_tp8_enabled, qwen4_comm_overlap_enabled, qwen4_expert_range, qwen4_moe_mode,
    qwen4_shared_expert_shard, Qwen4MoeMode, HTP8_WORLD,
};
#[cfg(all(feature = "v100", feature = "nccl"))]
use super::hyper::V100Rows;
#[cfg(feature = "v100")]
use super::qsa::QsaDcpPairComm;
use super::{
    config::{LayerType, QsaConfig, TextConfig},
    hyper::GatedResidual,
    mtp::Qwen4ExpMtpHead,
    ple::{PleBatch, PleLayer, PleState},
    qsa::{QsaAttention, QsaMode, QsaStep},
};
#[cfg(feature = "v100")]
pub(crate) use crate::speculative::driver::SHARDED_VERIFY_TOPK;
use crate::{
    attention::AttentionMask,
    device_map::{DeviceMappedMask, DeviceMapper},
    gdn::{
        GatedDeltaNet, GdnConfig, GdnForwardContext, GdnGateActivation, GdnInputProjectionKind,
        GdnLayerCache, GdnSpeculativeStash, GdnTransitionStash, GdnVHeadLayout,
    },
    kv_cache::{
        HybridCache, HybridCacheConfig, HybridLayerCache, HybridLayerType, RecurrentLayerConfig,
        RecurrentStateSpec,
    },
    layers::{self, Qwen3VLRotaryEmbedding},
    moe::{MoEExperts, MoEExpertsConfig},
    paged_attention::{AttentionImplementation, ModelConfigMetadata},
    pipeline::{
        EitherCache, IsqModel, ModelForwardContext, NormalLoadingMetadata, RecurrentBatchKind,
    },
    speculative::{
        gdn_transitions::GdnTransitionLayers,
        hybrid_state::{
            refresh_gdn_stash_slots, replay_gdn_prefixes, should_stash_gdn_replay,
            GdnLayerRollback, GdnLayerStash, GdnReplayStash, SpecCapture, SpecGraphState,
        },
        SpeculativeCommitRow,
    },
    utils::{progress::NiceProgressBar, unvarbuilder::UnVarBuilder},
    vision_models::qwen3_5::packed_gdn::{forward_packed_gdn_ext, packed_gdn_layout},
};

#[cfg(feature = "cuda")]
use crate::pipeline::cuda_graph::CudaPhaseTimer;

const DFLASH_TAP_MODE_ENV: &str = "MISTRALRS_DFLASH_TAP_MODE";
const QWEN4_35B_HIDDEN_SIZE: usize = 2048;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DFlashTapMode {
    Mean,
    Mix,
    PreMean,
    Branch0,
}

impl DFlashTapMode {
    fn as_str(self) -> &'static str {
        match self {
            Self::Mean => "mean",
            Self::Mix => "mix",
            Self::PreMean => "pre_mean",
            Self::Branch0 => "branch0",
        }
    }

    fn default_for_hidden(hidden_size: usize) -> Self {
        if hidden_size == QWEN4_35B_HIDDEN_SIZE {
            Self::Mix
        } else {
            Self::Mean
        }
    }

    fn from_env_value(val: Option<&str>, hidden_size: usize) -> Self {
        match val.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("auto") | Some("") | None => Self::default_for_hidden(hidden_size),
            Some("mean") => Self::Mean,
            Some("mix") => Self::Mix,
            Some("pre_mean" | "pre-mean") => Self::PreMean,
            Some("branch0" | "stream0") => Self::Branch0,
            Some(other) => {
                tracing::warn!(
                    value = other,
                    env = DFLASH_TAP_MODE_ENV,
                    "Unknown DFlash tap mode; falling back to auto"
                );
                Self::default_for_hidden(hidden_size)
            }
        }
    }

    fn resolve(hidden_size: usize) -> Self {
        Self::from_env_value(
            std::env::var(DFLASH_TAP_MODE_ENV).ok().as_deref(),
            hidden_size,
        )
    }
}

fn capture_res_tap_mean(
    res: &Tensor,
    #[cfg(all(feature = "v100", feature = "nccl"))] rows: Option<V100Rows<'_>>,
    batch: usize,
    seq_len: usize,
    hc: usize,
    hidden: usize,
) -> Result<Tensor> {
    #[cfg(all(feature = "v100", feature = "nccl"))]
    {
        match rows {
            Some(r) => {
                let local = if r.len() == 0 {
                    Tensor::zeros((0, hidden), res.dtype(), res.device())?
                } else {
                    let streams = res.reshape((r.len(), hc, hidden))?;
                    crate::v100::glm5_next_mhc::hc_mean(&streams)?
                };
                r.gather(&local)?.reshape((batch, seq_len, hidden))
            }
            None => {
                let streams = res.reshape((batch, seq_len, hc, hidden))?;
                crate::v100::glm5_next_mhc::hc_mean(&streams)
            }
        }
    }
    #[cfg(all(feature = "v100", not(feature = "nccl")))]
    {
        let streams = res.reshape((batch, seq_len, hc, hidden))?;
        crate::v100::glm5_next_mhc::hc_mean(&streams)
    }
    #[cfg(not(feature = "v100"))]
    {
        let streams = res.reshape((batch, seq_len, hc, hidden))?;
        streams.to_dtype(DType::F32)?.mean(2)?.to_dtype(res.dtype())
    }
}

fn capture_res_tap_branch0(
    res: &Tensor,
    #[cfg(all(feature = "v100", feature = "nccl"))] rows: Option<V100Rows<'_>>,
    batch: usize,
    seq_len: usize,
    hc: usize,
    hidden: usize,
) -> Result<Tensor> {
    #[cfg(all(feature = "v100", feature = "nccl"))]
    if let Some(r) = rows {
        let local = if r.len() == 0 {
            Tensor::zeros((0, hidden), res.dtype(), res.device())?
        } else {
            res.reshape((r.len(), hc, hidden))?
                .narrow(1, 0, 1)?
                .squeeze(1)?
                .contiguous()?
        };
        return r.gather(&local)?.reshape((batch, seq_len, hidden));
    }
    res.reshape((batch, seq_len, hc, hidden))?
        .narrow(2, 0, 1)?
        .squeeze(2)?
        .contiguous()
}

// Logits are `[batch, rows, vocab]`; a vocab-parallel head gathers the last axis.
#[cfg(feature = "v100")]
const LOGITS_VOCAB_DIM: usize = 2;
#[cfg(feature = "v100")]
const GDN_FAST_RING_ENV: &str = "MISTRALRS_V100_GDN_FAST_RING";
#[cfg(feature = "v100")]
const SHARDED_VERIFY_HEAD_ENV: &str = "MISTRALRS_V100_SHARDED_VERIFY_HEAD";
#[cfg(any(feature = "v100", test))]
const GDN_FAST_RING_MAX_CAPACITY: usize = 17;
#[cfg(any(feature = "v100", test))]
const HOST_KV_FAST_RING_MAX_SERVING_BATCH: usize = 8;
// +1 accounts for HybridCache's pad/spare slot beside active serving sequences.
#[cfg(any(feature = "v100", test))]
const HOST_KV_FAST_RING_MAX_CAPACITY: usize = HOST_KV_FAST_RING_MAX_SERVING_BATCH + 1;
#[cfg(feature = "v100")]
const GDN_FAST_RING_MIN_LANES: usize = 6;
#[cfg(feature = "v100")]
const GDN_FAST_RING_MAX_LANES: usize = 9;
#[cfg(feature = "v100")]
const GDN_FAST_RING_VRAM_HEADROOM_BYTES: usize = 4 << 30;
#[cfg(feature = "v100")]
const GDN_FAST_RING_GROW_HEADROOM_BYTES: usize = 512 << 20;
#[cfg(feature = "v100")]
const GDN_HEAD_DIM: usize = 128;
#[cfg(feature = "v100")]
const GDN_ZERO_SNAP_MAX_BATCH_HEADS: usize = 256;

#[cfg(any(feature = "v100", test))]
fn gdn_fast_ring_capacity_cap(host_kv: bool) -> usize {
    if host_kv {
        HOST_KV_FAST_RING_MAX_CAPACITY
    } else {
        GDN_FAST_RING_MAX_CAPACITY
    }
}

#[cfg(any(feature = "v100", test))]
fn should_prefer_leapquant_for_host_kv(
    host_kv: bool,
    serving_capacity: Option<usize>,
    recurrent_capacity: usize,
) -> bool {
    host_kv
        && (serving_capacity.is_some_and(|cap| cap > HOST_KV_FAST_RING_MAX_SERVING_BATCH)
            || recurrent_capacity > HOST_KV_FAST_RING_MAX_CAPACITY)
}

#[cfg(feature = "v100")]
fn gdn_fast_ring_env_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| match std::env::var(GDN_FAST_RING_ENV).ok().as_deref() {
        Some("1") | Some("true") => true,
        Some("0") | Some("false") => false,
        _ => {
            std::env::var("MISTRALRS_V100_GDN_LEAPQUANT")
                .ok()
                .as_deref()
                != Some("1")
        }
    })
}

#[cfg(feature = "v100")]
fn sharded_verify_head_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var(SHARDED_VERIFY_HEAD_ENV).as_deref() != Ok("0"))
}

#[cfg(feature = "v100")]
fn cuda_free_bytes(device: &Device) -> Option<usize> {
    let Device::Cuda(cuda) = device else {
        return None;
    };
    cuda.cuda_stream().context().bind_to_thread().ok()?;
    candle_core::cuda::cudarc::driver::result::mem_get_info()
        .ok()
        .map(|(free, _)| free)
}

#[cfg(feature = "v100")]
#[allow(clippy::too_many_arguments)]
pub(super) fn sample_mtp_ranked_step_into(
    ranked_packed: &Tensor,
    row_params: &Tensor,
    step_uniforms: &Tensor,
    out_next_tokens: &Tensor,
    out_all_drafts: &Tensor,
    out_cand_ids: &Tensor,
    out_cand_probs: &Tensor,
    step: usize,
) -> Result<()> {
    crate::v100::qwen4_spec::sample_mtp_ranked_step(crate::v100::qwen4_spec::MtpRankedStepArgs {
        ranked_packed,
        row_params,
        step_uniforms,
        out_next_tokens,
        out_all_drafts,
        out_cand_ids,
        out_cand_probs,
        step,
    })
}

const ROUTER_OUTPUT_SCALE: f32 = 1.0;

const QWEN_OVERLAP_HIDDEN_ALIGN: usize = 128;
const QWEN_OVERLAP_NUM_BANDS: usize = 2;
#[cfg(all(feature = "v100", feature = "nccl"))]
const QWEN_OVERLAP_COL_BANDS: usize = 4;
const QWEN_OVERLAP_MIN_ROWS: usize = 512;
const QWEN_OVERLAP_MAX_ROWS: usize = 12288;
#[cfg(all(feature = "v100", feature = "nccl"))]
const QWEN_OVERLAP_ALIGN_BYTES: u64 = 16;
#[cfg(all(feature = "v100", feature = "nccl"))]
const QWEN_OVERLAP_PIN_SLOT: usize = 4;
#[cfg(all(feature = "v100", feature = "nccl"))]
const QWEN_FORCE_2BAND_OVERLAP_ENV: &str = "MISTRALRS_V100_QWEN4_2BAND_OVERLAP";
#[cfg(feature = "v100")]
const QSA_DCP_CROSS_ISLAND_ENV: &str = "MISTRALRS_V100_QSA_DCP_CROSS_ISLAND";

#[cfg(all(feature = "v100", feature = "nccl"))]
fn qwen_force_2band_overlap() -> bool {
    static FORCE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FORCE.get_or_init(|| std::env::var(QWEN_FORCE_2BAND_OVERLAP_ENV).is_ok_and(|v| v == "1"))
}

fn qwen_overlap_hidden_supported(hidden: usize) -> bool {
    hidden > 0 && hidden.is_multiple_of(QWEN_OVERLAP_HIDDEN_ALIGN)
}

#[allow(dead_code)]
pub(crate) fn qwen_two_bands(hidden: usize) -> Option<[(usize, usize); QWEN_OVERLAP_NUM_BANDS]> {
    if !qwen_overlap_hidden_supported(hidden) {
        return None;
    }
    let band_cols = hidden / QWEN_OVERLAP_NUM_BANDS;
    Some([(0, band_cols), (band_cols, band_cols)])
}

#[allow(dead_code)]
pub(crate) fn qwen_admits_overlap(
    enabled: bool,
    world_size: usize,
    rows: usize,
    hidden: usize,
) -> bool {
    enabled
        && world_size > 1
        && qwen_overlap_hidden_supported(hidden)
        && (QWEN_OVERLAP_MIN_ROWS..=QWEN_OVERLAP_MAX_ROWS).contains(&rows)
}

#[cfg(test)]
fn split_2band_host_f16(
    src: &[half::f16],
    rows: usize,
    hidden: usize,
) -> (Vec<half::f16>, Vec<half::f16>) {
    assert!(qwen_overlap_hidden_supported(hidden));
    let band_cols = hidden / QWEN_OVERLAP_NUM_BANDS;
    assert_eq!(src.len(), rows * hidden);
    let mut b0 = vec![half::f16::ZERO; rows * band_cols];
    let mut b1 = vec![half::f16::ZERO; rows * band_cols];
    for r in 0..rows {
        let row = &src[r * hidden..(r + 1) * hidden];
        b0[r * band_cols..(r + 1) * band_cols].copy_from_slice(&row[..band_cols]);
        b1[r * band_cols..(r + 1) * band_cols].copy_from_slice(&row[band_cols..]);
    }
    (b0, b1)
}

#[cfg(test)]
fn stitch_2band_host_f16(
    band0: &[half::f16],
    band1: &[half::f16],
    rows: usize,
    hidden: usize,
) -> Vec<half::f16> {
    assert!(qwen_overlap_hidden_supported(hidden));
    let band_cols = hidden / QWEN_OVERLAP_NUM_BANDS;
    assert_eq!(band0.len(), rows * band_cols);
    assert_eq!(band1.len(), rows * band_cols);
    let mut dst = vec![half::f16::ZERO; rows * hidden];
    for r in 0..rows {
        let row = &mut dst[r * hidden..(r + 1) * hidden];
        row[..band_cols].copy_from_slice(&band0[r * band_cols..(r + 1) * band_cols]);
        row[band_cols..].copy_from_slice(&band1[r * band_cols..(r + 1) * band_cols]);
    }
    dst
}

#[cfg(all(feature = "v100", feature = "nccl"))]
struct OverlapBandJob {
    bytes: usize,
    band_slot: i32,
    four_band: bool,
    use_int8: bool,
    ready_ev: usize,
    done_ev: usize,
    reply: std::sync::mpsc::SyncSender<Result<bool>>,
}

#[cfg(all(feature = "v100", feature = "nccl"))]
struct Qwen2BandOverlap {
    dual_island_ar: Arc<mistralrs_quant::DualIslandStreamComm>,
    band_ready: [candle_core::cuda::cudarc::driver::sys::CUevent; QWEN_OVERLAP_COL_BANDS],
    band_done: [candle_core::cuda::cudarc::driver::sys::CUevent; QWEN_OVERLAP_COL_BANDS],
    job_tx: Option<std::sync::mpsc::SyncSender<OverlapBandJob>>,
    worker: Option<std::thread::JoinHandle<()>>,
}

#[cfg(all(feature = "v100", feature = "nccl"))]
unsafe impl Send for Qwen2BandOverlap {}
#[cfg(all(feature = "v100", feature = "nccl"))]
unsafe impl Sync for Qwen2BandOverlap {}

#[cfg(all(feature = "v100", feature = "nccl"))]
impl Drop for Qwen2BandOverlap {
    fn drop(&mut self) {
        use candle_core::cuda::cudarc::driver::sys;
        drop(self.job_tx.take());
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
        unsafe {
            for ev in self.band_ready.iter().chain(self.band_done.iter()) {
                if !ev.is_null() {
                    let _ = sys::cuEventDestroy_v2(*ev);
                }
            }
        }
    }
}

#[cfg(all(feature = "v100", feature = "nccl"))]
impl Qwen2BandOverlap {
    fn new(
        dual_island_ar: Arc<mistralrs_quant::DualIslandStreamComm>,
        device: &Device,
    ) -> Result<Self> {
        use candle_core::cuda::cudarc::driver::sys;
        let Device::Cuda(cuda) = device else {
            candle_core::bail!("Qwen2BandOverlap requires CUDA device");
        };
        let context = cuda.cuda_stream().context().clone();
        context.bind_to_thread().map_err(candle_core::Error::wrap)?;
        let make_ev = || -> Result<sys::CUevent> {
            let mut ev = std::ptr::null_mut();
            let est = unsafe {
                sys::cuEventCreate(
                    &mut ev,
                    sys::CUevent_flags_enum::CU_EVENT_DISABLE_TIMING as u32,
                )
            };
            if est != sys::cudaError_enum::CUDA_SUCCESS {
                candle_core::bail!("Qwen2BandOverlap cuEventCreate failed: {est:?}");
            }
            Ok(ev)
        };
        let band_ready = [make_ev()?, make_ev()?, make_ev()?, make_ev()?];
        let band_done = [make_ev()?, make_ev()?, make_ev()?, make_ev()?];
        let (job_tx, job_rx) =
            std::sync::mpsc::sync_channel::<OverlapBandJob>(QWEN_OVERLAP_COL_BANDS * 2);
        let ready_u = band_ready.map(|ev| ev as usize);
        let done_u = band_done.map(|ev| ev as usize);
        let worker_ar = Arc::clone(&dual_island_ar);
        let rank = dual_island_ar.rank();
        let worker = std::thread::Builder::new()
            .name(format!("v100-qwen-overlap-r{rank}"))
            .spawn(move || {
                mistralrs_quant::v100_pin_thread_for_rank(rank, QWEN_OVERLAP_PIN_SLOT);
                if let Err(err) = context.bind_to_thread() {
                    while let Ok(job) = job_rx.recv() {
                        let _ = job
                            .reply
                            .send(Err(candle_core::Error::Msg(format!("{err:?}"))));
                    }
                    return;
                }
                let ready_evs = ready_u.map(|u| u as sys::CUevent);
                let done_evs = done_u.map(|u| u as sys::CUevent);
                while let Ok(job) = job_rx.recv() {
                    let res = unsafe {
                        if job.four_band {
                            worker_ar.exchange_4band_dma_raw(
                                job.bytes,
                                job.band_slot,
                                job.use_int8,
                                ready_evs[job.ready_ev],
                                done_evs[job.done_ev],
                            )
                        } else {
                            worker_ar.exchange_band_dma_raw(
                                job.bytes,
                                job.band_slot,
                                job.use_int8,
                                ready_evs[job.ready_ev],
                                done_evs[job.done_ev],
                            )
                        }
                    };
                    let _ = job.reply.send(res);
                }
            })
            .map_err(|e| candle_core::Error::Msg(format!("spawn qwen overlap worker: {e}")))?;
        Ok(Self {
            dual_island_ar,
            band_ready,
            band_done,
            job_tx: Some(job_tx),
            worker: Some(worker),
        })
    }

    fn overlap_two_bands_inner(
        &self,
        xs: &Tensor,
        compute_band: impl Fn(&Tensor) -> Result<Tensor>,
    ) -> Result<
        Option<(
            usize,
            usize,
            usize,
            candle_core::cuda::cudarc::driver::sys::CUstream,
        )>,
    > {
        use candle_core::cuda::cudarc::driver::sys;
        let (batch, seq_len, hidden) = xs.dims3()?;
        let total_rows = batch * seq_len;
        if !qwen_overlap_hidden_supported(hidden)
            || !(QWEN_OVERLAP_MIN_ROWS..=QWEN_OVERLAP_MAX_ROWS).contains(&total_rows)
            || xs.dtype() != DType::F16
            || !xs.device().is_cuda()
        {
            return Ok(None);
        }
        let half_rows = total_rows / QWEN_OVERLAP_NUM_BANDS;
        let rest_rows = total_rows - half_rows;
        let row_bytes = hidden * DType::F16.size_in_bytes();
        let bytes0 = half_rows * row_bytes;
        let bytes1 = rest_rows * row_bytes;
        if !self.dual_island_ar.supports_band_bytes(bytes1) {
            return Ok(None);
        }
        let xs_2d = xs.reshape((total_rows, hidden))?;
        let x0 = xs_2d
            .narrow(0, 0, half_rows)?
            .contiguous()?
            .reshape((1, half_rows, hidden))?;
        let x1 = xs_2d
            .narrow(0, half_rows, rest_rows)?
            .contiguous()?
            .reshape((1, rest_rows, hidden))?;

        let mut b0 = compute_band(&x0)?.contiguous()?;
        if b0.dtype() != DType::F16 {
            return Ok(None);
        }
        if !crate::cuda::qwen4_exp::dev_ptr(&b0)?.is_multiple_of(QWEN_OVERLAP_ALIGN_BYTES) {
            b0 = b0.copy()?;
        }
        let compute_stream = b0.device().as_cuda_device()?.cuda_stream().cu_stream();
        let ptr0 = crate::cuda::qwen4_exp::dev_ptr(&b0)?;
        let use_int8_0 = self.dual_island_ar.use_int8_for_bytes(bytes0);
        if !unsafe {
            self.dual_island_ar
                .stage1_band_f16_raw(ptr0, bytes0, 0, use_int8_0, compute_stream)?
        } {
            return Ok(None);
        }
        unsafe {
            let st = sys::cuEventRecord(self.band_ready[0], compute_stream);
            if st != sys::cudaError_enum::CUDA_SUCCESS {
                candle_core::bail!("Qwen2BandOverlap cuEventRecord band0 failed: {st:?}");
            }
        }
        let tx = self.job_tx.as_ref().expect("overlap comm worker active");
        let (tx0, rx0) = std::sync::mpsc::sync_channel(1);
        if tx
            .send(OverlapBandJob {
                bytes: bytes0,
                band_slot: 0,
                four_band: false,
                use_int8: use_int8_0,
                ready_ev: 0,
                done_ev: 0,
                reply: tx0,
            })
            .is_err()
        {
            candle_core::bail!("Qwen2BandOverlap Band 0 worker send failed");
        }

        let b1_res = compute_band(&x1);
        let ok0 = rx0.recv().map_err(|_| {
            candle_core::Error::Msg("Qwen2BandOverlap Band 0 worker dropped".into())
        })??;
        if !ok0 {
            unsafe {
                let _ = sys::cuStreamWaitEvent(compute_stream, self.band_done[0], 0);
            }
            return Ok(None);
        }
        let mut b1 = match b1_res {
            Ok(t) => t.contiguous()?,
            Err(e) => {
                unsafe {
                    let _ = sys::cuStreamWaitEvent(compute_stream, self.band_done[0], 0);
                }
                return Err(e);
            }
        };
        if b1.dtype() != DType::F16 {
            unsafe {
                let _ = sys::cuStreamWaitEvent(compute_stream, self.band_done[0], 0);
            }
            return Ok(None);
        }
        if !crate::cuda::qwen4_exp::dev_ptr(&b1)?.is_multiple_of(QWEN_OVERLAP_ALIGN_BYTES) {
            b1 = b1.copy()?;
        }
        let ptr1 = crate::cuda::qwen4_exp::dev_ptr(&b1)?;
        let use_int8_1 = self.dual_island_ar.use_int8_for_bytes(bytes1);
        if !unsafe {
            self.dual_island_ar
                .stage1_band_f16_raw(ptr1, bytes1, 1, use_int8_1, compute_stream)?
        } {
            unsafe {
                let _ = sys::cuStreamWaitEvent(compute_stream, self.band_done[0], 0);
            }
            return Ok(None);
        }
        unsafe {
            let st = sys::cuEventRecord(self.band_ready[1], compute_stream);
            if st != sys::cudaError_enum::CUDA_SUCCESS {
                let _ = sys::cuStreamWaitEvent(compute_stream, self.band_done[0], 0);
                candle_core::bail!("Qwen2BandOverlap cuEventRecord band1 failed: {st:?}");
            }
        }
        let (tx1, rx1) = std::sync::mpsc::sync_channel(1);
        if tx
            .send(OverlapBandJob {
                bytes: bytes1,
                band_slot: 1,
                four_band: false,
                use_int8: use_int8_1,
                ready_ev: 1,
                done_ev: 1,
                reply: tx1,
            })
            .is_err()
        {
            unsafe {
                let _ = sys::cuStreamWaitEvent(compute_stream, self.band_done[0], 0);
            }
            candle_core::bail!("Qwen2BandOverlap Band 1 worker send failed");
        }
        unsafe {
            let _ = sys::cuStreamWaitEvent(compute_stream, self.band_done[0], 0);
        }
        if !unsafe {
            self.dual_island_ar
                .add_band_f16_raw(bytes0, 0, use_int8_0, compute_stream)?
        } {
            let _ = rx1.recv();
            unsafe {
                let _ = sys::cuStreamWaitEvent(compute_stream, self.band_done[1], 0);
            }
            return Ok(None);
        }
        let ok1 = rx1.recv().map_err(|_| {
            candle_core::Error::Msg("Qwen2BandOverlap Band 1 worker dropped".into())
        })??;
        unsafe {
            let _ = sys::cuStreamWaitEvent(compute_stream, self.band_done[1], 0);
        }
        if !ok1 {
            return Ok(None);
        }
        if !unsafe {
            self.dual_island_ar
                .add_band_f16_raw(bytes1, 1, use_int8_1, compute_stream)?
        } {
            return Ok(None);
        }
        Ok(Some((total_rows, half_rows, hidden, compute_stream)))
    }

    fn overlap_two_bands_rs(
        &self,
        xs: &Tensor,
        out_row_start: usize,
        out_row_len: usize,
        compute_band: impl Fn(&Tensor) -> Result<Tensor>,
    ) -> Result<Option<Tensor>> {
        let Some((total_rows, half_rows, hidden, compute_stream)) =
            self.overlap_two_bands_inner(xs, compute_band)?
        else {
            return Ok(None);
        };
        let out = unsafe { Tensor::empty((out_row_len, hidden), DType::F16, xs.device())? };
        let out_ptr = crate::cuda::qwen4_exp::dev_ptr(&out)?;
        let ok = unsafe {
            self.dual_island_ar.repack_2band_rs_f16_raw(
                out_ptr,
                total_rows,
                half_rows,
                hidden,
                out_row_start,
                out_row_len,
                compute_stream,
            )?
        };
        Ok(ok.then_some(out))
    }

    fn overlap_two_bands(
        &self,
        xs: &Tensor,
        compute_band: impl Fn(&Tensor) -> Result<Tensor>,
    ) -> Result<Option<Tensor>> {
        let (batch, seq_len, hidden) = xs.dims3()?;
        let Some((total_rows, half_rows, _, compute_stream)) =
            self.overlap_two_bands_inner(xs, compute_band)?
        else {
            return Ok(None);
        };
        let out = unsafe { Tensor::empty((batch, seq_len, hidden), DType::F16, xs.device())? };
        let out_ptr = crate::cuda::qwen4_exp::dev_ptr(&out)?;
        let ok = unsafe {
            self.dual_island_ar.repack_2band_ag_f16_raw(
                out_ptr,
                total_rows,
                half_rows,
                hidden,
                compute_stream,
            )?
        };
        Ok(ok.then_some(out))
    }

    fn overlap_four_col_bands_inner(
        &self,
        total_rows: usize,
        hidden: usize,
        run_col_bands: impl FnOnce(
            &mut dyn FnMut(
                usize,
                u64,
                usize,
                candle_core::cuda::cudarc::driver::sys::CUstream,
            ) -> Result<bool>,
        ) -> Result<bool>,
        compute_stream: candle_core::cuda::cudarc::driver::sys::CUstream,
    ) -> Result<bool> {
        use candle_core::cuda::cudarc::driver::sys;
        if !qwen_overlap_hidden_supported(hidden)
            || !(QWEN_OVERLAP_MIN_ROWS..=QWEN_OVERLAP_MAX_ROWS).contains(&total_rows)
        {
            return Ok(false);
        }
        let band_cols = hidden / QWEN_OVERLAP_COL_BANDS;
        let band_bytes = total_rows * band_cols * DType::F16.size_in_bytes();
        if !self.dual_island_ar.supports_4band_bytes(band_bytes) {
            return Ok(false);
        }
        let use_int8 = self.dual_island_ar.use_int8_for_bytes(band_bytes);
        let tx = self.job_tx.as_ref().expect("overlap comm worker active");
        let mut replies = Vec::with_capacity(QWEN_OVERLAP_COL_BANDS);
        let drain_inflight =
            |replies: &mut Vec<(usize, std::sync::mpsc::Receiver<Result<bool>>)>| {
                for (b, rx) in replies.drain(..) {
                    let _ = rx.recv();
                    unsafe {
                        let _ = sys::cuStreamWaitEvent(compute_stream, self.band_done[b], 0);
                    }
                }
            };
        let mut on_ready =
            |b: usize, band_ptr: u64, bytes: usize, stream: sys::CUstream| -> Result<bool> {
                if !unsafe {
                    self.dual_island_ar
                        .stage1_4band_f16_raw(band_ptr, bytes, b as i32, use_int8, stream)?
                } {
                    return Ok(false);
                }
                unsafe {
                    let st = sys::cuEventRecord(self.band_ready[b], stream);
                    if st != sys::cudaError_enum::CUDA_SUCCESS {
                        candle_core::bail!(
                            "Qwen2BandOverlap cuEventRecord 4band {b} failed: {st:?}"
                        );
                    }
                }
                let (rtx, rrx) = std::sync::mpsc::sync_channel(1);
                if tx
                    .send(OverlapBandJob {
                        bytes,
                        band_slot: b as i32,
                        four_band: true,
                        use_int8,
                        ready_ev: b,
                        done_ev: b,
                        reply: rtx,
                    })
                    .is_err()
                {
                    candle_core::bail!("Qwen2BandOverlap 4band {b} worker send failed");
                }
                replies.push((b, rrx));
                Ok(true)
            };
        let launched = match run_col_bands(&mut on_ready) {
            Ok(ok) => ok,
            Err(e) => {
                drain_inflight(&mut replies);
                return Err(e);
            }
        };
        if !launched || replies.len() != QWEN_OVERLAP_COL_BANDS {
            drain_inflight(&mut replies);
            return Ok(false);
        }
        let mut all_ok = true;
        let mut iter = replies.into_iter();
        while let Some((b, rx)) = iter.next() {
            let band_ok = match rx.recv() {
                Ok(Ok(v)) => v,
                Ok(Err(e)) => {
                    for (rem_b, rem_rx) in iter {
                        let _ = rem_rx.recv();
                        unsafe {
                            let _ =
                                sys::cuStreamWaitEvent(compute_stream, self.band_done[rem_b], 0);
                        }
                    }
                    return Err(e);
                }
                Err(_) => {
                    for (rem_b, rem_rx) in iter {
                        let _ = rem_rx.recv();
                        unsafe {
                            let _ =
                                sys::cuStreamWaitEvent(compute_stream, self.band_done[rem_b], 0);
                        }
                    }
                    candle_core::bail!("Qwen2BandOverlap 4band {b} worker dropped");
                }
            };
            unsafe {
                let _ = sys::cuStreamWaitEvent(compute_stream, self.band_done[b], 0);
            }
            if !band_ok {
                all_ok = false;
                continue;
            }
            if all_ok
                && !unsafe {
                    self.dual_island_ar.add_4band_f16_raw(
                        band_bytes,
                        b as i32,
                        use_int8,
                        compute_stream,
                    )?
                }
            {
                all_ok = false;
            }
        }
        Ok(all_ok)
    }
}

/// This rank's rows of the embedding table; the other ranks' tokens come back through one all-reduce.
#[cfg(feature = "v100")]
struct EmbedShard {
    weight: Tensor,
    start: usize,
    all_reduce: mistralrs_quant::SumAllReduce,
}

#[cfg(feature = "v100")]
impl EmbedShard {
    fn forward(&self, input_ids: &Tensor) -> Result<Tensor> {
        let owned = crate::cuda::qwen4_exp::embed_shard(input_ids, &self.weight, self.start)?;
        self.all_reduce.sum_all_reduce(&owned)
    }
}

/// Set to `0` to keep the QSA/GDN output projections on all-reduce.
#[cfg(all(feature = "v100", feature = "nccl"))]
const V100_RS_OUT_PROJ_ENV: &str = "MISTRALRS_V100_RS_OUT_PROJ";

#[cfg(all(feature = "v100", feature = "nccl"))]
fn v100_rs_out_proj_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var(V100_RS_OUT_PROJ_ENV).as_deref() != Ok("0"))
}

impl GdnConfig for TextConfig {
    fn hidden_size(&self) -> usize {
        self.hidden_size
    }
    fn rms_norm_eps(&self) -> f64 {
        self.rms_norm_eps
    }
    fn linear_conv_kernel_dim(&self) -> usize {
        self.linear_conv_kernel_dim
    }
    fn linear_key_head_dim(&self) -> usize {
        self.linear_key_head_dim
    }
    fn linear_value_head_dim(&self) -> usize {
        self.linear_value_head_dim
    }
    fn linear_num_key_heads(&self) -> usize {
        self.linear_num_key_heads
    }
    fn linear_num_value_heads(&self) -> usize {
        self.linear_num_value_heads
    }
    fn quantization_config(&self) -> &Option<QuantizedConfig> {
        &self.quantization_config
    }
    fn v_head_layout(&self) -> GdnVHeadLayout {
        self.gdn_v_head_layout
    }
    fn output_gate_activation(&self) -> GdnGateActivation {
        self.output_gate_activation()
            .expect("output gate activation is validated at load")
    }
}

enum SharedExpertMlp {
    Standard(layers::Mlp),
    #[cfg(feature = "v100")]
    Asymmetric {
        gate: Arc<dyn QuantMethod>,
        up: Arc<dyn QuantMethod>,
        down: Arc<dyn QuantMethod>,
        act: crate::layers::Activation,
    },
}

impl SharedExpertMlp {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::Standard(mlp) => mlp.forward(xs),
            #[cfg(feature = "v100")]
            Self::Asymmetric {
                gate,
                up,
                down,
                act,
            } => {
                let g = gate.forward(xs)?;
                let u = up.forward(xs)?;
                let act_out = crate::ops::mul_and_act(&g, &u, *act)?;
                down.forward(&act_out)
            }
        }
    }

    #[cfg(feature = "v100")]
    fn weights(
        &self,
    ) -> (
        &Arc<dyn QuantMethod>,
        &Arc<dyn QuantMethod>,
        &Arc<dyn QuantMethod>,
    ) {
        match self {
            Self::Standard(mlp) => (&mlp.gate, &mlp.up, &mlp.down),
            Self::Asymmetric { gate, up, down, .. } => (gate, up, down),
        }
    }

    #[cfg(feature = "v100")]
    fn quantize_w8(&mut self) -> Result<()> {
        match self {
            Self::Standard(mlp) => {
                mlp.gate = mistralrs_quant::v100_quantize_linear_w8(mlp.gate.clone())?;
                mlp.up = mistralrs_quant::v100_quantize_linear_w8(mlp.up.clone())?;
                mlp.down = mistralrs_quant::v100_quantize_linear_w8(mlp.down.clone())?;
            }
            Self::Asymmetric { gate, up, down, .. } => {
                *gate = mistralrs_quant::v100_quantize_linear_w8(gate.clone())?;
                *up = mistralrs_quant::v100_quantize_linear_w8(up.clone())?;
                *down = mistralrs_quant::v100_quantize_linear_w8(down.clone())?;
            }
        }
        Ok(())
    }
}

#[cfg(feature = "v100")]
struct EpExperts {
    gate: Arc<dyn QuantMethod>,
    up: Arc<dyn QuantMethod>,
    down: Arc<dyn QuantMethod>,
    expert_base: usize,
}

#[cfg(feature = "v100")]
fn try_load_ep_nvfp4_experts(
    cfg: &TextConfig,
    vb: &ShardedVarBuilder,
    comm: &Arc<mistralrs_quant::Comm>,
    island_comm: Option<&Arc<mistralrs_quant::Comm>>,
    mode: Qwen4MoeMode,
) -> Result<Option<EpExperts>> {
    if mode == Qwen4MoeMode::TensorParallel || comm.world_size() != HTP8_WORLD {
        return Ok(None);
    }
    let Some(qcfg @ QuantizedConfig::ModelOpt { .. }) = &cfg.quantization_config else {
        return Ok(None);
    };
    if !matches!(
        cfg.hidden_act,
        crate::layers::Activation::Silu | crate::layers::Activation::Swish
    ) {
        return Ok(None);
    }
    let (expert_base, local_experts) =
        qwen4_expert_range(cfg.num_experts, comm.rank(), comm.world_size(), mode);
    let experts_vb = vb.pp("experts");
    let probe_vb = experts_vb.pp(expert_base).pp("gate_proj");
    if !matches!(
        qcfg.resolve_checkpoint(&probe_vb.prefix())?,
        Some(mistralrs_quant::CheckpointLinearSpec::Nvfp4(_))
    ) {
        return Ok(None);
    }
    let (row_shard, col_shard) = match mode {
        Qwen4MoeMode::HybridEp2Tp4 => {
            let Some(ic) = island_comm else {
                return Ok(None);
            };
            (
                mistralrs_quant::Shard::Simple {
                    dim: 0,
                    rank: ic.rank(),
                    world_size: ic.world_size(),
                },
                mistralrs_quant::Shard::Simple {
                    dim: 1,
                    rank: ic.rank(),
                    world_size: ic.world_size(),
                },
            )
        }
        Qwen4MoeMode::PureEp8 => (
            mistralrs_quant::Shard::default(),
            mistralrs_quant::Shard::default(),
        ),
        Qwen4MoeMode::TensorParallel => return Ok(None),
    };
    let load_proj = |in_dim: usize,
                     out_dim: usize,
                     name: &str,
                     shard: mistralrs_quant::Shard|
     -> Result<Arc<dyn QuantMethod>> {
        let layers = (expert_base..expert_base + local_experts)
            .map(|expert| {
                let pvb = experts_vb.pp(expert).pp(name);
                let Some(mistralrs_quant::CheckpointLinearSpec::Nvfp4(spec)) =
                    qcfg.resolve_checkpoint(&pvb.prefix())?
                else {
                    candle_core::bail!("EP checkpoint expert `{}` must be NVFP4", pvb.prefix());
                };
                mistralrs_quant::Nvfp4Layer::load(in_dim, out_dim, spec, false, shard, pvb)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Arc::new(mistralrs_quant::Nvfp4Layer::stack(layers)?))
    };
    Ok(Some(EpExperts {
        gate: load_proj(
            cfg.hidden_size,
            cfg.moe_intermediate_size,
            "gate_proj",
            row_shard,
        )?,
        up: load_proj(
            cfg.hidden_size,
            cfg.moe_intermediate_size,
            "up_proj",
            row_shard,
        )?,
        down: load_proj(
            cfg.moe_intermediate_size,
            cfg.hidden_size,
            "down_proj",
            col_shard,
        )?,
        expert_base,
    }))
}

#[cfg(feature = "v100")]
fn try_load_ep_fp8_experts(
    cfg: &TextConfig,
    vb: &ShardedVarBuilder,
    layer_device: &Device,
    comm: &Arc<mistralrs_quant::Comm>,
    island_comm: Option<&Arc<mistralrs_quant::Comm>>,
    mode: Qwen4MoeMode,
) -> Result<Option<EpExperts>> {
    const FP8_TILE_ALIGN: usize = 32;
    const FP8_BLOCK_SIZE: [usize; 2] = [128, 128];

    if mode == Qwen4MoeMode::TensorParallel
        || comm.world_size() != HTP8_WORLD
        || !crate::v100::enabled()
        || !layer_device.is_cuda()
    {
        return Ok(None);
    }
    let Some(qcfg) = &cfg.quantization_config else {
        return Ok(None);
    };
    if !matches!(
        cfg.hidden_act,
        crate::layers::Activation::Silu | crate::layers::Activation::Swish
    ) {
        return Ok(None);
    }
    let (tp_rank, tp_world) = match mode {
        Qwen4MoeMode::HybridEp2Tp4 => {
            let Some(ic) = island_comm else {
                return Ok(None);
            };
            (ic.rank(), ic.world_size())
        }
        Qwen4MoeMode::PureEp8 => (0, 1),
        Qwen4MoeMode::TensorParallel => return Ok(None),
    };
    if !cfg.hidden_size.is_multiple_of(FP8_TILE_ALIGN)
        || !cfg.moe_intermediate_size.is_multiple_of(tp_world)
        || !(cfg.moe_intermediate_size / tp_world).is_multiple_of(FP8_TILE_ALIGN)
    {
        return Ok(None);
    }
    let (expert_base, local_experts) =
        qwen4_expert_range(cfg.num_experts, comm.rank(), comm.world_size(), mode);
    let experts_vb = vb.pp("experts");
    let is_blockwise_fp8 = match qcfg {
        QuantizedConfig::Fp8 {
            weight_block_size: Some(block),
            ..
        } if block.as_slice() == FP8_BLOCK_SIZE => {
            experts_vb.contains_tensor("gate_up_proj.weight_scale_inv")
                || experts_vb.contains_tensor("gate_up_proj_scale_inv")
                || experts_vb
                    .pp(expert_base)
                    .pp("gate_proj")
                    .contains_tensor("weight_scale_inv")
                || experts_vb
                    .pp(expert_base)
                    .pp("gate_proj")
                    .contains_tensor("weight_scale")
        }
        QuantizedConfig::ModelOpt { .. } | QuantizedConfig::CompressedTensors { .. } => {
            let probe = if experts_vb.contains_tensor("gate_up_proj") {
                experts_vb.pp("gate_up_proj").prefix()
            } else {
                experts_vb.pp(expert_base).pp("gate_proj").prefix()
            };
            matches!(
                qcfg.resolve_checkpoint(&probe)?,
                Some(mistralrs_quant::CheckpointLinearSpec::Fp8(spec))
                    if spec.weight_scale
                        == mistralrs_quant::Fp8WeightScaleLayout::Block(FP8_BLOCK_SIZE)
            )
        }
        _ => false,
    };
    if !is_blockwise_fp8 {
        return Ok(None);
    }
    let loaded = mistralrs_quant::PreQuantizedExperts::new_ep_tp_fp8(
        cfg.hidden_size,
        cfg.moe_intermediate_size,
        expert_base,
        local_experts,
        cfg.num_experts,
        qcfg,
        vb.clone().set_device(layer_device.clone()),
        tp_rank,
        tp_world,
    )?;
    if loaded.fused_gate_proj.v100_nvfp4_experts().is_none() {
        return Ok(None);
    }
    Ok(Some(EpExperts {
        gate: loaded.fused_gate_proj,
        up: loaded.fused_up_proj,
        down: loaded.fused_down_proj,
        expert_base,
    }))
}

pub(super) struct SparseMoeBlock {
    gate: Linear,
    experts: Option<MoEExperts>,
    #[cfg(feature = "v100")]
    ep_experts: Option<EpExperts>,
    shared_expert: SharedExpertMlp,
    shared_expert_gate: Linear,
    num_experts_per_tok: usize,
    norm_topk_prob: bool,
    #[cfg(feature = "v100")]
    moe_all_reduce: Option<mistralrs_quant::SumAllReduce>,
    #[cfg(feature = "v100")]
    v100_front: Option<mistralrs_quant::V100MoeDecodeFront>,
    #[cfg(all(feature = "v100", feature = "nccl"))]
    dual_island_ar: Option<Arc<mistralrs_quant::DualIslandStreamComm>>,
    #[cfg(all(feature = "v100", feature = "nccl"))]
    overlap: Option<Arc<Qwen2BandOverlap>>,
}

#[cfg(feature = "v100")]
fn v100_moe_front(
    cfg: &TextConfig,
    gate: &Linear,
    shared: &SharedExpertMlp,
    shared_expert_gate: &Linear,
) -> Result<Option<mistralrs_quant::V100MoeDecodeFront>> {
    if !matches!(cfg.hidden_act, crate::layers::Activation::Silu) || gate.bias().is_some() {
        return Ok(None);
    }
    let plain = |layer: &Arc<dyn QuantMethod>| -> Result<Option<Tensor>> {
        if layer.has_bias() || layer.is_dynamic_lora_active() {
            return Ok(None);
        }
        if let Some((w, None)) = layer.unquant_weight_bias() {
            return Ok((w.dtype() == DType::F16).then_some(w));
        }
        if layer.name() == "v100-w8a16" {
            return Ok(Some(layer.dequantize_w()?.to_dtype(DType::F16)?));
        }
        Ok(None)
    };
    let (sg, su, sd) = shared.weights();
    let (Some(shared_gate), Some(shared_up), Some(shared_down)) =
        (plain(sg)?, plain(su)?, plain(sd)?)
    else {
        return Ok(None);
    };
    mistralrs_quant::V100MoeDecodeFront::new_with_shared_gate(
        gate.weight(),
        &shared_gate,
        &shared_up,
        &shared_down,
        shared_expert_gate.weight(),
    )
}

#[cfg(feature = "v100")]
struct MtpQ8ExpertWeightSource {
    cpu_experts_vb: ShardedVarBuilder,
    keys: mistralrs_quant::QuantizedExpertKeys,
    num_experts: usize,
    hidden_size: usize,
    moe_inter: usize,
}

#[cfg(feature = "v100")]
impl MtpQ8ExpertWeightSource {
    fn has_experts(&self) -> bool {
        self.cpu_experts_vb.tensor_shape("gate_up_proj").is_some()
            || crate::moe::ExpertProjNames::KNOWN.iter().any(|n| {
                self.cpu_experts_vb
                    .tensor_shape(&format!("0.{}.weight", n.gate))
                    .is_some()
            })
    }

    fn read_stacked(
        &self,
        proj: crate::moe::ExpertProj,
        shard: mistralrs_quant::Shard,
    ) -> Result<Tensor> {
        let e = self.num_experts;
        let inter = self.moe_inter;
        let h = self.hidden_size;
        let (rank, world) = match shard {
            mistralrs_quant::Shard::Simple {
                rank, world_size, ..
            } => (rank, world_size),
            _ => (0, 1),
        };
        if let Some(gu_shape) = self.cpu_experts_vb.tensor_shape("gate_up_proj") {
            let transposed = gu_shape.as_ref() == [e, h, 2 * inter];
            return match proj {
                crate::moe::ExpertProj::Gate | crate::moe::ExpertProj::Up => {
                    let inter_shard = inter / world;
                    let base = if matches!(proj, crate::moe::ExpertProj::Gate) {
                        0
                    } else {
                        inter
                    } + rank * inter_shard;
                    if transposed {
                        self.cpu_experts_vb
                            .get_with_hints(
                                (e, h, 2 * inter),
                                "gate_up_proj",
                                mistralrs_quant::Shard::Offset {
                                    dim: 2,
                                    offset: base,
                                    len: inter_shard,
                                },
                            )?
                            .transpose(1, 2)?
                            .contiguous()
                    } else {
                        self.cpu_experts_vb.get_with_hints(
                            (e, 2 * inter, h),
                            "gate_up_proj",
                            mistralrs_quant::Shard::Offset {
                                dim: 1,
                                offset: base,
                                len: inter_shard,
                            },
                        )
                    }
                }
                crate::moe::ExpertProj::Down => {
                    if transposed {
                        self.cpu_experts_vb
                            .get_with_hints(
                                (e, inter, h),
                                "down_proj",
                                crate::moe::shard(1, rank, world),
                            )?
                            .transpose(1, 2)?
                            .contiguous()
                    } else {
                        self.cpu_experts_vb.get_with_hints(
                            (e, h, inter),
                            "down_proj",
                            crate::moe::shard(2, rank, world),
                        )
                    }
                }
            };
        }
        let names = crate::moe::ExpertProjNames::KNOWN
            .into_iter()
            .find(|n| {
                self.cpu_experts_vb
                    .tensor_shape(&format!("0.{}.weight", n.gate))
                    .is_some()
            })
            .ok_or_else(|| candle_core::Error::msg("MTP expert checkpoint layout not found"))?;
        let name = proj.name_in(&names);
        let (shape, shard_dim) = match proj {
            crate::moe::ExpertProj::Gate | crate::moe::ExpertProj::Up => ((inter, h), 0),
            crate::moe::ExpertProj::Down => ((h, inter), 1),
        };
        let slabs = (0..e)
            .map(|idx| {
                self.cpu_experts_vb
                    .pp(idx.to_string())
                    .pp(name)
                    .get_with_hints(shape, "weight", crate::moe::shard(shard_dim, rank, world))
            })
            .collect::<Result<Vec<_>>>()?;
        Tensor::stack(&slabs, 0)
    }
}

#[cfg(feature = "v100")]
const MTP_EXPERTS_ENV: &str = "MISTRALRS_V100_MTP_EXPERTS";

#[cfg(feature = "v100")]
fn mtp_experts_use_q8() -> bool {
    std::env::var(MTP_EXPERTS_ENV)
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("q8") || v.eq_ignore_ascii_case("q8_0"))
}

#[cfg(feature = "v100")]
impl mistralrs_quant::QuantizedWeightSource for MtpQ8ExpertWeightSource {
    fn contains(&self, name: &str) -> bool {
        if !self.has_experts() {
            return false;
        }
        name == format!("{}.weight", self.keys.gate)
            || name == format!("{}.weight", self.keys.up)
            || name == format!("{}.weight", self.keys.down)
    }

    fn load_linear(
        &self,
        key: &str,
        device: &Device,
        shard: mistralrs_quant::Shard,
    ) -> Result<Option<Arc<dyn QuantMethod>>> {
        let proj = if key == self.keys.gate {
            crate::moe::ExpertProj::Gate
        } else if key == self.keys.up {
            crate::moe::ExpertProj::Up
        } else if key == self.keys.down {
            crate::moe::ExpertProj::Down
        } else {
            return Ok(None);
        };
        let w = self.read_stacked(proj, shard)?;
        if !mtp_experts_use_q8() && device.is_cuda() {
            let layer = mistralrs_quant::Nvfp4Layer::quantize_experts_onto(&w, device)?;
            return Ok(Some(Arc::new(layer)));
        }
        let qt = candle_core::quantized::QTensor::quantize_onto(
            &w,
            candle_core::quantized::GgmlDType::Q8_0,
            device,
        )?;
        Ok(Some(Arc::new(mistralrs_quant::GgufMatMul::new(
            mistralrs_quant::QuantMethodConfig::Gguf {
                q_weight: Arc::new(qt),
                b: None,
            },
        )?)))
    }

    fn load_optional_tensor(&self, _name: &str, _device: &Device) -> Result<Option<Tensor>> {
        Ok(None)
    }

    fn shard_alignment(&self, _key: &str) -> Result<usize> {
        Ok(candle_core::quantized::GgmlDType::Q8_0.block_size())
    }

    fn pack_factor(&self, dtype: DType) -> Result<usize> {
        Ok(mistralrs_quant::IsqType::Q8_0.pack_factor(dtype))
    }

    fn pack_factor_for(&self, _key: &str, dtype: DType) -> Result<Option<usize>> {
        Ok(Some(mistralrs_quant::IsqType::Q8_0.pack_factor(dtype)))
    }
}

/// Under tensor parallelism the routed and shared experts each end in an all-reduce; leaving both as
/// per-rank partial sums lets the block reduce once.
#[cfg(feature = "v100")]
fn defer_moe_all_reduce(
    cfg: &TextConfig,
    vb: &ShardedVarBuilder,
    comm: &Arc<mistralrs_quant::Comm>,
    experts: &mut MoEExperts,
    shared_expert: &mut layers::Mlp,
) -> Result<Option<mistralrs_quant::SumAllReduce>> {
    if comm.world_size() == 1 || !experts.defer_all_reduce() {
        return Ok(None);
    }
    shared_expert.down = mistralrs_quant::ColumnParallelLayer::new_with_shard(
        cfg.shared_expert_intermediate_size,
        cfg.hidden_size,
        &cfg.quantization_config,
        false,
        comm,
        mistralrs_quant::Shard::Simple {
            dim: 1,
            rank: comm.rank(),
            world_size: comm.world_size(),
        },
        vb.pp("shared_expert").pp("down_proj"),
    )?;
    Ok(Some(mistralrs_quant::SumAllReduce::new(comm)))
}

fn linear_forward(linear: &Linear, xs: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "v100")]
    if let Some(out) = mistralrs_quant::v100_dense_gemv(xs, linear.weight(), linear.bias())? {
        return Ok(out);
    }
    linear.forward(xs)
}

/// A mixer's `(block input, injection logits)`; with `rows` the residual is split by tokens, so `xn` and the
/// injection logits are this rank's rows while the block input covers every token of `(batch, seq_len)`.
#[cfg(all(feature = "v100", feature = "nccl"))]
fn mix_inject_rows(
    mixer: &GatedResidual,
    xn: &Tensor,
    rows: Option<V100Rows<'_>>,
    (batch, seq_len): (usize, usize),
) -> Result<(Tensor, Tensor)> {
    let Some(rows) = rows else {
        return mixer.mix_inject(xn);
    };
    let (h, inject) = mixer.v100_mix_inject_rows(xn, rows)?;
    Ok((h.reshape((batch, seq_len, ()))?, inject))
}

impl SparseMoeBlock {
    #[cfg(feature = "v100")]
    pub(super) fn new_mtp_w8(
        cfg: &TextConfig,
        vb: ShardedVarBuilder,
        layer_device: Device,
        loading_isq: bool,
        comm: &Arc<mistralrs_quant::Comm>,
    ) -> Result<Self> {
        let experts_vb = if !loading_isq
            && vb.weight_source().is_none()
            && cfg.quantization_config.is_none()
            && mistralrs_quant::get_immediate_isq().is_none()
            && mistralrs_quant::v100_w8_enabled()
            && layer_device.is_cuda()
        {
            let exp = vb.pp("experts");
            let source = MtpQ8ExpertWeightSource {
                cpu_experts_vb: exp.clone().set_device(Device::Cpu),
                keys: mistralrs_quant::QuantizedExpertKeys::new(&exp.prefix()),
                num_experts: cfg.num_experts,
                hidden_size: cfg.hidden_size,
                moe_inter: cfg.moe_intermediate_size,
            };
            if source.has_experts() {
                vb.clone().with_weight_source(Arc::new(source))
            } else {
                vb.clone()
            }
        } else {
            vb.clone()
        };
        Self::new_inner(
            cfg,
            vb,
            experts_vb,
            layer_device,
            loading_isq,
            comm,
            None,
            #[cfg(all(feature = "v100", feature = "nccl"))]
            None,
            #[cfg(all(feature = "v100", feature = "nccl"))]
            None,
        )
    }

    pub(super) fn new(
        cfg: &TextConfig,
        vb: ShardedVarBuilder,
        layer_device: Device,
        loading_isq: bool,
        comm: &Arc<mistralrs_quant::Comm>,
    ) -> Result<Self> {
        let experts_vb = vb.clone();
        Self::new_inner(
            cfg,
            vb,
            experts_vb,
            layer_device,
            loading_isq,
            comm,
            #[cfg(feature = "v100")]
            None,
            #[cfg(all(feature = "v100", feature = "nccl"))]
            None,
            #[cfg(all(feature = "v100", feature = "nccl"))]
            None,
        )
    }

    #[cfg(feature = "v100")]
    #[allow(clippy::too_many_arguments)]
    fn new_hierarchical(
        cfg: &TextConfig,
        vb: ShardedVarBuilder,
        layer_device: Device,
        loading_isq: bool,
        comm: &Arc<mistralrs_quant::Comm>,
        island_comm: Option<&Arc<mistralrs_quant::Comm>>,
        #[cfg(feature = "nccl")] dual_island_ar: Option<Arc<mistralrs_quant::DualIslandStreamComm>>,
        #[cfg(feature = "nccl")] overlap: Option<Arc<Qwen2BandOverlap>>,
    ) -> Result<Self> {
        let experts_vb = vb.clone();
        Self::new_inner(
            cfg,
            vb,
            experts_vb,
            layer_device,
            loading_isq,
            comm,
            island_comm,
            #[cfg(feature = "nccl")]
            dual_island_ar,
            #[cfg(feature = "nccl")]
            overlap,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_inner(
        cfg: &TextConfig,
        vb: ShardedVarBuilder,
        experts_vb: ShardedVarBuilder,
        layer_device: Device,
        loading_isq: bool,
        comm: &Arc<mistralrs_quant::Comm>,
        #[cfg(feature = "v100")] island_comm: Option<&Arc<mistralrs_quant::Comm>>,
        #[cfg(all(feature = "v100", feature = "nccl"))] dual_island_ar: Option<
            Arc<mistralrs_quant::DualIslandStreamComm>,
        >,
        #[cfg(all(feature = "v100", feature = "nccl"))] overlap: Option<Arc<Qwen2BandOverlap>>,
    ) -> Result<Self> {
        let gate = layers::linear_no_bias(
            cfg.hidden_size,
            cfg.num_experts,
            vb.pp("gate").set_device(layer_device.clone()),
        )?;
        #[cfg(feature = "v100")]
        let htp8 = hierarchical_tp8_enabled() && comm.world_size() == HTP8_WORLD;
        #[cfg(feature = "v100")]
        let ep_experts = if htp8 && island_comm.is_some() {
            let mode = qwen4_moe_mode(comm.world_size());
            match try_load_ep_nvfp4_experts(cfg, &experts_vb, comm, island_comm, mode)? {
                Some(ep) => Some(ep),
                None => try_load_ep_fp8_experts(
                    cfg,
                    &experts_vb,
                    &layer_device,
                    comm,
                    island_comm,
                    mode,
                )?,
            }
        } else {
            None
        };
        #[cfg(feature = "v100")]
        let has_ep = ep_experts.is_some();
        #[cfg(not(feature = "v100"))]
        let has_ep = false;
        let experts = if has_ep {
            None
        } else {
            Some(MoEExperts::new(
                &MoEExpertsConfig {
                    num_experts: cfg.num_experts,
                    num_experts_per_tok: cfg.num_experts_per_tok,
                    hidden_size: cfg.hidden_size,
                    moe_intermediate_size: cfg.moe_intermediate_size,
                    expert_proj_names: crate::moe::ExpertProjNames::DEFAULT,
                },
                experts_vb,
                layer_device.clone(),
                comm,
                loading_isq,
                &cfg.quantization_config,
                cfg.hidden_act,
            )?)
        };
        let shared_expert_gate = Linear::new(
            vb.pp("shared_expert_gate")
                .get((1, cfg.hidden_size), "weight")?
                .to_device(&layer_device)?,
            None,
        );
        #[cfg(feature = "v100")]
        let (experts, mut shared_expert, moe_all_reduce) = if htp8 && has_ep {
            // Asymmetric 384+256 shared_expert sharding (0B padding) with deferred dual-island reduce.
            let (offset, len) = qwen4_shared_expert_shard(
                cfg.shared_expert_intermediate_size,
                comm.rank(),
                comm.world_size(),
                true,
            );
            let se_vb = vb.pp("shared_expert");
            let row_shard = mistralrs_quant::Shard::Offset {
                dim: 0,
                offset,
                len,
            };
            let col_shard = mistralrs_quant::Shard::Offset {
                dim: 1,
                offset,
                len,
            };
            let se_gate = mistralrs_quant::ColumnParallelLayer::new_with_shard(
                cfg.hidden_size,
                cfg.shared_expert_intermediate_size,
                &cfg.quantization_config,
                false,
                comm,
                row_shard,
                se_vb.pp("gate_proj"),
            )?;
            let se_up = mistralrs_quant::ColumnParallelLayer::new_with_shard(
                cfg.hidden_size,
                cfg.shared_expert_intermediate_size,
                &cfg.quantization_config,
                false,
                comm,
                row_shard,
                se_vb.pp("up_proj"),
            )?;
            let se_down = mistralrs_quant::ColumnParallelLayer::new_with_shard(
                cfg.shared_expert_intermediate_size,
                cfg.hidden_size,
                &cfg.quantization_config,
                false,
                comm,
                col_shard,
                se_vb.pp("down_proj"),
            )?;
            (
                experts,
                SharedExpertMlp::Asymmetric {
                    gate: se_gate,
                    up: se_up,
                    down: se_down,
                    act: cfg.hidden_act,
                },
                Some(mistralrs_quant::SumAllReduce::new(comm)),
            )
        } else {
            let mut std_shared = layers::Mlp::new(
                vb.pp("shared_expert"),
                cfg.hidden_size,
                cfg.shared_expert_intermediate_size,
                &cfg.quantization_config,
                cfg.hidden_act,
                comm,
            )?;
            let mut experts = experts;
            let ar = match experts.as_mut() {
                Some(e) => defer_moe_all_reduce(cfg, &vb, comm, e, &mut std_shared)?,
                None => None,
            };
            (experts, SharedExpertMlp::Standard(std_shared), ar)
        };
        #[cfg(not(feature = "v100"))]
        let shared_expert = SharedExpertMlp::Standard(layers::Mlp::new(
            vb.pp("shared_expert"),
            cfg.hidden_size,
            cfg.shared_expert_intermediate_size,
            &cfg.quantization_config,
            cfg.hidden_act,
            comm,
        )?);
        #[cfg(feature = "v100")]
        let v100_front = if comm.world_size() == 1 || moe_all_reduce.is_some() {
            v100_moe_front(cfg, &gate, &shared_expert, &shared_expert_gate)?
        } else {
            None
        };
        #[cfg(feature = "v100")]
        if !loading_isq && mistralrs_quant::get_immediate_isq().is_none() && layer_device.is_cuda()
        {
            shared_expert.quantize_w8()?;
        }
        Ok(Self {
            gate,
            experts,
            #[cfg(feature = "v100")]
            ep_experts,
            shared_expert,
            shared_expert_gate,
            num_experts_per_tok: cfg.num_experts_per_tok,
            norm_topk_prob: cfg.norm_topk_prob,
            #[cfg(feature = "v100")]
            moe_all_reduce,
            #[cfg(feature = "v100")]
            v100_front,
            #[cfg(all(feature = "v100", feature = "nccl"))]
            dual_island_ar,
            #[cfg(all(feature = "v100", feature = "nccl"))]
            overlap,
        })
    }

    #[cfg(feature = "v100")]
    pub(super) fn should_overlap(&self, tokens: usize) -> bool {
        #[cfg(feature = "nccl")]
        {
            self.overlap.is_some()
                && self.moe_all_reduce.is_some()
                && (QWEN_OVERLAP_MIN_ROWS..=QWEN_OVERLAP_MAX_ROWS).contains(&tokens)
        }
        #[cfg(not(feature = "nccl"))]
        {
            let _ = tokens;
            false
        }
    }

    fn router_topk(&self, router_logits: &Tensor) -> Result<crate::ops::TopKOutput> {
        crate::ops::moe_router_topk(
            router_logits,
            crate::ops::MoeRouterTopKConfig {
                top_k: self.num_experts_per_tok,
                score_function: crate::ops::MoeRouterScoreFunction::Softmax,
                selected_weight: crate::ops::MoeRouterSelectedWeight::Score,
                renormalize: self.norm_topk_prob,
                norm_min: 0.0,
                output_scale: ROUTER_OUTPUT_SCALE,
                logit_clip: None,
            },
            None,
            None,
        )
    }

    #[cfg(feature = "v100")]
    fn v100_experts_with_shared(
        &self,
        xs: &Tensor,
        topk_weights: &Tensor,
        topk_ids: &Tensor,
        shared: &mistralrs_quant::V100SharedExpert<'_>,
    ) -> Result<Option<Tensor>> {
        if let Some(ep) = &self.ep_experts {
            let (b_size, seq_len, hidden) = xs.dims3()?;
            let xs_flat = xs.reshape((b_size * seq_len, hidden))?;
            return mistralrs_quant::V100MoeDecodeFront::moe_forward_ep(
                &*ep.gate,
                &*ep.up,
                &*ep.down,
                &xs_flat,
                topk_ids,
                topk_weights,
                Some(shared),
                ep.expert_base,
            )?
            .map(|ys| ys.reshape((b_size, seq_len, hidden)))
            .transpose();
        }
        match &self.experts {
            Some(experts) => experts.v100_forward_with_shared(xs, topk_weights, topk_ids, shared),
            None => Ok(None),
        }
    }

    #[cfg(feature = "v100")]
    fn v100_decode(&self, xs: &Tensor) -> Result<Option<Tensor>> {
        let Some(front_exec) = &self.v100_front else {
            return Ok(None);
        };
        let hidden_dim = xs.dim(candle_core::D::Minus1)?;
        let xs_flat = xs.reshape(((), hidden_dim))?;
        let Some(front) = front_exec.forward(
            &xs_flat,
            self.num_experts_per_tok,
            self.norm_topk_prob,
            ROUTER_OUTPUT_SCALE,
        )?
        else {
            return Ok(None);
        };
        let shared = mistralrs_quant::V100SharedExpert {
            out: &front.shared_out,
            gate_weight: self.shared_expert_gate.weight(),
            precomputed_gate: front.shared_gate.as_ref(),
        };
        self.v100_experts_with_shared(xs, &front.weights, &front.ids, &shared)
    }

    #[cfg(feature = "v100")]
    fn v100_decode_acc_buf(
        &self,
        xs: &Tensor,
        distributed_ar: bool,
    ) -> Result<Option<(Tensor, Tensor, Tensor)>> {
        if distributed_ar && self.moe_all_reduce.is_none() {
            return Ok(None);
        }
        let Some(front_exec) = &self.v100_front else {
            return Ok(None);
        };
        let (b_size, seq_len, hidden_dim) = xs.dims3()?;
        let tokens = b_size * seq_len;
        let xs_flat = xs.reshape((tokens, hidden_dim))?;
        let Some(front) = front_exec.forward(
            &xs_flat,
            self.num_experts_per_tok,
            self.norm_topk_prob,
            ROUTER_OUTPUT_SCALE,
        )?
        else {
            return Ok(None);
        };
        let shared = mistralrs_quant::V100SharedExpert {
            out: &front.shared_out,
            gate_weight: self.shared_expert_gate.weight(),
            precomputed_gate: front.shared_gate.as_ref(),
        };
        let acc_out = if let Some(ep) = &self.ep_experts {
            mistralrs_quant::V100MoeDecodeFront::moe_forward_ep_acc_buf(
                &*ep.gate,
                &*ep.up,
                &*ep.down,
                &xs_flat,
                &front.ids,
                &front.weights,
                Some(&shared),
                ep.expert_base,
            )?
        } else if let Some(experts) = &self.experts {
            experts.v100_forward_acc_buf_with_shared(
                xs,
                &front.weights,
                &front.ids,
                Some(&shared),
            )?
        } else {
            None
        };
        let Some((acc_buf, sg_opt)) = acc_out else {
            return Ok(None);
        };
        let shared_gate = match sg_opt {
            Some(sg) => sg,
            None => {
                let sg_logit = linear_forward(&self.shared_expert_gate, &xs_flat)?;
                candle_nn::ops::sigmoid(&sg_logit)?
                    .to_dtype(DType::F32)?
                    .reshape((tokens,))?
            }
        };
        Ok(Some((acc_buf, front.shared_out, shared_gate)))
    }

    pub(super) fn add_residual_tensors(&self, uvb: &UnVarBuilder) {
        uvb.pp("gate")
            .add_tensor("weight", self.gate.weight().clone());
        uvb.pp("shared_expert_gate")
            .add_tensor("weight", self.shared_expert_gate.weight().clone());
    }

    #[cfg(all(feature = "v100", feature = "nccl"))]
    fn forward_ep_4band_common(
        &self,
        xs: &Tensor,
        overlap: &Qwen2BandOverlap,
    ) -> Result<
        Option<(
            usize,
            usize,
            candle_core::cuda::cudarc::driver::sys::CUstream,
        )>,
    > {
        if qwen_force_2band_overlap() {
            return Ok(None);
        }
        let Some(ep) = &self.ep_experts else {
            return Ok(None);
        };
        let (b_size, seq_len, hidden) = xs.dims3()?;
        let total_rows = b_size * seq_len;
        if !qwen_overlap_hidden_supported(hidden)
            || !(QWEN_OVERLAP_MIN_ROWS..=QWEN_OVERLAP_MAX_ROWS).contains(&total_rows)
            || xs.dtype() != DType::F16
            || !xs.device().is_cuda()
        {
            return Ok(None);
        }
        let band_cols = hidden / QWEN_OVERLAP_COL_BANDS;
        let band_bytes = total_rows * band_cols * DType::F16.size_in_bytes();
        if !overlap.dual_island_ar.supports_4band_bytes(band_bytes) {
            return Ok(None);
        }
        let xs_flat = xs.reshape((total_rows, hidden))?;
        let (router_logits, shared_out, merged_sg) = if let Some(front_exec) = &self.v100_front {
            if let Some((rl, so, sg)) = front_exec.forward_prefill_merged(&xs_flat)? {
                (rl, so.reshape((total_rows, hidden))?, Some(sg))
            } else {
                (
                    linear_forward(&self.gate, &xs_flat)?,
                    self.shared_expert
                        .forward(xs)?
                        .reshape((total_rows, hidden))?,
                    None,
                )
            }
        } else {
            (
                linear_forward(&self.gate, &xs_flat)?,
                self.shared_expert
                    .forward(xs)?
                    .reshape((total_rows, hidden))?,
                None,
            )
        };
        let topk = self.router_topk(&router_logits)?;
        let shared = mistralrs_quant::V100SharedExpert {
            out: &shared_out,
            gate_weight: self.shared_expert_gate.weight(),
            precomputed_gate: merged_sg.as_ref(),
        };
        let stream = xs.device().as_cuda_device()?.cuda_stream().cu_stream();
        let ok = overlap.overlap_four_col_bands_inner(
            total_rows,
            hidden,
            |on_ready| {
                mistralrs_quant::V100MoeDecodeFront::moe_prefill_ep_col_bands(
                    &*ep.gate,
                    &*ep.up,
                    &*ep.down,
                    &xs_flat,
                    &topk.indices,
                    &topk.values,
                    Some(&shared),
                    ep.expert_base,
                    QWEN_OVERLAP_COL_BANDS,
                    |b, ptr, bytes, st| on_ready(b, ptr, bytes, st),
                )
            },
            stream,
        )?;
        Ok(ok.then_some((total_rows, band_cols, stream)))
    }

    #[cfg(feature = "v100")]
    pub(super) fn forward_partial(&self, xs: &Tensor) -> Result<Option<Tensor>> {
        if self.moe_all_reduce.is_none() {
            return Ok(None);
        }
        self.forward_reduced(xs, Ok).map(Some)
    }

    pub(super) fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        let (batch, rows, _) = xs.dims3()?;
        #[cfg(feature = "cuda")]
        let phase_timer = if xs.device().is_cuda() {
            CudaPhaseTimer::start(&xs.device().as_cuda_device()?.cuda_stream())?
        } else {
            None
        };
        #[cfg(all(feature = "v100", feature = "nccl"))]
        if let (Some(overlap), Some(_)) = (&self.overlap, &self.moe_all_reduce) {
            if let Some((total_rows, band_cols, stream)) =
                self.forward_ep_4band_common(xs, overlap)?
            {
                let hidden = band_cols * QWEN_OVERLAP_COL_BANDS;
                let out = unsafe { Tensor::empty((batch, rows, hidden), DType::F16, xs.device())? };
                let out_ptr = crate::cuda::qwen4_exp::dev_ptr(&out)?;
                if unsafe {
                    overlap
                        .dual_island_ar
                        .repack_4band_col_ag_f16_raw(out_ptr, total_rows, band_cols, stream)?
                } {
                    mistralrs_quant::v100_retain_capture_tensors([xs, &out])?;
                    if let Some(timer) = phase_timer {
                        timer.finish("qwen_moe_overlap_4band", batch, rows)?;
                    }
                    return Ok(out);
                }
            }
            if let Some(output) =
                overlap.overlap_two_bands(xs, |band_x| self.forward_reduced_inner(band_x, Ok))?
            {
                if let Some(timer) = phase_timer {
                    timer.finish("qwen_moe_overlap_2band", batch, rows)?;
                }
                return Ok(output);
            }
        }
        #[cfg(feature = "v100")]
        let output = self.forward_reduced(xs, |out| match &self.moe_all_reduce {
            Some(all_reduce) => all_reduce.sum_all_reduce(&out),
            None => Ok(out),
        })?;
        #[cfg(feature = "cuda")]
        if let Some(timer) = phase_timer {
            timer.finish("qwen_moe_allreduce", batch, rows)?;
        }
        #[cfg(feature = "v100")]
        return Ok(output);
        #[cfg(not(feature = "v100"))]
        self.forward_reduced(xs, Ok)
    }

    #[cfg(all(feature = "v100", feature = "nccl"))]
    pub(super) fn can_p2p_rs_combine(&self) -> bool {
        self.dual_island_ar.is_none() && self.moe_all_reduce.is_some()
    }

    /// With the residual split by tokens: this rank's rows of the block output, summed over the ranks.
    #[cfg(all(feature = "v100", feature = "nccl"))]
    pub(super) fn forward_rows(&self, xs: &Tensor, rows: V100Rows<'_>) -> Result<Tensor> {
        let (batch, row_count, hidden) = xs.dims3()?;
        let total_rows = batch * row_count;
        #[cfg(feature = "cuda")]
        let phase_timer = if xs.device().is_cuda() {
            CudaPhaseTimer::start(&xs.device().as_cuda_device()?.cuda_stream())?
        } else {
            None
        };
        if let Some(ar) = &self.dual_island_ar {
            if let Some(overlap) = &self.overlap {
                if let Some((total_rows, band_cols, stream)) =
                    self.forward_ep_4band_common(xs, overlap)?
                {
                    let out =
                        unsafe { Tensor::empty((rows.len(), hidden), DType::F16, xs.device())? };
                    let out_ptr = crate::cuda::qwen4_exp::dev_ptr(&out)?;
                    if unsafe {
                        ar.repack_4band_col_rs_f16_raw(
                            out_ptr,
                            total_rows,
                            band_cols,
                            rows.start(),
                            rows.len(),
                            stream,
                        )?
                    } {
                        mistralrs_quant::v100_retain_capture_tensors([xs, &out])?;
                        #[cfg(feature = "cuda")]
                        if let Some(timer) = phase_timer {
                            timer.finish("qwen_moe_overlap_4band_rs", batch, row_count)?;
                        }
                        return Ok(out);
                    }
                }
                if let Some(out) =
                    overlap.overlap_two_bands_rs(xs, rows.start(), rows.len(), |band_x| {
                        self.forward_reduced_inner(band_x, Ok)
                    })?
                {
                    #[cfg(feature = "cuda")]
                    if let Some(timer) = phase_timer {
                        timer.finish("qwen_moe_overlap_2band_rs", batch, row_count)?;
                    }
                    return Ok(out);
                }
            }
            if self.moe_all_reduce.is_some() && xs.dtype() == DType::F16 && xs.device().is_cuda() {
                let mut partial = self.forward_reduced_inner(xs, Ok)?.contiguous()?;
                if !crate::cuda::qwen4_exp::dev_ptr(&partial)?
                    .is_multiple_of(QWEN_OVERLAP_ALIGN_BYTES)
                {
                    partial = partial.copy()?;
                }
                let out = unsafe { Tensor::empty((rows.len(), hidden), DType::F16, xs.device())? };
                let stream = partial.device().as_cuda_device()?.cuda_stream().cu_stream();
                let ok = unsafe {
                    ar.reduce_scatter_single_f16_raw(
                        crate::cuda::qwen4_exp::dev_ptr(&partial)?,
                        crate::cuda::qwen4_exp::dev_ptr(&out)?,
                        total_rows,
                        hidden,
                        rows.start(),
                        rows.len(),
                        stream,
                    )?
                };
                if ok {
                    #[cfg(feature = "cuda")]
                    if let Some(timer) = phase_timer {
                        timer.finish("qwen_moe_reduce_scatter", batch, row_count)?;
                    }
                    return Ok(out);
                }
            }
        }
        let output = self.forward_reduced(xs, |out| match &self.moe_all_reduce {
            Some(all_reduce) if self.dual_island_ar.is_some() => {
                rows.narrow(&all_reduce.sum_all_reduce(&out)?)
            }
            Some(_) => rows.reduce_scatter(&out),
            None => rows.narrow(&out),
        })?;
        #[cfg(feature = "cuda")]
        if let Some(timer) = phase_timer {
            timer.finish("qwen_moe_reduce_scatter", batch, row_count)?;
        }
        Ok(output)
    }

    /// The block output, with `reduce` finishing the per-rank partial sum when the all-reduce was deferred.
    fn forward_reduced(
        &self,
        xs: &Tensor,
        reduce: impl Fn(Tensor) -> Result<Tensor>,
    ) -> Result<Tensor> {
        let (batch, rows, _) = xs.dims3()?;
        #[cfg(feature = "cuda")]
        let phase_timer = if xs.device().is_cuda() {
            CudaPhaseTimer::start(&xs.device().as_cuda_device()?.cuda_stream())?
        } else {
            None
        };
        let output = self.forward_reduced_inner(xs, reduce)?;
        #[cfg(feature = "cuda")]
        if let Some(timer) = phase_timer {
            timer.finish("qwen_moe", batch, rows)?;
        }
        Ok(output)
    }

    fn forward_reduced_inner(
        &self,
        xs: &Tensor,
        reduce: impl Fn(Tensor) -> Result<Tensor>,
    ) -> Result<Tensor> {
        #[cfg(feature = "v100")]
        if let Some(out) = self.v100_decode(xs)? {
            return reduce(out);
        }
        let (b_size, seq_len, hidden_dim) = xs.dims3()?;
        let xs_flat = xs.reshape(((), hidden_dim))?;
        #[cfg(feature = "v100")]
        let (router_logits, shared_out, merged_shared_gate) =
            if let Some(front_exec) = &self.v100_front {
                if let Some((rl, so, sg)) = front_exec.forward_prefill_merged(&xs_flat)? {
                    (rl, so.reshape((b_size, seq_len, hidden_dim))?, Some(sg))
                } else {
                    (
                        linear_forward(&self.gate, &xs_flat)?,
                        self.shared_expert.forward(xs)?,
                        None,
                    )
                }
            } else {
                (
                    linear_forward(&self.gate, &xs_flat)?,
                    self.shared_expert.forward(xs)?,
                    None,
                )
            };
        #[cfg(not(feature = "v100"))]
        let (router_logits, shared_out) = (
            linear_forward(&self.gate, &xs_flat)?,
            self.shared_expert.forward(xs)?,
        );
        let topk = self.router_topk(&router_logits)?;
        #[cfg(feature = "v100")]
        {
            let shared_rows = shared_out.reshape(((), hidden_dim))?;
            let shared = mistralrs_quant::V100SharedExpert {
                out: &shared_rows,
                gate_weight: self.shared_expert_gate.weight(),
                precomputed_gate: merged_shared_gate.as_ref(),
            };
            if let Some(out) =
                self.v100_experts_with_shared(xs, &topk.values, &topk.indices, &shared)?
            {
                return reduce(out);
            }
        }
        let experts = self
            .experts
            .as_ref()
            .ok_or_else(|| candle_core::Error::msg("EP NVFP4 MoE fallback unavailable"))?;
        let y = experts
            .forward(xs, topk.values, &topk.indices)?
            .reshape((b_size, seq_len, hidden_dim))?;
        #[cfg(feature = "v100")]
        let shared_gate = match merged_shared_gate {
            Some(sg) => sg.to_dtype(xs.dtype())?.reshape((b_size, seq_len, 1))?,
            None => {
                let sg_logit = linear_forward(&self.shared_expert_gate, &xs_flat)?;
                candle_nn::ops::sigmoid(&sg_logit)?.reshape((b_size, seq_len, 1))?
            }
        };
        #[cfg(not(feature = "v100"))]
        let shared_gate = {
            let shared_gate_logit = linear_forward(&self.shared_expert_gate, &xs_flat)?;
            candle_nn::ops::sigmoid(&shared_gate_logit)?.reshape((b_size, seq_len, 1))?
        };
        reduce((y + shared_out.broadcast_mul(&shared_gate)?)?)
    }
}

enum Mixer {
    Attention(QsaAttention),
    Linear(GatedDeltaNet),
}

struct DecoderLayer {
    mixer: Mixer,
    ple: Option<PleLayer>,
    attn_hc: GatedResidual,
    mlp_hc: GatedResidual,
    moe: SparseMoeBlock,
}

/// Recurrent-pool layer index that holds the PLE state (one past the decoder layers).
fn ple_state_layer(cfg: &TextConfig) -> usize {
    cfg.num_hidden_layers
}

#[cfg(feature = "v100")]
struct LmHeadShard {
    all_reduce: mistralrs_quant::SumAllReduce,
    peers: Option<mistralrs_quant::V100GatherPeers>,
    rank: usize,
    world_size: usize,
    local_vocab: usize,
}

#[cfg(feature = "v100")]
struct GdnFastRingLayer {
    conv_ring: Tensor,
    rec_ring: Tensor,
    zero_snap: Option<crate::v100::qwen4_spec::GdnZeroSnapStash>,
    num_k_heads: usize,
    num_v_heads: usize,
    conv_dim: usize,
    conv_width: usize,
    tiled_v_heads: bool,
}

#[cfg(feature = "v100")]
struct GdnFastRingState {
    capacity: usize,
    lanes: usize,
    max_v_heads: usize,
    zero_snap_max_rows: usize,
    last_zero_snap_rows: u32,
    owners: Vec<Option<usize>>,
    ahead: Vec<bool>,
    cursors: HashMap<candle_core::DeviceLocation, (Device, Tensor)>,
    layers: HashMap<usize, GdnFastRingLayer>,
    replay_tables:
        HashMap<candle_core::DeviceLocation, crate::v100::qwen4_spec::GdnReplayBatchTable>,
}

#[cfg(feature = "v100")]
impl GdnFastRingState {
    fn can_zero_snap(&self, batch: usize, seq_len: usize) -> bool {
        crate::v100::qwen4_spec::gdn_zero_snap_enabled()
            && seq_len > 1
            && seq_len <= self.zero_snap_max_rows
            && batch.saturating_mul(self.max_v_heads) <= GDN_ZERO_SNAP_MAX_BATCH_HEADS
            && !self.replay_tables.is_empty()
    }

    fn rebuild_replay_tables(&mut self, dtype: DType) -> Result<()> {
        self.replay_tables.clear();
        if !crate::v100::qwen4_spec::gdn_zero_snap_enabled() || self.zero_snap_max_rows == 0 {
            return Ok(());
        }
        let mut by_loc: HashMap<candle_core::DeviceLocation, (Device, Vec<usize>)> = HashMap::new();
        for (&idx, layer) in &self.layers {
            if layer.zero_snap.is_none() {
                return Ok(());
            }
            let dev = layer.rec_ring.device();
            by_loc
                .entry(dev.location())
                .or_insert_with(|| (dev.clone(), Vec::new()))
                .1
                .push(idx);
        }
        for (loc, (dev, mut indices)) in by_loc {
            indices.sort_unstable();
            let specs = indices
                .iter()
                .map(|idx| {
                    let l = &self.layers[idx];
                    crate::v100::qwen4_spec::GdnReplayLayerSpec {
                        rec_ring: &l.rec_ring,
                        stash: l.zero_snap.as_ref().expect("checked above"),
                        num_k_heads: l.num_k_heads,
                        num_v_heads: l.num_v_heads,
                        tiled_v_heads: l.tiled_v_heads,
                    }
                })
                .collect::<Vec<_>>();
            self.replay_tables.insert(
                loc,
                crate::v100::qwen4_spec::GdnReplayBatchTable::new(&specs, dtype, &dev)?,
            );
        }
        Ok(())
    }
}

#[cfg(feature = "v100")]
enum GdnFastRingMode {
    Pending,
    Active(GdnFastRingState),
    Disabled,
}

pub struct Qwen4ExpTextModel {
    embed_tokens: Arc<dyn QuantMethod>,
    #[cfg(feature = "v100")]
    embed_shard: Option<EmbedShard>,
    layers: Vec<DecoderLayer>,
    final_mixer: GatedResidual,
    pub(super) layer_types: Vec<LayerType>,
    mapper: Box<dyn DeviceMapper + Send + Sync>,
    lm_head: Arc<dyn QuantMethod>,
    #[cfg(feature = "v100")]
    lm_head_gather: Option<mistralrs_quant::distributed::AllGather>,
    #[cfg(feature = "v100")]
    lm_head_shard: Option<LmHeadShard>,
    #[cfg(feature = "v100")]
    drafter_comm: Option<Arc<mistralrs_quant::Comm>>,
    rotary_emb: Arc<Qwen3VLRotaryEmbedding>,
    pub(super) qsa: QsaConfig,
    hc: usize,
    pub(super) cache: EitherCache,
    pub(super) cfg: ModelConfigMetadata,
    pub(super) device: Device,
    pub(super) dtype: DType,
    pub(super) max_seq_len: usize,
    pub(super) aux_dim: usize,
    pub(super) full_aux_dim: usize,
    pub(super) raw_tail_enabled: bool,
    pub(super) mtp_raw_tail_enabled: bool,
    pub(super) dense_kv_cap: usize,
    pub(super) mtp: Option<Qwen4ExpMtpHead>,
    store_spec_hidden: AtomicBool,
    dflash_tap_layers: Mutex<Vec<usize>>,
    dflash_tap_mode: DFlashTapMode,
    // Pre-final-mixer residual of the rows the sampler sees, for the MTP proposer
    last_spec_capture: Mutex<Option<SpecCapture>>,
    // Same, over every row of a prompt chunk
    last_full_capture: Mutex<Option<SpecCapture>>,
    // Final post-mixer hidden states of verify rows for full-vocab fallback logits
    last_verify_xs: Mutex<Option<Tensor>>,
    gdn_replay_stash: Mutex<Option<GdnReplayStash>>,
    last_ple_verify: Mutex<Option<(Vec<u32>, usize)>>,
    #[cfg(feature = "v100")]
    gdn_fast_ring: Mutex<GdnFastRingMode>,
    #[cfg(feature = "v100")]
    gdn_fast_ring_target_lanes: AtomicUsize,
    #[cfg(feature = "v100")]
    qsa_commit_state: Mutex<HashMap<candle_core::DeviceLocation, (Device, Tensor)>>,
    #[cfg(feature = "v100")]
    cold_qsa_tier: Option<Arc<crate::v100::qsa_cold_tier::ColdQsaTier>>,
}

fn text_model_vb(vb: &ShardedVarBuilder) -> ShardedVarBuilder {
    if layers::contains_tensor_or_uqff(vb, "language_model.model.embed_tokens.weight") {
        vb.pp("language_model").pp("model")
    } else {
        vb.pp("model").pp("language_model")
    }
}

impl Qwen4ExpTextModel {
    #[cfg(feature = "host-session-validation")]
    pub(super) fn host_session_validation_tensors(
        &self,
        context: &crate::paged_attention::session_snapshot::HostSessionContext,
    ) -> Result<Vec<crate::paged_attention::session_snapshot::validation::ValidationTensor>> {
        self.validate_host_session_support(context)?;
        let mut tensors = Vec::new();
        for (index, layer) in self.layers.iter().enumerate() {
            if let Mixer::Attention(attention) = &layer.mixer {
                tensors.extend(
                    attention
                        .host_session_validation_tensors(context, &format!("qsa.layer{index}"))?,
                );
            }
        }
        Ok(tensors)
    }

    #[cfg(feature = "host-session-validation")]
    pub(super) fn host_session_validation_metadata(
        &self,
        context: &crate::paged_attention::session_snapshot::HostSessionContext,
    ) -> Result<serde_json::Value> {
        self.validate_host_session_support(context)?;
        let mut layers = Vec::new();
        for (index, layer) in self.layers.iter().enumerate() {
            if let Mixer::Attention(attention) = &layer.mixer {
                layers.push(serde_json::json!({"layer": index, "metadata": attention.host_session_validation_metadata(context)?}));
            }
        }
        Ok(serde_json::Value::Array(layers))
    }

    fn validate_host_session_support(
        &self,
        context: &crate::paged_attention::session_snapshot::HostSessionContext,
    ) -> Result<()> {
        if self.mtp.is_some() || self.store_spec_hidden.load(Ordering::Relaxed) {
            candle_core::bail!(
                "Qwen4-Exp host session snapshots require unloaded and disabled MTP"
            );
        }
        let layers = self
            .layers
            .iter()
            .enumerate()
            .filter_map(|(index, layer)| {
                matches!(&layer.mixer, Mixer::Attention(_)).then_some(index)
            })
            .collect::<Vec<_>>();
        if context
            .kv
            .layers
            .iter()
            .map(|layer| layer.layer)
            .collect::<Vec<_>>()
            != layers
        {
            candle_core::bail!("Qwen4-Exp host session KV layers do not match attention layers");
        }
        Ok(())
    }

    pub(super) fn capture_host_session_auxiliary(
        &self,
        context: &crate::paged_attention::session_snapshot::HostSessionContext,
    ) -> Result<super::session::Qwen4HostSessionState> {
        self.validate_host_session_support(context)?;
        let mut layers = Vec::new();
        for (index, layer) in self.layers.iter().enumerate() {
            if let Mixer::Attention(attention) = &layer.mixer {
                layers.push((index, attention.capture_host_session(context)?));
            }
        }
        Ok(super::session::Qwen4HostSessionState { layers })
    }

    pub(super) fn validate_host_session_auxiliary(
        &self,
        context: &crate::paged_attention::session_snapshot::HostSessionContext,
        state: &super::session::Qwen4HostSessionState,
    ) -> Result<()> {
        self.validate_host_session_support(context)?;
        if state
            .layers
            .iter()
            .map(|(layer, _)| *layer)
            .collect::<Vec<_>>()
            != context
                .kv
                .layers
                .iter()
                .map(|layer| layer.layer)
                .collect::<Vec<_>>()
        {
            candle_core::bail!("Qwen4-Exp host session auxiliary layer list mismatch");
        }
        for (index, snapshot) in &state.layers {
            let Mixer::Attention(attention) = &self.layers[*index].mixer else {
                candle_core::bail!("Qwen4-Exp host session layer is not attention");
            };
            attention.validate_host_session_restore(context, snapshot)?;
        }
        Ok(())
    }

    pub(super) fn restore_host_session_auxiliary(
        &self,
        context: &crate::paged_attention::session_snapshot::HostSessionContext,
        state: &super::session::Qwen4HostSessionState,
    ) -> Result<()> {
        self.validate_host_session_auxiliary(context, state)?;
        for (index, snapshot) in &state.layers {
            let Mixer::Attention(attention) = &self.layers[*index].mixer else {
                candle_core::bail!("Qwen4-Exp host session layer is not attention");
            };
            attention.restore_host_session_in_place(context, snapshot)?;
        }
        Ok(())
    }

    pub fn new(
        cfg: &TextConfig,
        vb: ShardedVarBuilder,
        tie: bool,
        mtp: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        cfg.validate()?;
        let qsa = cfg.qsa()?.ok_or_else(|| {
            candle_core::Error::msg("Qwen4-Exp checkpoints without a QSA indexer are unsupported")
        })?;
        let ple = cfg.ple()?;
        let mapper = normal_loading_metadata.mapper;
        let vb =
            match mistralrs_quant::DenseFakeQuant::from_env().map_err(candle_core::Error::Msg)? {
                Some(policy) => vb.with_dense_fake_quant(Arc::new(policy)),
                None => vb,
            };
        let vb_m = text_model_vb(&vb);
        let real_device = normal_loading_metadata.real_device.clone();

        #[cfg(feature = "v100")]
        let root_comm = mapper.get_comm_for(0)?;
        #[cfg(feature = "v100")]
        let htp8_active = hierarchical_tp8_enabled() && root_comm.world_size() == HTP8_WORLD;
        #[cfg(feature = "v100")]
        let island_comm = if htp8_active {
            root_comm.split_island(&real_device)?
        } else {
            None
        };
        #[cfg(feature = "v100")]
        let drafter_comm = island_comm
            .clone()
            .or_else(|| (root_comm.world_size() > 1).then(|| root_comm.clone()));

        let embed_vb =
            mapper.set_nm_device(vb_m.pp("embed_tokens"), normal_loading_metadata.loading_isq);
        // Vocab-parallel table under tensor parallelism (intra-island under HTP8 to avoid cross-island sync)
        #[cfg(feature = "v100")]
        let embed_comm = island_comm.as_ref().unwrap_or(&root_comm);
        #[cfg(feature = "v100")]
        let embed_sharded = !tie
            && !mtp
            && embed_comm.world_size() > 1
            && cfg.vocab_size.is_multiple_of(embed_comm.world_size())
            && !normal_loading_metadata.loading_isq
            && embed_vb.weight_source().is_none()
            && embed_vb.contains_tensor("weight")
            && !matches!(
                cfg.quantization_config,
                Some(mistralrs_quant::QuantizedConfig::Afq { .. })
            );
        #[cfg(feature = "v100")]
        let (embed_tokens, embed_shard) = if embed_sharded {
            let world_size = embed_comm.world_size();
            let weight = embed_vb
                .get_with_hints(
                    (cfg.vocab_size, cfg.hidden_size),
                    "weight",
                    mistralrs_quant::Shard::Simple {
                        dim: 0,
                        rank: embed_comm.rank(),
                        world_size,
                    },
                )?
                .to_dtype(vb.dtype())?;
            let table = mistralrs_quant::UnquantLinear::new(
                mistralrs_quant::QuantMethodConfig::Unquantized(Linear::new(weight.clone(), None)),
            )?;
            let shard = EmbedShard {
                weight,
                start: embed_comm.rank() * (cfg.vocab_size / world_size),
                all_reduce: mistralrs_quant::SumAllReduce::new(embed_comm),
            };
            (Arc::new(table) as Arc<dyn QuantMethod>, Some(shard))
        } else {
            (
                layers::embedding_with_legacy_tied_uqff(
                    cfg.vocab_size,
                    cfg.hidden_size,
                    embed_vb,
                    tie.then(|| {
                        mapper.set_nm_device(vb.pp("lm_head"), normal_loading_metadata.loading_isq)
                    }),
                    &cfg.quantization_config,
                )?,
                None,
            )
        };
        #[cfg(not(feature = "v100"))]
        let embed_tokens = layers::embedding_with_legacy_tied_uqff(
            cfg.vocab_size,
            cfg.hidden_size,
            embed_vb,
            tie.then(|| {
                mapper.set_nm_device(vb.pp("lm_head"), normal_loading_metadata.loading_isq)
            }),
            &cfg.quantization_config,
        )?;

        let layer_types = cfg.layer_types();
        let yarn = cfg.yarn_rope_config()?;
        let make_rope = |device: &Device| -> Result<Qwen3VLRotaryEmbedding> {
            match yarn.as_ref() {
                Some(yarn) => {
                    Qwen3VLRotaryEmbedding::new_yarn(yarn, device, cfg.mrope_section().to_vec())
                }
                None => Qwen3VLRotaryEmbedding::new(
                    cfg.rope_theta() as f32,
                    cfg.rot_dim(),
                    device,
                    cfg.mrope_section().to_vec(),
                ),
            }
        };
        let rotary_emb = Arc::new(make_rope(&real_device)?);
        let mut ropes = HashMap::new();
        for (layer_idx, layer_type) in layer_types.iter().enumerate() {
            if *layer_type != LayerType::FullAttention {
                continue;
            }
            let device = mapper.device_for(layer_idx, false).unwrap_or(&real_device);
            if let std::collections::hash_map::Entry::Vacant(entry) = ropes.entry(device.location())
            {
                entry.insert(Arc::new(make_rope(device)?));
            }
        }

        let vb_l = vb_m.pp("layers");
        let use_paged = matches!(attention_mechanism, AttentionImplementation::PagedAttention);
        #[cfg(feature = "v100")]
        let dcp_comm = if htp8_active
            && island_comm.is_some()
            && std::env::var(QSA_DCP_CROSS_ISLAND_ENV).is_ok_and(|v| v == "1")
        {
            QsaDcpPairComm::for_comm(&root_comm, &real_device)?
        } else {
            None
        };
        #[cfg(all(feature = "v100", feature = "nccl"))]
        let dual_island_ar = if htp8_active {
            mistralrs_quant::DualIslandStreamComm::for_comm(&root_comm, &real_device)?.map(Arc::new)
        } else {
            None
        };
        #[cfg(all(feature = "v100", feature = "nccl"))]
        let moe_overlap = if htp8_active && qwen4_comm_overlap_enabled(root_comm.world_size()) {
            dual_island_ar
                .as_ref()
                .and_then(|ar| Qwen2BandOverlap::new(ar.clone(), &real_device).ok())
                .map(Arc::new)
        } else {
            None
        };
        let layers = NiceProgressBar::<_, 'b'>(
            0..cfg.num_hidden_layers,
            "Loading repeating layers",
            &normal_loading_metadata.multi_progress,
        )
        .par_iter_if_isq(|layer_idx| {
            let comm = mapper.get_comm_for(layer_idx)?;
            let layer_device = mapper
                .device_for(layer_idx, false)
                .cloned()
                .unwrap_or(real_device.clone());
            let vb_layer = vb_l.pp(layer_idx);
            let mixer = match layer_types[layer_idx] {
                LayerType::FullAttention => {
                    let qsa_ordinal = layer_types[..layer_idx]
                        .iter()
                        .filter(|t| **t == LayerType::FullAttention)
                        .count();
                    let rope = ropes
                        .get(&layer_device.location())
                        .expect("rope per attention device")
                        .clone();
                    #[cfg(feature = "v100")]
                    let attn = if let Some(ic) = &island_comm {
                        if let Some(dc) = &dcp_comm {
                            QsaAttention::load_hierarchical(
                                mapper.set_device(
                                    layer_idx,
                                    vb_layer.pp("self_attn"),
                                    normal_loading_metadata.loading_isq,
                                ),
                                mapper.set_device(layer_idx, vb_layer.pp("self_attn"), false),
                                cfg,
                                qsa,
                                rope,
                                use_paged,
                                ic,
                                dc.clone(),
                                layer_idx,
                                qsa_ordinal,
                            )?
                        } else {
                            QsaAttention::load(
                                mapper.set_device(
                                    layer_idx,
                                    vb_layer.pp("self_attn"),
                                    normal_loading_metadata.loading_isq,
                                ),
                                mapper.set_device(layer_idx, vb_layer.pp("self_attn"), false),
                                cfg,
                                qsa,
                                rope,
                                use_paged,
                                ic,
                                layer_idx,
                                qsa_ordinal,
                            )?
                        }
                    } else {
                        QsaAttention::load(
                            mapper.set_device(
                                layer_idx,
                                vb_layer.pp("self_attn"),
                                normal_loading_metadata.loading_isq,
                            ),
                            mapper.set_device(layer_idx, vb_layer.pp("self_attn"), false),
                            cfg,
                            qsa,
                            rope,
                            use_paged,
                            &comm,
                            layer_idx,
                            qsa_ordinal,
                        )?
                    };
                    #[cfg(not(feature = "v100"))]
                    let attn = QsaAttention::load(
                        mapper.set_device(
                            layer_idx,
                            vb_layer.pp("self_attn"),
                            normal_loading_metadata.loading_isq,
                        ),
                        mapper.set_device(layer_idx, vb_layer.pp("self_attn"), false),
                        cfg,
                        qsa,
                        rope,
                        use_paged,
                        &comm,
                        layer_idx,
                        qsa_ordinal,
                    )?;
                    Mixer::Attention(attn)
                }
                LayerType::LinearAttention => {
                    #[cfg(feature = "v100")]
                    let gdn_comm = island_comm.as_ref().unwrap_or(&comm);
                    #[cfg(not(feature = "v100"))]
                    let gdn_comm = &comm;
                    Mixer::Linear(GatedDeltaNet::load(
                        vb_layer.clone(),
                        cfg as &dyn GdnConfig,
                        &*mapper,
                        layer_idx,
                        normal_loading_metadata.loading_isq,
                        gdn_comm,
                        GdnInputProjectionKind::Split,
                    )?)
                }
            };
            let vb_plain = mapper.set_device(layer_idx, vb_layer.clone(), false);
            let ple = match &ple {
                Some(ple_cfg) if ple_cfg.layer_idx == layer_idx => {
                    #[cfg(feature = "v100")]
                    let ple = PleLayer::load(cfg, ple_cfg, vb_plain.pp("ple"), &comm)?;
                    #[cfg(not(feature = "v100"))]
                    let ple = PleLayer::load(cfg, ple_cfg, vb_plain.pp("ple"))?;
                    Some(ple)
                }
                _ => None,
            };
            #[cfg(feature = "v100")]
            let moe = SparseMoeBlock::new_hierarchical(
                cfg,
                mapper.set_device(
                    layer_idx,
                    vb_layer.pp("mlp"),
                    normal_loading_metadata.loading_isq,
                ),
                layer_device,
                normal_loading_metadata.loading_isq,
                &comm,
                island_comm.as_ref(),
                #[cfg(feature = "nccl")]
                dual_island_ar.clone(),
                #[cfg(feature = "nccl")]
                moe_overlap.clone(),
            )?;
            #[cfg(not(feature = "v100"))]
            let moe = SparseMoeBlock::new(
                cfg,
                mapper.set_device(
                    layer_idx,
                    vb_layer.pp("mlp"),
                    normal_loading_metadata.loading_isq,
                ),
                layer_device,
                normal_loading_metadata.loading_isq,
                &comm,
            )?;
            let attn_hc = GatedResidual::load(cfg, vb_plain.pp("attn_hyper_connection"), true)?;
            let mlp_hc = GatedResidual::load(cfg, vb_plain.pp("mlp_hyper_connection"), true)?;
            #[cfg(feature = "v100")]
            let (attn_hc, mlp_hc) = if let Some(ic) = &island_comm {
                (
                    attn_hc.with_v100_hierarchical(
                        ic,
                        true,
                        #[cfg(feature = "nccl")]
                        dual_island_ar.clone(),
                    ),
                    mlp_hc.with_v100_hierarchical(
                        ic,
                        false,
                        #[cfg(feature = "nccl")]
                        dual_island_ar.clone(),
                    ),
                )
            } else {
                (
                    attn_hc.with_v100_gather(&comm),
                    mlp_hc.with_v100_gather(&comm),
                )
            };
            Ok(DecoderLayer {
                mixer,
                ple,
                attn_hc,
                mlp_hc,
                moe,
            })
        })?;

        let mut layers = layers;
        for (layer_idx, layer) in layers.iter_mut().enumerate() {
            if let Some(ple) = layer.ple.as_mut() {
                let device = mapper.device_for(layer_idx, false).unwrap_or(&real_device);
                ple.make_table_resident(
                    device,
                    #[cfg(feature = "v100")]
                    &mapper.get_comm_for(layer_idx)?,
                )?;
            }
        }
        let main_qsa_layers = layer_types
            .iter()
            .filter(|t| **t == LayerType::FullAttention)
            .count();
        #[cfg(feature = "v100")]
        let mtp_qsa_ordinal = if crate::v100::qsa_cold_tier::host_kv_enabled() {
            main_qsa_layers
        } else {
            super::qsa::QSA_ORDINAL_NONE
        };
        #[cfg(not(feature = "v100"))]
        let mtp_qsa_ordinal = super::qsa::QSA_ORDINAL_NONE;
        let mtp = mtp
            .then(|| {
                Qwen4ExpMtpHead::load(
                    &vb,
                    cfg,
                    qsa,
                    &*mapper,
                    normal_loading_metadata.loading_isq,
                    &real_device,
                    &attention_mechanism,
                    rotary_emb.clone(),
                    mtp_qsa_ordinal,
                )
            })
            .transpose()?;
        let final_mixer = GatedResidual::load(
            cfg,
            mapper.set_nm_device(vb_m.pp("hyper_connection_mixer"), false),
            false,
        )?;
        // Vocab-parallel head under tensor parallelism (intra-island under HTP8 to keep decode/verify local)
        #[cfg(feature = "v100")]
        let lm_head_comm = island_comm.as_ref().unwrap_or(&root_comm);
        #[cfg(feature = "v100")]
        let can_shard_head = lm_head_comm.world_size() > 1
            && cfg.vocab_size.is_multiple_of(lm_head_comm.world_size());
        #[cfg(feature = "v100")]
        let quantize_head_w8 = !normal_loading_metadata.loading_isq
            && mistralrs_quant::get_immediate_isq().is_none()
            && real_device.is_cuda();
        #[cfg(feature = "v100")]
        let (lm_head, head_sharded) = if !tie {
            let lm_head_vb =
                mapper.set_nm_device(vb.pp("lm_head"), normal_loading_metadata.loading_isq);
            let head = if can_shard_head {
                mistralrs_quant::ColumnParallelLayer::new(
                    cfg.hidden_size,
                    cfg.vocab_size,
                    &cfg.quantization_config,
                    false,
                    lm_head_comm,
                    lm_head_vb,
                )?
            } else {
                ReplicatedLayer::new(
                    cfg.hidden_size,
                    cfg.vocab_size,
                    &cfg.quantization_config,
                    false,
                    lm_head_vb,
                )?
            };
            let head = if quantize_head_w8 {
                mistralrs_quant::v100_quantize_linear_w8(head)?
            } else {
                head
            };
            (head, can_shard_head)
        } else if can_shard_head {
            if let Some((weight, bias)) = embed_tokens
                .unquant_weight_bias()
                .filter(|(w, _)| w.dims().first().copied() == Some(cfg.vocab_size))
            {
                let world_size = lm_head_comm.world_size();
                let local_vocab = cfg.vocab_size / world_size;
                let offset = lm_head_comm.rank() * local_vocab;
                let shard_w = weight.narrow(0, offset, local_vocab)?.contiguous()?;
                let shard_b = bias
                    .map(|b| b.narrow(0, offset, local_vocab)?.contiguous())
                    .transpose()?;
                let head: Arc<dyn QuantMethod> = Arc::new(mistralrs_quant::UnquantLinear::new(
                    mistralrs_quant::QuantMethodConfig::Unquantized(Linear::new(shard_w, shard_b)),
                )?);
                let head = if quantize_head_w8 {
                    mistralrs_quant::v100_quantize_linear_w8(head)?
                } else {
                    head
                };
                (head, true)
            } else {
                (embed_tokens.clone(), false)
            }
        } else if quantize_head_w8 && embed_tokens.unquant_weight_bias().is_some() {
            (
                mistralrs_quant::v100_quantize_linear_w8(embed_tokens.clone())?,
                false,
            )
        } else {
            (embed_tokens.clone(), false)
        };
        #[cfg(feature = "v100")]
        let lm_head_gather = head_sharded
            .then(|| mistralrs_quant::distributed::AllGather::new(lm_head_comm, LOGITS_VOCAB_DIM));
        #[cfg(feature = "v100")]
        let lm_head_shard = head_sharded.then(|| LmHeadShard {
            all_reduce: mistralrs_quant::SumAllReduce::new(lm_head_comm),
            peers: lm_head_comm.v100_gather_peers(),
            rank: lm_head_comm.rank(),
            world_size: lm_head_comm.world_size(),
            local_vocab: cfg.vocab_size / lm_head_comm.world_size(),
        });
        #[cfg(not(feature = "v100"))]
        let lm_head = if !tie {
            let lm_head_vb =
                mapper.set_nm_device(vb.pp("lm_head"), normal_loading_metadata.loading_isq);
            ReplicatedLayer::new(
                cfg.hidden_size,
                cfg.vocab_size,
                &cfg.quantization_config,
                false,
                lm_head_vb,
            )?
        } else {
            embed_tokens.clone()
        };

        let mut hybrid_layer_types = layer_types
            .iter()
            .map(|lt| match lt {
                LayerType::FullAttention => HybridLayerType::Attention,
                LayerType::LinearAttention => HybridLayerType::Recurrent,
            })
            .collect::<Vec<_>>();
        let mut layer_devices = (0..cfg.num_hidden_layers)
            .map(|layer_idx| {
                mapper
                    .device_for(layer_idx, false)
                    .unwrap_or(&real_device)
                    .clone()
            })
            .collect::<Vec<_>>();
        let mut overrides = layers
            .iter()
            .enumerate()
            .filter_map(|(idx, layer)| match &layer.mixer {
                Mixer::Linear(gdn) => {
                    Some((idx, gdn.recurrent_cache_config(cfg.mamba_ssm_dtype.dtype())))
                }
                Mixer::Attention(_) => None,
            })
            .collect::<HashMap<_, _>>();
        if let Some(ple_cfg) = &ple {
            hybrid_layer_types.push(HybridLayerType::Recurrent);
            layer_devices.push(layer_devices[ple_cfg.layer_idx].clone());
            let ple_local_channels = layers[ple_cfg.layer_idx]
                .ple
                .as_ref()
                .map_or(cfg.hc_hidden_size(), PleLayer::local_conv_channels);
            overrides.insert(
                ple_state_layer(cfg),
                RecurrentLayerConfig {
                    conv_dim: ple_local_channels,
                    conv_width: super::ple::PLE_CONV_RING_WIDTH,
                    state: RecurrentStateSpec::Opaque {
                        dims: vec![super::ple::PLE_META_STRIDE],
                    },
                    recurrent_dtype: Some(DType::F32),
                },
            );
        }
        #[cfg(feature = "v100")]
        let tp_size = match &island_comm {
            Some(ic) => ic.world_size(),
            None => mapper.get_comm_for(0)?.world_size(),
        };
        #[cfg(not(feature = "v100"))]
        let tp_size = 1;
        // Allocate the host-KV HBM LRU tier before CacheEngine queries cuMemGetInfo.
        #[cfg(feature = "v100")]
        let cold_qsa_tier = {
            let num_qsa_layers = main_qsa_layers + usize::from(mtp.is_some());
            #[cfg(feature = "nccl")]
            let qsa_comm = island_comm.as_ref().unwrap_or(&root_comm);
            let tier = crate::v100::qsa_cold_tier::ColdQsaTier::maybe_new(
                &crate::v100::qsa_cold_tier::ColdQsaInit {
                    num_qsa_layers,
                    total_kv_heads: cfg.num_key_value_heads,
                    local_kv_heads: (cfg.num_key_value_heads / tp_size).max(1),
                    head_dim: cfg.head_dim,
                    block_size: crate::paged_attention::DEFAULT_PAGED_ATTENTION_BLOCK_SIZE,
                    compress_ratio: qsa.compress_ratio,
                    topk: qsa.block_topk(),
                    device: &real_device,
                    #[cfg(feature = "nccl")]
                    comm: Some(qsa_comm),
                },
            )?;
            if let Some(ref tier) = tier {
                for layer in &layers {
                    if let Mixer::Attention(attn) = &layer.mixer {
                        attn.set_cold_tier(tier.clone());
                    }
                }
                if let Some(ref mtp) = mtp {
                    mtp.set_cold_tier(tier.clone());
                }
            }
            tier
        };
        let mut hybrid_cache = HybridCache::new_with_recurrent_overrides(
            HybridCacheConfig {
                layer_types: hybrid_layer_types,
                max_seq_len: cfg.max_position_embeddings,
                recurrent: RecurrentLayerConfig {
                    conv_dim: cfg.linear_conv_dim(),
                    conv_width: cfg.linear_conv_kernel_dim,
                    state: RecurrentStateSpec::Gdn {
                        heads: cfg.linear_num_value_heads,
                        key_dim: cfg.linear_key_head_dim,
                        value_dim: cfg.linear_value_head_dim,
                    },
                    recurrent_dtype: Some(cfg.mamba_ssm_dtype.dtype()),
                },
            },
            vb_m.dtype(),
            &layer_devices,
            &overrides,
        )
        .map_err(|e| candle_core::Error::Msg(format!("Failed to create hybrid cache: {e}")))?;
        #[cfg(feature = "v100")]
        let fast_ring_eligible = crate::v100::enabled()
            && gdn_fast_ring_env_enabled()
            && mtp.is_some()
            && cfg.mamba_ssm_dtype.dtype() == DType::F32
            && matches!(vb.dtype(), DType::F16 | DType::BF16)
            && layers.iter().any(|l| matches!(l.mixer, Mixer::Linear(_)))
            && layers.iter().all(|l| match &l.mixer {
                Mixer::Linear(gdn) => gdn.v100_fast_ring_dims(None, vb.dtype()).is_some(),
                Mixer::Attention(_) => true,
            });
        #[cfg(feature = "v100")]
        let gdn_fast_ring_mode = if fast_ring_eligible {
            hybrid_cache.configure_transition_lanes(
                crate::v100::gdn_leapquant::LEAPQUANT_MAX_VERIFY_ROWS,
            )?;
            GdnFastRingMode::Pending
        } else {
            hybrid_cache.enable_gdn_leapquant()?;
            GdnFastRingMode::Disabled
        };
        #[cfg(not(feature = "v100"))]
        hybrid_cache.enable_gdn_leapquant()?;
        if let Some(policy) = vb.dense_fake_quant() {
            policy
                .summary()
                .lines()
                .for_each(|line| tracing::info!("{line}"));
        }
        let dflash_tap_mode = DFlashTapMode::resolve(cfg.hidden_size);
        tracing::info!(
            mode = dflash_tap_mode.as_str(),
            hidden = cfg.hidden_size,
            "Qwen4-Exp DFlash tap contraction mode"
        );
        Ok(Self {
            embed_tokens,
            #[cfg(feature = "v100")]
            embed_shard,
            layers,
            final_mixer,
            layer_types,
            rotary_emb,
            qsa,
            aux_dim: qsa.aux_cache_elements_per_token(cfg.rot_dim()),
            full_aux_dim: qsa.aux_cache_elements_per_token(cfg.rot_dim()),
            raw_tail_enabled: false,
            mtp_raw_tail_enabled: false,
            dense_kv_cap: qsa.max_selected_tokens(),
            hc: cfg.hc_count,
            lm_head,
            #[cfg(feature = "v100")]
            lm_head_gather,
            #[cfg(feature = "v100")]
            lm_head_shard,
            #[cfg(feature = "v100")]
            drafter_comm,
            cache: EitherCache::Hybrid(Arc::new(Mutex::new(hybrid_cache))),
            max_seq_len: cfg.max_position_embeddings,
            cfg: ModelConfigMetadata {
                max_seq_len: cfg.max_position_embeddings,
                num_layers: cfg.num_hidden_layers + cfg.mtp_layers(mtp.is_some()),
                hidden_size: cfg.hidden_size,
                num_attn_heads: cfg.num_attention_heads / tp_size,
                num_kv_heads: (cfg.num_key_value_heads / tp_size).max(1),
                sliding_window: None,
                k_head_dim: cfg.head_dim,
                v_head_dim: cfg.head_dim,
                kv_cache_layout: crate::paged_attention::KvCacheLayout::Standard,
            },
            device: real_device,
            dtype: vb.dtype(),
            mapper,
            mtp,
            store_spec_hidden: AtomicBool::new(false),
            dflash_tap_layers: Mutex::new(Vec::new()),
            dflash_tap_mode,
            last_spec_capture: Mutex::new(None),
            last_full_capture: Mutex::new(None),
            last_verify_xs: Mutex::new(None),
            gdn_replay_stash: Mutex::new(None),
            last_ple_verify: Mutex::new(None),
            #[cfg(feature = "v100")]
            gdn_fast_ring: Mutex::new(gdn_fast_ring_mode),
            #[cfg(feature = "v100")]
            gdn_fast_ring_target_lanes: AtomicUsize::new(GDN_FAST_RING_MIN_LANES),
            #[cfg(feature = "v100")]
            qsa_commit_state: Mutex::new(HashMap::new()),
            #[cfg(feature = "v100")]
            cold_qsa_tier,
        })
    }

    pub(super) fn has_cold_qsa_tier(&self) -> bool {
        #[cfg(feature = "v100")]
        {
            self.cold_qsa_tier.is_some()
        }
        #[cfg(not(feature = "v100"))]
        {
            false
        }
    }

    pub(super) fn has_mtp_cold_qsa_tier(&self) -> bool {
        self.has_cold_qsa_tier() && self.mtp.is_some()
    }

    pub(super) fn purge_cold_qsa_scratch(&self) {
        #[cfg(feature = "v100")]
        if let Some(tier) = &self.cold_qsa_tier {
            tier.purge_scratch();
        }
    }

    #[cfg(feature = "v100")]
    pub(super) fn set_gdn_fast_ring_target_lanes(&self, lanes: usize) {
        let clamped = lanes.clamp(GDN_FAST_RING_MIN_LANES, GDN_FAST_RING_MAX_LANES);
        self.gdn_fast_ring_target_lanes
            .store(clamped, Ordering::Relaxed);
    }

    #[cfg(feature = "v100")]
    pub(super) fn drafter_comm(&self) -> Option<&Arc<mistralrs_quant::Comm>> {
        self.drafter_comm.as_ref()
    }

    #[cfg(feature = "v100")]
    pub(super) fn lm_head_shard_info(
        &self,
    ) -> Option<(&mistralrs_quant::SumAllReduce, usize, usize, usize)> {
        self.lm_head_shard
            .as_ref()
            .map(|s| (&s.all_reduce, s.rank, s.world_size, s.local_vocab))
    }

    pub(super) fn set_dflash_tap_layers(&self, layers: Vec<usize>) {
        if !layers.is_empty() {
            tracing::info!(
                mode = self.dflash_tap_mode.as_str(),
                ?layers,
                "Qwen4-Exp DFlash tap layers active"
            );
        }
        *self
            .dflash_tap_layers
            .lock()
            .expect("dflash tap layers poisoned") = layers;
    }

    #[cfg(feature = "v100")]
    pub(super) fn enable_gdn_fast_ring_for_spec(&self) -> Result<()> {
        if self.raw_tail_enabled {
            let cap = self.cache.hybrid().recurrent_capacity();
            if cap > 0 {
                self.ensure_qsa_commit_state(cap)?;
            }
        }
        Ok(())
    }

    pub(super) fn supports_int8_paged_kv(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            matches!(self.dtype, DType::F16)
                && self.layers.iter().all(|layer| match &layer.mixer {
                    Mixer::Attention(qsa) => qsa.supports_raw_tail(),
                    Mixer::Linear(_) => true,
                })
                && self
                    .mtp
                    .as_ref()
                    .is_none_or(|mtp| mtp.supports_int8_paged_kv())
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }

    #[cfg(feature = "v100")]
    fn ensure_qsa_commit_state(&self, capacity: usize) -> Result<()> {
        if !self.raw_tail_enabled || capacity == 0 {
            return Ok(());
        }
        let mut states = self
            .qsa_commit_state
            .lock()
            .expect("qsa commit state poisoned");
        let mut updated = false;
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let Mixer::Attention(_) = &layer.mixer else {
                continue;
            };
            let dev = self
                .mapper
                .device_for(layer_idx, false)
                .unwrap_or(&self.device);
            if !dev.is_cuda() {
                continue;
            }
            let loc = dev.location();
            match states.get_mut(&loc) {
                Some((_, existing)) => {
                    let old_cap = existing.dim(0)?;
                    if capacity > old_cap {
                        let extra = Tensor::zeros((capacity - old_cap, 2), DType::U32, dev)?;
                        *existing = Tensor::cat(&[&*existing, &extra], 0)?;
                        updated = true;
                    }
                }
                None => {
                    let cs = Tensor::zeros((capacity, 2), DType::U32, dev)?;
                    states.insert(loc, (dev.clone(), cs));
                    updated = true;
                }
            }
        }
        if updated {
            for (layer_idx, layer) in self.layers.iter().enumerate() {
                let Mixer::Attention(qsa) = &layer.mixer else {
                    continue;
                };
                let dev = self
                    .mapper
                    .device_for(layer_idx, false)
                    .unwrap_or(&self.device);
                if let Some((_, cs)) = states.get(&dev.location()) {
                    qsa.set_raw_tail_commit_state(cs.clone());
                }
            }
        }
        Ok(())
    }

    pub(super) fn configure_paged_aux(
        &mut self,
        config: crate::paged_attention::PagedAttentionConfig,
    ) -> Result<()> {
        #[cfg(feature = "v100")]
        let host_kv = self.has_cold_qsa_tier() || crate::v100::qsa_cold_tier::host_kv_enabled();
        #[cfg(feature = "v100")]
        {
            let mut cache = self.cache.hybrid();
            if should_prefer_leapquant_for_host_kv(
                host_kv,
                config.serving_capacity,
                cache.recurrent_capacity(),
            ) {
                let mut guard = self.gdn_fast_ring.lock().expect("gdn fast ring poisoned");
                if matches!(*guard, GdnFastRingMode::Pending) {
                    *guard = GdnFastRingMode::Disabled;
                    drop(guard);
                    if cache.recurrent_slots_used() == 0 {
                        cache.enable_gdn_leapquant()?;
                    }
                    tracing::info!(
                        serving_capacity = ?config.serving_capacity,
                        recurrent_capacity = cache.recurrent_capacity(),
                        "QSA host-KV with B>8: disabled GDN fast ring and enabled batched LeapQuant GDN"
                    );
                }
            } else if config.recurrent_checkpoint_lanes > 1
                && crate::v100::enabled()
                && gdn_fast_ring_env_enabled()
                && matches!(self.dtype, DType::F16 | DType::BF16)
                && cache.recurrent_slots_used() == 0
            {
                let mut guard = self.gdn_fast_ring.lock().expect("gdn fast ring poisoned");
                if matches!(*guard, GdnFastRingMode::Disabled) {
                    let has_linear = self
                        .layers
                        .iter()
                        .any(|l| matches!(l.mixer, Mixer::Linear(_)));
                    let all_ok = self
                        .layers
                        .iter()
                        .enumerate()
                        .all(|(idx, l)| match &l.mixer {
                            Mixer::Linear(gdn) => {
                                let pool = match cache.get(idx) {
                                    Some(HybridLayerCache::Recurrent(pool)) => Some(pool),
                                    _ => None,
                                };
                                gdn.v100_fast_ring_dims(pool, self.dtype).is_some()
                            }
                            Mixer::Attention(_) => true,
                        });
                    if has_linear && all_ok {
                        cache.disable_gdn_leapquant();
                        cache.configure_transition_lanes(
                            crate::v100::gdn_leapquant::LEAPQUANT_MAX_VERIFY_ROWS,
                        )?;
                        *guard = GdnFastRingMode::Pending;
                    }
                }
            }
        }
        if !super::config::raw_tail_requested() {
            return Ok(());
        }
        #[cfg(feature = "v100")]
        let allow_mtp = crate::v100::enabled();
        #[cfg(not(feature = "v100"))]
        let allow_mtp = false;
        let eligibility = super::qsa_tail::Eligibility {
            mtp: self.mtp.is_some() && !allow_mtp,
            supported_layers: matches!(self.dtype, DType::F16 | DType::BF16)
                && self.layers.iter().all(|layer| match &layer.mixer {
                    Mixer::Attention(qsa) => qsa.supports_raw_tail(),
                    Mixer::Linear(_) => true,
                }),
        };
        if !eligibility.enabled() {
            tracing::info!("QSA raw-tail ineligible: requires paged ratio4");
            return Ok(());
        }
        let capacity = self
            .cache
            .hybrid()
            .recurrent_capacity()
            .max(config.serving_capacity.unwrap_or(0).saturating_add(1));
        for layer in &self.layers {
            if let Mixer::Attention(qsa) = &layer.mixer {
                qsa.configure_raw_tail(capacity, self.dtype)?;
            }
        }
        self.raw_tail_enabled = true;
        #[cfg(feature = "v100")]
        if host_kv {
            if let Some(ref mut mtp) = self.mtp {
                if mtp.supports_raw_tail() {
                    mtp.configure_raw_tail(capacity)?;
                    self.mtp_raw_tail_enabled = true;
                }
            }
        }
        #[cfg(feature = "v100")]
        if (self.mtp.is_some() || config.recurrent_checkpoint_lanes > 1) && crate::v100::enabled() {
            self.ensure_qsa_commit_state(capacity)?;
        }
        let compact_aux = self.qsa.head_dim.div_ceil(self.qsa.compress_ratio);
        self.aux_dim = if self.mtp.is_some() && !self.mtp_raw_tail_enabled {
            let n_attn = self
                .layer_types
                .iter()
                .filter(|t| **t == LayerType::FullAttention)
                .count();
            (n_attn * compact_aux + self.full_aux_dim).div_ceil(n_attn + 1)
        } else {
            compact_aux
        };
        tracing::info!(
            capacity,
            mtp = self.mtp.is_some(),
            mtp_raw_tail = self.mtp_raw_tail_enabled,
            aux_elements_per_token = self.aux_dim,
            "QSA raw-tail enabled"
        );
        Ok(())
    }

    pub(super) fn paged_aux_block_store(
        &self,
    ) -> Arc<dyn crate::paged_attention::PagedKvAuxiliaryBlockStore> {
        let mut layers = Vec::new();
        for layer in &self.layers {
            if let Mixer::Attention(qsa) = &layer.mixer {
                layers.push(qsa.paged_aux_layer(self.dtype));
            }
        }
        if let Some(mtp) = &self.mtp {
            layers.push(mtp.paged_aux_layer());
        }
        Arc::new(super::qsa::Qwen4PagedAuxStore::new(layers))
    }

    pub(super) fn lm_head(&self) -> &Arc<dyn QuantMethod> {
        &self.lm_head
    }

    pub(super) fn lm_head_forward(
        &self,
        head: &dyn QuantMethod,
        hidden: &Tensor,
    ) -> Result<Tensor> {
        let logits = head.forward(hidden)?;
        #[cfg(feature = "v100")]
        if let Some(gather) = &self.lm_head_gather {
            let local_vocab = self
                .lm_head_shard
                .as_ref()
                .map_or(0, |shard| shard.local_vocab);
            if local_vocab > 0 && logits.dim(candle_core::D::Minus1)? == local_vocab {
                if logits.rank() == LOGITS_VOCAB_DIM + 1 {
                    return gather.all_gather(&logits);
                }
                let mut out_dims = logits.dims().to_vec();
                if let Some(last) = out_dims.last_mut() {
                    *last = local_vocab
                        * self
                            .lm_head_shard
                            .as_ref()
                            .map_or(1, |shard| shard.world_size);
                }
                let rows = logits.elem_count() / local_vocab;
                let gathered = gather.all_gather(&logits.reshape((1, rows, local_vocab))?)?;
                return gathered.reshape(out_dims);
            }
        }
        Ok(logits)
    }

    #[cfg(feature = "v100")]
    pub(super) fn lm_head_sharded_topk_packed(
        &self,
        head: &dyn QuantMethod,
        hidden: &Tensor,
        k: usize,
    ) -> Result<Tensor> {
        let mut out_dims = hidden.dims()[..hidden.rank().saturating_sub(1)].to_vec();
        out_dims.push(2 * k);
        let local_logits = head.forward(hidden)?;
        let local_vocab = local_logits.dim(candle_core::D::Minus1)?;
        let shard = self
            .lm_head_shard
            .as_ref()
            .filter(|s| s.local_vocab == local_vocab);
        let packed = match shard {
            Some(s) => crate::v100::qwen4_spec::sharded_vocab_topk_packed_with_peers(
                &local_logits,
                k,
                (s.rank * local_vocab) as u32,
                Some((&s.all_reduce, s.rank, s.world_size)),
                s.peers.as_ref(),
            )?,
            None => crate::v100::qwen4_spec::sharded_vocab_topk_packed(&local_logits, k, 0, None)?,
        };
        packed.reshape(out_dims)
    }

    #[cfg(feature = "v100")]
    pub(super) fn lm_head_sharded_argmax(
        &self,
        head: &dyn QuantMethod,
        hidden: &Tensor,
    ) -> Result<Tensor> {
        let local_logits = head.forward(hidden)?;
        let local_vocab = local_logits.dim(candle_core::D::Minus1)?;
        let shard = self
            .lm_head_shard
            .as_ref()
            .filter(|s| s.local_vocab == local_vocab);
        match shard {
            Some(s) => crate::v100::qwen4_spec::sharded_vocab_argmax(
                &local_logits,
                (s.rank * local_vocab) as u32,
                Some((&s.all_reduce, s.rank, s.world_size)),
            ),
            None => crate::v100::qwen4_spec::sharded_vocab_argmax(&local_logits, 0, None),
        }
    }

    pub(super) fn verify_full_logits_from_capture(&self) -> Result<Option<Tensor>> {
        let xs = self
            .last_verify_xs
            .lock()
            .expect("verify xs poisoned")
            .clone();
        let Some(xs) = xs else {
            return Ok(None);
        };
        self.lm_head_forward(&*self.lm_head, &xs).map(Some)
    }

    pub(super) fn speculative_verify_mutates_recurrent_state(&self) -> bool {
        #[cfg(feature = "v100")]
        if matches!(
            &*self.gdn_fast_ring.lock().expect("gdn fast ring poisoned"),
            GdnFastRingMode::Active(_) | GdnFastRingMode::Pending
        ) {
            return false;
        }
        true
    }

    pub(super) fn set_store_spec_hidden(&self, store: bool) {
        self.store_spec_hidden.store(store, Ordering::Relaxed);
        if store {
            let mut cache = self.cache.hybrid();
            if !cache.uses_recurrent_transition_log() && cache.recurrent_slots_used() == 0 {
                #[cfg(feature = "v100")]
                let want_transition = self.uses_leapquant_gdn(&cache)
                    || matches!(
                        &*self.gdn_fast_ring.lock().expect("gdn fast ring poisoned"),
                        GdnFastRingMode::Active(_) | GdnFastRingMode::Pending
                    );
                #[cfg(not(feature = "v100"))]
                let want_transition = self.uses_leapquant_gdn(&cache);
                if want_transition {
                    let _ = cache.configure_transition_lanes(
                        crate::v100::gdn_leapquant::LEAPQUANT_MAX_VERIFY_ROWS,
                    );
                }
            }
        } else {
            self.clear_spec_captures();
            self.clear_speculative_stash();
        }
    }

    pub(super) fn last_spec_capture(&self) -> Option<SpecCapture> {
        self.last_spec_capture
            .lock()
            .expect("spec capture poisoned")
            .clone()
    }

    pub(super) fn last_full_capture(&self) -> Option<SpecCapture> {
        self.last_full_capture
            .lock()
            .expect("spec capture poisoned")
            .take()
    }

    pub(super) fn take_spec_graph_state(&self) -> Option<SpecGraphState> {
        if !self.store_spec_hidden.load(Ordering::Relaxed) {
            return None;
        }
        Some(SpecGraphState {
            spec_capture: self
                .last_spec_capture
                .lock()
                .expect("spec capture poisoned")
                .take(),
            full_capture: self
                .last_full_capture
                .lock()
                .expect("spec capture poisoned")
                .take(),
            gdn_stash: self
                .gdn_replay_stash
                .lock()
                .expect("gdn stash poisoned")
                .take(),
            aux: self
                .last_verify_xs
                .lock()
                .expect("verify xs poisoned")
                .take()
                .into_iter()
                .collect(),
        })
    }

    /// Reinstalls a replayed graph's outputs; the stashes take the live batch's slots.
    pub(super) fn install_spec_graph_state(&self, state: &SpecGraphState) -> Result<()> {
        let mut gdn_stash = state.gdn_stash.clone();
        let slots = self
            .cache
            .hybrid()
            .state_indices_host()
            .map(ToOwned::to_owned);
        if let (Some(stash), Some(slots)) = (gdn_stash.as_mut(), slots.as_deref()) {
            refresh_gdn_stash_slots(stash, slots)?;
        }
        *self
            .last_spec_capture
            .lock()
            .expect("spec capture poisoned") = state.spec_capture.clone();
        *self
            .last_full_capture
            .lock()
            .expect("spec capture poisoned") = state.full_capture.clone();
        *self.last_verify_xs.lock().expect("verify xs poisoned") = state.aux.first().cloned();
        #[cfg(feature = "v100")]
        if let GdnFastRingMode::Active(ring) =
            &mut *self.gdn_fast_ring.lock().expect("gdn fast ring poisoned")
        {
            ring.last_zero_snap_rows = if gdn_stash.is_some() {
                state
                    .spec_capture
                    .as_ref()
                    .and_then(|c| c.hidden.dims3().ok())
                    .or_else(|| state.aux.first().and_then(|t| t.dims3().ok()))
                    .filter(|&(b, s, _)| ring.can_zero_snap(b, s))
                    .map_or(0, |(_, s, _)| s as u32)
            } else {
                0
            };
        }
        *self.gdn_replay_stash.lock().expect("gdn stash poisoned") = gdn_stash;
        Ok(())
    }

    pub(super) fn clear_spec_captures(&self) {
        *self
            .last_full_capture
            .lock()
            .expect("spec capture poisoned") = None;
        *self
            .last_spec_capture
            .lock()
            .expect("spec capture poisoned") = None;
        *self.last_verify_xs.lock().expect("verify xs poisoned") = None;
    }

    pub(super) fn clear_speculative_stash(&self) {
        // Keep last_spec_capture intact: speculative_propose runs right after speculative_commit.
        *self.gdn_replay_stash.lock().expect("gdn stash poisoned") = None;
        *self
            .last_ple_verify
            .lock()
            .expect("ple verify stash poisoned") = None;
        *self
            .last_full_capture
            .lock()
            .expect("spec capture poisoned") = None;
    }

    fn vote_all_ok(&self, local_ok: bool) -> Result<bool> {
        let Ok(comm) = self.mapper.get_comm_for(0) else {
            return Ok(local_ok);
        };
        let world = comm.world_size();
        if world <= 1 {
            return Ok(local_ok);
        }
        let reduce = mistralrs_quant::SumAllReduce::new(&comm);
        let flag = Tensor::new(&[if local_ok { 1.0f32 } else { 0.0f32 }], &self.device)?;
        let reduced = reduce.sum_all_reduce(&flag)?.to_vec1::<f32>()?;
        Ok(reduced.first().copied().unwrap_or(0.0) >= (world as f32) - 0.5)
    }

    /// Undoes the rejected tail of the last verify: each `(batch_idx, keep_rows)` keeps only its prefix.
    pub(super) fn replay_recurrent_prefixes(&self, rows: &[(usize, usize)]) -> Result<()> {
        if rows.is_empty() {
            return Ok(());
        }
        let gdn_stash = self
            .gdn_replay_stash
            .lock()
            .expect("gdn stash poisoned")
            .take()
            .ok_or_else(|| {
                candle_core::Error::msg("no GDN replay stash for speculative rollback")
            })?;
        replay_gdn_prefixes(
            &gdn_stash,
            rows,
            &mut self.cache.hybrid(),
            |idx| match &self.layers.get(idx)?.mixer {
                Mixer::Linear(gdn) => Some(gdn),
                Mixer::Attention(_) => None,
            },
        )?;
        self.rollback_ple_prefixes(rows)
    }

    pub(super) fn rollback_ple_prefixes(&self, rows: &[(usize, usize)]) -> Result<()> {
        let Some((slots, verify_len)) = self
            .last_ple_verify
            .lock()
            .expect("ple verify stash poisoned")
            .take()
        else {
            return Ok(());
        };
        if rows.is_empty() || verify_len == 0 {
            return Ok(());
        }
        let cache = self.cache.hybrid();
        let Some(HybridLayerCache::Recurrent(pool)) = cache.get(self.layers.len()) else {
            return Ok(());
        };
        let ring_len = super::ple::PLE_CONV_RING_WIDTH;
        let ring_mask = ring_len - 1;
        let mut rewind_slots = Vec::with_capacity(rows.len());
        let mut rewind_deltas = Vec::with_capacity(rows.len());
        for &(batch_idx, keep_rows) in rows {
            if keep_rows >= verify_len {
                continue;
            }
            let slot = *slots.get(batch_idx).ok_or_else(|| {
                candle_core::Error::msg(format!(
                    "PLE rollback batch index {batch_idx} exceeds {} slots",
                    slots.len()
                ))
            })?;
            if slot == u32::MAX {
                continue;
            }
            let delta = (ring_len - ((verify_len - keep_rows) & ring_mask)) & ring_mask;
            if delta != 0 {
                rewind_slots.push(slot);
                rewind_deltas.push(delta as u32);
            }
        }
        if rewind_slots.is_empty() {
            return Ok(());
        }
        #[cfg(feature = "v100")]
        if pool.device().is_cuda() && crate::v100::enabled() {
            if rewind_slots.len() <= crate::v100::qwen4_spec::SPEC_CURSORS_INLINE_MAX {
                return crate::v100::qwen4_spec::spec_cursors_advance_inline(
                    crate::v100::qwen4_spec::SpecCursorsAdvanceInlineArgs {
                        device: pool.device(),
                        slots: &rewind_slots,
                        keep_rows: Some(&rewind_deltas),
                        uniform_keep: 0,
                        gdn_cursor: None,
                        ple_hist_meta: Some(&pool.recurrent_state),
                        qsa_commit_state: None,
                    },
                );
            }
            let slots_gpu =
                Tensor::from_slice(&rewind_slots, (rewind_slots.len(),), pool.device())?;
            let deltas_gpu =
                Tensor::from_slice(&rewind_deltas, (rewind_deltas.len(),), pool.device())?;
            return crate::v100::qwen4_spec::spec_cursors_advance(
                crate::v100::qwen4_spec::SpecCursorsAdvanceArgs {
                    device: pool.device(),
                    slots: &slots_gpu,
                    keep_rows: Some(&deltas_gpu),
                    uniform_keep: 0,
                    gdn_cursor: None,
                    ple_hist_meta: Some(&pool.recurrent_state),
                    qsa_commit_state: None,
                },
            );
        }
        let meta_cpu = pool.recurrent_state.to_device(&Device::Cpu)?;
        for (&slot, &delta) in rewind_slots.iter().zip(&rewind_deltas) {
            let s = slot as usize;
            let mut row = meta_cpu.narrow(0, s, 1)?.flatten_all()?.to_vec1::<f32>()?;
            let head = (row[ring_len] as usize + delta as usize) & ring_mask;
            row[ring_len] = head as f32;
            let updated = Tensor::from_vec(row, (1, super::ple::PLE_META_STRIDE), pool.device())?;
            pool.recurrent_state.slice_set(&updated, 0, s)?;
        }
        Ok(())
    }

    #[cfg(feature = "v100")]
    fn sync_gdn_fast_ring_slots(
        &self,
        cache: &HybridCache,
        ring: &mut GdnFastRingState,
        slots: &[u32],
        to_pool: bool,
    ) -> Result<()> {
        if slots.is_empty() {
            return Ok(());
        }
        let mut by_loc: HashMap<candle_core::DeviceLocation, Tensor> = HashMap::new();
        for (&idx, layer_ring) in &ring.layers {
            let Some(HybridLayerCache::Recurrent(pool)) = cache.get(idx) else {
                continue;
            };
            let loc = pool.device().location();
            let Some((dev, cursor)) = ring.cursors.get(&loc) else {
                continue;
            };
            let slots_gpu = match by_loc.get(&loc) {
                Some(t) => t.clone(),
                None => {
                    let t = Tensor::from_slice(slots, (slots.len(),), dev)?;
                    by_loc.insert(loc, t.clone());
                    t
                }
            };
            crate::v100::qwen4_spec::gdn_fast_ring_sync(
                crate::v100::qwen4_spec::GdnFastRingSyncArgs {
                    pool_conv: &pool.conv_state,
                    conv_ring: &layer_ring.conv_ring,
                    pool_rec: &pool.recurrent_state,
                    rec_ring: &layer_ring.rec_ring,
                    ring_cursor: cursor,
                    slots: &slots_gpu,
                    ring_lanes: ring.lanes,
                    to_pool,
                },
            )?;
        }
        if to_pool {
            for &s in slots {
                if let Some(flag) = ring.ahead.get_mut(s as usize) {
                    *flag = false;
                }
            }
        }
        Ok(())
    }

    #[cfg(feature = "v100")]
    fn ensure_gdn_fast_ring(&self, cache: &mut HybridCache, active_batch: usize) -> Result<usize> {
        let mut guard = self.gdn_fast_ring.lock().expect("gdn fast ring poisoned");
        let cap = cache.recurrent_capacity();
        if cap == 0 {
            return Ok(0);
        }
        let host_kv = self.has_cold_qsa_tier() || crate::v100::qsa_cold_tier::host_kv_enabled();
        let max_cap = gdn_fast_ring_capacity_cap(host_kv);
        let batch_allowed = !host_kv || active_batch <= HOST_KV_FAST_RING_MAX_SERVING_BATCH;
        match &mut *guard {
            GdnFastRingMode::Disabled => Ok(0),
            GdnFastRingMode::Active(ring) => {
                if cap <= ring.capacity && batch_allowed {
                    return Ok(ring.lanes);
                }
                if cap <= max_cap && batch_allowed {
                    let delta = cap - ring.capacity;
                    let mut fits = true;
                    let mut per_dev_extra: HashMap<candle_core::DeviceLocation, (Device, usize)> =
                        HashMap::new();
                    for (idx, layer) in self.layers.iter().enumerate() {
                        let Mixer::Linear(gdn) = &layer.mixer else {
                            continue;
                        };
                        let pool = match cache.get(idx) {
                            Some(HybridLayerCache::Recurrent(pool)) => Some(pool),
                            _ => None,
                        };
                        let Some((num_k_heads, num_v_heads, conv_dim, conv_width)) =
                            gdn.v100_fast_ring_dims(pool, self.dtype)
                        else {
                            fits = false;
                            break;
                        };
                        let dev = self.mapper.device_for(idx, false).unwrap_or(&self.device);
                        let conv_b =
                            delta * ring.lanes * conv_dim * conv_width * self.dtype.size_in_bytes();
                        let rec_b =
                            delta * ring.lanes * num_v_heads * GDN_HEAD_DIM * GDN_HEAD_DIM * 4;
                        let stash_b = if ring.zero_snap_max_rows > 0 {
                            let rows = ring.zero_snap_max_rows;
                            let kv_b = delta
                                * rows
                                * (num_k_heads + num_v_heads)
                                * GDN_HEAD_DIM
                                * self.dtype.size_in_bytes();
                            let gb_b = delta * rows * num_v_heads * 2 * 4;
                            kv_b + gb_b
                        } else {
                            0
                        };
                        let entry = per_dev_extra
                            .entry(dev.location())
                            .or_insert_with(|| (dev.clone(), 0));
                        entry.1 = entry.1.saturating_add(conv_b + rec_b + stash_b);
                    }
                    if fits {
                        for (_, (dev, extra)) in &per_dev_extra {
                            if cuda_free_bytes(dev).is_some_and(|free| {
                                free < extra.saturating_add(GDN_FAST_RING_GROW_HEADROOM_BYTES)
                            }) {
                                fits = false;
                                break;
                            }
                        }
                    }
                    // All TP ranks must agree on fast-ring growth so graph/kernel selection never diverges.
                    fits = self.vote_all_ok(fits)?;
                    if fits {
                        for (_, (dev, cursor)) in &mut ring.cursors {
                            let extra = Tensor::zeros((delta,), DType::U32, dev)?;
                            *cursor = Tensor::cat(&[&*cursor, &extra], 0)?;
                        }
                        for layer_ring in ring.layers.values_mut() {
                            let mut c_dims = layer_ring.conv_ring.dims().to_vec();
                            c_dims[0] = delta;
                            let c_extra = Tensor::zeros(
                                c_dims,
                                layer_ring.conv_ring.dtype(),
                                layer_ring.conv_ring.device(),
                            )?;
                            layer_ring.conv_ring =
                                Tensor::cat(&[&layer_ring.conv_ring, &c_extra], 0)?;
                            let mut r_dims = layer_ring.rec_ring.dims().to_vec();
                            r_dims[0] = delta;
                            let r_extra =
                                Tensor::zeros(r_dims, DType::F32, layer_ring.rec_ring.device())?;
                            layer_ring.rec_ring =
                                Tensor::cat(&[&layer_ring.rec_ring, &r_extra], 0)?;
                            if let Some(stash) = layer_ring.zero_snap.as_mut() {
                                stash.grow(delta)?;
                            }
                        }
                        ring.owners.resize(cap, None);
                        ring.ahead.resize(cap, false);
                        ring.capacity = cap;
                        ring.rebuild_replay_tables(self.dtype)?;
                        return Ok(ring.lanes);
                    }
                }
                let dirty_slots: Vec<u32> = ring
                    .ahead
                    .iter()
                    .enumerate()
                    .filter_map(|(s, &ahead)| ahead.then_some(s as u32))
                    .collect();
                self.sync_gdn_fast_ring_slots(cache, ring, &dirty_slots, true)?;
                *guard = GdnFastRingMode::Disabled;
                drop(guard);
                if cache.recurrent_slots_used() == 0 {
                    cache.enable_gdn_leapquant()?;
                } else if cache.uses_recurrent_transition_log() {
                    self.gdn_transition_layers().reserve(cache)?;
                }
                Ok(0)
            }
            GdnFastRingMode::Pending => {
                let lanes = self
                    .gdn_fast_ring_target_lanes
                    .load(Ordering::Relaxed)
                    .max(cache.checkpoint_lanes().saturating_add(1))
                    .clamp(GDN_FAST_RING_MIN_LANES, GDN_FAST_RING_MAX_LANES);
                let mut fits = cap <= max_cap && batch_allowed;
                let mut per_dev_bytes: HashMap<candle_core::DeviceLocation, (Device, usize)> =
                    HashMap::new();
                let zero_snap_rows =
                    if crate::v100::qwen4_spec::gdn_zero_snap_enabled() && lanes > 1 {
                        lanes - 1
                    } else {
                        0
                    };
                if fits {
                    for (idx, layer) in self.layers.iter().enumerate() {
                        let Mixer::Linear(gdn) = &layer.mixer else {
                            continue;
                        };
                        let pool = match cache.get(idx) {
                            Some(HybridLayerCache::Recurrent(pool)) => Some(pool),
                            _ => None,
                        };
                        let Some((num_k_heads, num_v_heads, conv_dim, conv_width)) =
                            gdn.v100_fast_ring_dims(pool, self.dtype)
                        else {
                            fits = false;
                            break;
                        };
                        let dev = self.mapper.device_for(idx, false).unwrap_or(&self.device);
                        if !dev.is_cuda() {
                            fits = false;
                            break;
                        }
                        let conv_b =
                            cap * lanes * conv_dim * conv_width * self.dtype.size_in_bytes();
                        let rec_b = cap * lanes * num_v_heads * GDN_HEAD_DIM * GDN_HEAD_DIM * 4;
                        let stash_b = if zero_snap_rows > 0 {
                            let kv_b = cap
                                * zero_snap_rows
                                * (num_k_heads + num_v_heads)
                                * GDN_HEAD_DIM
                                * self.dtype.size_in_bytes();
                            let gb_b = cap * zero_snap_rows * num_v_heads * 2 * 4;
                            kv_b + gb_b
                        } else {
                            0
                        };
                        let entry = per_dev_bytes
                            .entry(dev.location())
                            .or_insert_with(|| (dev.clone(), 0));
                        entry.1 = entry.1.saturating_add(conv_b + rec_b + stash_b);
                    }
                }
                if fits {
                    for (_, (dev, need)) in &per_dev_bytes {
                        if cuda_free_bytes(dev).is_some_and(|free| {
                            free < need.saturating_add(GDN_FAST_RING_VRAM_HEADROOM_BYTES)
                        }) {
                            fits = false;
                            break;
                        }
                    }
                }
                // All TP ranks must agree on fast-ring init so LeapQuant vs fast-ring never diverges.
                fits = self.vote_all_ok(fits)?;
                if !fits {
                    *guard = GdnFastRingMode::Disabled;
                    drop(guard);
                    cache.enable_gdn_leapquant()?;
                    tracing::info!(
                        capacity = cap,
                        lanes,
                        "GDN fast snapshot ring skipped; enabled LeapQuant GDN fallback"
                    );
                    return Ok(0);
                }
                let mut cursors = HashMap::new();
                for (loc, (dev, _)) in &per_dev_bytes {
                    crate::v100::qwen4_spec::prewarm_gdn_l2_sync(dev)?;
                    cursors.insert(*loc, (dev.clone(), Tensor::zeros((cap,), DType::U32, dev)?));
                }
                let mut ring_layers = HashMap::new();
                let mut total_mib = 0usize;
                let mut max_v_heads = 0usize;
                for (idx, layer) in self.layers.iter().enumerate() {
                    let Mixer::Linear(gdn) = &layer.mixer else {
                        continue;
                    };
                    let pool = match cache.get(idx) {
                        Some(HybridLayerCache::Recurrent(pool)) => Some(pool),
                        _ => None,
                    };
                    let (num_k_heads, num_v_heads, conv_dim, conv_width) = gdn
                        .v100_fast_ring_dims(pool, self.dtype)
                        .expect("validated above");
                    max_v_heads = max_v_heads.max(num_v_heads);
                    let dev = self.mapper.device_for(idx, false).unwrap_or(&self.device);
                    let conv_ring =
                        Tensor::zeros((cap, lanes, conv_dim, conv_width), self.dtype, dev)?;
                    let rec_ring = Tensor::zeros(
                        (cap, lanes, num_v_heads, GDN_HEAD_DIM, GDN_HEAD_DIM),
                        DType::F32,
                        dev,
                    )?;
                    let zero_snap = if zero_snap_rows > 0 {
                        Some(crate::v100::qwen4_spec::GdnZeroSnapStash::new(
                            cap,
                            zero_snap_rows,
                            num_k_heads,
                            num_v_heads,
                            self.dtype,
                            dev,
                        )?)
                    } else {
                        None
                    };
                    total_mib += (conv_ring.elem_count() * self.dtype.size_in_bytes()
                        + rec_ring.elem_count() * 4)
                        >> 20;
                    ring_layers.insert(
                        idx,
                        GdnFastRingLayer {
                            conv_ring,
                            rec_ring,
                            zero_snap,
                            num_k_heads,
                            num_v_heads,
                            conv_dim,
                            conv_width,
                            tiled_v_heads: gdn.is_tiled_v_heads(),
                        },
                    );
                }
                let mut ring_state = GdnFastRingState {
                    capacity: cap,
                    lanes,
                    max_v_heads,
                    zero_snap_max_rows: zero_snap_rows,
                    last_zero_snap_rows: 0,
                    owners: vec![None; cap],
                    ahead: vec![false; cap],
                    cursors,
                    layers: ring_layers,
                    replay_tables: HashMap::new(),
                };
                ring_state.rebuild_replay_tables(self.dtype)?;
                *guard = GdnFastRingMode::Active(ring_state);
                tracing::info!(
                    capacity = cap,
                    lanes,
                    total_mib,
                    "GDN lossless fast snapshot ring enabled"
                );
                Ok(lanes)
            }
        }
    }

    #[cfg(feature = "v100")]
    fn advance_ple_and_qsa_cursors(
        &self,
        cache: &HybridCache,
        slots: &[u32],
        keep_rows: &[u32],
        gdn_ring: Option<&mut GdnFastRingState>,
    ) -> Result<()> {
        if slots.is_empty() {
            return Ok(());
        }
        let mut devices: Vec<Device> = Vec::new();
        let mut push_dev = |dev: &Device| {
            if dev.is_cuda() && !devices.iter().any(|d| d.same_device(dev)) {
                devices.push(dev.clone());
            }
        };
        let ple_pool = match cache.get(self.layers.len()) {
            Some(HybridLayerCache::Recurrent(pool)) => {
                push_dev(pool.device());
                Some(pool)
            }
            _ => None,
        };
        let qsa_states = self
            .qsa_commit_state
            .lock()
            .expect("qsa commit state poisoned");
        for (dev, _) in qsa_states.values() {
            push_dev(dev);
        }
        if let Some(ring) = gdn_ring.as_deref() {
            for (dev, _) in ring.cursors.values() {
                push_dev(dev);
            }
        }
        for dev in &devices {
            let loc = dev.location();
            let gdn_cursor = gdn_ring
                .as_deref()
                .and_then(|ring| ring.cursors.get(&loc).map(|(_, c)| (c, ring.lanes)));
            let ple_hist_meta = ple_pool
                .filter(|pool| pool.device().same_device(dev))
                .map(|pool| &pool.recurrent_state);
            let qsa_commit_state = qsa_states.get(&loc).map(|(_, cs)| cs);
            if gdn_cursor.is_none() && ple_hist_meta.is_none() && qsa_commit_state.is_none() {
                continue;
            }
            if slots.len() <= crate::v100::qwen4_spec::SPEC_CURSORS_INLINE_MAX
                && slots.len() == keep_rows.len()
            {
                crate::v100::qwen4_spec::spec_cursors_advance_inline(
                    crate::v100::qwen4_spec::SpecCursorsAdvanceInlineArgs {
                        device: dev,
                        slots,
                        keep_rows: Some(keep_rows),
                        uniform_keep: 0,
                        gdn_cursor,
                        ple_hist_meta,
                        qsa_commit_state,
                    },
                )?;
            } else {
                let slots_gpu = Tensor::from_slice(slots, (slots.len(),), dev)?;
                let keep_gpu = Tensor::from_slice(keep_rows, (keep_rows.len(),), dev)?;
                crate::v100::qwen4_spec::spec_cursors_advance(
                    crate::v100::qwen4_spec::SpecCursorsAdvanceArgs {
                        device: dev,
                        slots: &slots_gpu,
                        keep_rows: Some(&keep_gpu),
                        uniform_keep: 0,
                        gdn_cursor,
                        ple_hist_meta,
                        qsa_commit_state,
                    },
                )?;
            }
        }
        drop(qsa_states);
        if self.raw_tail_enabled {
            let commits: Vec<(u32, usize)> = slots
                .iter()
                .copied()
                .zip(keep_rows.iter().map(|&k| k as usize))
                .filter(|&(s, _)| s != u32::MAX)
                .collect();
            for layer in &self.layers {
                if let Mixer::Attention(qsa) = &layer.mixer {
                    qsa.advance_raw_tail_progress(&commits);
                }
            }
        }
        if let Some(ring) = gdn_ring {
            for &s in slots {
                if let Some(flag) = ring.ahead.get_mut(s as usize) {
                    *flag = true;
                }
            }
        }
        Ok(())
    }

    fn gdn_transition_layers(&self) -> GdnTransitionLayers<'_> {
        GdnTransitionLayers {
            layers: self
                .layers
                .iter()
                .enumerate()
                .filter_map(|(idx, layer)| match &layer.mixer {
                    Mixer::Linear(gdn) => Some((idx, gdn)),
                    Mixer::Attention(_) => None,
                })
                .collect(),
            dtype: self.dtype,
            device: &self.device,
        }
    }

    fn uses_leapquant_gdn(&self, cache: &HybridCache) -> bool {
        let mut has_linear = false;
        for (idx, layer) in self.layers.iter().enumerate() {
            if let Mixer::Linear(gdn) = &layer.mixer {
                has_linear = true;
                let Some(HybridLayerCache::Recurrent(pool)) = cache.get(idx) else {
                    return false;
                };
                if !gdn.leapquant_supported(pool, self.dtype) {
                    return false;
                }
            }
        }
        has_linear
    }

    fn flush_leapquant_slots(&self, cache: &HybridCache, slots: &[u32]) -> Result<()> {
        if slots.is_empty() {
            return Ok(());
        }
        let mut by_device: Vec<(Device, Vec<(usize, &GatedDeltaNet)>)> = Vec::new();
        for (idx, layer) in self.layers.iter().enumerate() {
            let Mixer::Linear(gdn) = &layer.mixer else {
                continue;
            };
            let Some(HybridLayerCache::Recurrent(pool)) = cache.get(idx) else {
                continue;
            };
            if let Some((_, group)) = by_device
                .iter_mut()
                .find(|(dev, _)| dev.same_device(pool.device()))
            {
                group.push((idx, gdn));
            } else {
                by_device.push((pool.device().clone(), vec![(idx, gdn)]));
            }
        }
        for (device, group) in by_device {
            let mut slot_tensor: Option<Tensor> = None;
            for (idx, gdn) in group {
                let Some(HybridLayerCache::Recurrent(pool)) = cache.get(idx) else {
                    continue;
                };
                let Some(lq) = pool.leapquant() else {
                    continue;
                };
                if !slots
                    .iter()
                    .any(|&s| s != u32::MAX && lq.slot_needs_flush(s as usize, 1))
                {
                    continue;
                }
                let tensor = match &slot_tensor {
                    Some(t) => t,
                    None => {
                        slot_tensor =
                            Some(Tensor::from_vec(slots.to_vec(), (slots.len(),), &device)?);
                        slot_tensor.as_ref().expect("just inserted")
                    }
                };
                crate::v100::gdn_leapquant::flush_cuda(
                    crate::v100::gdn_leapquant::LeapQuantFlushCtx {
                        recurrent_state: &pool.recurrent_state,
                        leapquant: lq,
                        slots: tensor,
                        tiled_v_heads: gdn.is_tiled_v_heads(),
                        min_flush_window: 1,
                    },
                )?;
                lq.mark_slots_flushed(slots, 1);
            }
        }
        Ok(())
    }

    fn stage_leapquant_prefixes(
        &self,
        cache: &HybridCache,
        stash: &GdnReplayStash,
        rows: &[SpeculativeCommitRow],
    ) -> Result<bool> {
        if stash.layers.is_empty()
            || !stash
                .layers
                .iter()
                .all(|layer| matches!(layer.rollback, GdnLayerRollback::Transition(_)))
        {
            return Ok(false);
        }
        let batch_size = stash.slots.len();
        if rows.len() != batch_size {
            candle_core::bail!(
                "LeapQuant GDN commit has {} rows for a {batch_size}-row stash",
                rows.len()
            );
        }
        let max_rows = cache
            .checkpoint_lanes()
            .min(crate::v100::gdn_leapquant::LEAPQUANT_MAX_VERIFY_ROWS);
        let mut keep_opt = vec![None; batch_size];
        let mut terminal_slots = Vec::new();
        for row in rows {
            if row.keep_rows == 0 || row.keep_rows > max_rows {
                candle_core::bail!(
                    "LeapQuant GDN commit row {} keeps {}, expected 1..={max_rows}",
                    row.batch_idx,
                    row.keep_rows
                );
            }
            let dst = keep_opt.get_mut(row.batch_idx).ok_or_else(|| {
                candle_core::Error::msg(format!(
                    "LeapQuant GDN stash has no batch row {}",
                    row.batch_idx
                ))
            })?;
            if dst.is_some() {
                candle_core::bail!(
                    "LeapQuant GDN commit contains batch row {} more than once",
                    row.batch_idx
                );
            }
            *dst = Some(row.keep_rows as u32);
            if row.terminal {
                let slot = stash.slots[row.batch_idx];
                if slot != u32::MAX && !terminal_slots.contains(&slot) {
                    terminal_slots.push(slot);
                }
            }
        }
        let keep_rows_host = keep_opt
            .into_iter()
            .enumerate()
            .map(|(idx, val)| {
                val.ok_or_else(|| {
                    candle_core::Error::msg(format!("LeapQuant GDN commit missing batch row {idx}"))
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let mut by_device: Vec<(Device, Vec<(usize, &GatedDeltaNet)>)> = Vec::new();
        for layer_stash in &stash.layers {
            let idx = layer_stash.layer_idx;
            let Some(Mixer::Linear(gdn)) = self.layers.get(idx).map(|l| &l.mixer) else {
                candle_core::bail!("LeapQuant GDN stash references non-linear layer {idx}");
            };
            let Some(HybridLayerCache::Recurrent(pool)) = cache.get(idx) else {
                candle_core::bail!("LeapQuant GDN layer {idx} has no recurrent pool");
            };
            if let Some((_, group)) = by_device
                .iter_mut()
                .find(|(dev, _)| dev.same_device(pool.device()))
            {
                group.push((idx, gdn));
            } else {
                by_device.push((pool.device().clone(), vec![(idx, gdn)]));
            }
        }

        for (device, group) in by_device {
            let slots_tensor = Tensor::from_vec(stash.slots.clone(), (batch_size,), &device)?;
            let keep_tensor = Tensor::from_vec(keep_rows_host.clone(), (batch_size,), &device)?;
            let mut cached_win_flush: Option<(Vec<u32>, Tensor)> = None;
            let mut cached_term_flush: Option<(Vec<u32>, Tensor)> = None;

            for (idx, gdn) in group {
                let Some(HybridLayerCache::Recurrent(pool)) = cache.get(idx) else {
                    candle_core::bail!("LeapQuant GDN layer {idx} has no recurrent pool");
                };
                let Some(lq) = pool.leapquant() else {
                    candle_core::bail!("LeapQuant GDN layer {idx} pool missing sidecar");
                };
                crate::v100::gdn_leapquant::commit_cuda(
                    crate::v100::gdn_leapquant::LeapQuantCommitCtx {
                        conv_state: &pool.conv_state,
                        leapquant: lq,
                        slots: &slots_tensor,
                        keep_rows: &keep_tensor,
                    },
                )?;
                let win_slots =
                    lq.record_commit_and_collect_flush_slots(&stash.slots, &keep_rows_host, &[]);
                if !win_slots.is_empty() {
                    let flush_tensor = match &cached_win_flush {
                        Some((prev, tensor)) if *prev == win_slots => tensor,
                        _ => {
                            let t =
                                Tensor::from_vec(win_slots.clone(), (win_slots.len(),), &device)?;
                            cached_win_flush = Some((win_slots.clone(), t));
                            &cached_win_flush.as_ref().expect("just inserted").1
                        }
                    };
                    crate::v100::gdn_leapquant::flush_cuda(
                        crate::v100::gdn_leapquant::LeapQuantFlushCtx {
                            recurrent_state: &pool.recurrent_state,
                            leapquant: lq,
                            slots: flush_tensor,
                            tiled_v_heads: gdn.is_tiled_v_heads(),
                            min_flush_window: crate::v100::gdn_leapquant::LEAPQUANT_FLUSH_WIN,
                        },
                    )?;
                    lq.mark_slots_flushed(
                        &win_slots,
                        crate::v100::gdn_leapquant::LEAPQUANT_FLUSH_WIN as u32,
                    );
                }
                if !terminal_slots.is_empty() {
                    let term_pending: Vec<u32> = terminal_slots
                        .iter()
                        .copied()
                        .filter(|&s| lq.slot_needs_flush(s as usize, 1))
                        .collect();
                    if !term_pending.is_empty() {
                        let flush_tensor = match &cached_term_flush {
                            Some((prev, tensor)) if *prev == term_pending => tensor,
                            _ => {
                                let t = Tensor::from_vec(
                                    term_pending.clone(),
                                    (term_pending.len(),),
                                    &device,
                                )?;
                                cached_term_flush = Some((term_pending.clone(), t));
                                &cached_term_flush.as_ref().expect("just inserted").1
                            }
                        };
                        crate::v100::gdn_leapquant::flush_cuda(
                            crate::v100::gdn_leapquant::LeapQuantFlushCtx {
                                recurrent_state: &pool.recurrent_state,
                                leapquant: lq,
                                slots: flush_tensor,
                                tiled_v_heads: gdn.is_tiled_v_heads(),
                                min_flush_window: 1,
                            },
                        )?;
                        lq.mark_slots_flushed(&term_pending, 1);
                    }
                }
            }
        }
        #[cfg(feature = "v100")]
        self.advance_ple_and_qsa_cursors(cache, &stash.slots, &keep_rows_host, None)?;
        Ok(true)
    }

    pub(super) fn supports_recurrent_speculative_transitions(&self) -> bool {
        #[cfg(feature = "v100")]
        if matches!(
            &*self.gdn_fast_ring.lock().expect("gdn fast ring poisoned"),
            GdnFastRingMode::Active(_) | GdnFastRingMode::Pending
        ) {
            return true;
        }
        let cache = self.cache.hybrid();
        self.uses_leapquant_gdn(&cache) || self.gdn_transition_layers().supported(&cache)
    }

    pub(super) fn reserve_recurrent_transition_storage(&self) -> Result<bool> {
        let mut cache = self.cache.hybrid();
        #[cfg(feature = "v100")]
        if self.ensure_gdn_fast_ring(&mut cache, 0)? > 0 {
            return Ok(true);
        }
        if self.uses_leapquant_gdn(&cache) {
            return Ok(false);
        }
        self.gdn_transition_layers().reserve(&mut cache)
    }

    pub(super) fn apply_current_recurrent_transitions(&self) -> Result<bool> {
        #[cfg(feature = "v100")]
        if matches!(
            &*self.gdn_fast_ring.lock().expect("gdn fast ring poisoned"),
            GdnFastRingMode::Active(_) | GdnFastRingMode::Pending
        ) {
            return Ok(true);
        }
        let cache = self.cache.hybrid();
        if self.uses_leapquant_gdn(&cache) {
            return Ok(true);
        }
        self.gdn_transition_layers()
            .apply_pending_for_current_batch(&cache)
    }

    pub(super) fn flush_current_recurrent_state(&self) -> Result<()> {
        let cache = self.cache.hybrid();
        #[cfg(feature = "v100")]
        if let GdnFastRingMode::Active(ring) =
            &mut *self.gdn_fast_ring.lock().expect("gdn fast ring poisoned")
        {
            if let Some(host_slots) = cache.state_indices_host() {
                let dirty: Vec<u32> = host_slots
                    .iter()
                    .copied()
                    .filter(|&s| {
                        s != u32::MAX && ring.ahead.get(s as usize).copied().unwrap_or(false)
                    })
                    .collect();
                return self.sync_gdn_fast_ring_slots(&cache, ring, &dirty, true);
            }
            return Ok(());
        }
        if self.uses_leapquant_gdn(&cache) {
            return Ok(());
        }
        let has_slots = cache
            .state_indices()
            .is_some_and(|slots| slots.elem_count() != 0);
        if has_slots
            && cache.uses_recurrent_transition_log()
            && !self
                .gdn_transition_layers()
                .apply_pending_for_current_batch(&cache)?
        {
            candle_core::bail!("Qwen4-Exp pending recurrent transitions cannot be applied");
        }
        Ok(())
    }

    pub(super) fn flush_recurrent_transitions_for_sequences(
        &self,
        seq_ids: &[usize],
    ) -> Result<()> {
        #[cfg(feature = "v100")]
        if let Some(tier) = &self.cold_qsa_tier {
            let owners: Vec<u64> = seq_ids.iter().map(|&id| id as u64).collect();
            tier.evict_sequences(&owners);
        }
        let cache = self.cache.hybrid();
        let slots = cache.recurrent_slots_for_sequences(seq_ids);
        #[cfg(feature = "v100")]
        if let GdnFastRingMode::Active(ring) =
            &mut *self.gdn_fast_ring.lock().expect("gdn fast ring poisoned")
        {
            let dirty: Vec<u32> = slots
                .iter()
                .copied()
                .filter(|&s| s != u32::MAX && ring.ahead.get(s as usize).copied().unwrap_or(false))
                .collect();
            self.sync_gdn_fast_ring_slots(&cache, ring, &dirty, true)?;
            for &s in &slots {
                if let Some(owner) = ring.owners.get_mut(s as usize) {
                    *owner = None;
                }
            }
            return Ok(());
        }
        if self.uses_leapquant_gdn(&cache) {
            return self.flush_leapquant_slots(&cache, &slots);
        }
        if cache.uses_recurrent_transition_log()
            && !self
                .gdn_transition_layers()
                .apply_pending_for_slots(&cache, &slots)?
            && !slots.is_empty()
        {
            candle_core::bail!("Qwen4-Exp pending recurrent transitions cannot be applied");
        }
        Ok(())
    }

    /// Publishes every row's accepted prefix to the transition log; `false` means the stash needs a replay.
    pub(super) fn stage_recurrent_prefixes(&self, rows: &[SpeculativeCommitRow]) -> Result<bool> {
        if rows.is_empty() {
            return Ok(true);
        }
        let Some(stash) = self
            .gdn_replay_stash
            .lock()
            .expect("gdn stash poisoned")
            .clone()
        else {
            candle_core::bail!("no GDN transition stash for speculative commit");
        };
        let cache = self.cache.hybrid();
        #[cfg(feature = "v100")]
        if let GdnFastRingMode::Active(ring) =
            &mut *self.gdn_fast_ring.lock().expect("gdn fast ring poisoned")
        {
            let batch_size = stash.slots.len();
            if rows.len() != batch_size {
                candle_core::bail!(
                    "GDN fast ring commit has {} rows for a {batch_size}-row stash",
                    rows.len()
                );
            }
            let max_rows = (ring.lanes - 1).min(cache.checkpoint_lanes());
            let mut keep_opt = vec![None; batch_size];
            let mut terminal_slots = Vec::new();
            for row in rows {
                if row.keep_rows == 0 || row.keep_rows > max_rows {
                    candle_core::bail!(
                        "GDN fast ring commit row {} keeps {}, expected 1..={max_rows}",
                        row.batch_idx,
                        row.keep_rows
                    );
                }
                let dst = keep_opt.get_mut(row.batch_idx).ok_or_else(|| {
                    candle_core::Error::msg(format!(
                        "GDN fast ring stash has no batch row {}",
                        row.batch_idx
                    ))
                })?;
                if dst.is_some() {
                    candle_core::bail!(
                        "GDN fast ring commit contains batch row {} more than once",
                        row.batch_idx
                    );
                }
                *dst = Some(row.keep_rows as u32);
                if row.terminal {
                    let slot = stash.slots[row.batch_idx];
                    if slot != u32::MAX && !terminal_slots.contains(&slot) {
                        terminal_slots.push(slot);
                    }
                }
            }
            let keep_rows_host = keep_opt
                .into_iter()
                .enumerate()
                .map(|(idx, val)| {
                    val.ok_or_else(|| {
                        candle_core::Error::msg(format!(
                            "GDN fast ring commit missing batch row {idx}"
                        ))
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            if ring.last_zero_snap_rows > 0 {
                let written_rows = ring.last_zero_snap_rows;
                for (loc, table) in &ring.replay_tables {
                    if let Some((_, cursor)) = ring.cursors.get(loc) {
                        crate::v100::qwen4_spec::replay_gdn_fast_ring_batch_inline(
                            table,
                            cursor,
                            ring.lanes,
                            &stash.slots,
                            &keep_rows_host,
                            written_rows,
                        )?;
                    }
                }
                ring.last_zero_snap_rows = 0;
            }
            self.advance_ple_and_qsa_cursors(&cache, &stash.slots, &keep_rows_host, Some(ring))?;
            if !terminal_slots.is_empty() {
                self.sync_gdn_fast_ring_slots(&cache, ring, &terminal_slots, true)?;
            }
            return Ok(true);
        }
        if self.uses_leapquant_gdn(&cache) {
            return self.stage_leapquant_prefixes(&cache, &stash, rows);
        }
        let staged = self
            .gdn_transition_layers()
            .stage_prefixes(&cache, &stash, rows)?;
        let mut keep_rows_host = vec![0u32; stash.slots.len()];
        for row in rows {
            if let Some(dst) = keep_rows_host.get_mut(row.batch_idx) {
                *dst = row.keep_rows as u32;
            }
        }
        #[cfg(feature = "v100")]
        self.advance_ple_and_qsa_cursors(&cache, &stash.slots, &keep_rows_host, None)?;
        if let Some(HybridLayerCache::Recurrent(pool)) = cache.get(self.layers.len()) {
            if !pool.device().is_cuda() {
                let meta_cpu = pool.recurrent_state.to_device(&Device::Cpu)?;
                for (&slot, &keep) in stash.slots.iter().zip(&keep_rows_host) {
                    if slot == u32::MAX || keep == 0 {
                        continue;
                    }
                    let s = slot as usize;
                    let mut row = meta_cpu.narrow(0, s, 1)?.flatten_all()?.to_vec1::<f32>()?;
                    let ring_len = super::ple::PLE_CONV_RING_WIDTH;
                    let head = (row[ring_len] as usize + keep as usize) & (ring_len - 1);
                    row[ring_len] = head as f32;
                    let updated =
                        Tensor::from_vec(row, (1, super::ple::PLE_META_STRIDE), pool.device())?;
                    pool.recurrent_state.slice_set(&updated, 0, s)?;
                }
            }
        }
        Ok(staged)
    }

    /// The decode step is graph-capturable unless PLE runs on host or host-KV QSA runs dynamic DMA.
    #[cfg(feature = "cuda")]
    pub fn supports_decode_graphs(&self) -> bool {
        if self.has_cold_qsa_tier() || crate::v100::qsa_cold_tier::host_kv_enabled() {
            return false;
        }
        self.layers
            .iter()
            .filter_map(|layer| layer.ple.as_ref())
            .all(PleLayer::gathers_on_device)
    }

    pub fn embed_tokens(&self, input_ids: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "v100")]
        if let Some(shard) = &self.embed_shard {
            return shard.forward(input_ids);
        }
        self.embed_tokens.embedding_forward(input_ids, self.dtype)
    }

    /// `(start, len)` of every logical sequence on the flattened token axis of `xs: [b, s, h]`.
    fn sequence_spans(xs: &Tensor, ctx: &ModelForwardContext<'_>) -> Result<Vec<(usize, usize)>> {
        let (batch, seq_len, _) = xs.dims3()?;
        let query_lens = ctx
            .paged_input_metadata()
            .and_then(|metadata| metadata.query_lens.clone());
        if ctx.flash_params().packed {
            let query_lens = query_lens.ok_or_else(|| {
                candle_core::Error::msg("packed Qwen4-Exp prefill requires query lengths")
            })?;
            let mut start = 0;
            return Ok(query_lens
                .into_iter()
                .map(|len| {
                    let span = (start, len);
                    start += len;
                    span
                })
                .collect());
        }
        Ok((0..batch)
            .map(|b| {
                let len = query_lens
                    .as_ref()
                    .and_then(|lens| lens.get(b).copied())
                    .unwrap_or(seq_len)
                    .min(seq_len);
                (b * seq_len, len)
            })
            .collect())
    }

    /// Kv length after this step of every logical sequence.
    fn kv_lens(spans: &[(usize, usize)], ctx: &ModelForwardContext<'_>) -> Vec<usize> {
        if let Some(lens) = ctx
            .paged_input_metadata()
            .and_then(|metadata| metadata.full_paged_context_lens_cpu.clone())
            .filter(|lens| lens.len() == spans.len())
        {
            return lens;
        }
        let offsets = ctx.seqlen_offsets();
        spans
            .iter()
            .enumerate()
            .map(|(i, (_, len))| offsets.get(i).copied().unwrap_or(0) + len)
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_embeds(
        &self,
        xs: Tensor,
        input_ids: &Tensor,
        attention_mask: &AttentionMask,
        position_ids: &Tensor,
        ctx: &ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let mut hybrid_cache = self.cache.hybrid();
        let recurrent_metadata = ctx
            .recurrent_metadata()
            .cloned()
            .ok_or_else(|| candle_core::Error::msg("Qwen4-Exp requires recurrent metadata"))?;
        let packed_layout = packed_gdn_layout(&xs, ctx)?;
        let cos_sin = self.rotary_emb.compute_cos_sin(position_ids, xs.dtype())?;
        let attention_mask = DeviceMappedMask::new(attention_mask.clone(), &*self.mapper)?;

        let (batch, seq_len, _) = xs.dims3()?;
        let batch_kind = recurrent_metadata.batch_kind();
        // Multi-token verify rows arrive as decode metadata but run like a prompt chunk per sequence
        let is_verify = batch_kind == RecurrentBatchKind::SpeculativeDecode && seq_len > 1;
        let is_decode = !is_verify
            && ctx
                .paged_input_metadata()
                .is_some_and(|metadata| metadata.is_decode_step());
        if batch_kind == RecurrentBatchKind::Prefill {
            *self
                .last_full_capture
                .lock()
                .expect("spec capture poisoned") = None;
            *self
                .last_spec_capture
                .lock()
                .expect("spec capture poisoned") = None;
        }
        #[cfg(feature = "v100")]
        let fast_ring_lanes = self.ensure_gdn_fast_ring(&mut hybrid_cache, batch)?;
        #[cfg(not(feature = "v100"))]
        let fast_ring_lanes = 0usize;
        let fast_ring_active = fast_ring_lanes > 0;
        #[cfg(feature = "v100")]
        let use_fast_ring_step =
            fast_ring_active && is_verify && packed_layout.is_none() && seq_len < fast_ring_lanes;
        #[cfg(not(feature = "v100"))]
        let use_fast_ring_step = false;
        #[cfg(feature = "v100")]
        let use_gdn_zero_snap = if fast_ring_active {
            let seq_owners = (!use_fast_ring_step)
                .then(|| hybrid_cache.current_sequence_slots().ok())
                .flatten();
            let mut guard = self.gdn_fast_ring.lock().expect("gdn fast ring poisoned");
            if let GdnFastRingMode::Active(ring) = &mut *guard {
                if use_fast_ring_step {
                    let ok = ring.can_zero_snap(batch, seq_len);
                    ring.last_zero_snap_rows = if ok { seq_len as u32 } else { 0 };
                    ok
                } else {
                    ring.last_zero_snap_rows = 0;
                    let mut pre_sync = Vec::new();
                    if let Some(owners) = &seq_owners {
                        for &(owner, slot) in owners {
                            if owner == HybridCache::GRAPH_PAD_OWNER
                                || slot as usize >= ring.capacity
                            {
                                continue;
                            }
                            let s = slot as usize;
                            if ring.ahead[s] {
                                if ring.owners[s] == Some(owner) {
                                    pre_sync.push(slot);
                                } else {
                                    ring.ahead[s] = false;
                                }
                            }
                            ring.owners[s] = Some(owner);
                        }
                    } else if let Some(host_slots) = recurrent_metadata.state_indices_host() {
                        for &slot in host_slots {
                            if slot != u32::MAX
                                && ring.ahead.get(slot as usize).copied().unwrap_or(false)
                            {
                                pre_sync.push(slot);
                            }
                        }
                    }
                    if !pre_sync.is_empty() {
                        self.sync_gdn_fast_ring_slots(&hybrid_cache, ring, &pre_sync, true)?;
                    }
                    false
                }
            } else {
                false
            }
        } else {
            false
        };
        let checkpoint_lanes = hybrid_cache.checkpoint_lanes();
        let transition_log = hybrid_cache.uses_recurrent_transition_log();
        let leapquant_gdn = self.uses_leapquant_gdn(&hybrid_cache);
        let transition_gdn = is_verify
            && transition_log
            && if use_fast_ring_step {
                true
            } else if leapquant_gdn {
                seq_len
                    <= checkpoint_lanes.min(crate::v100::gdn_leapquant::LEAPQUANT_MAX_VERIFY_ROWS)
            } else {
                seq_len <= checkpoint_lanes.min(crate::cuda::gdn::GDN_SPEC_FUSED_MAX_TOKENS)
                    && self.gdn_transition_layers().supported(&hybrid_cache)
            };
        if transition_log && !transition_gdn && !leapquant_gdn && !fast_ring_active {
            let has_slots = hybrid_cache
                .state_indices()
                .is_some_and(|slots| slots.elem_count() != 0);
            if !self
                .gdn_transition_layers()
                .apply_pending_for_current_batch(&hybrid_cache)?
                && has_slots
            {
                candle_core::bail!("Qwen4-Exp pending recurrent transitions cannot be applied");
            }
        }
        let store_spec = self.store_spec_hidden.load(Ordering::Relaxed);
        let stash = should_stash_gdn_replay(
            false,
            store_spec,
            seq_len,
            Some(batch_kind),
            ctx.paged_input_metadata().is_some_and(|meta| {
                !meta.is_first_prompt_chunk && meta.num_cached_tokens.is_none()
            }),
        );
        let stash_slots = || {
            recurrent_metadata
                .state_indices_host()
                .map(<[u32]>::to_vec)
                .unwrap_or_default()
        };
        let mut gdn_stash = stash.then(|| GdnReplayStash {
            slots: stash_slots(),
            layers: Vec::new(),
        });
        let spans = if is_decode {
            (0..batch).map(|b| (b, 1)).collect::<Vec<_>>()
        } else {
            Self::sequence_spans(&xs, ctx)?
        };
        let kv_lens = Self::kv_lens(&spans, ctx);
        let raw_tail_owners = if self.raw_tail_enabled {
            #[cfg(feature = "v100")]
            let spec_ok = crate::v100::enabled() && transition_log;
            #[cfg(not(feature = "v100"))]
            let spec_ok = false;
            if !ctx.is_paged()
                || (!spec_ok && (is_verify || batch_kind == RecurrentBatchKind::SpeculativeDecode))
            {
                candle_core::bail!(
                    "QSA raw-tail only supports append-only paged prefill and decode"
                );
            }
            #[cfg(feature = "v100")]
            if (self.mtp.is_some() || store_spec) && spec_ok {
                self.ensure_qsa_commit_state(hybrid_cache.recurrent_capacity())?;
            }
            let owners = hybrid_cache.current_sequence_slots()?;
            if owners.len() != spans.len() {
                candle_core::bail!("QSA raw-tail sequence slots do not match token spans");
            }
            Some(owners)
        } else {
            None
        };
        // Decode and verify rows read kv lengths from the paged metadata on device, which keeps them graph-safe
        // and off the dense paged kernels; under the budget the selection keeps every block
        let rectangular = is_decode || (is_verify && ctx.is_paged());
        let mode = if rectangular {
            let cap_blocks = (self.max_seq_len / self.qsa.compress_ratio).max(1);
            let max_blocks = ctx
                .paged_input_metadata()
                .and_then(|meta| {
                    let block_size = meta.block_size?;
                    let table_blocks = meta
                        .block_tables
                        .as_ref()?
                        .values()
                        .filter_map(|t| t.dim(1).ok())
                        .max()?;
                    let mut max_kv = table_blocks.saturating_mul(block_size);
                    #[cfg(feature = "cuda")]
                    if !crate::pipeline::cuda_graph::cuda_decode_graphs_enabled() {
                        if let Some(ctx_max) = meta.max_context_len {
                            max_kv = max_kv.min(ctx_max);
                        }
                    }
                    Some(
                        max_kv
                            .div_ceil(self.qsa.compress_ratio)
                            .clamp(1, cap_blocks),
                    )
                })
                .unwrap_or(cap_blocks);
            QsaMode::Sparse { max_blocks }
        } else {
            QsaMode::for_max_kv_len(&self.qsa, kv_lens.iter().copied().max().unwrap_or(0))
        };
        let mut positions = vec![None; batch * seq_len];
        if !ctx.is_paged() {
            for (&(start, len), &kv_len) in spans.iter().zip(&kv_lens) {
                for local in 0..len {
                    positions[start + local] = Some(kv_len - len + local);
                }
            }
        }
        #[cfg(feature = "cuda")]
        let mut layouts = HashMap::new();

        let mut res = xs.repeat((1, 1, self.hc))?;
        let mut pending_norm: Option<Tensor> = None;
        let n_layers = self.layers.len();
        // From the last PLE layer on, the residual can live split by token rows over the ranks.
        #[cfg(all(feature = "v100", feature = "nccl"))]
        let split_from = self
            .layers
            .iter()
            .rposition(|layer| layer.ple.is_some())
            .unwrap_or(0);
        #[cfg(all(feature = "v100", feature = "nccl"))]
        let mut rows: Option<V100Rows<'_>> = None;
        #[cfg(feature = "v100")]
        let mut prefetched_ple: Option<(usize, super::ple::PrefetchedPle)> = None;
        #[cfg(feature = "v100")]
        let cold_qsa_active_owners: Vec<u64> =
            if self.cold_qsa_tier.is_some() && (is_decode || is_verify) {
                match &raw_tail_owners {
                    Some(owners) => owners.iter().map(|&(seq_id, _)| seq_id as u64).collect(),
                    None => hybrid_cache
                        .current_sequence_slots()
                        .map(|owners| {
                            owners
                                .into_iter()
                                .map(|(seq_id, _)| seq_id as u64)
                                .collect()
                        })
                        .unwrap_or_default(),
                }
            } else {
                Vec::new()
            };
        #[cfg(feature = "v100")]
        let mut next_qsa_ordinal = 0usize;
        #[cfg(feature = "v100")]
        let mut prefetched_qsa_ordinal: Option<usize> = None;
        let n_tokens = batch * seq_len;
        let tap_layers = if store_spec {
            self.dflash_tap_layers
                .lock()
                .expect("dflash tap layers poisoned")
                .clone()
        } else {
            Vec::new()
        };
        let mut dflash_taps: Vec<Tensor> = Vec::with_capacity(tap_layers.len());
        for (i, layer) in self.layers.iter().enumerate() {
            res = self.mapper.map(res, i)?;
            if self.dflash_tap_mode == DFlashTapMode::PreMean
                && !tap_layers.is_empty()
                && tap_layers.contains(&i)
            {
                let tap = capture_res_tap_mean(
                    &res,
                    #[cfg(all(feature = "v100", feature = "nccl"))]
                    rows,
                    batch,
                    seq_len,
                    self.hc,
                    self.cfg.hidden_size,
                )?;
                dflash_taps.push(crate::v100::ordered_to_device(&tap, &self.device)?);
            }
            // Start async cold-pool DMA at the head of each 3-layer GDN block to hide PCIe latency.
            #[cfg(feature = "v100")]
            if let Some(tier) = &self.cold_qsa_tier {
                if !cold_qsa_active_owners.is_empty() {
                    match &layer.mixer {
                        Mixer::Linear(_) if prefetched_qsa_ordinal != Some(next_qsa_ordinal) => {
                            tier.prefetch_next_qsa_layer(
                                next_qsa_ordinal,
                                &cold_qsa_active_owners,
                                res.device(),
                            )?;
                            prefetched_qsa_ordinal = Some(next_qsa_ordinal);
                        }
                        Mixer::Attention(_) => {
                            next_qsa_ordinal += 1;
                        }
                        _ => {}
                    }
                }
            }
            #[cfg(feature = "cuda")]
            let layout = if res.device().is_cuda() {
                let location = res.device().location();
                if let std::collections::hash_map::Entry::Vacant(entry) = layouts.entry(location) {
                    let mut layout = if rectangular {
                        crate::cuda::qwen4_exp::TokenLayout::rectangular(batch, seq_len)
                    } else {
                        crate::cuda::qwen4_exp::TokenLayout::from_host(
                            &spans,
                            &kv_lens,
                            n_tokens,
                            res.device(),
                        )?
                    };
                    if let Some(owners) = &raw_tail_owners {
                        let slots = if hybrid_cache.physical_checkpoint_lanes() == 1 {
                            hybrid_cache.state_indices_for_device(res.device())
                        } else {
                            None
                        };
                        let slots = match slots {
                            Some(slots) => slots,
                            None => Tensor::from_vec(
                                owners.iter().map(|&(_, slot)| slot).collect::<Vec<_>>(),
                                owners.len(),
                                res.device(),
                            )?,
                        };
                        layout.raw_tail = Some(Arc::new(crate::cuda::qwen4_exp::QsaTailLayout {
                            slots,
                            owners: owners.clone(),
                            spans: spans.clone(),
                            kv_lens: kv_lens.clone(),
                            capacity: hybrid_cache.recurrent_capacity(),
                        }));
                    }
                    entry.insert(layout);
                }
                layouts.get(&location)
            } else {
                None
            };
            #[cfg(feature = "v100")]
            if i == 0 && prefetched_ple.is_none() && res.device().is_cuda() {
                if let Some((ple_idx, ple)) = self
                    .layers
                    .iter()
                    .enumerate()
                    .skip(1)
                    .find_map(|(idx, l)| l.ple.as_ref().map(|p| (idx, p)))
                {
                    if let (Some(indices), Some(HybridLayerCache::Recurrent(pool))) = (
                        hybrid_cache.state_indices_for_layer(n_layers)?,
                        hybrid_cache.get_mut(n_layers),
                    ) {
                        let state = PleState {
                            conv: &pool.conv_state,
                            history: &pool.recurrent_state,
                            slots: &indices,
                        };
                        if let Some(pf) = ple.start_prefetch(
                            &crate::v100::ordered_to_device(input_ids, res.device())?,
                            &state,
                            &PleBatch {
                                seqs: &spans,
                                is_verify: is_verify && transition_log,
                                #[cfg(feature = "cuda")]
                                layout,
                            },
                            res.device(),
                        )? {
                            prefetched_ple = Some((ple_idx, pf));
                        }
                    }
                }
            }
            if let Some(ple) = &layer.ple {
                let indices = hybrid_cache
                    .state_indices_for_layer(n_layers)?
                    .ok_or_else(|| candle_core::Error::msg("PLE state indices are missing"))?;
                let Some(HybridLayerCache::Recurrent(pool)) = hybrid_cache.get_mut(n_layers) else {
                    candle_core::bail!("Qwen4-Exp PLE state pool is missing");
                };
                let state = PleState {
                    conv: &pool.conv_state,
                    history: &pool.recurrent_state,
                    slots: &indices,
                };
                #[cfg(feature = "v100")]
                let pf = prefetched_ple
                    .take()
                    .and_then(|(idx, pf)| (idx == i).then_some(pf));
                res = ple.forward(
                    &res,
                    &crate::v100::ordered_to_device(input_ids, res.device())?,
                    &state,
                    &PleBatch {
                        seqs: &spans,
                        is_verify: is_verify && transition_log,
                        #[cfg(feature = "cuda")]
                        layout,
                    },
                    #[cfg(feature = "v100")]
                    pf,
                )?;
                pending_norm = None;
            }
            #[cfg(all(feature = "v100", feature = "nccl"))]
            if rows.is_none() && i >= split_from {
                rows = layer.attn_hc.v100_rows(n_tokens);
                if let Some(r) = rows {
                    res = r.narrow(&res)?;
                    pending_norm = pending_norm.map(|xn| r.narrow(&xn)).transpose()?;
                }
            }
            #[cfg(all(feature = "v100", feature = "nccl"))]
            let defer_out_proj = rows.is_some()
                && v100_rs_out_proj_enabled()
                && match &layer.mixer {
                    Mixer::Attention(_) => true,
                    Mixer::Linear(gdn) => gdn.supports_deferred_output_reduce(),
                };
            #[cfg(not(all(feature = "v100", feature = "nccl")))]
            let defer_out_proj = false;
            #[cfg(feature = "v100")]
            let hc_ar_attn = !defer_out_proj
                && packed_layout.is_none()
                && res.dtype() == DType::F16
                && layer.attn_hc.can_allreduce_combine(n_tokens)
                && match &layer.mixer {
                    Mixer::Attention(_) => true,
                    Mixer::Linear(gdn) => gdn.supports_deferred_output_reduce(),
                };
            #[cfg(not(feature = "v100"))]
            let hc_ar_attn = false;
            let step = QsaStep {
                mode,
                positions: &positions,
                #[cfg(feature = "cuda")]
                layout,
                single_kv_len: (spans.len() == 1 && spans[0] == (0, n_tokens)).then(|| kv_lens[0]),
                #[cfg(all(feature = "v100", feature = "nccl"))]
                rows: if defer_out_proj { rows } else { None },
            };
            let xn = match pending_norm.take() {
                Some(xn) if xn.device().same_device(res.device()) => xn,
                _ => layer.attn_hc.norm(&res)?,
            };
            #[cfg(all(feature = "v100", feature = "nccl"))]
            let (h, inject) = mix_inject_rows(&layer.attn_hc, &xn, rows, (batch, seq_len))?;
            #[cfg(not(all(feature = "v100", feature = "nccl")))]
            let (h, inject) = layer.attn_hc.mix_inject(&xn)?;
            if self.dflash_tap_mode == DFlashTapMode::Mix
                && i > 0
                && !tap_layers.is_empty()
                && tap_layers.contains(&(i - 1))
            {
                dflash_taps.push(crate::v100::ordered_to_device(&h, &self.device)?);
            }
            #[cfg(feature = "v100")]
            let fused_attn_w8: Option<(&Tensor, &Tensor)> = if !defer_out_proj
                && packed_layout.is_none()
                && res.dtype() == DType::F16
                && h.dtype() == DType::F16
                && res.device().is_cuda()
            {
                let pair = match &layer.mixer {
                    Mixer::Attention(attn) => attn.o_proj_w8_weight(),
                    Mixer::Linear(gdn) => {
                        let ar_ok = !layer.attn_hc.can_allreduce_combine(n_tokens)
                            || gdn.supports_deferred_output_reduce();
                        (use_fast_ring_step && ar_ok)
                            .then(|| gdn.out_proj_w8_weight())
                            .flatten()
                    }
                };
                pair.filter(|(w8, scales)| {
                    w8.device().same_device(res.device())
                        && scales.device().same_device(res.device())
                        && w8.dims2().is_ok_and(|(n, k)| {
                            n == self.cfg.hidden_size
                                && layer.attn_hc.can_out_proj_w8_allreduce_combine(n_tokens, k)
                        })
                })
            } else {
                None
            };
            enum MixerStep {
                Out(Tensor),
                #[cfg(feature = "v100")]
                Combined(Tensor, Option<Tensor>),
            }
            let mixer_step = match &layer.mixer {
                Mixer::Attention(attn) => {
                    let Some(HybridLayerCache::Attention(kv_cache)) = hybrid_cache.get_mut(i)
                    else {
                        candle_core::bail!("Hybrid cache layer {i} is not an attention cache");
                    };
                    #[cfg(feature = "cuda")]
                    let phase_timer = if h.device().is_cuda() {
                        CudaPhaseTimer::start(&h.device().as_cuda_device()?.cuda_stream())?
                    } else {
                        None
                    };
                    #[cfg(feature = "v100")]
                    let step_out = if let Some((w8, scales)) = fused_attn_w8 {
                        let y = attn.forward_core_ext(
                            &h,
                            &attention_mask.get(h.device()),
                            &cos_sin,
                            Some(kv_cache),
                            ctx.paged_layer(i),
                            ctx.flash_params(),
                            &step,
                            is_verify && transition_log,
                        )?;
                        let (next_res, xn) = layer
                            .attn_hc
                            .out_proj_w8_allreduce_combine(super::hyper::OutProjW8CombineArgs {
                                res: &res,
                                x: &y,
                                weight_i8: w8,
                                scales,
                                inject: &inject,
                                next: Some(&layer.mlp_hc),
                            })?
                            .ok_or_else(|| {
                                candle_core::Error::msg(
                                    "Qwen4-Exp attn_hc fused out_proj_w8_allreduce_combine declined",
                                )
                            })?;
                        MixerStep::Combined(next_res, xn)
                    } else {
                        MixerStep::Out(attn.forward_ext(
                            &h,
                            &attention_mask.get(h.device()),
                            &cos_sin,
                            Some(kv_cache),
                            ctx.paged_layer(i),
                            ctx.flash_params(),
                            &step,
                            hc_ar_attn,
                            is_verify && transition_log,
                        )?)
                    };
                    #[cfg(not(feature = "v100"))]
                    let step_out = MixerStep::Out(attn.forward_ext(
                        &h,
                        &attention_mask.get(h.device()),
                        &cos_sin,
                        Some(kv_cache),
                        ctx.paged_layer(i),
                        ctx.flash_params(),
                        &step,
                        hc_ar_attn,
                        is_verify && transition_log,
                    )?);
                    #[cfg(feature = "cuda")]
                    if let Some(timer) = phase_timer {
                        timer.finish("qwen_attention", batch, seq_len)?;
                    }
                    step_out
                }
                Mixer::Linear(gdn) => {
                    #[cfg(feature = "cuda")]
                    let phase_timer = if h.device().is_cuda() {
                        CudaPhaseTimer::start(&h.device().as_cuda_device()?.cuda_stream())?
                    } else {
                        None
                    };
                    let indices = hybrid_cache.state_indices_for_layer(i)?.ok_or_else(|| {
                        candle_core::Error::msg(format!(
                            "Hybrid cache layer {i} has no state indices"
                        ))
                    })?;
                    #[cfg(feature = "v100")]
                    let fast_step = if use_fast_ring_step {
                        enum FastRingRes {
                            Core(Tensor),
                            Out(Tensor),
                        }
                        let ring_res = {
                            let guard = self.gdn_fast_ring.lock().expect("gdn fast ring poisoned");
                            if let GdnFastRingMode::Active(ring) = &*guard {
                                let loc = h.device().location();
                                if let (Some((_, cursor)), Some(layer_ring)) =
                                    (ring.cursors.get(&loc), ring.layers.get(&i))
                                {
                                    let exec = crate::v100::qwen4_spec::GdnFastRingExec {
                                        x: &h,
                                        batch_kind,
                                        defer_output_reduce: defer_out_proj || hc_ar_attn,
                                        conv_ring: &layer_ring.conv_ring,
                                        rec_ring: &layer_ring.rec_ring,
                                        ring_cursor: cursor,
                                        active_slots: &indices,
                                        ring_lanes: ring.lanes,
                                        num_k_heads: layer_ring.num_k_heads,
                                        num_v_heads: layer_ring.num_v_heads,
                                        conv_dim: layer_ring.conv_dim,
                                        conv_width: layer_ring.conv_width,
                                    };
                                    let zero_snap = use_gdn_zero_snap
                                        .then(|| layer_ring.zero_snap.as_ref())
                                        .flatten();
                                    if fused_attn_w8.is_some() {
                                        Some(FastRingRes::Core(
                                            gdn.v100_fast_ring_core(&exec, zero_snap)?,
                                        ))
                                    } else {
                                        Some(FastRingRes::Out(
                                            gdn.v100_fast_ring_forward_with_stash(
                                                &exec, zero_snap,
                                            )?,
                                        ))
                                    }
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        };
                        match (ring_res, fused_attn_w8) {
                            (Some(FastRingRes::Core(y)), Some((w8, scales))) => {
                                let (next_res, xn) = layer
                                    .attn_hc
                                    .out_proj_w8_allreduce_combine(
                                        super::hyper::OutProjW8CombineArgs {
                                            res: &res,
                                            x: &y,
                                            weight_i8: w8,
                                            scales,
                                            inject: &inject,
                                            next: Some(&layer.mlp_hc),
                                        },
                                    )?
                                    .ok_or_else(|| {
                                        candle_core::Error::msg(
                                            "Qwen4-Exp gdn fused out_proj_w8_allreduce_combine declined",
                                        )
                                    })?;
                                Some(MixerStep::Combined(next_res, xn))
                            }
                            (Some(FastRingRes::Out(out)), _) => Some(MixerStep::Out(out)),
                            _ => None,
                        }
                    } else {
                        None
                    };
                    #[cfg(not(feature = "v100"))]
                    let fast_step: Option<MixerStep> = None;
                    let step_out = if let Some(done) = fast_step {
                        if let Some(stash) = gdn_stash.as_mut() {
                            let Some(HybridLayerCache::Recurrent(pool)) = hybrid_cache.get(i)
                            else {
                                candle_core::bail!("Hybrid cache layer {i} is not recurrent");
                            };
                            stash.layers.push(GdnLayerStash {
                                layer_idx: i,
                                state_layout: pool.state_layout(),
                                rollback: GdnLayerRollback::Transition(GdnTransitionStash),
                            });
                        }
                        done
                    } else {
                        let Some(HybridLayerCache::Recurrent(pool)) = hybrid_cache.get_mut(i)
                        else {
                            candle_core::bail!("Hybrid cache layer {i} is not recurrent");
                        };
                        let pre_state = (gdn_stash.is_some() && !transition_gdn)
                            .then(|| -> Result<_> {
                                Ok((
                                    pool.gather_conv_state(&indices)?,
                                    pool.gather_recurrent_state(&indices)?,
                                ))
                            })
                            .transpose()?;
                        let mut gdn_cache = if packed_layout.is_some() {
                            pool.dequantize_leapquant_slots(
                                &indices,
                                recurrent_metadata.state_indices_host(),
                                gdn.is_tiled_v_heads(),
                            )?;
                            GdnLayerCache::gathered(
                                pool.gather_conv_state(&indices)?,
                                pool.gather_recurrent_state(&indices)?,
                                pool.state_layout(),
                            )
                        } else {
                            GdnLayerCache::checkout(pool, &indices)?
                        };
                        let mut projected = None;
                        let out = match &packed_layout {
                            Some(packed) => forward_packed_gdn_ext(
                                gdn,
                                &h,
                                &mut gdn_cache,
                                batch_kind,
                                packed,
                                defer_out_proj || hc_ar_attn,
                            )?,
                            None => gdn.forward_with_leapquant(
                                &h,
                                &mut gdn_cache,
                                GdnForwardContext {
                                    batch_kind,
                                    checkpoint_lanes: if transition_gdn {
                                        checkpoint_lanes
                                    } else {
                                        1
                                    },
                                    transition_checkpoints: transition_gdn,
                                    stash_out: gdn_stash.as_ref().map(|_| &mut projected),
                                    defer_output_reduce: defer_out_proj || hc_ar_attn,
                                },
                                pool.leapquant(),
                                recurrent_metadata.state_indices_host(),
                            )?,
                        };
                        if let Some(stash) = gdn_stash.as_mut() {
                            let rollback = match (projected, pre_state) {
                                (Some(GdnSpeculativeStash::Transition(transitions)), None) => {
                                    GdnLayerRollback::Transition(transitions)
                                }
                                (
                                    Some(GdnSpeculativeStash::Replay(projected)),
                                    Some((conv_state, recurrent_state)),
                                ) => GdnLayerRollback::Replay {
                                    projected,
                                    conv_state,
                                    recurrent_state,
                                },
                                _ => candle_core::bail!(
                                    "Qwen4-Exp GDN verify returned no matching rollback stash"
                                ),
                            };
                            stash.layers.push(GdnLayerStash {
                                layer_idx: i,
                                state_layout: pool.state_layout(),
                                rollback,
                            });
                        }
                        gdn_cache.commit(
                            pool,
                            &indices,
                            recurrent_metadata.state_indices_host(),
                        )?;
                        if packed_layout.is_some() {
                            pool.quantize_leapquant_slots(
                                &indices,
                                recurrent_metadata.state_indices_host(),
                            )?;
                        }
                        #[cfg(feature = "v100")]
                        if fast_ring_active {
                            let guard = self.gdn_fast_ring.lock().expect("gdn fast ring poisoned");
                            if let GdnFastRingMode::Active(ring) = &*guard {
                                let loc = pool.device().location();
                                if let (Some((_, cursor)), Some(layer_ring)) =
                                    (ring.cursors.get(&loc), ring.layers.get(&i))
                                {
                                    crate::v100::qwen4_spec::gdn_fast_ring_sync(
                                        crate::v100::qwen4_spec::GdnFastRingSyncArgs {
                                            pool_conv: &pool.conv_state,
                                            conv_ring: &layer_ring.conv_ring,
                                            pool_rec: &pool.recurrent_state,
                                            rec_ring: &layer_ring.rec_ring,
                                            ring_cursor: cursor,
                                            slots: &indices,
                                            ring_lanes: ring.lanes,
                                            to_pool: false,
                                        },
                                    )?;
                                }
                            }
                        }
                        MixerStep::Out(out)
                    };
                    #[cfg(feature = "cuda")]
                    if let Some(timer) = phase_timer {
                        timer.finish("qwen_gdn", batch, seq_len)?;
                    }
                    step_out
                }
            };
            let (h, inject) = match mixer_step {
                #[cfg(feature = "v100")]
                MixerStep::Combined(next_res, xn) => {
                    res = next_res;
                    let xn = match xn {
                        Some(xn) => xn,
                        None => layer.mlp_hc.norm(&res)?,
                    };
                    layer.mlp_hc.mix_inject(&xn)?
                }
                MixerStep::Out(out) => {
                    #[cfg(feature = "v100")]
                    let fused_attn_mlp = if hc_ar_attn {
                        layer
                            .attn_hc
                            .hc_allreduce_mix_inject(&res, &out, &inject, &layer.mlp_hc)?
                    } else {
                        None
                    };
                    #[cfg(not(feature = "v100"))]
                    let fused_attn_mlp: Option<(Tensor, Tensor, Tensor)> = None;
                    match fused_attn_mlp {
                        Some((next_res, next_h, next_inject)) => {
                            res = next_res;
                            (next_h, next_inject)
                        }
                        None => {
                            if hc_ar_attn {
                                candle_core::bail!(
                                    "Qwen4-Exp attn_hc fused allreduce_combine declined"
                                );
                            }
                            #[cfg(all(feature = "v100", feature = "nccl"))]
                            let p2p_combined = match (rows, defer_out_proj) {
                                (Some(r), true) => r.reduce_scatter_combine(
                                    &out,
                                    &res,
                                    &inject,
                                    &layer.attn_hc,
                                    Some(&layer.mlp_hc),
                                )?,
                                _ => None,
                            };
                            #[cfg(not(all(feature = "v100", feature = "nccl")))]
                            let p2p_combined: Option<(
                                Tensor,
                                Option<Tensor>,
                            )> = None;
                            let (next_res, xn) = match p2p_combined {
                                Some(done) => done,
                                None => {
                                    #[cfg(all(feature = "v100", feature = "nccl"))]
                                    let out = match (rows, defer_out_proj) {
                                        (Some(r), true) => r.reduce_scatter(&out)?,
                                        (Some(r), false) => r.narrow(&out)?,
                                        (None, _) => out,
                                    };
                                    layer.attn_hc.combine(
                                        &res,
                                        &out,
                                        &inject,
                                        Some(&layer.mlp_hc),
                                    )?
                                }
                            };
                            res = next_res;
                            let xn = match xn {
                                Some(xn) => xn,
                                None => layer.mlp_hc.norm(&res)?,
                            };
                            #[cfg(all(feature = "v100", feature = "nccl"))]
                            let mixed =
                                mix_inject_rows(&layer.mlp_hc, &xn, rows, (batch, seq_len))?;
                            #[cfg(not(all(feature = "v100", feature = "nccl")))]
                            let mixed = layer.mlp_hc.mix_inject(&xn)?;
                            mixed
                        }
                    }
                }
            };
            let next = match self.layers.get(i + 1) {
                Some(next) if next.ple.is_none() => Some(&next.attn_hc),
                Some(_) => None,
                None => Some(&self.final_mixer),
            };
            #[cfg(feature = "v100")]
            let no_rows = {
                #[cfg(feature = "nccl")]
                {
                    rows.is_none()
                }
                #[cfg(not(feature = "nccl"))]
                {
                    true
                }
            };
            #[cfg(feature = "v100")]
            let can_mlp_ar = no_rows
                && !layer.moe.should_overlap(n_tokens)
                && res.dtype() == DType::F16
                && layer.mlp_hc.can_allreduce_combine(n_tokens);
            #[cfg(feature = "v100")]
            let can_mlp_fused_finalize = no_rows
                && !layer.moe.should_overlap(n_tokens)
                && res.dtype() == DType::F16
                && h.dtype() == DType::F16
                && layer.mlp_hc.can_moe_finalize_allreduce_combine(n_tokens);
            #[cfg(feature = "v100")]
            let fused_mlp = if can_mlp_fused_finalize {
                let phase_timer = if h.device().is_cuda() {
                    CudaPhaseTimer::start(&h.device().as_cuda_device()?.cuda_stream())?
                } else {
                    None
                };
                match layer.moe.v100_decode_acc_buf(&h, can_mlp_ar)? {
                    Some((acc_buf, shared_out, shared_gate)) => {
                        let combined = layer
                            .mlp_hc
                            .moe_finalize_allreduce_combine(super::hyper::MoeFinalizeCombineArgs {
                                res: &res,
                                acc_buf: &acc_buf,
                                shared_out: Some(&shared_out),
                                shared_gate: Some(&shared_gate),
                                inject: &inject,
                                next,
                            })?
                            .ok_or_else(|| {
                                candle_core::Error::msg(
                                    "Qwen4-Exp mlp_hc fused moe_finalize_allreduce_combine failed",
                                )
                            })?;
                        if let Some(timer) = phase_timer {
                            timer.finish("qwen_moe", batch, seq_len)?;
                        }
                        Some(combined)
                    }
                    None => None,
                }
            } else {
                None
            };
            #[cfg(feature = "v100")]
            let fused_mlp = match fused_mlp {
                Some(done) => Some(done),
                None if can_mlp_ar => match layer.moe.forward_partial(&h)? {
                    Some(partial) => {
                        let combined = layer
                            .mlp_hc
                            .allreduce_combine(&res, &partial, &inject, next)?
                            .ok_or_else(|| {
                                candle_core::Error::msg(
                                    "Qwen4-Exp mlp_hc fused allreduce_combine failed",
                                )
                            })?;
                        Some(combined)
                    }
                    None => None,
                },
                None => None,
            };
            #[cfg(not(feature = "v100"))]
            let fused_mlp: Option<(Tensor, Option<Tensor>)> = None;
            let (next_res, xn) = match fused_mlp {
                Some(combined) => combined,
                None => {
                    #[cfg(all(feature = "v100", feature = "nccl"))]
                    let p2p_mlp = match rows {
                        Some(r) if layer.moe.can_p2p_rs_combine() => match layer
                            .moe
                            .forward_partial(&h)?
                        {
                            Some(partial) => {
                                match r.reduce_scatter_combine(
                                    &partial,
                                    &res,
                                    &inject,
                                    &layer.mlp_hc,
                                    next,
                                )? {
                                    Some(done) => Some(done),
                                    None => {
                                        let out_rs = r.reduce_scatter(&partial)?;
                                        Some(layer.mlp_hc.combine(&res, &out_rs, &inject, next)?)
                                    }
                                }
                            }
                            None => None,
                        },
                        _ => None,
                    };
                    #[cfg(not(all(feature = "v100", feature = "nccl")))]
                    let p2p_mlp: Option<(Tensor, Option<Tensor>)> = None;
                    match p2p_mlp {
                        Some(done) => done,
                        None => {
                            #[cfg(all(feature = "v100", feature = "nccl"))]
                            let out = match rows {
                                Some(r) => layer.moe.forward_rows(&h, r)?,
                                None => layer.moe.forward(&h)?,
                            };
                            #[cfg(not(all(feature = "v100", feature = "nccl")))]
                            let out = layer.moe.forward(&h)?;
                            layer.mlp_hc.combine(&res, &out, &inject, next)?
                        }
                    }
                }
            };
            res = next_res;
            pending_norm = xn;
            if !tap_layers.is_empty() && tap_layers.contains(&i) {
                let hidden = self.cfg.hidden_size;
                let tap = match self.dflash_tap_mode {
                    DFlashTapMode::Mean => Some(capture_res_tap_mean(
                        &res,
                        #[cfg(all(feature = "v100", feature = "nccl"))]
                        rows,
                        batch,
                        seq_len,
                        self.hc,
                        hidden,
                    )?),
                    DFlashTapMode::Branch0 => Some(capture_res_tap_branch0(
                        &res,
                        #[cfg(all(feature = "v100", feature = "nccl"))]
                        rows,
                        batch,
                        seq_len,
                        self.hc,
                        hidden,
                    )?),
                    DFlashTapMode::Mix | DFlashTapMode::PreMean => None,
                };
                if let Some(tap) = tap {
                    dflash_taps.push(crate::v100::ordered_to_device(&tap, &self.device)?);
                }
            }
        }
        #[cfg(feature = "v100")]
        if self.mtp.is_some() && !cold_qsa_active_owners.is_empty() {
            if let Some(tier) = &self.cold_qsa_tier {
                tier.prefetch_next_qsa_layer(
                    next_qsa_ordinal,
                    &cold_qsa_active_owners,
                    res.device(),
                )?;
            }
        }
        // Only the final norm, and the residual for speculative capture, go back to every row.
        #[cfg(all(feature = "v100", feature = "nccl"))]
        if let Some(r) = rows {
            let full = |t: &Tensor| r.gather(t)?.reshape((batch, seq_len, ()));
            if ctx.needs_logits() {
                pending_norm = Some(match pending_norm.take() {
                    Some(xn) => full(&xn)?,
                    None => full(&self.final_mixer.norm(&res)?)?,
                });
            }
            if store_spec {
                res = full(&res)?;
            }
        }
        let res = crate::v100::ordered_to_device(&res, &self.device)?;
        if self.dflash_tap_mode == DFlashTapMode::Mix
            && !tap_layers.is_empty()
            && n_layers > 0
            && tap_layers.contains(&(n_layers - 1))
        {
            let tap_xn = match pending_norm.as_ref() {
                Some(xn) if xn.device().same_device(&self.device) && xn.dims() == res.dims() => {
                    xn.clone()
                }
                _ => self.final_mixer.norm(&res)?,
            };
            dflash_taps.push(self.final_mixer.mix(&tap_xn)?);
        }
        if !ctx.needs_logits() {
            if store_spec {
                *self.gdn_replay_stash.lock().expect("gdn stash poisoned") = gdn_stash;
                *self
                    .last_ple_verify
                    .lock()
                    .expect("ple verify stash poisoned") = None;
                let positions = position_ids.to_device(&self.device)?;
                *self
                    .last_full_capture
                    .lock()
                    .expect("spec capture poisoned") = (batch_kind == RecurrentBatchKind::Prefill)
                    .then(|| SpecCapture {
                        hidden: res.clone(),
                        positions,
                        taps: dflash_taps,
                    });
                *self
                    .last_spec_capture
                    .lock()
                    .expect("spec capture poisoned") = None;
                *self.last_verify_xs.lock().expect("verify xs poisoned") = None;
            }
            return Tensor::zeros((spans.len().max(1), 1, 1), res.dtype(), &self.device);
        }
        let xn = match pending_norm {
            Some(xn) if xn.device().same_device(&self.device) => xn,
            _ => self.final_mixer.norm(&res)?,
        };
        let xn = ctx.logits(&xn)?;
        let xs = self.final_mixer.mix(&xn)?;
        if store_spec {
            *self.gdn_replay_stash.lock().expect("gdn stash poisoned") = gdn_stash;
            *self
                .last_ple_verify
                .lock()
                .expect("ple verify stash poisoned") =
                (is_verify && !transition_log && self.layers.iter().any(|l| l.ple.is_some()))
                    .then(|| (stash_slots(), seq_len));
            let positions = position_ids.to_device(&self.device)?;
            *self
                .last_full_capture
                .lock()
                .expect("spec capture poisoned") = (batch_kind == RecurrentBatchKind::Prefill)
                .then(|| SpecCapture {
                    hidden: res.clone(),
                    positions: positions.clone(),
                    taps: dflash_taps.clone(),
                });
            let positions = ctx
                .logits(&positions.permute((1, 2, 0))?.contiguous()?)?
                .permute((2, 0, 1))?
                .contiguous()?;
            let spec_hidden = ctx.logits(&res)?;
            let spec_hidden = if batch_kind == RecurrentBatchKind::Prefill && seq_len > 1 {
                spec_hidden.copy()?
            } else {
                spec_hidden
            };
            let spec_taps = dflash_taps
                .into_iter()
                .map(|tap| {
                    let t = ctx.logits(&tap)?;
                    if batch_kind == RecurrentBatchKind::Prefill && seq_len > 1 {
                        t.copy()
                    } else {
                        t.contiguous()
                    }
                })
                .collect::<Result<Vec<_>>>()?;
            *self.last_verify_xs.lock().expect("verify xs poisoned") = Some(xs.clone());
            *self
                .last_spec_capture
                .lock()
                .expect("spec capture poisoned") = Some(SpecCapture {
                hidden: spec_hidden,
                positions,
                taps: spec_taps,
            });
        }
        #[cfg(feature = "v100")]
        if is_verify
            && store_spec
            && self.lm_head_gather.is_some()
            && ctx.needs_logits()
            && sharded_verify_head_enabled()
        {
            #[cfg(feature = "cuda")]
            let lm_head_timer = if xs.device().is_cuda() {
                CudaPhaseTimer::start(&xs.device().as_cuda_device()?.cuda_stream())?
            } else {
                None
            };
            let packed =
                self.lm_head_sharded_topk_packed(&*self.lm_head, &xs, SHARDED_VERIFY_TOPK)?;
            #[cfg(feature = "cuda")]
            if let Some(timer) = lm_head_timer {
                timer.finish("qwen_lm_head_sharded_topk", batch, seq_len)?;
            }
            return Ok(packed);
        }
        #[cfg(feature = "cuda")]
        let lm_head_timer = if xs.device().is_cuda() {
            CudaPhaseTimer::start(&xs.device().as_cuda_device()?.cuda_stream())?
        } else {
            None
        };
        let logits = ctx.lm_head(&*self.lm_head, &xs)?;
        #[cfg(feature = "cuda")]
        if let Some(timer) = lm_head_timer {
            timer.finish("qwen_lm_head", batch, seq_len)?;
        }
        #[cfg(feature = "v100")]
        if let (Some(gather), true) = (&self.lm_head_gather, ctx.needs_logits()) {
            #[cfg(feature = "cuda")]
            let gather_timer = if logits.device().is_cuda() {
                CudaPhaseTimer::start(&logits.device().as_cuda_device()?.cuda_stream())?
            } else {
                None
            };
            let output = gather.all_gather(&logits)?;
            #[cfg(feature = "cuda")]
            if let Some(timer) = gather_timer {
                timer.finish("qwen_lm_head_allgather", batch, seq_len)?;
            }
            return Ok(output);
        }
        Ok(logits)
    }
}

impl IsqModel for Qwen4ExpTextModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let uvb_lm = uvb.pp("model").pp("language_model");
        #[cfg(feature = "v100")]
        let full_table = self.embed_shard.is_none();
        #[cfg(not(feature = "v100"))]
        let full_table = true;
        if full_table {
            uvb_lm.pp("embed_tokens").add(&self.embed_tokens);
        }
        let add_hc = |uvb: &UnVarBuilder, hc: &GatedResidual| {
            uvb.pp("hc_norm")
                .add_tensor("weight", (&hc.norm_weight - 1.0).expect("hc norm weight"));
        };
        add_hc(&uvb_lm.pp("hyper_connection_mixer"), &self.final_mixer);
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let uvb_l = uvb_lm.pp("layers").pp(layer_idx);
            add_hc(&uvb_l.pp("attn_hyper_connection"), &layer.attn_hc);
            add_hc(&uvb_l.pp("mlp_hyper_connection"), &layer.mlp_hc);
            match &layer.mixer {
                Mixer::Attention(attn) => {
                    let sa = uvb_l.pp("self_attn");
                    sa.pp("q_norm").add(&attn.q_norm);
                    sa.pp("k_norm").add(&attn.k_norm);
                    sa.pp("indexer").pp("q_layernorm").add(&attn.index_q_norm);
                    sa.pp("indexer").pp("k_layernorm").add(&attn.index_k_norm);
                }
                Mixer::Linear(gdn) => {
                    let la = uvb_l.pp("linear_attn");
                    la.add_tensor("conv1d.weight", gdn.conv1d_weight.clone());
                    la.add_tensor("dt_bias", gdn.dt_bias.clone());
                    la.add_tensor("A_log", gdn.a_log.clone());
                    la.pp("norm").add_tensor("weight", gdn.norm.weight.clone());
                }
            }
            layer.moe.add_residual_tensors(&uvb_l.pp("mlp"));
        }
        if let Some(mtp) = &self.mtp {
            mtp.residual_tensors(&uvb);
        }
        uvb.to_safetensors()
    }
}

#[cfg(test)]
mod tests {
    use super::{qwen_admits_overlap, qwen_two_bands, split_2band_host_f16, stitch_2band_host_f16};
    use half::f16;

    #[test]
    fn qwen_two_band_geometry_and_admission() {
        assert_eq!(qwen_two_bands(2048), Some([(0, 1024), (1024, 1024)]));
        assert_eq!(qwen_two_bands(2560), Some([(0, 1280), (1280, 1280)]));
        assert_eq!(qwen_two_bands(0), None);
        assert_eq!(qwen_two_bands(2000), None);
        assert!(qwen_admits_overlap(true, 8, 512, 2048));
        assert!(qwen_admits_overlap(true, 8, 4096, 2048));
        assert!(qwen_admits_overlap(true, 8, 512, 2560));
        assert!(qwen_admits_overlap(true, 8, 4096, 2560));
        assert!(qwen_admits_overlap(true, 8, 8192, 2560));
        assert!(qwen_admits_overlap(true, 8, 12288, 2560));
        assert!(!qwen_admits_overlap(true, 8, 16384, 2560));
        assert!(!qwen_admits_overlap(true, 8, 256, 2560));
        assert!(!qwen_admits_overlap(true, 1, 1024, 2560));
        assert!(!qwen_admits_overlap(false, 8, 1024, 2560));
        assert!(!qwen_admits_overlap(true, 8, 1024, 2000));
        assert!(!qwen_admits_overlap(true, 8, 1024, 0));
    }

    #[test]
    fn qwen_two_band_split_stitch_exact() {
        let rows = 16;
        for hidden in [2048usize, 2560] {
            let band_cols = hidden / 2;
            let src: Vec<f16> = (0..rows * hidden)
                .map(|i| f16::from_f32(((i % 251) as f32 - 125.0) * 0.03125))
                .collect();
            let (b0, b1) = split_2band_host_f16(&src, rows, hidden);
            assert_eq!(b0.len(), rows * band_cols);
            assert_eq!(b1.len(), rows * band_cols);
            let stitched = stitch_2band_host_f16(&b0, &b1, rows, hidden);
            assert_eq!(stitched, src);
        }
    }

    #[test]
    fn host_kv_prefers_leapquant_above_batch_eight() {
        assert_eq!(super::gdn_fast_ring_capacity_cap(false), 17);
        assert_eq!(super::gdn_fast_ring_capacity_cap(true), 9);
        assert!(!super::should_prefer_leapquant_for_host_kv(
            false,
            Some(16),
            17
        ));
        assert!(!super::should_prefer_leapquant_for_host_kv(
            true,
            Some(8),
            9
        ));
        assert!(super::should_prefer_leapquant_for_host_kv(true, Some(9), 2));
        assert!(super::should_prefer_leapquant_for_host_kv(
            true,
            Some(16),
            17
        ));
        assert!(super::should_prefer_leapquant_for_host_kv(true, None, 10));
    }

    #[test]
    fn dflash_tap_mode_env_parsing_and_defaults() {
        use super::{DFlashTapMode, QWEN4_35B_HIDDEN_SIZE};

        assert_eq!(
            DFlashTapMode::from_env_value(None, QWEN4_35B_HIDDEN_SIZE),
            DFlashTapMode::Mix
        );
        assert_eq!(
            DFlashTapMode::from_env_value(Some("auto"), QWEN4_35B_HIDDEN_SIZE),
            DFlashTapMode::Mix
        );
        assert_eq!(
            DFlashTapMode::from_env_value(Some(""), QWEN4_35B_HIDDEN_SIZE),
            DFlashTapMode::Mix
        );
        assert_eq!(
            DFlashTapMode::from_env_value(None, 4096),
            DFlashTapMode::Mean
        );
        assert_eq!(
            DFlashTapMode::from_env_value(Some("auto"), 2560),
            DFlashTapMode::Mean
        );
        assert_eq!(
            DFlashTapMode::from_env_value(Some("mean"), QWEN4_35B_HIDDEN_SIZE),
            DFlashTapMode::Mean
        );
        assert_eq!(
            DFlashTapMode::from_env_value(Some("mix"), 4096),
            DFlashTapMode::Mix
        );
        assert_eq!(
            DFlashTapMode::from_env_value(Some("pre_mean"), QWEN4_35B_HIDDEN_SIZE),
            DFlashTapMode::PreMean
        );
        assert_eq!(
            DFlashTapMode::from_env_value(Some("pre-mean"), 4096),
            DFlashTapMode::PreMean
        );
        assert_eq!(
            DFlashTapMode::from_env_value(Some("branch0"), QWEN4_35B_HIDDEN_SIZE),
            DFlashTapMode::Branch0
        );
        assert_eq!(
            DFlashTapMode::from_env_value(Some("stream0"), 4096),
            DFlashTapMode::Branch0
        );
        assert_eq!(
            DFlashTapMode::from_env_value(Some("unknown"), QWEN4_35B_HIDDEN_SIZE),
            DFlashTapMode::Mix
        );
        assert_eq!(
            DFlashTapMode::from_env_value(Some("unknown"), 4096),
            DFlashTapMode::Mean
        );
    }
}
