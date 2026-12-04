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
use crate::v100::qsa_backend::{AttnBackend, ChunkCosts, ChunkRoute, IndexerBackend};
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
const QSA_GATE_ENV: &str = "MISTRALRS_V100_QSA_GATE";
#[cfg(feature = "v100")]
const QSA_PREP_FUSED_ENV: &str = "MISTRALRS_V100_QSA_PREP_FUSED";
#[cfg(feature = "v100")]
const QSA_DECODE_FUSED_ENV: &str = "MISTRALRS_V100_QSA_DECODE_FUSED";
#[cfg(feature = "v100")]
const QSA_DECODE_FUSED_MIN_SCRATCH_ROWS: usize = 1024;
#[cfg(feature = "v100")]
const QSA_DECODE_ALIGN_BYTES: u64 = 16;
#[cfg(feature = "v100")]
const QSA_DECODE_HEAD_DIM: usize = 256;
#[cfg(feature = "v100")]
const QSA_PREP_MAX_Q_LEN: usize = 8;
#[cfg(feature = "v100")]
const QSA_KV_MODE_FP16_STD: i32 = 0;
#[cfg(feature = "v100")]
const QSA_KV_MODE_FP16_FI: i32 = 1;
#[cfg(feature = "v100")]
const QSA_KV_MODE_I8G64: i32 = 2;
#[cfg(feature = "v100")]
const QSA_STD_KV_X: usize = 8;

#[cfg(feature = "v100")]
fn v100_qsa_gate_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var(QSA_GATE_ENV).as_deref() != Ok("0"))
}

#[cfg(feature = "v100")]
fn v100_qsa_prep_fused_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var(QSA_PREP_FUSED_ENV).as_deref() == Ok("1"))
}

#[cfg(feature = "v100")]
fn v100_qsa_decode_fused_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var(QSA_DECODE_FUSED_ENV).as_deref() == Ok("1"))
}

#[cfg(feature = "v100")]
struct FusedDecodeScratch {
    part_acc: Tensor,
    part_ml: Tensor,
    rows: usize,
}

#[cfg(feature = "v100")]
fn is_cuda_capturing(device: &Device) -> bool {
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

#[cfg(feature = "v100")]
fn fused_decode_scratch(
    device: &Device,
    stream_key: usize,
    needed_rows: usize,
) -> Result<(Tensor, Tensor)> {
    static POOL: OnceLock<
        Mutex<std::collections::HashMap<(candle_core::DeviceLocation, usize), FusedDecodeScratch>>,
    > = OnceLock::new();
    let mut map = POOL
        .get_or_init(Default::default)
        .lock()
        .expect("decode fused scratch poisoned");
    let key = (device.location(), stream_key);
    if let Some(pair) = map
        .get(&key)
        .filter(|s| s.rows >= needed_rows)
        .map(|s| (s.part_acc.clone(), s.part_ml.clone()))
    {
        return Ok(pair);
    }
    if is_cuda_capturing(device) {
        let (part_acc, part_ml) = unsafe {
            (
                Tensor::empty((needed_rows, QSA_DECODE_HEAD_DIM), DType::F32, device)?,
                Tensor::empty((needed_rows, 2), DType::F32, device)?,
            )
        };
        return Ok((part_acc, part_ml));
    }
    let alloc_rows = needed_rows.max(QSA_DECODE_FUSED_MIN_SCRATCH_ROWS);
    let (part_acc, part_ml) = unsafe {
        (
            Tensor::empty((alloc_rows, QSA_DECODE_HEAD_DIM), DType::F32, device)?,
            Tensor::empty((alloc_rows, 2), DType::F32, device)?,
        )
    };
    let pair = (part_acc.clone(), part_ml.clone());
    map.insert(
        key,
        FusedDecodeScratch {
            part_acc,
            part_ml,
            rows: alloc_rows,
        },
    );
    Ok(pair)
}

#[cfg(feature = "v100")]
fn prewarm_decode_fused(device: &Device) -> Result<()> {
    if !v100_qsa_decode_fused_enabled() || !device.is_cuda() || is_cuda_capturing(device) {
        return Ok(());
    }
    let stream_raw = device.as_cuda_device()?.cuda_stream().cu_stream() as i64;
    unsafe { qsa_decode_ext_ffi::mistralrs_v100_qsa_decode_fused_prewarm(stream_raw) };
    let _ = fused_decode_scratch(
        device,
        stream_raw as usize,
        QSA_DECODE_FUSED_MIN_SCRATCH_ROWS,
    )?;
    Ok(())
}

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
        pub raw_key_stride: i64,
        pub layout: Q4Tokens,
        pub paged: Q4Paged,
        pub half_rot: i32,
        pub max_verify_tokens: i32,
        pub is_verify: i32,
        pub dtype: i32,
        pub eps: f32,
        pub pad: i32,
    }

    impl RawTailSpecParams {
        pub(super) fn zeroed() -> Self {
            Self {
                raw_key: core::ptr::null(),
                cos: core::ptr::null(),
                sin: core::ptr::null(),
                tail_raw: core::ptr::null_mut(),
                tail_rope: core::ptr::null_mut(),
                verify_raw: core::ptr::null_mut(),
                verify_rope: core::ptr::null_mut(),
                verify_meta: core::ptr::null_mut(),
                commit_state: core::ptr::null(),
                slots: core::ptr::null(),
                slot_mapping: core::ptr::null(),
                block_keys: core::ptr::null_mut(),
                norm_weight: core::ptr::null(),
                raw_key_stride: 0,
                layout: Q4Tokens {
                    tok_seq: 0,
                    tok_local: 0,
                    seq_start: 0,
                    seq_len: 0,
                    n_tokens: 0,
                    n_seqs: 0,
                    q_len: 0,
                },
                paged: Q4Paged {
                    block_tables: 0,
                    kv_lens: 0,
                    max_blocks_per_seq: 0,
                    block_size: 0,
                },
                half_rot: 0,
                max_verify_tokens: 0,
                is_verify: 0,
                dtype: 0,
                eps: 0.0,
                pad: 0,
            }
        }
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

#[cfg(feature = "v100")]
mod qsa_decode_ext_ffi {
    use core::ffi::c_void;

    use crate::cuda::qwen4_exp::{Q4Paged, Q4Tokens};

    #[repr(C)]
    pub(super) struct DecodeExtParams {
        pub q: *const c_void,
        pub k_cache: *const c_void,
        pub v_cache: *const c_void,
        pub layout: Q4Tokens,
        pub paged: Q4Paged,
        pub selected: *const i32,
        pub n_selected: *const i32,
        pub out: *mut c_void,
        pub part_acc: *mut f32,
        pub part_ml: *mut f32,
        pub gate: *const c_void,
        pub gate_row_stride: i64,
        pub gate_head_stride: i64,
        pub topk: i32,
        pub n_q_heads: i32,
        pub n_kv_heads: i32,
        pub splits: i32,
        pub packed_int8: i32,
        pub flashinfer_layout: i32,
        pub dtype: i32,
        pub scale: f32,
    }

    #[repr(C)]
    pub(super) struct Int8KvWriteParams {
        pub key: *const c_void,
        pub value: *const c_void,
        pub key_cache: *mut c_void,
        pub value_cache: *mut c_void,
        pub slots: *const i64,
        pub key_seq_stride: i64,
        pub key_tok_stride: i64,
        pub key_head_stride: i64,
        pub val_seq_stride: i64,
        pub val_tok_stride: i64,
        pub val_head_stride: i64,
        pub heads: i32,
        pub tokens: i32,
        pub seq_len: i32,
        pub pad: i32,
    }

    #[repr(C)]
    pub(super) struct PrepKvTailParams {
        pub q_in: *const c_void,
        pub k_in: *const c_void,
        pub v_in: *const c_void,
        pub q_weight: *const c_void,
        pub k_weight: *const c_void,
        pub cos: *const c_void,
        pub sin: *const c_void,
        pub q_out: *mut c_void,
        pub key_cache: *mut c_void,
        pub value_cache: *mut c_void,
        pub slot_mapping: *const i64,
        pub q_seq_stride: i64,
        pub q_tok_stride: i64,
        pub q_head_stride: i64,
        pub k_seq_stride: i64,
        pub k_tok_stride: i64,
        pub k_head_stride: i64,
        pub v_seq_stride: i64,
        pub v_tok_stride: i64,
        pub v_head_stride: i64,
        pub cos_seq_stride: i64,
        pub n_seqs: i32,
        pub q_len: i32,
        pub n_q_heads: i32,
        pub n_kv_heads: i32,
        pub half_rot: i32,
        pub block_size: i32,
        pub kv_mode: i32,
        pub has_raw_tail: i32,
        pub block_keys_i8: i32,
        pub q_eps: f32,
        pub k_eps: f32,
        pub pad: i32,
        pub raw_tail: super::raw_tail_spec_ffi::RawTailSpecParams,
    }

    extern "C" {
        pub(super) fn mistralrs_v100_qsa_decode_attn_splits(
            n_tokens: i32,
            n_q_heads: i32,
            n_kv_heads: i32,
            topk: i32,
        ) -> i32;
        pub(super) fn mistralrs_v100_qsa_decode_attn_fused_splits(
            n_tokens: i32,
            n_q_heads: i32,
            n_kv_heads: i32,
            max_blocks: i32,
        ) -> i32;
        pub(super) fn mistralrs_v100_qsa_decode_attn_ext(
            ctx: *const DecodeExtParams,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_qsa_decode_fused_prewarm(stream: i64);
        pub(super) fn mistralrs_v100_qsa_decode_attn_ext_fused(
            ctx: *const DecodeExtParams,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_qsa_int8_kv_write_strided(
            params: *const Int8KvWriteParams,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_qsa_prep_kv_tail_fused(
            params: *const PrepKvTailParams,
            stream: i64,
        ) -> i32;
    }
}

#[cfg(feature = "v100")]
fn strided_raw_key(
    raw_key: &Tensor,
    b_sz: usize,
    seq_len: usize,
    head_dim: usize,
) -> Result<(Tensor, i64)> {
    if let Ok((b, s, d)) = raw_key.dims3() {
        if (b, s, d) == (b_sz, seq_len, head_dim) {
            let st = raw_key.stride();
            if st[2] == 1 {
                let tok_stride = if b == 1 {
                    Some(st[1])
                } else if s == 1 {
                    Some(st[0])
                } else if st[0] == s * st[1] {
                    Some(st[1])
                } else {
                    None
                };
                if let Some(stride) = tok_stride.filter(|&stride| stride >= head_dim) {
                    return Ok((raw_key.clone(), stride as i64));
                }
            }
        }
    }
    Ok((raw_key.contiguous()?, head_dim as i64))
}

#[cfg(feature = "v100")]
fn fused_gate_strides(
    gate: &Tensor,
    b_sz: usize,
    seq_len: usize,
    q_heads: usize,
    head_dim: usize,
    dtype: DType,
    device: &Device,
) -> Result<Option<(i64, i64)>> {
    if !v100_qsa_gate_enabled() || gate.dtype() != dtype || !gate.device().same_device(device) {
        return Ok(None);
    }
    let Ok((b, s, h, d)) = gate.dims4() else {
        return Ok(None);
    };
    if (b, s, h, d) != (b_sz, seq_len, q_heads, head_dim) {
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
    o_proj_w8: Option<(Tensor, Tensor)>,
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

// Merged [q_gate, k, v, raw_key] projection with dead index_q split out for short-ctx single-wave W8 GEMV.
#[cfg(feature = "v100")]
struct V100QsaProjection {
    merged: crate::ops::MergedDenseProjection,
    parts: [usize; 4],
    index_q_proj: Arc<dyn QuantMethod>,
}

#[cfg(feature = "v100")]
fn extract_v100_f16_weight(layer: &Arc<dyn QuantMethod>) -> Result<Option<Tensor>> {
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
}

#[cfg(feature = "v100")]
const V100_W8_K_ALIGN: usize = 8;

#[cfg(feature = "v100")]
fn quantize_o_proj_w8(
    layer: Arc<dyn QuantMethod>,
    comm: &Arc<mistralrs_quant::Comm>,
) -> Result<(Arc<dyn QuantMethod>, Option<(Tensor, Tensor)>)> {
    if layer.has_bias() || layer.is_dynamic_lora_active() {
        return Ok((layer, None));
    }
    if let Some(w8) = layer.v100_w8_linear() {
        let pair = (w8.weight_i8().clone(), w8.scales().clone());
        return Ok((layer, Some(pair)));
    }
    let w_f16 = if let Some((w, None)) = layer.unquant_weight_bias() {
        matches!(w.dtype(), DType::F16 | DType::BF16).then_some(w)
    } else if matches!(layer.name(), "v100-w8a16" | "blockwise-fp8" | "fp8") {
        Some(layer.dequantize_w()?.to_dtype(DType::F16)?)
    } else {
        None
    };
    let Some(w) = w_f16 else {
        return Ok((layer, None));
    };
    if !mistralrs_quant::v100_sm70(w.device())
        || !w
            .dims2()
            .is_ok_and(|(n, k)| n > 0 && k > 0 && k.is_multiple_of(V100_W8_K_ALIGN))
    {
        return Ok((layer, None));
    }
    let w8 = Arc::new(mistralrs_quant::V100W8Linear::from_weight(&w, None)?);
    let pair = (w8.weight_i8().clone(), w8.scales().clone());
    Ok((
        RowParallelLayer::from_rank_weight(w8 as Arc<dyn QuantMethod>, comm),
        Some(pair),
    ))
}

#[cfg(feature = "v100")]
fn merge_input_projections(
    layers: [&Arc<dyn QuantMethod>; 4],
    index_q_dim: usize,
) -> Result<Option<V100QsaProjection>> {
    let mut weights = Vec::with_capacity(layers.len());
    for layer in layers {
        match extract_v100_f16_weight(layer)? {
            Some(w) => weights.push(w),
            None => return Ok(None),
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
    let w_index_q = weights[3].narrow(0, 0, index_q_dim)?.contiguous()?;
    let w_index_k = weights[3].narrow(0, index_q_dim, index_k)?.contiguous()?;
    let merged = crate::ops::MergedDenseProjection::from_weight(
        Tensor::cat(&[&weights[0], &weights[1], &weights[2], &w_index_k], 0)?,
        vec![q_gate, k, v, index_k],
    )?;
    let index_q_unquant = Arc::new(<mistralrs_quant::UnquantLinear as QuantMethod>::new(
        mistralrs_quant::QuantMethodConfig::Unquantized(candle_nn::Linear::new(w_index_q, None)),
    )?) as Arc<dyn QuantMethod>;
    let index_q_proj =
        if mistralrs_quant::v100_w8_enabled() && mistralrs_quant::v100_sm70(weights[0].device()) {
            mistralrs_quant::v100_quantize_linear_w8(index_q_unquant)?
        } else {
            index_q_unquant
        };
    Ok(Some(V100QsaProjection {
        merged,
        parts: [q_gate, k, v, index_k],
        index_q_proj,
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
        let (o_proj, o_proj_w8) = if o_unquantized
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
            let lin = mistralrs_quant::v100_quantize_linear_w8(lin)?;
            let pair = lin
                .v100_w8_linear()
                .map(|w8| (w8.weight_i8().clone(), w8.scales().clone()));
            (RowParallelLayer::from_rank_weight(lin, comm), pair)
        } else {
            let loaded = RowParallelLayer::new(
                num_heads * head_dim,
                cfg.hidden_size,
                &cfg.quantization_config,
                false,
                comm,
                o_vb,
            )?;
            if vb_sa.device().is_cuda()
                && mistralrs_quant::get_immediate_isq().is_none()
                && mistralrs_quant::v100_w8_enabled()
            {
                quantize_o_proj_w8(loaded, comm)?
            } else {
                (loaded, None)
            }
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
        #[cfg(feature = "v100")]
        if vb_sa.device().is_cuda() {
            crate::v100::qsa_grouped::prewarm_verify_fused(vb_sa.device())?;
            prewarm_decode_fused(vb_sa.device())?;
        }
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
            o_proj_w8,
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

    #[cfg(feature = "v100")]
    pub(super) fn o_proj_w8_weight(&self) -> Option<(&Tensor, &Tensor)> {
        if self.o_proj.is_dynamic_lora_active() {
            return None;
        }
        self.o_proj_w8.as_ref().map(|(w, s)| (w, s))
    }

    // Returns (q_gate, k, v, optional index_q, raw_key); v100_proj defers index_q until block selection runs.
    fn input_projections(
        &self,
        x: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor, Option<Tensor>, Tensor)> {
        #[cfg(feature = "v100")]
        if let Some(proj) = &self.v100_proj {
            let [q_gate, k, v, raw_key]: [Tensor; 4] = proj
                .merged
                .forward_split(x, &proj.parts)?
                .try_into()
                .map_err(|_| {
                    candle_core::Error::msg("merged QSA projection returned the wrong output count")
                })?;
            return Ok((q_gate, k, v, None, raw_key));
        }
        let (q_gate, k, v) =
            crate::ops::qkv_projections(x, &*self.q_proj, &*self.k_proj, &*self.v_proj)?;
        let index_qk = self.index_qk_proj.forward(x)?;
        let index_q_dim = self.qsa.n_heads * self.qsa.head_dim;
        let index_q = index_qk.narrow(D::Minus1, 0, index_q_dim)?;
        let raw_key = index_qk.narrow(D::Minus1, index_q_dim, self.qsa.head_dim)?;
        Ok((q_gate, k, v, Some(index_q), raw_key))
    }

    fn resolve_index_q(
        &self,
        x: &Tensor,
        precomputed: Option<&Tensor>,
        b_sz: usize,
        seq_len: usize,
    ) -> Result<Tensor> {
        if let Some(index_q) = precomputed {
            return index_q.reshape((b_sz, seq_len, self.qsa.n_heads, self.qsa.head_dim));
        }
        #[cfg(feature = "v100")]
        if let Some(proj) = &self.v100_proj {
            return proj.index_q_proj.forward(x)?.reshape((
                b_sz,
                seq_len,
                self.qsa.n_heads,
                self.qsa.head_dim,
            ));
        }
        let index_qk = self.index_qk_proj.forward(x)?;
        let index_q_dim = self.qsa.n_heads * self.qsa.head_dim;
        index_qk.narrow(D::Minus1, 0, index_q_dim)?.reshape((
            b_sz,
            seq_len,
            self.qsa.n_heads,
            self.qsa.head_dim,
        ))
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
    pub(super) fn forward_core_ext(
        &self,
        x: &Tensor,
        attention_mask: &AttentionMask,
        cos_sin: &(Tensor, Tensor),
        kv_cache: Option<&mut KvCache>,
        metadata: Option<((Tensor, Tensor), &PagedAttentionInputMetadata)>,
        flash_params: &FlashParams,
        step: &QsaStep<'_>,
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
        let (y, already_gated) = match (&self.paged_attn, metadata) {
            (Some(paged_attn), Some(((key_cache, value_cache), input_metadata))) => {
                #[cfg(feature = "v100")]
                let fused = self.try_v100_fused_prep_kv_tail(FusedPrepArgs {
                    q: &q,
                    k: &k,
                    v: &v,
                    raw_key: &raw_key,
                    cos_sin: &cos_sin,
                    attention_mask,
                    key_cache: &key_cache,
                    value_cache: &value_cache,
                    metadata: input_metadata,
                    flash_params,
                    step,
                    is_verify,
                })?;
                #[cfg(not(feature = "v100"))]
                let fused: Option<(Tensor, PreparedPagedQsa<'_>)> = None;
                match fused {
                    Some((q_rot, prepared)) => self.forward_paged(PagedQsaInputs {
                        paged_attn,
                        x,
                        q: &q_rot,
                        k: None,
                        v: &v,
                        gate: &gate,
                        index_q: index_q.as_ref(),
                        raw_key: &raw_key,
                        cos_sin: &cos_sin,
                        attention_mask,
                        key_cache,
                        value_cache,
                        metadata: input_metadata,
                        flash_params,
                        step,
                        is_verify,
                        #[cfg(feature = "cuda")]
                        prepared: Some(prepared),
                    })?,
                    None => {
                        let (q, k) = self.rotary_emb.forward_qk_norm(
                            &cos_sin,
                            &q.transpose(1, 2)?,
                            &k.transpose(1, 2)?,
                            self.q_norm.weight(),
                            self.k_norm.weight(),
                            self.q_norm.eps(),
                            self.k_norm.eps(),
                        )?;
                        self.forward_paged(PagedQsaInputs {
                            paged_attn,
                            x,
                            q: &q,
                            k: Some(&k),
                            v: &v,
                            gate: &gate,
                            index_q: index_q.as_ref(),
                            raw_key: &raw_key,
                            cos_sin: &cos_sin,
                            attention_mask,
                            key_cache,
                            value_cache,
                            metadata: input_metadata,
                            flash_params,
                            step,
                            is_verify,
                            #[cfg(feature = "cuda")]
                            prepared: None,
                        })?
                    }
                }
            }
            (Some(paged_attn), None) => {
                let (q, k) = self.rotary_emb.forward_qk_norm(
                    &cos_sin,
                    &q.transpose(1, 2)?,
                    &k.transpose(1, 2)?,
                    self.q_norm.weight(),
                    self.k_norm.weight(),
                    self.q_norm.eps(),
                    self.k_norm.eps(),
                )?;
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
                (y.transpose(1, 2)?.reshape((b_sz, seq_len, ()))?, false)
            }
            (None, _) => {
                let (q, k) = self.rotary_emb.forward_qk_norm(
                    &cos_sin,
                    &q.transpose(1, 2)?,
                    &k.transpose(1, 2)?,
                    self.q_norm.weight(),
                    self.k_norm.weight(),
                    self.q_norm.eps(),
                    self.k_norm.eps(),
                )?;
                (
                    self.forward_unpaged(UnpagedQsaInputs {
                        x,
                        q: &q,
                        k: &k,
                        v: &v,
                        index_q: index_q.as_ref(),
                        raw_key: &raw_key,
                        cos_sin: &cos_sin,
                        attention_mask,
                        kv_cache: kv_cache.ok_or_else(|| {
                            candle_core::Error::msg("unpaged Qwen4-Exp QSA requires a KV cache")
                        })?,
                        flash_params,
                        step,
                    })?,
                    false,
                )
            }
        };

        if already_gated {
            Ok(y)
        } else {
            #[cfg(feature = "v100")]
            let fused = crate::v100::qsa_gate::gate_mul(&y, &gate)?;
            #[cfg(not(feature = "v100"))]
            let fused: Option<Tensor> = None;
            match fused {
                Some(y) => Ok(y),
                None => y.broadcast_mul(&candle_nn::ops::sigmoid(
                    &gate.reshape((b_sz, seq_len, ()))?.to_dtype(y.dtype())?,
                )?),
            }
        }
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
        let y = self.forward_core_ext(
            x,
            attention_mask,
            cos_sin,
            kv_cache,
            metadata,
            flash_params,
            step,
            is_verify,
        )?;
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
                let raw_key = {
                    #[cfg(feature = "v100")]
                    let merged_k = self
                        .v100_proj
                        .as_ref()
                        .map(|proj| proj.merged.constituent(3).forward(x))
                        .transpose()?;
                    #[cfg(not(feature = "v100"))]
                    let merged_k: Option<Tensor> = None;
                    match merged_k {
                        Some(raw_key) => raw_key,
                        None => {
                            let index_q_dim = self.qsa.n_heads * self.qsa.head_dim;
                            match self.index_qk_proj.unquant_weight_bias() {
                                Some((w, None)) => {
                                    let wk = w.narrow(0, index_q_dim, self.qsa.head_dim)?;
                                    candle_nn::Module::forward(
                                        &candle_nn::Linear::new(wk, None),
                                        x,
                                    )?
                                }
                                _ => self.index_qk_proj.forward(x)?.narrow(
                                    D::Minus1,
                                    index_q_dim,
                                    self.qsa.head_dim,
                                )?,
                            }
                        }
                    }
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
                    self.write_kv_cache(WriteKvCacheArgs {
                        paged_attn,
                        k: &k,
                        v: &v,
                        key_cache: &mut key_cache,
                        value_cache: &mut value_cache,
                        slot_mapping: prepared.slot_mapping,
                        int8: prepared.int8,
                    })?;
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
    fn forward_paged(&self, inputs: PagedQsaInputs<'_>) -> Result<(Tensor, bool)> {
        self.staging.begin_call();
        let out = self.forward_paged_impl(inputs);
        // The rows that were staged survive only when this same call staged them and the call succeeded;
        // every other outcome - a decode step, a first chunk, another sequence, an error - drops them, so a
        // later chunk that happens to fill the same positions can never read a different sequence's rows.
        self.staging.finish_call(out.is_ok());
        out
    }

    #[cfg(feature = "cuda")]
    fn write_kv_cache(&self, args: WriteKvCacheArgs<'_>) -> Result<()> {
        let (b_sz, num_kv_heads, seq_len, head_dim) = args.k.dims4()?;
        #[cfg(all(feature = "v100", target_family = "unix"))]
        if args.int8
            && crate::v100::enabled()
            && args.k.dtype() == DType::F16
            && args.v.dtype() == DType::F16
            && head_dim == QSA_DECODE_HEAD_DIM
            && args.k.stride()[3] == 1
            && args.v.stride()[3] == 1
            && args.v.dims4()? == (b_sz, seq_len, num_kv_heads, head_dim)
        {
            use crate::cuda::qwen4_exp as kernels;
            let smap = args.slot_mapping.contiguous()?;
            let ks = args.k.stride();
            let vs = args.v.stride();
            let tokens = b_sz * seq_len;
            let params = qsa_decode_ext_ffi::Int8KvWriteParams {
                key: kernels::dev_ptr(args.k)? as *const _,
                value: kernels::dev_ptr(args.v)? as *const _,
                key_cache: kernels::dev_ptr(args.key_cache)? as *mut _,
                value_cache: kernels::dev_ptr(args.value_cache)? as *mut _,
                slots: kernels::dev_ptr(&smap)? as *const i64,
                key_seq_stride: ks[0] as i64,
                key_tok_stride: ks[2] as i64,
                key_head_stride: ks[1] as i64,
                val_seq_stride: vs[0] as i64,
                val_tok_stride: vs[1] as i64,
                val_head_stride: vs[2] as i64,
                heads: num_kv_heads as i32,
                tokens: tokens as i32,
                seq_len: seq_len as i32,
                pad: 0,
            };
            let stream = args.k.device().as_cuda_device()?.cuda_stream().cu_stream() as i64;
            let status = unsafe {
                qsa_decode_ext_ffi::mistralrs_v100_qsa_int8_kv_write_strided(&params, stream)
            };
            if status != 0 {
                candle_core::bail!(
                    "mistralrs_v100_qsa_int8_kv_write_strided failed with CUDA status {status}"
                );
            }
            mistralrs_quant::v100_retain_capture_tensors([
                args.k,
                args.v,
                &*args.key_cache,
                &*args.value_cache,
                &smap,
            ])?;
            return Ok(());
        }
        // Avoid copying k when num_kv_heads == 1 or seq_len == 1; paged_attn handles strided 4D v directly.
        let k_view = if args.k.is_contiguous() && (num_kv_heads == 1 || seq_len == 1) {
            args.k.reshape((b_sz, seq_len, num_kv_heads, head_dim))?
        } else {
            args.k.transpose(1, 2)?.contiguous()?
        };
        #[cfg(not(target_family = "unix"))]
        let v_packed = args.v.contiguous()?;
        #[cfg(not(target_family = "unix"))]
        let v_view = &v_packed;
        #[cfg(target_family = "unix")]
        let v_view = args.v;
        args.paged_attn.write_cache(
            &k_view,
            v_view,
            args.key_cache,
            args.value_cache,
            args.slot_mapping,
        )
    }

    #[cfg(feature = "v100")]
    fn v100_decode_attn_ext(&self, args: V100DecodeExtArgs<'_>) -> Result<Option<(Tensor, bool)>> {
        use crate::cuda::qwen4_exp as kernels;

        let (b_sz, q_heads, seq_len, head_dim) = args.q.dims4()?;
        let n_tokens = b_sz * seq_len;
        let device = args.q.device();
        if seq_len != 1
            || n_tokens == 0
            || head_dim != QSA_DECODE_HEAD_DIM
            || args.shape.ratio != kernels::QSA_RAW_TAIL_RATIO
            || args.paged.block_size < args.shape.ratio
            || !args.paged.block_size.is_multiple_of(args.shape.ratio)
            || self.num_kv_heads == 0
            || !q_heads.is_multiple_of(self.num_kv_heads)
            || AttnBackend::from_env() != AttnBackend::WarpBlock
        {
            return Ok(None);
        }
        let (flashinfer_layout, dtype_code) = if args.int8 {
            #[cfg(target_family = "unix")]
            {
                if args.q.dtype() != DType::F16
                    || args.key_cache.dtype() != DType::U8
                    || args.value_cache.dtype() != DType::U8
                    || args.paged.block_size != mistralrs_paged_attn::int8_kv::INT8_KV_BLOCK_SIZE
                {
                    return Ok(None);
                }
                (1i32, 0i32)
            }
            #[cfg(not(target_family = "unix"))]
            {
                return Ok(None);
            }
        } else {
            let dtype_code = match args.q.dtype() {
                DType::F16 => 0,
                DType::BF16 => 1,
                _ => return Ok(None),
            };
            if args.key_cache.dtype() != args.q.dtype()
                || args.value_cache.dtype() != args.q.dtype()
                || !kernels::dev_ptr(args.key_cache)?.is_multiple_of(QSA_DECODE_ALIGN_BYTES)
                || !kernels::dev_ptr(args.value_cache)?.is_multiple_of(QSA_DECODE_ALIGN_BYTES)
            {
                return Ok(None);
            }
            let fi = match args.key_cache.rank() {
                4 => 1,
                5 => 0,
                _ => return Ok(None),
            };
            (fi, dtype_code)
        };
        let q_tokens = if args.q.is_contiguous() {
            args.q.reshape((n_tokens, q_heads, head_dim))?
        } else {
            args.q
                .transpose(1, 2)?
                .contiguous()?
                .reshape((n_tokens, q_heads, head_dim))?
        };
        let q_tokens = if kernels::dev_ptr(&q_tokens)?.is_multiple_of(QSA_DECODE_ALIGN_BYTES) {
            q_tokens
        } else {
            q_tokens.copy()?
        };
        let (sel_c, nsel_c, topk, split_topk) = match args.selection {
            Some((sel, nsel)) => {
                let sel_c = sel.contiguous()?;
                let nsel_c = nsel.contiguous()?;
                let topk = sel_c.dim(1)?;
                (Some(sel_c), Some(nsel_c), topk, topk)
            }
            None => (None, None, 0usize, args.max_blocks.min(args.shape.topk)),
        };
        let gate_strides = match args.gate {
            Some(gate) => fused_gate_strides(
                gate,
                b_sz,
                seq_len,
                q_heads,
                head_dim,
                q_tokens.dtype(),
                device,
            )?,
            None => None,
        };
        let gate_tensor = gate_strides.and(args.gate);
        let (gate_row_stride, gate_head_stride) = gate_strides.unwrap_or((0, 0));
        let stream = device.as_cuda_device()?.cuda_stream().cu_stream() as i64;
        let short_dense = sel_c.is_none();
        let fused_splits =
            if short_dense && args.max_blocks <= args.shape.topk && v100_qsa_decode_fused_enabled()
            {
                let s = unsafe {
                    qsa_decode_ext_ffi::mistralrs_v100_qsa_decode_attn_fused_splits(
                        n_tokens as i32,
                        q_heads as i32,
                        self.num_kv_heads as i32,
                        split_topk as i32,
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
                qsa_decode_ext_ffi::mistralrs_v100_qsa_decode_attn_splits(
                    n_tokens as i32,
                    q_heads as i32,
                    self.num_kv_heads as i32,
                    split_topk as i32,
                )
            };
            s as usize
        };
        let partial_rows = n_tokens * q_heads * splits;
        let out =
            unsafe { Tensor::empty((n_tokens, q_heads, head_dim), q_tokens.dtype(), device)? };
        let (part_acc, part_ml) = if splits > 1 {
            if use_fused {
                let (acc, ml) = fused_decode_scratch(device, stream as usize, partial_rows)?;
                (Some(acc), Some(ml))
            } else {
                unsafe {
                    (
                        Some(Tensor::empty((partial_rows, head_dim), DType::F32, device)?),
                        Some(Tensor::empty((partial_rows, 2), DType::F32, device)?),
                    )
                }
            }
        } else {
            (None, None)
        };
        let opt_ptr = |t: Option<&Tensor>| t.map_or(Ok(0), kernels::dev_ptr);
        let params = qsa_decode_ext_ffi::DecodeExtParams {
            q: kernels::dev_ptr(&q_tokens)? as *const _,
            k_cache: kernels::dev_ptr(args.key_cache)? as *const _,
            v_cache: kernels::dev_ptr(args.value_cache)? as *const _,
            layout: args.layout.ffi()?,
            paged: args.paged.ffi()?,
            selected: opt_ptr(sel_c.as_ref())? as *const i32,
            n_selected: opt_ptr(nsel_c.as_ref())? as *const i32,
            out: kernels::dev_ptr(&out)? as *mut _,
            part_acc: opt_ptr(part_acc.as_ref())? as *mut f32,
            part_ml: opt_ptr(part_ml.as_ref())? as *mut f32,
            gate: opt_ptr(gate_tensor)? as *const _,
            gate_row_stride,
            gate_head_stride,
            topk: topk as i32,
            n_q_heads: q_heads as i32,
            n_kv_heads: self.num_kv_heads as i32,
            splits: splits as i32,
            packed_int8: i32::from(args.int8),
            flashinfer_layout,
            dtype: dtype_code,
            scale: self.sdpa_params.softmax_scale,
        };
        let status = unsafe {
            if use_fused {
                qsa_decode_ext_ffi::mistralrs_v100_qsa_decode_attn_ext_fused(&params, stream)
            } else {
                qsa_decode_ext_ffi::mistralrs_v100_qsa_decode_attn_ext(&params, stream)
            }
        };
        if status != 0 {
            candle_core::bail!(
                "mistralrs_v100_qsa_decode_attn_ext failed with CUDA status {status}"
            );
        }
        mistralrs_quant::v100_retain_capture_tensors(
            [
                &q_tokens,
                args.key_cache,
                args.value_cache,
                args.paged.block_tables,
                args.paged.kv_lens,
                &out,
            ]
            .into_iter()
            .chain(sel_c.as_ref())
            .chain(nsel_c.as_ref())
            .chain(part_acc.as_ref())
            .chain(part_ml.as_ref())
            .chain(gate_tensor)
            .chain(args.layout.tok_seq.as_ref())
            .chain(args.layout.tok_local.as_ref())
            .chain(args.layout.seq_start.as_ref())
            .chain(args.layout.seq_len.as_ref()),
        )?;
        Ok(Some((out, gate_tensor.is_some())))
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
            let cos_flat = args.cos_sin.0.reshape((n_tokens, shape.half_rot))?;
            let sin_flat = args.cos_sin.1.reshape((n_tokens, shape.half_rot))?;
            #[cfg(feature = "v100")]
            let block_keys_i8 = aux.block_keys.dtype() == DType::U8;
            #[cfg(feature = "v100")]
            let spec_launched = if crate::v100::enabled()
                && (!(args.is_verify || tail.commit_state.is_some())
                    || (tail.verify_raw.is_some()
                        && tail.verify_rope.is_some()
                        && tail.verify_meta.is_some()))
            {
                let (raw_src, raw_key_stride) =
                    strided_raw_key(args.raw_key, b_sz, seq_len, self.qsa.head_dim)?;
                let cos_c = cos_flat.contiguous()?;
                let sin_c = sin_flat.contiguous()?;
                let slots_c = host.slots.contiguous()?;
                let smap_c = slot_mapping.contiguous()?;
                let dtype_code = match raw_src.dtype() {
                    DType::F16 => 0,
                    DType::BF16 => 1,
                    other => {
                        candle_core::bail!("QSA raw-tail spec requires f16/bf16, got {other:?}")
                    }
                };
                let opt_ptr = |t: Option<&Tensor>| t.map_or(Ok(0), kernels::dev_ptr);
                let params = raw_tail_spec_ffi::RawTailSpecParams {
                    raw_key: kernels::dev_ptr(&raw_src)? as *const _,
                    cos: kernels::dev_ptr(&cos_c)? as *const _,
                    sin: kernels::dev_ptr(&sin_c)? as *const _,
                    tail_raw: kernels::dev_ptr(&tail.raw)? as *mut _,
                    tail_rope: kernels::dev_ptr(&tail.rope)? as *mut _,
                    verify_raw: opt_ptr(tail.verify_raw.as_ref())? as *mut _,
                    verify_rope: opt_ptr(tail.verify_rope.as_ref())? as *mut _,
                    verify_meta: opt_ptr(tail.verify_meta.as_ref())? as *mut u32,
                    commit_state: opt_ptr(tail.commit_state.as_ref())? as *const u32,
                    slots: kernels::dev_ptr(&slots_c)? as *const u32,
                    slot_mapping: kernels::dev_ptr(&smap_c)? as *const i64,
                    block_keys: kernels::dev_ptr(&aux.block_keys)? as *mut _,
                    norm_weight: kernels::dev_ptr(&self.index_k_norm_f32)? as *const f32,
                    raw_key_stride,
                    layout: layout.ffi()?,
                    paged: paged.ffi()?,
                    half_rot: shape.half_rot as i32,
                    max_verify_tokens: RAW_TAIL_VERIFY_MAX_TOKENS as i32,
                    is_verify: i32::from(args.is_verify),
                    dtype: dtype_code,
                    eps: self.eps as f32,
                    pad: 0,
                };
                let stream = raw_src.device().as_cuda_device()?.cuda_stream().cu_stream() as i64;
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
                mistralrs_quant::v100_retain_capture_tensors(
                    [
                        &raw_src,
                        &cos_c,
                        &sin_c,
                        &tail.raw,
                        &tail.rope,
                        &slots_c,
                        &smap_c,
                        &aux.block_keys,
                        &self.index_k_norm_f32,
                        paged.block_tables,
                        paged.kv_lens,
                    ]
                    .into_iter()
                    .chain(tail.verify_raw.as_ref())
                    .chain(tail.verify_rope.as_ref())
                    .chain(tail.verify_meta.as_ref())
                    .chain(tail.commit_state.as_ref())
                    .chain(layout.tok_seq.as_ref())
                    .chain(layout.tok_local.as_ref())
                    .chain(layout.seq_start.as_ref())
                    .chain(layout.seq_len.as_ref()),
                )?;
                true
            } else {
                false
            };
            #[cfg(not(feature = "v100"))]
            let spec_launched = false;
            if !spec_launched {
                let raw_key_flat = args.raw_key.reshape((n_tokens, self.qsa.head_dim))?;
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

    #[cfg(feature = "v100")]
    fn try_v100_fused_prep_kv_tail<'m>(
        &self,
        args: FusedPrepArgs<'_, 'm>,
    ) -> Result<Option<(Tensor, PreparedPagedQsa<'m>)>> {
        use crate::cuda::qwen4_exp as kernels;

        if !crate::v100::enabled()
            || !v100_qsa_prep_fused_enabled()
            || !matches!(args.step.mode, QsaMode::Sparse { .. })
            || !matches!(args.attention_mask, AttentionMask::None)
            || args.metadata.query_lens.is_some()
            || self.cold_tier.get().is_some()
            || self.host_only_kv(args.key_cache)
            || !args.q.device().is_cuda()
            || args.q.dtype() != DType::F16
            || args.k.dtype() != DType::F16
            || args.v.dtype() != DType::F16
            || self.head_dim != QSA_DECODE_HEAD_DIM
        {
            return Ok(None);
        }
        let (b_sz, seq_len, num_q_heads, head_dim) = args.q.dims4()?;
        if b_sz == 0
            || !(1..=QSA_PREP_MAX_Q_LEN).contains(&seq_len)
            || num_q_heads != self.num_heads
            || head_dim != QSA_DECODE_HEAD_DIM
            || args.k.dims4()? != (b_sz, seq_len, self.num_kv_heads, QSA_DECODE_HEAD_DIM)
            || args.v.dims4()? != (b_sz, seq_len, self.num_kv_heads, QSA_DECODE_HEAD_DIM)
            || args.q.stride()[3] != 1
            || args.k.stride()[3] != 1
            || args.v.stride()[3] != 1
        {
            return Ok(None);
        }
        let Some(layout) = args.step.layout else {
            return Ok(None);
        };
        if layout.tok_seq.is_some()
            || layout.seq_len.is_some()
            || layout.n_seqs != b_sz
            || layout.q_len != seq_len
        {
            return Ok(None);
        }
        let half_rot = self.rotary_emb_half_dim();
        if half_rot == 0 || half_rot > 128 || !half_rot.is_multiple_of(4) {
            return Ok(None);
        }
        let device = args.q.device();
        let q_w = self.q_norm.weight();
        let k_w = self.k_norm.weight();
        if q_w.dtype() != DType::F16
            || k_w.dtype() != DType::F16
            || !q_w.is_contiguous()
            || !k_w.is_contiguous()
            || !q_w.device().same_device(device)
            || !k_w.device().same_device(device)
            || q_w.dims() != [QSA_DECODE_HEAD_DIM]
            || k_w.dims() != [QSA_DECODE_HEAD_DIM]
        {
            return Ok(None);
        }
        let Some(block_size) = args.metadata.block_size else {
            return Ok(None);
        };
        let (kv_mode, int8) = if args.key_cache.dtype() == DType::U8
            || args.value_cache.dtype() == DType::U8
        {
            #[cfg(target_family = "unix")]
            {
                use mistralrs_paged_attn::int8_kv::{
                    PackedInt8KvLayout, INT8_KV_BLOCK_SIZE, INT8_KV_HEAD_DIM,
                };
                let Ok(kv_layout) = PackedInt8KvLayout::validate(args.key_cache, args.value_cache)
                else {
                    return Ok(None);
                };
                if self.head_dim != INT8_KV_HEAD_DIM
                    || kv_layout.heads != self.num_kv_heads
                    || block_size != INT8_KV_BLOCK_SIZE
                    || self.qsa.compress_ratio != kernels::QSA_RAW_TAIL_RATIO
                    || !(args.metadata.is_decode_step() || args.flash_params.causal)
                    || self.sdpa_params.sliding_window.is_some()
                    || self.sdpa_params.softcap.is_some()
                    || self.sdpa_params.sinks.is_some()
                    || args.metadata.has_noncausal_mm_context
                    || args.metadata.mm_prefix_ranges.is_some()
                    || args.metadata.full_mm_prefix_ranges.is_some()
                {
                    return Ok(None);
                }
                (QSA_KV_MODE_I8G64, true)
            }
            #[cfg(not(target_family = "unix"))]
            {
                return Ok(None);
            }
        } else if args.key_cache.dtype() == DType::F16
            && args.value_cache.dtype() == DType::F16
            && args.key_cache.is_contiguous()
            && args.value_cache.is_contiguous()
        {
            match (args.key_cache.dims(), args.value_cache.dims()) {
                ([kb, kh, kbs, kd], [vb, vh, vbs, vd])
                    if *kb == *vb
                        && *kh == self.num_kv_heads
                        && *vh == self.num_kv_heads
                        && *kbs == block_size
                        && *vbs == block_size
                        && *kd == QSA_DECODE_HEAD_DIM
                        && *vd == QSA_DECODE_HEAD_DIM =>
                {
                    (QSA_KV_MODE_FP16_FI, false)
                }
                ([kb, kh, kx_chunks, kbs, kx], [vb, vh, vd, vbs])
                    if *kb == *vb
                        && *kh == self.num_kv_heads
                        && *vh == self.num_kv_heads
                        && *kx == QSA_STD_KV_X
                        && *kx_chunks * *kx == QSA_DECODE_HEAD_DIM
                        && *kbs == block_size
                        && *vbs == block_size
                        && *vd == QSA_DECODE_HEAD_DIM =>
                {
                    (QSA_KV_MODE_FP16_STD, false)
                }
                _ => return Ok(None),
            }
        } else {
            return Ok(None);
        };
        let location = device.location();
        let Some(block_tables_raw) = args
            .metadata
            .block_tables
            .as_ref()
            .and_then(|tables| tables.get(&location))
        else {
            return Ok(None);
        };
        let Some(slot_mapping) = args.metadata.slot_mappings.get(&location) else {
            return Ok(None);
        };
        let block_tables = per_sequence_block_tables(block_tables_raw, layout.n_seqs)?;
        let kv_lens = match &layout.kv_lens {
            Some(kv_lens) => kv_lens.clone(),
            None => {
                let Some(ctx_lens) = args
                    .metadata
                    .context_lens
                    .as_ref()
                    .and_then(|lens| lens.get(&location))
                else {
                    return Ok(None);
                };
                last_row_per_sequence(ctx_lens, layout.n_seqs)?
            }
        };
        if !matches!(block_tables.dtype(), DType::U32 | DType::I32)
            || !matches!(kv_lens.dtype(), DType::U32 | DType::I32)
        {
            return Ok(None);
        }
        let n_tokens = b_sz * seq_len;
        let cos_c = args.cos_sin.0.contiguous()?;
        let sin_c = args.cos_sin.1.contiguous()?;
        if cos_c.dtype() != DType::F16
            || sin_c.dtype() != DType::F16
            || cos_c.elem_count() != sin_c.elem_count()
        {
            return Ok(None);
        }
        let (cos_seq_stride, cos_has_all_tokens) = if cos_c.elem_count() == n_tokens * half_rot {
            ((seq_len * half_rot) as i64, true)
        } else if cos_c.elem_count() == seq_len * half_rot {
            (0i64, false)
        } else {
            return Ok(None);
        };
        let paged = kernels::PagedView {
            block_tables: &block_tables,
            kv_lens: &kv_lens,
            block_size,
        };
        let shape = kernels::QsaShape {
            ratio: self.qsa.compress_ratio,
            topk: self.qsa.block_topk(),
            half_rot,
            n_index_heads: self.qsa.n_heads,
        };
        let aux = self.aux_cache(args.key_cache, block_size, DType::F16)?;
        let smap_c = slot_mapping.contiguous()?;
        let q_out = unsafe {
            Tensor::empty(
                (b_sz, self.num_heads, seq_len, QSA_DECODE_HEAD_DIM),
                DType::F16,
                device,
            )?
        };
        let qs = args.q.stride();
        let ks = args.k.stride();
        let vs = args.v.stride();
        let stream = device.as_cuda_device()?.cuda_stream().cu_stream() as i64;

        if let Some(raw) = &aux.raw {
            let params = qsa_decode_ext_ffi::PrepKvTailParams {
                q_in: kernels::dev_ptr(args.q)? as *const _,
                k_in: kernels::dev_ptr(args.k)? as *const _,
                v_in: kernels::dev_ptr(args.v)? as *const _,
                q_weight: kernels::dev_ptr(q_w)? as *const _,
                k_weight: kernels::dev_ptr(k_w)? as *const _,
                cos: kernels::dev_ptr(&cos_c)? as *const _,
                sin: kernels::dev_ptr(&sin_c)? as *const _,
                q_out: kernels::dev_ptr(&q_out)? as *mut _,
                key_cache: kernels::dev_ptr(args.key_cache)? as *mut _,
                value_cache: kernels::dev_ptr(args.value_cache)? as *mut _,
                slot_mapping: kernels::dev_ptr(&smap_c)? as *const i64,
                q_seq_stride: qs[0] as i64,
                q_tok_stride: qs[1] as i64,
                q_head_stride: qs[2] as i64,
                k_seq_stride: ks[0] as i64,
                k_tok_stride: ks[1] as i64,
                k_head_stride: ks[2] as i64,
                v_seq_stride: vs[0] as i64,
                v_tok_stride: vs[1] as i64,
                v_head_stride: vs[2] as i64,
                cos_seq_stride,
                n_seqs: b_sz as i32,
                q_len: seq_len as i32,
                n_q_heads: self.num_heads as i32,
                n_kv_heads: self.num_kv_heads as i32,
                half_rot: half_rot as i32,
                block_size: block_size as i32,
                kv_mode,
                has_raw_tail: 0,
                block_keys_i8: 0,
                q_eps: self.q_norm.eps() as f32,
                k_eps: self.k_norm.eps() as f32,
                pad: 0,
                raw_tail: raw_tail_spec_ffi::RawTailSpecParams::zeroed(),
            };
            let status = unsafe {
                qsa_decode_ext_ffi::mistralrs_v100_qsa_prep_kv_tail_fused(&params, stream)
            };
            if status != 0 {
                candle_core::bail!(
                    "mistralrs_v100_qsa_prep_kv_tail_fused failed with CUDA status {status}"
                );
            }
            mistralrs_quant::v100_retain_capture_tensors([
                args.q,
                args.k,
                args.v,
                q_w,
                k_w,
                &cos_c,
                &sin_c,
                &q_out,
                args.key_cache,
                args.value_cache,
                &smap_c,
            ])?;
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
            if !cos_has_all_tokens || half_rot > 64 {
                return Ok(None);
            }
            let Some(host) = layout.raw_tail.as_ref() else {
                return Ok(None);
            };
            let mut tails = self.raw_tail.lock().expect("QSA raw-tail poisoned");
            let Some(tail) = tails.as_mut() else {
                return Ok(None);
            };
            if (args.is_verify || tail.commit_state.is_some())
                && !(tail.verify_raw.is_some()
                    && tail.verify_rope.is_some()
                    && tail.verify_meta.is_some())
            {
                return Ok(None);
            }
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
                        kernels::QSA_RAW_TAIL_RATIO,
                    )
                    .map_err(candle_core::Error::msg)?
                };
                next.push((slot as usize, progress));
            }
            let (raw_src, raw_key_stride) =
                strided_raw_key(args.raw_key, b_sz, seq_len, self.qsa.head_dim)?;
            if raw_src.dtype() != DType::F16 {
                return Ok(None);
            }
            let slots_c = host.slots.contiguous()?;
            let opt_ptr = |t: Option<&Tensor>| t.map_or(Ok(0), kernels::dev_ptr);
            let raw_tail_params = raw_tail_spec_ffi::RawTailSpecParams {
                raw_key: kernels::dev_ptr(&raw_src)? as *const _,
                cos: kernels::dev_ptr(&cos_c)? as *const _,
                sin: kernels::dev_ptr(&sin_c)? as *const _,
                tail_raw: kernels::dev_ptr(&tail.raw)? as *mut _,
                tail_rope: kernels::dev_ptr(&tail.rope)? as *mut _,
                verify_raw: opt_ptr(tail.verify_raw.as_ref())? as *mut _,
                verify_rope: opt_ptr(tail.verify_rope.as_ref())? as *mut _,
                verify_meta: opt_ptr(tail.verify_meta.as_ref())? as *mut u32,
                commit_state: opt_ptr(tail.commit_state.as_ref())? as *const u32,
                slots: kernels::dev_ptr(&slots_c)? as *const u32,
                slot_mapping: kernels::dev_ptr(&smap_c)? as *const i64,
                block_keys: kernels::dev_ptr(&aux.block_keys)? as *mut _,
                norm_weight: kernels::dev_ptr(&self.index_k_norm_f32)? as *const f32,
                raw_key_stride,
                layout: layout.ffi()?,
                paged: paged.ffi()?,
                half_rot: shape.half_rot as i32,
                max_verify_tokens: RAW_TAIL_VERIFY_MAX_TOKENS as i32,
                is_verify: i32::from(args.is_verify),
                dtype: 0,
                eps: self.eps as f32,
                pad: 0,
            };
            let params = qsa_decode_ext_ffi::PrepKvTailParams {
                q_in: kernels::dev_ptr(args.q)? as *const _,
                k_in: kernels::dev_ptr(args.k)? as *const _,
                v_in: kernels::dev_ptr(args.v)? as *const _,
                q_weight: kernels::dev_ptr(q_w)? as *const _,
                k_weight: kernels::dev_ptr(k_w)? as *const _,
                cos: kernels::dev_ptr(&cos_c)? as *const _,
                sin: kernels::dev_ptr(&sin_c)? as *const _,
                q_out: kernels::dev_ptr(&q_out)? as *mut _,
                key_cache: kernels::dev_ptr(args.key_cache)? as *mut _,
                value_cache: kernels::dev_ptr(args.value_cache)? as *mut _,
                slot_mapping: kernels::dev_ptr(&smap_c)? as *const i64,
                q_seq_stride: qs[0] as i64,
                q_tok_stride: qs[1] as i64,
                q_head_stride: qs[2] as i64,
                k_seq_stride: ks[0] as i64,
                k_tok_stride: ks[1] as i64,
                k_head_stride: ks[2] as i64,
                v_seq_stride: vs[0] as i64,
                v_tok_stride: vs[1] as i64,
                v_head_stride: vs[2] as i64,
                cos_seq_stride,
                n_seqs: b_sz as i32,
                q_len: seq_len as i32,
                n_q_heads: self.num_heads as i32,
                n_kv_heads: self.num_kv_heads as i32,
                half_rot: half_rot as i32,
                block_size: block_size as i32,
                kv_mode,
                has_raw_tail: 1,
                block_keys_i8: i32::from(aux.block_keys.dtype() == DType::U8),
                q_eps: self.q_norm.eps() as f32,
                k_eps: self.k_norm.eps() as f32,
                pad: 0,
                raw_tail: raw_tail_params,
            };
            let status = unsafe {
                qsa_decode_ext_ffi::mistralrs_v100_qsa_prep_kv_tail_fused(&params, stream)
            };
            if status != 0 {
                candle_core::bail!(
                    "mistralrs_v100_qsa_prep_kv_tail_fused failed with CUDA status {status}"
                );
            }
            mistralrs_quant::v100_retain_capture_tensors(
                [
                    args.q,
                    args.k,
                    args.v,
                    q_w,
                    k_w,
                    &raw_src,
                    &cos_c,
                    &sin_c,
                    &q_out,
                    args.key_cache,
                    args.value_cache,
                    &smap_c,
                    &tail.raw,
                    &tail.rope,
                    &slots_c,
                    &aux.block_keys,
                    &self.index_k_norm_f32,
                    paged.block_tables,
                    paged.kv_lens,
                ]
                .into_iter()
                .chain(tail.verify_raw.as_ref())
                .chain(tail.verify_rope.as_ref())
                .chain(tail.verify_meta.as_ref())
                .chain(tail.commit_state.as_ref()),
            )?;
            for (slot, progress) in next {
                tail.progress[slot] = Some(progress);
            }
        }
        Ok(Some((
            q_out,
            PreparedPagedQsa {
                int8,
                host_only_kv: false,
                block_size,
                block_tables,
                kv_lens,
                slot_mapping,
                layout,
                shape,
                aux,
            },
        )))
    }

    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
    fn forward_paged_impl(&self, inputs: PagedQsaInputs<'_>) -> Result<(Tensor, bool)> {
        let PagedQsaInputs {
            paged_attn,
            x,
            q,
            k,
            v,
            gate,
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
            #[cfg(feature = "cuda")]
            prepared,
        } = inputs;
        let (b_sz, _, seq_len, _) = q.dims4()?;
        #[cfg(feature = "cuda")]
        if q.device().is_cuda() {
            use crate::cuda::qwen4_exp as kernels;
            let already_wrote_kv = prepared.is_some();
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
            } = match prepared {
                Some(prep) => prep,
                None => self.write_paged_aux(PagedAuxWrite {
                    k: k.expect("unfused paged QSA requires k"),
                    raw_key,
                    cos_sin,
                    attention_mask,
                    key_cache: &key_cache,
                    value_cache: &value_cache,
                    metadata,
                    flash_params,
                    step,
                    is_verify,
                })?,
            };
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
                        k.expect("dense paged QSA requires k"),
                        &v.transpose(1, 2)?.contiguous()?,
                        attention_mask,
                        Some(key_cache.clone()),
                        Some(value_cache.clone()),
                        metadata,
                        &self.sdpa_params,
                        Some(flash_params),
                    )?;
                    return Ok((paged_output_rows(y, attention_mask, b_sz, seq_len)?, false));
                }
            };
            let mut key_cache = key_cache.clone();
            let mut value_cache = value_cache.clone();
            if !host_only_kv && !already_wrote_kv {
                self.write_kv_cache(WriteKvCacheArgs {
                    paged_attn,
                    k: k.expect("unfused write_kv_cache requires k"),
                    v,
                    key_cache: &mut key_cache,
                    value_cache: &mut value_cache,
                    slot_mapping,
                    int8,
                })?;
            }
            #[cfg(feature = "v100")]
            if let Some(cold) = cold {
                let k_cold = k.expect("cold tier QSA requires k");
                cold.ingest_kv(
                    self.qsa_ordinal,
                    &k_cold.transpose(1, 2)?,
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
                        k_cold,
                        &v.transpose(1, 2)?.contiguous()?,
                        attention_mask,
                        Some(flash_params),
                        &self.sdpa_params,
                    )?;
                    return Ok((y.transpose(1, 2)?.reshape((b_sz, seq_len, ()))?, false));
                }
            }
            #[cfg(feature = "v100")]
            let fused_gate = fused_gate_strides(
                gate,
                b_sz,
                seq_len,
                self.num_heads,
                self.head_dim,
                DType::F16,
                q.device(),
            )?
            .map(|_| gate);
            #[cfg(feature = "v100")]
            let can_verify_tc = crate::v100::enabled()
                && cold.is_none()
                && (2..=8).contains(&seq_len)
                && layout.tok_seq.is_none()
                && layout.seq_len.is_none()
                && layout.n_seqs == b_sz
                && layout.q_len == seq_len
                && shape.ratio == crate::cuda::qwen4_exp::QSA_RAW_TAIL_RATIO
                && (!int8 || cfg!(target_family = "unix"));
            #[cfg(feature = "v100")]
            let can_decode_ext = crate::v100::enabled() && cold.is_none() && seq_len == 1;
            // Under the topk budget every complete block is selected, so bypass index_query, select and plan.
            #[cfg(feature = "v100")]
            if crate::v100::enabled()
                && cold.is_none()
                && max_blocks <= shape.topk
                && !metadata.has_noncausal_mm_context
                && qsa_dump_cfg().is_none()
            {
                if can_verify_tc {
                    if let Some(output) = crate::v100::qsa_grouped::verify_attention_tc(
                        &crate::v100::qsa_grouped::VerifyQsaTcArgs {
                            q,
                            key_cache: &key_cache,
                            value_cache: &value_cache,
                            block_tables,
                            kv_lens: &kv_lens,
                            selected: None,
                            n_selected: None,
                            gate: fused_gate,
                            n_seqs: b_sz,
                            q_len: seq_len,
                            n_kv_heads: self.num_kv_heads,
                            block_size,
                            ratio: shape.ratio,
                            max_blocks,
                            packed_int8: int8,
                            scale: self.sdpa_params.softmax_scale,
                        },
                    )? {
                        return Ok((output.reshape((b_sz, seq_len, ()))?, fused_gate.is_some()));
                    }
                }
                if can_decode_ext {
                    if let Some((output, gated)) = self.v100_decode_attn_ext(V100DecodeExtArgs {
                        q,
                        key_cache: &key_cache,
                        value_cache: &value_cache,
                        layout,
                        paged: &paged,
                        selection: None,
                        shape: &shape,
                        max_blocks,
                        int8,
                        gate: Some(gate),
                    })? {
                        return Ok((output.reshape((b_sz, seq_len, ()))?, gated));
                    }
                }
            }
            let index_q_raw = self.resolve_index_q(x, index_q, b_sz, seq_len)?;
            let index_q = self.index_query(&index_q_raw, cos_sin)?;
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
                    if let Some(y) = self.v100_block_sparse_prefill(
                        q,
                        k.expect("sparse first chunk requires k"),
                        v,
                        &selected,
                        &n_selected,
                    )? {
                        return Ok((y, false));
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
                return Ok((
                    cold.sparse_attention(&crate::v100::qsa_cold_tier::ColdQsaAttnCall {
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
                    .reshape((b_sz, seq_len, ()))?,
                    false,
                ));
            }
            #[cfg(all(feature = "v100", target_family = "unix"))]
            if int8 {
                if can_verify_tc {
                    if let Some(output) = crate::v100::qsa_grouped::verify_attention_tc(
                        &crate::v100::qsa_grouped::VerifyQsaTcArgs {
                            q,
                            key_cache: &key_cache,
                            value_cache: &value_cache,
                            block_tables,
                            kv_lens: &kv_lens,
                            selected: Some(&selected),
                            n_selected: Some(&n_selected),
                            gate: fused_gate,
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
                        return Ok((output.reshape((b_sz, seq_len, ()))?, fused_gate.is_some()));
                    }
                }
                if can_decode_ext {
                    if let Some((output, gated)) = self.v100_decode_attn_ext(V100DecodeExtArgs {
                        q,
                        key_cache: &key_cache,
                        value_cache: &value_cache,
                        layout,
                        paged: &paged,
                        selection: Some((&selected, &n_selected)),
                        shape: &shape,
                        max_blocks,
                        int8: true,
                        gate: Some(gate),
                    })? {
                        return Ok((output.reshape((b_sz, seq_len, ()))?, gated));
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
                        return Ok((merged.reshape((b_sz, seq_len, ()))?, false));
                    }
                    if self.dcp_comm.is_none() {
                        if let Some(output) =
                            crate::v100::qsa_grouped::attention_int8(&grouped_args)?
                        {
                            return Ok((output.reshape((b_sz, seq_len, ()))?, false));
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
                        return Ok((
                            Tensor::cat(&seq_outs, 0)?.reshape((b_sz, seq_len, ()))?,
                            false,
                        ));
                    }
                }
                return Ok((
                    crate::v100::qsa_decode_attn::attention_int8(&kernels::QsaAttentionArgs {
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
                    .reshape((b_sz, seq_len, ()))?,
                    false,
                ));
            }
            #[cfg(feature = "v100")]
            if can_verify_tc {
                if let Some(output) = crate::v100::qsa_grouped::verify_attention_tc(
                    &crate::v100::qsa_grouped::VerifyQsaTcArgs {
                        q,
                        key_cache: &key_cache,
                        value_cache: &value_cache,
                        block_tables,
                        kv_lens: &kv_lens,
                        selected: Some(&selected),
                        n_selected: Some(&n_selected),
                        gate: fused_gate,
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
                    return Ok((output.reshape((b_sz, seq_len, ()))?, fused_gate.is_some()));
                }
            }
            #[cfg(feature = "v100")]
            if can_decode_ext {
                if let Some((output, gated)) = self.v100_decode_attn_ext(V100DecodeExtArgs {
                    q,
                    key_cache: &key_cache,
                    value_cache: &value_cache,
                    layout,
                    paged: &paged,
                    selection: Some((&selected, &n_selected)),
                    shape: &shape,
                    max_blocks,
                    int8: false,
                    gate: Some(gate),
                })? {
                    return Ok((output.reshape((b_sz, seq_len, ()))?, gated));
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
                    let chunk_k = k
                        .expect("grouped prefill chunk requires k")
                        .transpose(1, 2)?
                        .contiguous()?
                        .reshape((seq_len, self.num_kv_heads, self.head_dim))?;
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
                        return Ok((y.reshape((b_sz, seq_len, ()))?, false));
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
                    AttentionMask::Custom(_) | AttentionMask::CausalFlash => self
                        .v100_block_sparse_prefill(
                            q,
                            k.expect("block sparse prefill requires k"),
                            v,
                            &selected,
                            &n_selected,
                        )?,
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
                    return Ok((y, false));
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
                                k.expect("dense batch prefill requires k")
                                    .transpose(1, 2)?
                                    .contiguous()?
                                    .reshape((n_tokens, self.num_kv_heads, self.head_dim))?,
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
                            return Ok((
                                Tensor::cat(&seq_outs, 0)?.reshape((b_sz, seq_len, ()))?,
                                false,
                            ));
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
            return Ok((y.reshape((b_sz, seq_len, ()))?, false));
        }
        candle_core::bail!(
            "Qwen4-Exp paged attention requires CUDA; run with paged attention disabled on this device"
        )
    }

    fn forward_unpaged(&self, inputs: UnpagedQsaInputs<'_>) -> Result<Tensor> {
        let UnpagedQsaInputs {
            x,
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
                let index_q_raw = self.resolve_index_q(x, index_q, b_sz, seq_len)?;
                let index_q = self.index_query(&index_q_raw, cos_sin)?;
                let mask = self.selection_mask(&index_q, &aux, step, b_sz, seq_len, q.dtype())?;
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

#[cfg(feature = "v100")]
struct FusedPrepArgs<'a, 'm> {
    q: &'a Tensor,
    k: &'a Tensor,
    v: &'a Tensor,
    raw_key: &'a Tensor,
    cos_sin: &'a (Tensor, Tensor),
    attention_mask: &'a AttentionMask,
    key_cache: &'a Tensor,
    value_cache: &'a Tensor,
    metadata: &'m PagedAttentionInputMetadata,
    flash_params: &'a FlashParams,
    step: &'a QsaStep<'m>,
    is_verify: bool,
}

struct PagedQsaInputs<'a> {
    paged_attn: &'a PagedAttention,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    x: &'a Tensor,
    q: &'a Tensor,
    k: Option<&'a Tensor>,
    v: &'a Tensor,
    #[cfg_attr(not(feature = "v100"), allow(dead_code))]
    gate: &'a Tensor,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    index_q: Option<&'a Tensor>,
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
    #[cfg(feature = "cuda")]
    prepared: Option<PreparedPagedQsa<'a>>,
}

#[cfg(feature = "cuda")]
struct WriteKvCacheArgs<'a> {
    paged_attn: &'a PagedAttention,
    k: &'a Tensor,
    v: &'a Tensor,
    key_cache: &'a mut Tensor,
    value_cache: &'a mut Tensor,
    slot_mapping: &'a Tensor,
    #[cfg_attr(not(all(feature = "v100", target_family = "unix")), allow(dead_code))]
    int8: bool,
}

#[cfg(feature = "v100")]
struct V100DecodeExtArgs<'a> {
    q: &'a Tensor,
    key_cache: &'a Tensor,
    value_cache: &'a Tensor,
    layout: &'a crate::cuda::qwen4_exp::TokenLayout,
    paged: &'a crate::cuda::qwen4_exp::PagedView<'a>,
    selection: Option<(&'a Tensor, &'a Tensor)>,
    shape: &'a crate::cuda::qwen4_exp::QsaShape,
    max_blocks: usize,
    int8: bool,
    gate: Option<&'a Tensor>,
}

struct UnpagedQsaInputs<'a> {
    x: &'a Tensor,
    q: &'a Tensor,
    k: &'a Tensor,
    v: &'a Tensor,
    index_q: Option<&'a Tensor>,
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

    #[cfg(feature = "v100")]
    #[test]
    fn wave2c_cuda_launch_abis_match_headers() {
        const RAW_TAIL_BYTES: usize = 208;
        const DECODE_EXT_BYTES: usize = 192;
        const INT8_WRITE_BYTES: usize = 104;
        const PREP_KV_TAIL_BYTES: usize = 424;
        let source = include_str!("../../../cuda/v100/qsa_decode_attn.cu");
        assert_eq!(
            size_of::<raw_tail_spec_ffi::RawTailSpecParams>(),
            RAW_TAIL_BYTES
        );
        assert_eq!(
            size_of::<qsa_decode_ext_ffi::DecodeExtParams>(),
            DECODE_EXT_BYTES
        );
        assert_eq!(
            size_of::<qsa_decode_ext_ffi::Int8KvWriteParams>(),
            INT8_WRITE_BYTES
        );
        assert_eq!(
            size_of::<qsa_decode_ext_ffi::PrepKvTailParams>(),
            PREP_KV_TAIL_BYTES
        );
        assert!(source.contains(&format!(
            "constexpr size_t RAW_TAIL_SPEC_PARAMS_BYTES = {RAW_TAIL_BYTES};"
        )));
        assert!(source.contains(&format!(
            "constexpr size_t DECODE_EXT_PARAMS_BYTES = {DECODE_EXT_BYTES};"
        )));
        assert!(source.contains(&format!(
            "constexpr size_t INT8_KV_WRITE_PARAMS_BYTES = {INT8_WRITE_BYTES};"
        )));
        assert!(source.contains(&format!(
            "constexpr size_t PREP_KV_TAIL_PARAMS_BYTES = {PREP_KV_TAIL_BYTES};"
        )));
    }

    #[cfg(feature = "v100")]
    #[test]
    fn fused_raw_tail_spec_strided_matches_unfused_reference() -> Result<()> {
        use crate::cuda::qwen4_exp as kernels;

        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        if !mistralrs_paged_attn::v100_flash_prefill_available(&dev) {
            return Ok(());
        }
        const BLOCK_SIZE: usize = 32;
        const RATIO: usize = 4;
        const HEAD_DIM: usize = 128;
        const HALF_ROT: usize = 32;
        const WIDE_DIM: usize = 640;
        const EPS: f64 = 1e-6;

        let norm_w = (Tensor::randn(0f32, 0.1, HEAD_DIM, &dev)? + 1.0)?;
        let pages = 4usize;
        let blocks_per_page = BLOCK_SIZE / RATIO;
        let block_table = Tensor::from_vec(vec![2u32, 0, 3, 1], (1, pages), &dev)?;
        let slots = Tensor::from_vec(vec![0u32], 1, &dev)?;
        let shape = kernels::QsaShape {
            ratio: RATIO,
            topk: 512,
            half_rot: HALF_ROT,
            n_index_heads: 4,
        };
        let total_tokens = 14usize;
        let wide_proj =
            Tensor::randn(0f32, 1.0, (1, total_tokens, WIDE_DIM), &dev)?.to_dtype(DType::F16)?;
        let raw_view = wide_proj.narrow(D::Minus1, WIDE_DIM - HEAD_DIM, HEAD_DIM)?;
        let angles = Tensor::randn(0f32, 1.0, (1, total_tokens, HALF_ROT), &dev)?;
        let cos_all = angles.cos()?.to_dtype(DType::F16)?;
        let sin_all = angles.sin()?.to_dtype(DType::F16)?;

        let slot_ids = |start: usize, len: usize| -> Vec<i64> {
            let tbl = [2i64, 0, 3, 1];
            (start..start + len)
                .map(|p| tbl[p / BLOCK_SIZE] * BLOCK_SIZE as i64 + (p % BLOCK_SIZE) as i64)
                .collect()
        };

        // Reference: unfused kernels::qsa_raw_tail over contiguous raw_key for step1 (len=5) then step2 (len=6).
        let bk_ref = Tensor::zeros((pages * blocks_per_page, HEAD_DIM), DType::F16, &dev)?;
        let tail_raw_ref = Tensor::zeros((1, RATIO - 1, HEAD_DIM), DType::F16, &dev)?;
        let tail_rope_ref = Tensor::zeros((1, 2 * HALF_ROT), DType::F16, &dev)?;
        for (start, len) in [(0usize, 5usize), (5, 6)] {
            let kv_lens = Tensor::from_vec(vec![(start + len) as u32], 1, &dev)?;
            let smap = Tensor::from_vec(slot_ids(start, len), len, &dev)?;
            let layout = kernels::TokenLayout::rectangular(1, len);
            let paged = kernels::PagedView {
                block_tables: &block_table,
                kv_lens: &kv_lens,
                block_size: BLOCK_SIZE,
            };
            let raw_step = raw_view
                .narrow(1, start, len)?
                .contiguous()?
                .reshape((len, HEAD_DIM))?;
            let cos_step = cos_all
                .narrow(1, start, len)?
                .contiguous()?
                .reshape((len, HALF_ROT))?;
            let sin_step = sin_all
                .narrow(1, start, len)?
                .contiguous()?
                .reshape((len, HALF_ROT))?;
            kernels::qsa_raw_tail(kernels::QsaRawTailArgs {
                raw_key: &raw_step,
                cos: &cos_step,
                sin: &sin_step,
                tail_raw: &tail_raw_ref,
                tail_rope: &tail_rope_ref,
                slots: &slots,
                slot_mapping: Some(&smap),
                block_keys: &bk_ref,
                layout: &layout,
                paged: &paged,
                norm_weight: &norm_w,
                shape: &shape,
                eps: EPS,
            })?;
        }

        // Fused 1-CTA kernel with strided raw_key + verify (len=8, keep=5 via commit_state) + decode (len=7).
        let bk_fused = Tensor::zeros((pages * blocks_per_page, HEAD_DIM), DType::F16, &dev)?;
        let tail_raw_f = Tensor::zeros((1, RATIO - 1, HEAD_DIM), DType::F16, &dev)?;
        let tail_rope_f = Tensor::zeros((1, 2 * HALF_ROT), DType::F16, &dev)?;
        let v_raw = Tensor::zeros((1, RAW_TAIL_VERIFY_MAX_TOKENS, HEAD_DIM), DType::F16, &dev)?;
        let v_rope = Tensor::zeros(
            (1, RAW_TAIL_VERIFY_MAX_TOKENS * 2 * HALF_ROT),
            DType::F16,
            &dev,
        )?;
        let v_meta = Tensor::zeros((1, RAW_TAIL_VERIFY_META_STRIDE), DType::U32, &dev)?;
        let commit_state = Tensor::zeros((1, 2), DType::U32, &dev)?;
        let stream = dev.as_cuda_device()?.cuda_stream().cu_stream() as i64;

        let run_fused = |start: usize, len: usize, is_verify: bool, cs: &Tensor| -> Result<()> {
            let kv_lens = Tensor::from_vec(vec![(start + len) as u32], 1, &dev)?;
            let smap = Tensor::from_vec(slot_ids(start, len), len, &dev)?;
            let layout = kernels::TokenLayout::rectangular(1, len);
            let paged = kernels::PagedView {
                block_tables: &block_table,
                kv_lens: &kv_lens,
                block_size: BLOCK_SIZE,
            };
            let raw_step = raw_view.narrow(1, start, len)?;
            let (raw_src, raw_stride) = strided_raw_key(&raw_step, 1, len, HEAD_DIM)?;
            assert_eq!(raw_stride as usize, WIDE_DIM);
            let cos_step = cos_all
                .narrow(1, start, len)?
                .contiguous()?
                .reshape((len, HALF_ROT))?;
            let sin_step = sin_all
                .narrow(1, start, len)?
                .contiguous()?
                .reshape((len, HALF_ROT))?;
            let params = raw_tail_spec_ffi::RawTailSpecParams {
                raw_key: kernels::dev_ptr(&raw_src)? as *const _,
                cos: kernels::dev_ptr(&cos_step)? as *const _,
                sin: kernels::dev_ptr(&sin_step)? as *const _,
                tail_raw: kernels::dev_ptr(&tail_raw_f)? as *mut _,
                tail_rope: kernels::dev_ptr(&tail_rope_f)? as *mut _,
                verify_raw: kernels::dev_ptr(&v_raw)? as *mut _,
                verify_rope: kernels::dev_ptr(&v_rope)? as *mut _,
                verify_meta: kernels::dev_ptr(&v_meta)? as *mut u32,
                commit_state: kernels::dev_ptr(cs)? as *const u32,
                slots: kernels::dev_ptr(&slots)? as *const u32,
                slot_mapping: kernels::dev_ptr(&smap)? as *const i64,
                block_keys: kernels::dev_ptr(&bk_fused)? as *mut _,
                norm_weight: kernels::dev_ptr(&norm_w)? as *const f32,
                raw_key_stride: raw_stride,
                layout: layout.ffi()?,
                paged: paged.ffi()?,
                half_rot: HALF_ROT as i32,
                max_verify_tokens: RAW_TAIL_VERIFY_MAX_TOKENS as i32,
                is_verify: i32::from(is_verify),
                dtype: 0,
                eps: EPS as f32,
                pad: 0,
            };
            let status =
                unsafe { raw_tail_spec_ffi::mistralrs_v100_qsa_raw_tail_spec(&params, stream) };
            assert_eq!(status, 0);
            Ok(())
        };

        // Verify 8 tokens at pos 0..8, then commit keep=5 (epoch=1), then decode 6 tokens at pos 5..11.
        run_fused(0, 8, true, &commit_state)?;
        let committed = Tensor::from_vec(vec![1u32, 5], (1, 2), &dev)?;
        run_fused(5, 6, false, &committed)?;

        let bits = |t: &Tensor| -> Result<Vec<u16>> {
            Ok(t.flatten_all()?
                .to_vec1::<half::f16>()?
                .into_iter()
                .map(half::f16::to_bits)
                .collect())
        };
        assert_eq!(bits(&bk_fused)?, bits(&bk_ref)?, "block_keys mismatch");
        assert_eq!(
            bits(&tail_raw_f)?,
            bits(&tail_raw_ref)?,
            "tail_raw mismatch"
        );
        assert_eq!(
            bits(&tail_rope_f)?,
            bits(&tail_rope_ref)?,
            "tail_rope mismatch"
        );
        Ok(())
    }

    #[cfg(feature = "v100")]
    #[test]
    fn decode_attn_ext_short_dense_and_fused_gate_parity() -> Result<()> {
        use crate::cuda::qwen4_exp as kernels;

        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        if !mistralrs_paged_attn::v100_flash_prefill_available(&dev) {
            return Ok(());
        }
        const BLOCK_SIZE: usize = 32;
        const RATIO: usize = 4;
        const HEAD_DIM: usize = 256;
        const Q_HEADS: usize = 4;
        const KV_HEADS: usize = 1;
        const TOPK: usize = 512;
        const K_SPLIT: usize = 8;

        let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
        let stream = dev.as_cuda_device()?.cuda_stream().cu_stream() as i64;
        let bits = |t: &Tensor| -> Result<Vec<u16>> {
            Ok(t.flatten_all()?
                .to_vec1::<half::f16>()?
                .into_iter()
                .map(half::f16::to_bits)
                .collect())
        };

        let default_splits = unsafe {
            qsa_decode_ext_ffi::mistralrs_v100_qsa_decode_attn_splits(
                1,
                Q_HEADS as i32,
                KV_HEADS as i32,
                TOPK as i32,
            )
        } as usize;
        assert_eq!(default_splits, 64);

        for kv_len in [1usize, 15, 128, 2048] {
            let pages = kv_len.div_ceil(BLOCK_SIZE);
            let k_cache = Tensor::randn(
                0f32,
                0.5,
                (pages, KV_HEADS, HEAD_DIM / K_SPLIT, BLOCK_SIZE, K_SPLIT),
                &dev,
            )?
            .to_dtype(DType::F16)?;
            let v_cache = Tensor::randn(0f32, 0.5, (pages, KV_HEADS, HEAD_DIM, BLOCK_SIZE), &dev)?
                .to_dtype(DType::F16)?;
            let table: Vec<u32> = (0..pages as u32).rev().collect();
            let block_tables = Tensor::from_vec(table, (1, pages), &dev)?;
            let kv_lens = Tensor::from_vec(vec![kv_len as u32], 1, &dev)?;
            let q = Tensor::randn(0f32, 1.0, (1, Q_HEADS, HEAD_DIM), &dev)?.to_dtype(DType::F16)?;
            let merged_gate = Tensor::randn(0f32, 1.0, (1, 1, Q_HEADS, 2 * HEAD_DIM), &dev)?
                .to_dtype(DType::F16)?;
            let gate = merged_gate.narrow(3, HEAD_DIM, HEAD_DIM)?;
            let complete = kv_len / RATIO;
            let mut sel = vec![-1i32; TOPK];
            for (i, x) in sel.iter_mut().take(complete).enumerate() {
                *x = i as i32;
            }
            let selected = Tensor::from_vec(sel, (1, TOPK), &dev)?;
            let n_selected = Tensor::from_vec(vec![complete as i32], 1, &dev)?;
            let layout = kernels::TokenLayout::rectangular(1, 1);
            let paged = kernels::PagedView {
                block_tables: &block_tables,
                kv_lens: &kv_lens,
                block_size: BLOCK_SIZE,
            };
            let shape = kernels::QsaShape {
                ratio: RATIO,
                topk: TOPK,
                half_rot: 32,
                n_index_heads: 4,
            };
            let want_ungated = kernels::qsa_attention_scalar(kernels::QsaAttentionArgs {
                q: &q,
                key_cache: &k_cache,
                value_cache: &v_cache,
                layout: &layout,
                paged: &paged,
                selected: &selected,
                n_selected: &n_selected,
                shape: &shape,
                n_kv_heads: KV_HEADS,
                scale,
            })?;

            let run_ext = |use_sel: bool, with_gate: bool, splits: usize| -> Result<Tensor> {
                let out = unsafe { Tensor::empty((1, Q_HEADS, HEAD_DIM), DType::F16, &dev)? };
                let part_acc = (splits > 1)
                    .then(|| unsafe {
                        Tensor::empty((Q_HEADS * splits, HEAD_DIM), DType::F32, &dev)
                    })
                    .transpose()?;
                let part_ml = (splits > 1)
                    .then(|| unsafe { Tensor::empty((Q_HEADS * splits, 2), DType::F32, &dev) })
                    .transpose()?;
                let (g_ptr, g_row, g_head) = if with_gate {
                    let (rs, hs) =
                        fused_gate_strides(&gate, 1, 1, Q_HEADS, HEAD_DIM, DType::F16, &dev)?
                            .unwrap();
                    (kernels::dev_ptr(&gate)? as *const _, rs, hs)
                } else {
                    (core::ptr::null(), 0, 0)
                };
                let params = qsa_decode_ext_ffi::DecodeExtParams {
                    q: kernels::dev_ptr(&q)? as *const _,
                    k_cache: kernels::dev_ptr(&k_cache)? as *const _,
                    v_cache: kernels::dev_ptr(&v_cache)? as *const _,
                    layout: layout.ffi()?,
                    paged: paged.ffi()?,
                    selected: if use_sel {
                        kernels::dev_ptr(&selected)? as *const i32
                    } else {
                        core::ptr::null()
                    },
                    n_selected: if use_sel {
                        kernels::dev_ptr(&n_selected)? as *const i32
                    } else {
                        core::ptr::null()
                    },
                    out: kernels::dev_ptr(&out)? as *mut _,
                    part_acc: part_acc.as_ref().map_or(Ok(0), kernels::dev_ptr)? as *mut f32,
                    part_ml: part_ml.as_ref().map_or(Ok(0), kernels::dev_ptr)? as *mut f32,
                    gate: g_ptr,
                    gate_row_stride: g_row,
                    gate_head_stride: g_head,
                    topk: if use_sel { TOPK as i32 } else { 0 },
                    n_q_heads: Q_HEADS as i32,
                    n_kv_heads: KV_HEADS as i32,
                    splits: splits as i32,
                    packed_int8: 0,
                    flashinfer_layout: 0,
                    dtype: 0,
                    scale,
                };
                let st = unsafe {
                    qsa_decode_ext_ffi::mistralrs_v100_qsa_decode_attn_ext(&params, stream)
                };
                assert_eq!(st, 0);
                Ok(out)
            };

            let sparse_out = run_ext(true, false, default_splits)?;
            let dense_out = run_ext(false, false, default_splits)?;
            assert_eq!(
                bits(&dense_out)?,
                bits(&sparse_out)?,
                "r=1 short_dense must match sparse bitwise at kv_len={kv_len}"
            );
            let diff = (dense_out.to_dtype(DType::F32)? - want_ungated.to_dtype(DType::F32)?)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert!(
                diff <= 2e-3,
                "r=1 decode_ext vs scalar at kv_len={kv_len}: {diff}"
            );

            let gated_ext = run_ext(false, true, default_splits)?;
            let want_gated = crate::v100::qsa_gate::gate_mul(
                &dense_out.reshape((1, 1, Q_HEADS * HEAD_DIM))?,
                &gate,
            )?
            .unwrap();
            assert_eq!(
                bits(&gated_ext)?,
                bits(&want_gated)?,
                "r=1 fused gate mismatch at kv_len={kv_len}"
            );

            if kv_len == 15 {
                let single_ungated = run_ext(false, false, 1)?;
                assert_eq!(
                    bits(&single_ungated)?,
                    bits(&dense_out)?,
                    "r=1 splits=1 must match active_splits=1 reduce bitwise at kv_len={kv_len}"
                );
                let single_gated = run_ext(false, true, 1)?;
                assert_eq!(
                    bits(&single_gated)?,
                    bits(&want_gated)?,
                    "r=1 splits=1 fused gate mismatch at kv_len={kv_len}"
                );
            }
            if kv_len == 2048 {
                let wide_gated = run_ext(false, true, 96)?;
                let wide_diff = (wide_gated
                    .reshape((1, 1, Q_HEADS * HEAD_DIM))?
                    .to_dtype(DType::F32)?
                    - want_gated.to_dtype(DType::F32)?)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
                assert!(
                    wide_diff <= 2e-3,
                    "r=1 splits=96 legacy reduce mismatch at kv_len={kv_len}: {wide_diff}"
                );
            }
        }

        #[cfg(target_family = "unix")]
        {
            // Verify strided I8G64 KV write matches mistralrs_paged_attn::v100_int8_kv_write bit-for-bit.
            const TOKENS: usize = 8;
            let k_src = Tensor::randn(0f32, 1.0, (1, KV_HEADS, TOKENS, HEAD_DIM), &dev)?
                .to_dtype(DType::F16)?;
            let v_wide =
                Tensor::randn(0f32, 1.0, (1, TOKENS, 4 * HEAD_DIM), &dev)?.to_dtype(DType::F16)?;
            let v_strided = v_wide
                .narrow(2, 2 * HEAD_DIM, KV_HEADS * HEAD_DIM)?
                .reshape((1, TOKENS, KV_HEADS, HEAD_DIM))?;
            let smap = Tensor::from_vec(vec![0i64, 1, 2, 3, 32, 33, 34, 35], TOKENS, &dev)?;
            let kc_ref = Tensor::zeros((2, KV_HEADS, BLOCK_SIZE, 264), DType::U8, &dev)?;
            let vc_ref = Tensor::zeros((2, KV_HEADS, BLOCK_SIZE, 264), DType::U8, &dev)?;
            mistralrs_paged_attn::v100_int8_kv_write(&mistralrs_paged_attn::V100Int8KvWrite {
                key: &k_src
                    .transpose(1, 2)?
                    .contiguous()?
                    .reshape((TOKENS, KV_HEADS, HEAD_DIM))?,
                value: &v_strided
                    .contiguous()?
                    .reshape((TOKENS, KV_HEADS, HEAD_DIM))?,
                key_cache: &kc_ref,
                value_cache: &vc_ref,
                slot_mapping: &smap,
            })?;
            let kc_got = Tensor::zeros((2, KV_HEADS, BLOCK_SIZE, 264), DType::U8, &dev)?;
            let vc_got = Tensor::zeros((2, KV_HEADS, BLOCK_SIZE, 264), DType::U8, &dev)?;
            let ks = k_src.stride();
            let vs = v_strided.stride();
            let wp = qsa_decode_ext_ffi::Int8KvWriteParams {
                key: kernels::dev_ptr(&k_src)? as *const _,
                value: kernels::dev_ptr(&v_strided)? as *const _,
                key_cache: kernels::dev_ptr(&kc_got)? as *mut _,
                value_cache: kernels::dev_ptr(&vc_got)? as *mut _,
                slots: kernels::dev_ptr(&smap)? as *const i64,
                key_seq_stride: ks[0] as i64,
                key_tok_stride: ks[2] as i64,
                key_head_stride: ks[1] as i64,
                val_seq_stride: vs[0] as i64,
                val_tok_stride: vs[1] as i64,
                val_head_stride: vs[2] as i64,
                heads: KV_HEADS as i32,
                tokens: TOKENS as i32,
                seq_len: TOKENS as i32,
                pad: 0,
            };
            let st = unsafe {
                qsa_decode_ext_ffi::mistralrs_v100_qsa_int8_kv_write_strided(&wp, stream)
            };
            assert_eq!(st, 0);
            assert_eq!(
                kc_got.flatten_all()?.to_vec1::<u8>()?,
                kc_ref.flatten_all()?.to_vec1::<u8>()?,
                "strided i8g64 key_cache write mismatch"
            );
            assert_eq!(
                vc_got.flatten_all()?.to_vec1::<u8>()?,
                vc_ref.flatten_all()?.to_vec1::<u8>()?,
                "strided i8g64 value_cache write mismatch"
            );
        }
        Ok(())
    }

    #[cfg(feature = "v100")]
    #[test]
    fn qsa_prep_kv_tail_fused_parity() -> Result<()> {
        use crate::cuda::qwen4_exp as kernels;

        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        if !mistralrs_paged_attn::v100_flash_prefill_available(&dev) {
            return Ok(());
        }
        const BLOCK_SIZE: usize = 32;
        const RATIO: usize = 4;
        const Q_HEADS: usize = 8;
        const KV_HEADS: usize = 2;
        const HEAD_DIM: usize = 256;
        const INDEX_DIM: usize = 128;
        const HALF_ROT: usize = 32;
        const X: usize = 8;
        const EPS: f64 = 1e-6;
        let stream = dev.as_cuda_device()?.cuda_stream().cu_stream() as i64;
        let bits = |t: &Tensor| -> Result<Vec<u16>> {
            Ok(t.flatten_all()?
                .to_vec1::<half::f16>()?
                .into_iter()
                .map(half::f16::to_bits)
                .collect())
        };

        let q_w = (Tensor::randn(0f32, 0.1, HEAD_DIM, &dev)? + 1.0)?.to_dtype(DType::F16)?;
        let k_w = (Tensor::randn(0f32, 0.1, HEAD_DIM, &dev)? + 1.0)?.to_dtype(DType::F16)?;
        let idx_k_w = (Tensor::randn(0f32, 0.1, INDEX_DIM, &dev)? + 1.0)?;

        for &(b_sz, seq_len, is_verify) in &[(1usize, 1usize, false), (1, 8, true), (4, 8, true)] {
            let n_tokens = b_sz * seq_len;
            let q_gate_cols = Q_HEADS * 2 * HEAD_DIM;
            let kv_cols = KV_HEADS * HEAD_DIM;
            let merged_cols = q_gate_cols + 2 * kv_cols + INDEX_DIM;
            let merged = Tensor::randn(0f32, 0.8, (b_sz, seq_len, merged_cols), &dev)?
                .to_dtype(DType::F16)?;
            let q = merged
                .narrow(2, 0, q_gate_cols)?
                .reshape((b_sz, seq_len, Q_HEADS, 2 * HEAD_DIM))?
                .narrow(3, 0, HEAD_DIM)?;
            let k = merged
                .narrow(2, q_gate_cols, kv_cols)?
                .reshape((b_sz, seq_len, KV_HEADS, HEAD_DIM))?;
            let v = merged
                .narrow(2, q_gate_cols + kv_cols, kv_cols)?
                .reshape((b_sz, seq_len, KV_HEADS, HEAD_DIM))?;
            let raw_key = merged.narrow(2, q_gate_cols + 2 * kv_cols, INDEX_DIM)?;
            let angles = Tensor::randn(0f32, 1.0, (b_sz, seq_len, HALF_ROT), &dev)?;
            let cos = angles.cos()?.to_dtype(DType::F16)?;
            let sin = angles.sin()?.to_dtype(DType::F16)?;

            // Reference Q and K norm + NeoX RoPE.
            let (q_ref, k_ref) = crate::layers::qk_rms_norm_mrope_layout(
                &q.transpose(1, 2)?,
                &k.transpose(1, 2)?,
                &q_w,
                &k_w,
                EPS,
                EPS,
                &cos,
                &sin,
                true,
                false,
            )?;

            let pps = 2usize;
            let total_pages = b_sz * pps;
            let blocks_per_page = BLOCK_SIZE / RATIO;
            let bt_vec: Vec<u32> = (0..total_pages as u32).collect();
            let block_tables = Tensor::from_vec(bt_vec, (b_sz, pps), &dev)?;
            let kv_lens_vec: Vec<u32> = (0..b_sz).map(|s| (3 + s + seq_len) as u32).collect();
            let kv_lens = Tensor::from_vec(kv_lens_vec.clone(), b_sz, &dev)?;
            let mut smap_vec = Vec::with_capacity(n_tokens);
            for (s, &kvl) in kv_lens_vec.iter().enumerate() {
                let start = kvl as usize - seq_len;
                for local in 0..seq_len {
                    let pos = start + local;
                    let page = s * pps + pos / BLOCK_SIZE;
                    smap_vec.push((page * BLOCK_SIZE + pos % BLOCK_SIZE) as i64);
                }
            }
            let smap = Tensor::from_vec(smap_vec, n_tokens, &dev)?;
            let slots = Tensor::from_vec((0..b_sz as u32).collect::<Vec<_>>(), b_sz, &dev)?;
            let layout = kernels::TokenLayout::rectangular(b_sz, seq_len);
            let paged = kernels::PagedView {
                block_tables: &block_tables,
                kv_lens: &kv_lens,
                block_size: BLOCK_SIZE,
            };
            let (raw_src, raw_stride) = strided_raw_key(&raw_key, b_sz, seq_len, INDEX_DIM)?;

            let tail_raw_init = Tensor::randn(0f32, 0.5, (b_sz, RATIO - 1, INDEX_DIM), &dev)?
                .to_dtype(DType::F16)?;
            let tail_rope_init =
                Tensor::randn(0f32, 0.5, (b_sz, 2 * HALF_ROT), &dev)?.to_dtype(DType::F16)?;

            for block_keys_i8 in [false, true] {
                let bk_ref = if block_keys_i8 {
                    Tensor::zeros((total_pages * blocks_per_page, 136), DType::U8, &dev)?
                } else {
                    Tensor::zeros((total_pages * blocks_per_page, INDEX_DIM), DType::F16, &dev)?
                };
                let tr_ref = tail_raw_init.copy()?;
                let tro_ref = tail_rope_init.copy()?;
                let vr_ref = Tensor::zeros(
                    (b_sz, RAW_TAIL_VERIFY_MAX_TOKENS, INDEX_DIM),
                    DType::F16,
                    &dev,
                )?;
                let vro_ref = Tensor::zeros(
                    (b_sz, RAW_TAIL_VERIFY_MAX_TOKENS * 2 * HALF_ROT),
                    DType::F16,
                    &dev,
                )?;
                let vm_ref = Tensor::zeros((b_sz, RAW_TAIL_VERIFY_META_STRIDE), DType::U32, &dev)?;
                let rt_ref_params = raw_tail_spec_ffi::RawTailSpecParams {
                    raw_key: kernels::dev_ptr(&raw_src)? as *const _,
                    cos: kernels::dev_ptr(&cos)? as *const _,
                    sin: kernels::dev_ptr(&sin)? as *const _,
                    tail_raw: kernels::dev_ptr(&tr_ref)? as *mut _,
                    tail_rope: kernels::dev_ptr(&tro_ref)? as *mut _,
                    verify_raw: kernels::dev_ptr(&vr_ref)? as *mut _,
                    verify_rope: kernels::dev_ptr(&vro_ref)? as *mut _,
                    verify_meta: kernels::dev_ptr(&vm_ref)? as *mut u32,
                    commit_state: core::ptr::null(),
                    slots: kernels::dev_ptr(&slots)? as *const u32,
                    slot_mapping: kernels::dev_ptr(&smap)? as *const i64,
                    block_keys: kernels::dev_ptr(&bk_ref)? as *mut _,
                    norm_weight: kernels::dev_ptr(&idx_k_w)? as *const f32,
                    raw_key_stride: raw_stride,
                    layout: layout.ffi()?,
                    paged: paged.ffi()?,
                    half_rot: HALF_ROT as i32,
                    max_verify_tokens: RAW_TAIL_VERIFY_MAX_TOKENS as i32,
                    is_verify: i32::from(is_verify),
                    dtype: 0,
                    eps: EPS as f32,
                    pad: 0,
                };
                let st_rt = unsafe {
                    if block_keys_i8 {
                        raw_tail_spec_ffi::mistralrs_v100_qsa_raw_tail_spec_i8(
                            &rt_ref_params,
                            stream,
                        )
                    } else {
                        raw_tail_spec_ffi::mistralrs_v100_qsa_raw_tail_spec(&rt_ref_params, stream)
                    }
                };
                assert_eq!(st_rt, 0);

                // Check FP16 Std 5D and FP16 FI 4D (plus I8G64 on unix).
                let modes: Vec<i32> = {
                    #[cfg(target_family = "unix")]
                    {
                        vec![QSA_KV_MODE_FP16_STD, QSA_KV_MODE_FP16_FI, QSA_KV_MODE_I8G64]
                    }
                    #[cfg(not(target_family = "unix"))]
                    {
                        vec![QSA_KV_MODE_FP16_STD, QSA_KV_MODE_FP16_FI]
                    }
                };
                for kv_mode in modes {
                    let (kc_got, vc_got) = match kv_mode {
                        QSA_KV_MODE_FP16_STD => (
                            Tensor::zeros(
                                (total_pages, KV_HEADS, HEAD_DIM / X, BLOCK_SIZE, X),
                                DType::F16,
                                &dev,
                            )?,
                            Tensor::zeros(
                                (total_pages, KV_HEADS, HEAD_DIM, BLOCK_SIZE),
                                DType::F16,
                                &dev,
                            )?,
                        ),
                        QSA_KV_MODE_FP16_FI => (
                            Tensor::zeros(
                                (total_pages, KV_HEADS, BLOCK_SIZE, HEAD_DIM),
                                DType::F16,
                                &dev,
                            )?,
                            Tensor::zeros(
                                (total_pages, KV_HEADS, BLOCK_SIZE, HEAD_DIM),
                                DType::F16,
                                &dev,
                            )?,
                        ),
                        _ => (
                            Tensor::zeros(
                                (total_pages, KV_HEADS, BLOCK_SIZE, 264),
                                DType::U8,
                                &dev,
                            )?,
                            Tensor::zeros(
                                (total_pages, KV_HEADS, BLOCK_SIZE, 264),
                                DType::U8,
                                &dev,
                            )?,
                        ),
                    };
                    let bk_got = if block_keys_i8 {
                        Tensor::zeros((total_pages * blocks_per_page, 136), DType::U8, &dev)?
                    } else {
                        Tensor::zeros((total_pages * blocks_per_page, INDEX_DIM), DType::F16, &dev)?
                    };
                    let tr_got = tail_raw_init.copy()?;
                    let tro_got = tail_rope_init.copy()?;
                    let vr_got = Tensor::zeros(
                        (b_sz, RAW_TAIL_VERIFY_MAX_TOKENS, INDEX_DIM),
                        DType::F16,
                        &dev,
                    )?;
                    let vro_got = Tensor::zeros(
                        (b_sz, RAW_TAIL_VERIFY_MAX_TOKENS * 2 * HALF_ROT),
                        DType::F16,
                        &dev,
                    )?;
                    let vm_got =
                        Tensor::zeros((b_sz, RAW_TAIL_VERIFY_META_STRIDE), DType::U32, &dev)?;
                    let q_out =
                        Tensor::zeros((b_sz, Q_HEADS, seq_len, HEAD_DIM), DType::F16, &dev)?;
                    let qs = q.stride();
                    let ks = k.stride();
                    let vs = v.stride();
                    let rt_got_params = raw_tail_spec_ffi::RawTailSpecParams {
                        raw_key: kernels::dev_ptr(&raw_src)? as *const _,
                        cos: kernels::dev_ptr(&cos)? as *const _,
                        sin: kernels::dev_ptr(&sin)? as *const _,
                        tail_raw: kernels::dev_ptr(&tr_got)? as *mut _,
                        tail_rope: kernels::dev_ptr(&tro_got)? as *mut _,
                        verify_raw: kernels::dev_ptr(&vr_got)? as *mut _,
                        verify_rope: kernels::dev_ptr(&vro_got)? as *mut _,
                        verify_meta: kernels::dev_ptr(&vm_got)? as *mut u32,
                        commit_state: core::ptr::null(),
                        slots: kernels::dev_ptr(&slots)? as *const u32,
                        slot_mapping: kernels::dev_ptr(&smap)? as *const i64,
                        block_keys: kernels::dev_ptr(&bk_got)? as *mut _,
                        norm_weight: kernels::dev_ptr(&idx_k_w)? as *const f32,
                        raw_key_stride: raw_stride,
                        layout: layout.ffi()?,
                        paged: paged.ffi()?,
                        half_rot: HALF_ROT as i32,
                        max_verify_tokens: RAW_TAIL_VERIFY_MAX_TOKENS as i32,
                        is_verify: i32::from(is_verify),
                        dtype: 0,
                        eps: EPS as f32,
                        pad: 0,
                    };
                    let prep_params = qsa_decode_ext_ffi::PrepKvTailParams {
                        q_in: kernels::dev_ptr(&q)? as *const _,
                        k_in: kernels::dev_ptr(&k)? as *const _,
                        v_in: kernels::dev_ptr(&v)? as *const _,
                        q_weight: kernels::dev_ptr(&q_w)? as *const _,
                        k_weight: kernels::dev_ptr(&k_w)? as *const _,
                        cos: kernels::dev_ptr(&cos)? as *const _,
                        sin: kernels::dev_ptr(&sin)? as *const _,
                        q_out: kernels::dev_ptr(&q_out)? as *mut _,
                        key_cache: kernels::dev_ptr(&kc_got)? as *mut _,
                        value_cache: kernels::dev_ptr(&vc_got)? as *mut _,
                        slot_mapping: kernels::dev_ptr(&smap)? as *const i64,
                        q_seq_stride: qs[0] as i64,
                        q_tok_stride: qs[1] as i64,
                        q_head_stride: qs[2] as i64,
                        k_seq_stride: ks[0] as i64,
                        k_tok_stride: ks[1] as i64,
                        k_head_stride: ks[2] as i64,
                        v_seq_stride: vs[0] as i64,
                        v_tok_stride: vs[1] as i64,
                        v_head_stride: vs[2] as i64,
                        cos_seq_stride: (seq_len * HALF_ROT) as i64,
                        n_seqs: b_sz as i32,
                        q_len: seq_len as i32,
                        n_q_heads: Q_HEADS as i32,
                        n_kv_heads: KV_HEADS as i32,
                        half_rot: HALF_ROT as i32,
                        block_size: BLOCK_SIZE as i32,
                        kv_mode,
                        has_raw_tail: 1,
                        block_keys_i8: i32::from(block_keys_i8),
                        q_eps: EPS as f32,
                        k_eps: EPS as f32,
                        pad: 0,
                        raw_tail: rt_got_params,
                    };
                    let st = unsafe {
                        qsa_decode_ext_ffi::mistralrs_v100_qsa_prep_kv_tail_fused(
                            &prep_params,
                            stream,
                        )
                    };
                    assert_eq!(st, 0);

                    let q_err = (q_out.to_dtype(DType::F32)? - q_ref.to_dtype(DType::F32)?)?
                        .abs()?
                        .max_all()?
                        .to_scalar::<f32>()?;
                    assert!(
                        q_err <= 2e-3,
                        "prep_kv_tail q_out err={q_err} b={b_sz} s={seq_len} mode={kv_mode}"
                    );
                    if block_keys_i8 {
                        assert_eq!(
                            bk_got.flatten_all()?.to_vec1::<u8>()?,
                            bk_ref.flatten_all()?.to_vec1::<u8>()?,
                            "prep_kv_tail i8 block_keys mismatch"
                        );
                    } else {
                        assert_eq!(
                            bits(&bk_got)?,
                            bits(&bk_ref)?,
                            "prep_kv_tail f16 block_keys mismatch"
                        );
                    }
                    assert_eq!(
                        bits(&tr_got)?,
                        bits(&tr_ref)?,
                        "prep_kv_tail tail_raw mismatch"
                    );
                    assert_eq!(
                        bits(&tro_got)?,
                        bits(&tro_ref)?,
                        "prep_kv_tail tail_rope mismatch"
                    );
                    assert_eq!(
                        vm_got.flatten_all()?.to_vec1::<u32>()?,
                        vm_ref.flatten_all()?.to_vec1::<u32>()?,
                        "prep_kv_tail verify_meta mismatch"
                    );

                    let k_ref_flat = k_ref
                        .transpose(1, 2)?
                        .contiguous()?
                        .reshape((n_tokens, KV_HEADS, HEAD_DIM))?;
                    let v_ref_flat = v.contiguous()?.reshape((n_tokens, KV_HEADS, HEAD_DIM))?;
                    #[cfg(target_family = "unix")]
                    if kv_mode == QSA_KV_MODE_FP16_STD {
                        let kc_ref = Tensor::zeros(
                            (total_pages, KV_HEADS, HEAD_DIM / X, BLOCK_SIZE, X),
                            DType::F16,
                            &dev,
                        )?;
                        let vc_ref = Tensor::zeros(
                            (total_pages, KV_HEADS, HEAD_DIM, BLOCK_SIZE),
                            DType::F16,
                            &dev,
                        )?;
                        mistralrs_paged_attn::reshape_and_cache(
                            &k_ref_flat,
                            &v_ref_flat,
                            None,
                            None,
                            &kc_ref,
                            &vc_ref,
                            &smap,
                        )?;
                        let k_err = (kc_got.to_dtype(DType::F32)?
                            - kc_ref.to_dtype(DType::F32)?)?
                        .abs()?
                        .max_all()?
                        .to_scalar::<f32>()?;
                        let v_err = (vc_got.to_dtype(DType::F32)?
                            - vc_ref.to_dtype(DType::F32)?)?
                        .abs()?
                        .max_all()?
                        .to_scalar::<f32>()?;
                        assert!(
                            k_err <= 2e-3 && v_err == 0.0,
                            "std kv err k={k_err} v={v_err}"
                        );
                    } else if kv_mode == QSA_KV_MODE_FP16_FI {
                        let total_elems = total_pages * KV_HEADS * BLOCK_SIZE * HEAD_DIM;
                        let mut kc_ref_h = vec![0.0f32; total_elems];
                        let mut vc_ref_h = vec![0.0f32; total_elems];
                        let k_src_h = k_ref_flat
                            .to_dtype(DType::F32)?
                            .flatten_all()?
                            .to_vec1::<f32>()?;
                        let v_src_h = v_ref_flat
                            .to_dtype(DType::F32)?
                            .flatten_all()?
                            .to_vec1::<f32>()?;
                        let smap_h = smap.to_vec1::<i64>()?;
                        for (tok, &slot) in smap_h.iter().enumerate() {
                            if slot < 0 {
                                continue;
                            }
                            let blk = (slot as usize) / BLOCK_SIZE;
                            let off = (slot as usize) % BLOCK_SIZE;
                            for h in 0..KV_HEADS {
                                let src_base = (tok * KV_HEADS + h) * HEAD_DIM;
                                let dst_base = ((blk * KV_HEADS + h) * BLOCK_SIZE + off) * HEAD_DIM;
                                kc_ref_h[dst_base..dst_base + HEAD_DIM]
                                    .copy_from_slice(&k_src_h[src_base..src_base + HEAD_DIM]);
                                vc_ref_h[dst_base..dst_base + HEAD_DIM]
                                    .copy_from_slice(&v_src_h[src_base..src_base + HEAD_DIM]);
                            }
                        }
                        let kc_got_h = kc_got
                            .to_dtype(DType::F32)?
                            .flatten_all()?
                            .to_vec1::<f32>()?;
                        let vc_got_h = vc_got
                            .to_dtype(DType::F32)?
                            .flatten_all()?
                            .to_vec1::<f32>()?;
                        let k_err = kc_got_h
                            .iter()
                            .zip(&kc_ref_h)
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0f32, f32::max);
                        let v_err = vc_got_h
                            .iter()
                            .zip(&vc_ref_h)
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0f32, f32::max);
                        assert!(
                            k_err <= 2e-3 && v_err == 0.0,
                            "fi kv err k={k_err} v={v_err}"
                        );
                    } else {
                        let kc_ref = Tensor::zeros(
                            (total_pages, KV_HEADS, BLOCK_SIZE, 264),
                            DType::U8,
                            &dev,
                        )?;
                        let vc_ref = Tensor::zeros(
                            (total_pages, KV_HEADS, BLOCK_SIZE, 264),
                            DType::U8,
                            &dev,
                        )?;
                        mistralrs_paged_attn::v100_int8_kv_write(
                            &mistralrs_paged_attn::V100Int8KvWrite {
                                key: &k_ref_flat,
                                value: &v_ref_flat,
                                key_cache: &kc_ref,
                                value_cache: &vc_ref,
                                slot_mapping: &smap,
                            },
                        )?;
                        assert_eq!(
                            vc_got.flatten_all()?.to_vec1::<u8>()?,
                            vc_ref.flatten_all()?.to_vec1::<u8>()?,
                            "prep_kv_tail i8g64 value_cache mismatch"
                        );
                        let dequant_i8_rows = |raw: &[u8]| -> Vec<f32> {
                            let mut out = Vec::with_capacity((raw.len() / 264) * HEAD_DIM);
                            for row in raw.chunks_exact(264) {
                                for g in 0..4 {
                                    let s_off = HEAD_DIM + g * 2;
                                    let sc = half::f16::from_le_bytes([row[s_off], row[s_off + 1]])
                                        .to_f32();
                                    for d in 0..64 {
                                        out.push((row[g * 64 + d] as i8) as f32 * sc);
                                    }
                                }
                            }
                            out
                        };
                        let k_got_f = dequant_i8_rows(&kc_got.flatten_all()?.to_vec1::<u8>()?);
                        let k_ref_f = dequant_i8_rows(&kc_ref.flatten_all()?.to_vec1::<u8>()?);
                        let k_err = k_got_f
                            .iter()
                            .zip(&k_ref_f)
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0f32, f32::max);
                        assert!(k_err <= 3e-2, "prep_kv_tail i8g64 dequant k err={k_err}");
                    }
                    #[cfg(not(target_family = "unix"))]
                    let _ = (&k_ref_flat, &v_ref_flat);
                }
            }
        }
        Ok(())
    }

    #[cfg(feature = "v100")]
    #[test]
    fn qsa_decode_attn_fused_coresident_parity_and_replay() -> Result<()> {
        use crate::cuda::qwen4_exp as kernels;

        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        if !mistralrs_paged_attn::v100_flash_prefill_available(&dev) {
            return Ok(());
        }
        const BLOCK_SIZE: usize = 32;
        const Q_HEADS: usize = 8;
        const KV_HEADS: usize = 2;
        const HEAD_DIM: usize = 256;
        const X: usize = 8;
        const MAX_BLOCKS: usize = 512;
        let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
        let stream = dev.as_cuda_device()?.cuda_stream().cu_stream() as i64;

        let f_splits = unsafe {
            qsa_decode_ext_ffi::mistralrs_v100_qsa_decode_attn_fused_splits(
                1,
                Q_HEADS as i32,
                KV_HEADS as i32,
                MAX_BLOCKS as i32,
            )
        };
        assert_eq!(f_splits, 16);
        let b4_splits = unsafe {
            qsa_decode_ext_ffi::mistralrs_v100_qsa_decode_attn_fused_splits(
                4,
                Q_HEADS as i32,
                KV_HEADS as i32,
                MAX_BLOCKS as i32,
            )
        };
        assert!(b4_splits > 0 && b4_splits <= 10);

        let pages = 64usize;
        let k_cache = Tensor::randn(
            0f32,
            0.5,
            (pages, KV_HEADS, HEAD_DIM / X, BLOCK_SIZE, X),
            &dev,
        )?
        .to_dtype(DType::F16)?;
        let v_cache = Tensor::randn(0f32, 0.5, (pages, KV_HEADS, HEAD_DIM, BLOCK_SIZE), &dev)?
            .to_dtype(DType::F16)?;
        let block_table =
            Tensor::from_vec((0..pages as u32).collect::<Vec<_>>(), (1, pages), &dev)?;
        let q = Tensor::randn(0f32, 1.0, (1, Q_HEADS, HEAD_DIM), &dev)?.to_dtype(DType::F16)?;
        let gate_wide =
            Tensor::randn(0f32, 1.0, (1, 1, Q_HEADS, 2 * HEAD_DIM), &dev)?.to_dtype(DType::F16)?;
        let gate = gate_wide.narrow(3, HEAD_DIM, HEAD_DIM)?;
        let (g_row, g_head) =
            fused_gate_strides(&gate, 1, 1, Q_HEADS, HEAD_DIM, DType::F16, &dev)?.unwrap();
        let layout = kernels::TokenLayout::rectangular(1, 1);

        let replay_lens = [16usize, 128, 512, 2048, 128, 2048];
        let mut ref_2048_bits: Option<Vec<u16>> = None;
        for (idx, &kv_len) in replay_lens.iter().enumerate() {
            let kv_lens = Tensor::from_vec(vec![kv_len as u32], 1, &dev)?;
            let paged = kernels::PagedView {
                block_tables: &block_table,
                kv_lens: &kv_lens,
                block_size: BLOCK_SIZE,
            };
            let run = |fused: bool, with_gate: bool| -> Result<Tensor> {
                let splits = if fused { f_splits as usize } else { 32 };
                let out = unsafe { Tensor::empty((1, Q_HEADS, HEAD_DIM), DType::F16, &dev)? };
                let part_acc =
                    unsafe { Tensor::empty((Q_HEADS * splits, HEAD_DIM), DType::F32, &dev)? };
                let part_ml = unsafe { Tensor::empty((Q_HEADS * splits, 2), DType::F32, &dev)? };
                let params = qsa_decode_ext_ffi::DecodeExtParams {
                    q: kernels::dev_ptr(&q)? as *const _,
                    k_cache: kernels::dev_ptr(&k_cache)? as *const _,
                    v_cache: kernels::dev_ptr(&v_cache)? as *const _,
                    layout: layout.ffi()?,
                    paged: paged.ffi()?,
                    selected: core::ptr::null(),
                    n_selected: core::ptr::null(),
                    out: kernels::dev_ptr(&out)? as *mut _,
                    part_acc: kernels::dev_ptr(&part_acc)? as *mut f32,
                    part_ml: kernels::dev_ptr(&part_ml)? as *mut f32,
                    gate: if with_gate {
                        kernels::dev_ptr(&gate)? as *const _
                    } else {
                        core::ptr::null()
                    },
                    gate_row_stride: if with_gate { g_row } else { 0 },
                    gate_head_stride: if with_gate { g_head } else { 0 },
                    topk: 0,
                    n_q_heads: Q_HEADS as i32,
                    n_kv_heads: KV_HEADS as i32,
                    splits: splits as i32,
                    packed_int8: 0,
                    flashinfer_layout: 0,
                    dtype: 0,
                    scale,
                };
                let st = unsafe {
                    if fused {
                        qsa_decode_ext_ffi::mistralrs_v100_qsa_decode_attn_ext_fused(
                            &params, stream,
                        )
                    } else {
                        qsa_decode_ext_ffi::mistralrs_v100_qsa_decode_attn_ext(&params, stream)
                    }
                };
                assert_eq!(st, 0);
                Ok(out)
            };
            for with_gate in [false, true] {
                let got = run(true, with_gate)?;
                let want = run(false, with_gate)?;
                let diff = (got.to_dtype(DType::F32)? - want.to_dtype(DType::F32)?)?
                    .abs()?
                    .max_all()?
                    .to_scalar::<f32>()?;
                assert!(
                    diff <= 2e-3,
                    "fused decode_attn mismatch step={idx} kv_len={kv_len} gate={with_gate}: {diff}"
                );
                if kv_len == 2048 && with_gate {
                    let b: Vec<u16> = got
                        .flatten_all()?
                        .to_vec1::<half::f16>()?
                        .into_iter()
                        .map(half::f16::to_bits)
                        .collect();
                    if let Some(ref prev) = ref_2048_bits {
                        assert_eq!(
                            b, *prev,
                            "dual-epoch decode replay must be bitwise identical"
                        );
                    } else {
                        ref_2048_bits = Some(b);
                    }
                }
            }
        }

        #[cfg(target_family = "unix")]
        {
            let keys_fi = k_cache
                .transpose(2, 3)?
                .contiguous()?
                .reshape((pages, KV_HEADS, BLOCK_SIZE, HEAD_DIM))?;
            let vals_fi = v_cache.transpose(2, 3)?.contiguous()?;
            let packed = crate::v100::qsa_int8_test::quantize_pages(&keys_fi, &vals_fi)?;
            for &kv_len in &[16usize, 128, 512, 2048] {
                let kv_lens = Tensor::from_vec(vec![kv_len as u32], 1, &dev)?;
                let paged = kernels::PagedView {
                    block_tables: &block_table,
                    kv_lens: &kv_lens,
                    block_size: BLOCK_SIZE,
                };
                let run_i8 = |fused: bool| -> Result<Tensor> {
                    let splits = if fused { f_splits as usize } else { 32 };
                    let out = unsafe { Tensor::empty((1, Q_HEADS, HEAD_DIM), DType::F16, &dev)? };
                    let part_acc =
                        unsafe { Tensor::empty((Q_HEADS * splits, HEAD_DIM), DType::F32, &dev)? };
                    let part_ml =
                        unsafe { Tensor::empty((Q_HEADS * splits, 2), DType::F32, &dev)? };
                    let params = qsa_decode_ext_ffi::DecodeExtParams {
                        q: kernels::dev_ptr(&q)? as *const _,
                        k_cache: kernels::dev_ptr(&packed.key)? as *const _,
                        v_cache: kernels::dev_ptr(&packed.value)? as *const _,
                        layout: layout.ffi()?,
                        paged: paged.ffi()?,
                        selected: core::ptr::null(),
                        n_selected: core::ptr::null(),
                        out: kernels::dev_ptr(&out)? as *mut _,
                        part_acc: kernels::dev_ptr(&part_acc)? as *mut f32,
                        part_ml: kernels::dev_ptr(&part_ml)? as *mut f32,
                        gate: kernels::dev_ptr(&gate)? as *const _,
                        gate_row_stride: g_row,
                        gate_head_stride: g_head,
                        topk: 0,
                        n_q_heads: Q_HEADS as i32,
                        n_kv_heads: KV_HEADS as i32,
                        splits: splits as i32,
                        packed_int8: 1,
                        flashinfer_layout: 1,
                        dtype: 0,
                        scale,
                    };
                    let st = unsafe {
                        if fused {
                            qsa_decode_ext_ffi::mistralrs_v100_qsa_decode_attn_ext_fused(
                                &params, stream,
                            )
                        } else {
                            qsa_decode_ext_ffi::mistralrs_v100_qsa_decode_attn_ext(&params, stream)
                        }
                    };
                    assert_eq!(st, 0);
                    Ok(out)
                };
                let got = run_i8(true)?;
                let want = run_i8(false)?;
                let diff = (got.to_dtype(DType::F32)? - want.to_dtype(DType::F32)?)?
                    .abs()?
                    .max_all()?
                    .to_scalar::<f32>()?;
                assert!(
                    diff <= 2e-3,
                    "fused decode_attn i8g64 gated mismatch kv_len={kv_len}: {diff}"
                );
            }
        }
        Ok(())
    }

    #[cfg(feature = "v100")]
    #[test]
    fn split_index_q_merge_input_projections_and_o_proj_w8_parity() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        if !mistralrs_quant::v100_sm70(&dev) {
            return Ok(());
        }
        const HIDDEN: usize = 2048;
        const Q_GATE: usize = 1024;
        const K_DIM: usize = 512;
        const V_DIM: usize = 512;
        const INDEX_Q: usize = 512;
        const INDEX_K: usize = 128;

        let w_q = Tensor::randn(0f32, 0.05, (Q_GATE, HIDDEN), &dev)?.to_dtype(DType::F16)?;
        let w_k = Tensor::randn(0f32, 0.05, (K_DIM, HIDDEN), &dev)?.to_dtype(DType::F16)?;
        let w_v = Tensor::randn(0f32, 0.05, (V_DIM, HIDDEN), &dev)?.to_dtype(DType::F16)?;
        let w_iqk =
            Tensor::randn(0f32, 0.05, (INDEX_Q + INDEX_K, HIDDEN), &dev)?.to_dtype(DType::F16)?;
        let x = Tensor::randn(0f32, 0.5, (1, 8, HIDDEN), &dev)?.to_dtype(DType::F16)?;

        let make_unquant = |w: &Tensor| -> Result<Arc<dyn QuantMethod>> {
            Ok(Arc::new(
                <mistralrs_quant::UnquantLinear as QuantMethod>::new(
                    mistralrs_quant::QuantMethodConfig::Unquantized(candle_nn::Linear::new(
                        w.clone(),
                        None,
                    )),
                )?,
            ))
        };
        let make_w8 = |w: &Tensor| -> Result<Arc<dyn QuantMethod>> {
            Ok(Arc::new(mistralrs_quant::V100W8Linear::from_weight(
                w, None,
            )?))
        };

        let ref_q = make_unquant(&w_q)?.forward(&x)?;
        let ref_k = make_unquant(&w_k)?.forward(&x)?;
        let ref_v = make_unquant(&w_v)?.forward(&x)?;
        let ref_iqk = make_unquant(&w_iqk)?.forward(&x)?;
        let ref_iq = ref_iqk.narrow(D::Minus1, 0, INDEX_Q)?;
        let ref_ik = ref_iqk.narrow(D::Minus1, INDEX_Q, INDEX_K)?;

        for use_w8 in [false, true] {
            let l_q = if use_w8 {
                make_w8(&w_q)?
            } else {
                make_unquant(&w_q)?
            };
            let l_k = if use_w8 {
                make_w8(&w_k)?
            } else {
                make_unquant(&w_k)?
            };
            let l_v = if use_w8 {
                make_w8(&w_v)?
            } else {
                make_unquant(&w_v)?
            };
            let l_iqk = make_unquant(&w_iqk)?;
            let proj = merge_input_projections([&l_q, &l_k, &l_v, &l_iqk], INDEX_Q)?
                .expect("merge_input_projections must accept F16 and V100W8Linear");
            assert_eq!(proj.parts, [Q_GATE, K_DIM, V_DIM, INDEX_K]);
            let [got_q, got_k, got_v, got_ik]: [Tensor; 4] = proj
                .merged
                .forward_split(&x, &proj.parts)?
                .try_into()
                .unwrap();
            let got_iq = proj.index_q_proj.forward(&x)?;
            for (name, got, want) in [
                ("q_gate", &got_q, &ref_q),
                ("k", &got_k, &ref_k),
                ("v", &got_v, &ref_v),
                ("index_k", &got_ik, &ref_ik),
                ("index_q", &got_iq, &ref_iq),
            ] {
                let err = ((got.to_dtype(DType::F32)? - want.to_dtype(DType::F32)?)?.abs()?
                    / (want.to_dtype(DType::F32)?.abs()? + 1.0)?)?
                    .max_all()?
                    .to_scalar::<f32>()?;
                assert!(
                    err < 5e-2,
                    "split index_q {name} (use_w8={use_w8}) rel err={err}"
                );
            }
        }

        // Verify quantize_o_proj_w8 handles RowParallelLayer wrapping NVFP4-style V100W8Linear.
        let comm = Arc::new(mistralrs_quant::Comm::from_device(
            mistralrs_quant::distributed::Id::new(),
            &dev,
            0,
            1,
        )?);
        let w_o = Tensor::randn(0f32, 0.05, (HIDDEN, HIDDEN), &dev)?.to_dtype(DType::F16)?;
        let w8_inner: Arc<dyn QuantMethod> =
            Arc::new(mistralrs_quant::V100W8Linear::from_weight(&w_o, None)?);
        let row_wrapped = RowParallelLayer::from_rank_weight(w8_inner, &comm);
        let (o_layer, o_pair) = quantize_o_proj_w8(row_wrapped, &comm)?;
        let (w8_i8, w8_scales) = o_pair.expect("NVFP4 o_proj must expose W8 tensors");
        assert_eq!(w8_i8.dims(), &[HIDDEN, HIDDEN]);
        assert_eq!(w8_scales.dims(), &[HIDDEN]);
        let y_got = o_layer.forward(&x)?;
        let y_ref = make_unquant(&w_o)?.forward(&x)?;
        let o_err = ((y_got.to_dtype(DType::F32)? - y_ref.to_dtype(DType::F32)?)?.abs()?
            / (y_ref.to_dtype(DType::F32)?.abs()? + 1.0)?)?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(o_err < 5e-2, "quantize_o_proj_w8 rel err={o_err}");
        Ok(())
    }
}
