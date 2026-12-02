//! GLM-5.3-Flash DSA sparse MLA on SM70 (one 512-wide latent per token, no RoPE, k-pools of 4 tokens). The device code is
//! `src/cuda/v100/glm5_mla.cu`; the `ffi` structs mirror its C ABI field for field.

use std::{
    ffi::c_void,
    ops::Range,
    sync::{Arc, Mutex},
};

use candle_core::{
    cuda_backend::{
        cudarc::{
            cublas::{result::gemm_ex, sys as cublas_sys},
            driver::DevicePtr,
        },
        WrapErr,
    },
    DType, Device, Result, Storage, Tensor,
};

use crate::models::glm5_next::{config::Glm5NextKvFormat as LatentFormat, spec::MAX_VERIFY_ROWS};

pub(crate) const Q_LORA: usize = 1536;
pub(crate) const KV_DIM: usize = 512;
pub(crate) const INDEX_HEADS: usize = 32;
pub(crate) const INDEX_DIM: usize = 128;
pub(crate) const KPOOL: usize = 4;
pub(crate) const TOPK_POOLS: usize = 512;
pub(crate) const QK_DIM: usize = 256;
pub(crate) const V_DIM: usize = 256;
/// Width of a fused input projection row: q_a | kv_a | wk | k-pool gate | weights_proj, the order the kernels read.
pub(crate) const X_WIDTH: usize = Q_LORA + KV_DIM + 2 * INDEX_DIM + INDEX_HEADS;
/// Most rows the per-head GEMV takes; larger batches go through batched GEMMs.
pub(crate) const GEMV_MAX_TOKENS: usize = 8;
pub(crate) const MAX_TREE_VERIFY_ROWS: usize = 16;
pub(crate) const MAX_MULTI_VERIFY_SLOTS: usize = 16;
pub(crate) const MAX_KPOOL_SHARD_WORLD: usize = 4;
const GROUP_HEADS: usize = 16;
const HALF_GROUP_HEADS: usize = 8;
const HALF_GROUP_MAX_ROWS: usize = 4;
pub(crate) use crate::models::glm5_next::mla::index_plan::KS_PREFILL_MIN_TOKENS;
const INDEX_B_Q: usize = 128;
const INDEX_Q_COLS: usize = INDEX_HEADS * INDEX_DIM;
const GEMM_ALPHA: f32 = 1.0;
const GEMM_BETA: f32 = 0.0;
pub(crate) const RING_ROW: usize = 2 * INDEX_DIM;
const LATENT_GROUP: usize = 64;
const LATENT_I8_ROW_BYTES: usize = KV_DIM + KV_DIM / LATENT_GROUP * F16_BYTES;
const CAP_ALIGN: usize = 64;
const SCORE_STRIDE_ALIGN: usize = 4;
const SPLIT_CHUNK: usize = 8192;
const SPLIT_MAX: usize = 16;
const VEC_ALIGN_BYTES: u64 = 16;
const F16_BYTES: usize = 2;
const ML_FLOATS: usize = 2;
const HEAD_GEMV_K: [usize; 2] = [QK_DIM, KV_DIM];
// Most entries a row attends to: the selected pools' tokens plus an incomplete pool.
const MAX_ATTN_ENTRIES: usize = TOPK_POOLS * KPOOL + KPOOL - 1;
const MAX_TREE_ATTN_ENTRIES: usize = MAX_ATTN_ENTRIES + MAX_TREE_VERIFY_ROWS;
const MLA_PREFILL_BQ_ENV: &str = "GLM5_MLA_PREFILL_BQ";
const PREFILL_BQ_AUTO: i32 = 0;
const PACKED_TOPK_U32: usize = TOPK_POOLS / 2;

fn prefill_bq_override() -> i32 {
    static BQ: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *BQ.get_or_init(|| match std::env::var(MLA_PREFILL_BQ_ENV).ok().as_deref() {
        Some("1") => 1,
        Some("2") => 2,
        Some("4") => 4,
        _ => PREFILL_BQ_AUTO,
    })
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct RaggedMlaRow {
    pub latent: u64,
    pub latent_i8: u64,
    pub kpool: u64,
    pub ring: u64,
    pub past: i32,
    pub cap: i32,
    pub lat_cap: i32,
    pub pad0: i32,
}

mod ffi {
    use std::ffi::c_void;

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct MultiVerifyMlaSlot {
        pub latent: u64,
        pub latent_i8: u64,
        pub kpool: u64,
        pub ring: u64,
        pub scratch: u64,
        pub past: u64,
        pub row_offset: i32,
        pub rows: i32,
        pub s_prev: i32,
        pub cap: i32,
        pub lat_cap: i32,
        pub pad0: i32,
    }

    impl MultiVerifyMlaSlot {
        pub(super) const EMPTY: Self = Self {
            latent: 0,
            latent_i8: 0,
            kpool: 0,
            ring: 0,
            scratch: 0,
            past: 0,
            row_offset: 0,
            rows: 0,
            s_prev: 0,
            cap: 0,
            lat_cap: 0,
            pad0: 0,
        };
    }

    #[repr(C)]
    pub(super) struct FinishParams {
        pub x: u64,
        pub q_norm: u64,
        pub kv_norm: u64,
        pub k_norm_w: u64,
        pub k_norm_b: u64,
        pub ape: u64,
        pub q_lora: u64,
        pub latent: u64,
        pub latent_i8: u64,
        pub kpool: u64,
        pub ring: u64,
        pub scratch: u64,
        pub w_out: u64,
        pub past: u64,
        pub ragged: u64,
        pub x_ld: i32,
        pub rows: i32,
        pub s: i32,
        pub s_prev: i32,
        pub cap: i32,
        pub rms_eps: f32,
        pub ln_eps: f32,
        pub w_scale: f32,
        pub multi_slots: [MultiVerifyMlaSlot; super::MAX_MULTI_VERIFY_SLOTS],
        pub n_multi_slots: i32,
        pub multi_max_pools: i32,
        pub lat_cap: i32,
        pub dcp_size: i32,
        pub dcp_rank: i32,
        pub dcp_pad: i32,
        pub kpool_shard_world: i32,
        pub kpool_shard_rank: i32,
    }

    pub(super) const MLA_COMMIT_BATCH_MAX: usize = 32;

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct CommitParams {
        pub ring: u64,
        pub scratch: u64,
        pub past: i32,
        pub accepted: i32,
    }

    impl CommitParams {
        pub(super) const EMPTY: Self = Self {
            ring: 0,
            scratch: 0,
            past: 0,
            accepted: 0,
        };
    }

    #[repr(C)]
    pub(super) struct CommitBatch {
        pub items: [CommitParams; MLA_COMMIT_BATCH_MAX],
        pub count: i32,
    }

    #[repr(C)]
    pub(super) struct CommitTreeParams {
        pub latent: u64,
        pub latent_i8: u64,
        pub kpool: u64,
        pub ring: u64,
        pub scratch: u64,
        pub ape: u64,
        pub path: u64,
        pub past: i32,
        pub accepted: i32,
        pub cap: i32,
        pub tier_max_blocks: i32,
        pub kpool_shard_world: i32,
        pub kpool_shard_rank: i32,
    }

    #[repr(C)]
    pub(super) struct ScoreParams {
        pub iq: u64,
        pub w: u64,
        pub kpool: u64,
        pub scores: u64,
        pub lengths: u64,
        pub past: u64,
        pub ragged: u64,
        pub iq_ld: i32,
        pub rows: i32,
        pub s: i32,
        pub s_prev: i32,
        pub cap_pools: i32,
        pub stride: i32,
        pub group: i32,
        pub tree_mode: i32,
        pub multi_slots: [MultiVerifyMlaSlot; super::MAX_MULTI_VERIFY_SLOTS],
        pub n_multi_slots: i32,
        pub multi_pad: i32,
        pub kpool_shard_world: i32,
        pub kpool_shard_rank: i32,
    }

    #[repr(C)]
    pub(super) struct PrefillScoreParams {
        pub iq: u64,
        pub w: u64,
        pub kpool: u64,
        pub scores: u64,
        pub lengths: u64,
        pub past: u64,
        pub iq_ld: i32,
        pub rows: i32,
        pub s: i32,
        pub s_prev: i32,
        pub cap_pools: i32,
        pub stride: i32,
        pub max_visible: i32,
    }

    #[repr(C)]
    pub(super) struct TopkParams {
        pub scores: u64,
        pub lengths: u64,
        pub selected: u64,
        pub work: u64,
        pub rows: i32,
        pub stride: i32,
        pub splits: i32,
    }

    #[repr(C)]
    pub(super) struct AttnParams {
        pub q: u64,
        pub latent: u64,
        pub latent_i8: u64,
        pub sel: u64,
        pub out: u64,
        pub part_acc: u64,
        pub part_ml: u64,
        pub past: u64,
        pub ragged: u64,
        pub tree_mask: u64,
        pub rows: i32,
        pub heads: i32,
        pub groups: i32,
        pub s: i32,
        pub s_prev: i32,
        pub cap: i32,
        pub tiles_per_cta: i32,
        pub chunks: i32,
        pub i8: i32,
        pub score_scale_log2: f32,
        pub multi_slots: [MultiVerifyMlaSlot; super::MAX_MULTI_VERIFY_SLOTS],
        pub n_multi_slots: i32,
        pub multi_pad: i32,
        pub lse_out: u64,
        pub lat_cap: i32,
        pub dcp_size: i32,
        pub dcp_rank: i32,
        pub prefill_bq: i32,
    }

    #[repr(C)]
    pub(super) struct HeadGemvParams {
        pub x: u64,
        pub w: u64,
        pub y: u64,
        pub x_ld: i32,
        pub x_hs: i32,
        pub y_ld: i32,
        pub heads: i32,
        pub n: i32,
        pub k: i32,
        pub tokens: i32,
    }

    extern "C" {
        pub(super) fn mistralrs_v100_glm5_mla_finish(p: *const FinishParams, stream: i64) -> i32;
        pub(super) fn mistralrs_v100_glm5_mla_finish_verify(
            p: *const FinishParams,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_mla_finish_multi_verify(
            p: *const FinishParams,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_mla_finish_tree(
            p: *const FinishParams,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_mla_commit(p: *const CommitParams, stream: i64) -> i32;
        pub(super) fn mistralrs_v100_glm5_mla_commit_batch(
            b: *const CommitBatch,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_mla_commit_tree(
            p: *const CommitTreeParams,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_mla_index_score(
            p: *const ScoreParams,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_mla_index_prefill_score(
            p: *const PrefillScoreParams,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_mla_qside(
            score: *const ScoreParams,
            absorb: *const HeadGemvParams,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_mla_topk(p: *const TopkParams, stream: i64) -> i32;
        pub(super) fn mistralrs_v100_glm5_mla_pack_sharded_topk(
            scores: u64,
            local_sel: u64,
            packed: u64,
            rows: i32,
            stride: i32,
            shard_world: i32,
            shard_rank: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_mla_merge_sharded_topk(
            gathered: u64,
            out: u64,
            rows: i32,
            shard_world: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_mla_stage_q(
            src: u64,
            dst: u64,
            rows: i32,
            src_ld: i32,
            dst_rows: i32,
            cols: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_mla_unfold_rows(
            gathered: u64,
            out: u64,
            rows: i32,
            half: i32,
            world: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_mla_pack_rows_u16(
            src: u64,
            dst: u64,
            rows: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_mla_unfold_rows_u16(
            gathered: u64,
            out: u64,
            rows: i32,
            half: i32,
            world: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_mla_attn_plan(
            row_groups: i32,
            max_entries: i32,
            tiles_per_cta: *mut i32,
            chunks: *mut i32,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_mla_attn(p: *const AttnParams, stream: i64) -> i32;
        pub(super) fn mistralrs_v100_glm5_mla_head_gemv(
            p: *const HeadGemvParams,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_mla_dcp_bridge_bytes() -> usize;
        pub(super) fn mistralrs_v100_glm5_mla_dcp_max_rows() -> usize;
        pub(super) fn mistralrs_v100_glm5_mla_dcp_scratch_alloc(out_dev: *mut *mut c_void) -> i32;
        pub(super) fn mistralrs_v100_glm5_mla_dcp_scratch_free(dev: *mut c_void) -> i32;
        pub(super) fn mistralrs_v100_glm5_mla_dcp_host_alloc(
            bytes: usize,
            mapped: i32,
            out_host: *mut *mut c_void,
            out_dev: *mut *mut c_void,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_mla_dcp_host_dev_ptr(
            host_ptr: *mut c_void,
            out_dev: *mut *mut c_void,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_mla_dcp_host_free(host_ptr: *mut c_void) -> i32;
        #[cfg_attr(not(all(feature = "nccl", unix)), allow(dead_code))]
        pub(super) fn mistralrs_v100_glm5_mla_dcp_event_create(out_event: *mut *mut c_void) -> i32;
        #[cfg_attr(not(all(feature = "nccl", unix)), allow(dead_code))]
        pub(super) fn mistralrs_v100_glm5_mla_dcp_event_destroy(event: *mut c_void) -> i32;
        pub(super) fn mistralrs_v100_glm5_mla_dcp2_merge_bridge(
            v_local: *const c_void,
            lse_local: *const c_void,
            v_out: *mut c_void,
            bridge_dev: *mut c_void,
            scratch_dev: *mut c_void,
            rows: i32,
            heads: i32,
            island: i32,
            stream: i64,
        ) -> i32;
        #[cfg_attr(not(all(feature = "nccl", unix)), allow(dead_code))]
        pub(super) fn mistralrs_v100_glm5_mla_dcp_dma_exchange(
            v_local: *const c_void,
            lse_local: *const c_void,
            v_remote_dev: *mut c_void,
            lse_remote_dev: *mut c_void,
            v_out: *mut c_void,
            tx_host: *mut c_void,
            rx_host: *mut c_void,
            shm_bridge: *mut c_void,
            d2h_event: *mut c_void,
            task_slot: *mut c_void,
            host_seq: *mut u32,
            rows: i32,
            heads: i32,
            island: i32,
            stream: i64,
        ) -> i32;
    }
}

/// Local head counts the attention kernel takes: 8 (TP=8) or groups of 16.
pub(crate) fn heads_supported(heads: usize) -> bool {
    heads == HALF_GROUP_HEADS || (heads > 0 && heads.is_multiple_of(GROUP_HEADS))
}

/// One forward step over `tokens` new tokens of each of `batch` sequences that all hold `past` tokens; rows are
/// sequence-major.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Step {
    pub batch: usize,
    pub tokens: usize,
    pub past: usize,
}

impl Step {
    pub(crate) fn rows(self) -> usize {
        self.batch * self.tokens
    }

    pub(crate) fn total(self) -> usize {
        self.past + self.tokens
    }

    /// Some row sees more complete pools than the top-k keeps, so the indexer has to select.
    pub(crate) fn sparse(self) -> bool {
        self.total() / KPOOL > TOPK_POOLS
    }
}

/// How a single-token step that reads its past length from the device sizes its launches; every step of one bucket
/// enqueues the same kernels with the same arguments, so one captured graph replays the whole bucket.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum DecodeBucket {
    /// At most [`TOPK_POOLS`] complete pools: attention over all of them, no indexer.
    Dense,
    /// The indexer scores rows of `stride` pools, a power of two.
    Sparse { stride: usize },
}

impl DecodeBucket {
    pub(crate) fn of(step: Step) -> Self {
        if step.sparse() {
            Self::Sparse {
                stride: (step.total() / KPOOL).next_power_of_two(),
            }
        } else {
            Self::Dense
        }
    }
}

/// Test hook that rewrites the f16 latent rows a step just wrote: `(rows [batch, tokens, 512] f16, position of the first row)`
/// to the rows to keep, so that later reads see a quantization the kernels do not implement.
#[cfg(test)]
#[derive(Clone)]
pub(crate) struct FakeQuant(pub(crate) Arc<dyn Fn(&Tensor, usize) -> Result<Tensor> + Send + Sync>);

#[cfg(test)]
impl std::fmt::Debug for FakeQuant {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("FakeQuant")
    }
}

/// Fixed-capacity device state of one MLA layer: the latent of every token (f16, or int8 with an f16 scale per 64 values),
/// the f16 pooled index key of every complete pool, and each sequence's incomplete pool (normalized key, gate) by slot.
/// With a device past (i32 `[1]`), single-token steps read their past length from it and launch for their
/// [`DecodeBucket`]. Clones share the buffers.
#[derive(Debug, Clone)]
pub(crate) struct LatentCache {
    batch: usize,
    cap: usize,
    lat_cap: usize,
    dcp_size: usize,
    dcp_rank: usize,
    kpool_shard_world: usize,
    kpool_shard_rank: usize,
    format: LatentFormat,
    latent: Tensor,
    kpool: Tensor,
    ring: Tensor,
    verify_rows: Tensor,
    past: Option<Tensor>,
    verify: bool,
    tier_table: Option<super::glm5_mla_tier::TierBlockTable>,
    evicted_cold_blocks: Option<Arc<std::sync::atomic::AtomicUsize>>,
    #[cfg(test)]
    fake_quant: Option<FakeQuant>,
}

impl LatentCache {
    pub(crate) fn dcp_lat_cap(cap: usize, dcp_size: usize) -> usize {
        if dcp_size == 2 {
            (cap / KPOOL).div_ceil(2) * KPOOL
        } else {
            cap
        }
    }

    pub(crate) fn new(
        device: &Device,
        batch: usize,
        tokens: usize,
        format: LatentFormat,
    ) -> Result<Self> {
        Self::new_with_dcp(device, batch, tokens, format, 1, 0)
    }

    pub(crate) fn new_with_dcp(
        device: &Device,
        batch: usize,
        tokens: usize,
        format: LatentFormat,
        dcp_size: usize,
        dcp_rank: usize,
    ) -> Result<Self> {
        if !matches!(dcp_size, 1 | 2) || dcp_rank >= dcp_size {
            candle_core::bail!("invalid MLA DCP geometry rank={dcp_rank} size={dcp_size}");
        }
        let cap = tokens.max(1).div_ceil(CAP_ALIGN) * CAP_ALIGN;
        let lat_cap = Self::dcp_lat_cap(cap, dcp_size);
        let latent = match format {
            LatentFormat::F16 => Tensor::zeros((batch, lat_cap, KV_DIM), DType::F16, device)?,
            LatentFormat::I8G64 => {
                Tensor::zeros((batch, lat_cap, LATENT_I8_ROW_BYTES), DType::U8, device)?
            }
        };
        Ok(Self {
            batch,
            cap,
            lat_cap,
            dcp_size,
            dcp_rank,
            kpool_shard_world: 1,
            kpool_shard_rank: 0,
            format,
            latent,
            kpool: Tensor::zeros((batch, cap / KPOOL, INDEX_DIM), DType::F16, device)?,
            ring: Tensor::zeros((batch, KPOOL, RING_ROW), DType::F16, device)?,
            verify_rows: Tensor::zeros((MAX_TREE_VERIFY_ROWS, RING_ROW), DType::F16, device)?,
            past: None,
            verify: false,
            tier_table: None,
            evicted_cold_blocks: None,
            #[cfg(test)]
            fake_quant: None,
        })
    }

    pub(crate) fn new_kpool_only(device: &Device, tokens: usize) -> Result<Self> {
        Self::new_kpool_only_sharded(device, tokens, 1, 0)
    }

    pub(crate) fn new_kpool_only_sharded(
        device: &Device,
        tokens: usize,
        shard_world: usize,
        shard_rank: usize,
    ) -> Result<Self> {
        let world = shard_world.max(1);
        if world > MAX_KPOOL_SHARD_WORLD || shard_rank >= world {
            candle_core::bail!("invalid MLA kpool shard geometry rank={shard_rank} world={world}");
        }
        let cap = tokens.max(1).div_ceil(CAP_ALIGN) * CAP_ALIGN;
        let local_pools = (cap / KPOOL).div_ceil(world).max(1);
        Ok(Self {
            batch: 1,
            cap,
            lat_cap: 1,
            dcp_size: 1,
            dcp_rank: 0,
            kpool_shard_world: world,
            kpool_shard_rank: shard_rank,
            format: LatentFormat::I8G64,
            latent: Tensor::zeros((1, 1, LATENT_I8_ROW_BYTES), DType::U8, device)?,
            kpool: Tensor::zeros((1, local_pools, INDEX_DIM), DType::F16, device)?,
            ring: Tensor::zeros((1, KPOOL, RING_ROW), DType::F16, device)?,
            verify_rows: Tensor::zeros((MAX_TREE_VERIFY_ROWS, RING_ROW), DType::F16, device)?,
            past: None,
            verify: false,
            tier_table: None,
            evicted_cold_blocks: None,
            #[cfg(test)]
            fake_quant: None,
        })
    }

    pub(crate) fn from_compact_parts(
        latent: Tensor,
        cap: usize,
        kpool: Tensor,
        ring: Tensor,
        verify_rows: Tensor,
        past: Option<Tensor>,
        verify: bool,
    ) -> Self {
        Self {
            batch: 1,
            cap,
            lat_cap: cap,
            dcp_size: 1,
            dcp_rank: 0,
            kpool_shard_world: 1,
            kpool_shard_rank: 0,
            format: LatentFormat::I8G64,
            latent,
            kpool,
            ring,
            verify_rows,
            past,
            verify,
            tier_table: None,
            evicted_cold_blocks: None,
            #[cfg(test)]
            fake_quant: None,
        }
    }

    pub fn has_evicted_cold_blocks(&self) -> bool {
        self.evicted_cold_blocks
            .as_ref()
            .is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed) > 0)
    }

    pub(crate) fn with_tier_block_table(
        mut self,
        table: Option<super::glm5_mla_tier::TierBlockTable>,
        evicted_cold_blocks: Option<Arc<std::sync::atomic::AtomicUsize>>,
    ) -> Self {
        self.tier_table = table;
        self.evicted_cold_blocks = evicted_cold_blocks;
        self
    }

    /// The caller keeps the i32 `[1]` past equal to the step's `past` before every single-token step.
    pub(crate) fn with_device_past(mut self, past: Option<Tensor>) -> Result<Self> {
        if let Some(p) = &past {
            expect("device past", p, DType::I32, &[1])?;
        }
        self.past = past;
        Ok(self)
    }

    /// A cache with its own copy of every buffer and no device past.
    #[cfg(test)]
    pub(crate) fn deep_copy(&self) -> Result<Self> {
        Ok(Self {
            latent: self.latent.copy()?,
            kpool: self.kpool.copy()?,
            ring: self.ring.copy()?,
            verify_rows: self.verify_rows.copy()?,
            past: None,
            verify: false,
            ..self.clone()
        })
    }

    #[cfg(test)]
    pub(crate) fn with_fake_quant(mut self, hook: Option<FakeQuant>) -> Self {
        self.fake_quant = hook;
        self
    }

    /// The handle for a verify pass ([`finish_verify`]): its steps read a bound device past whatever their token count,
    /// and attention runs every row on the plan of a single-token step so that each row equals that step bit for bit.
    pub(crate) fn verifying(mut self) -> Self {
        self.verify = true;
        self
    }

    fn device_past(&self, step: Step) -> Option<&Tensor> {
        self.past
            .as_ref()
            .filter(|_| step.tokens == 1 || self.verify)
    }

    /// f16 `[batch, 4, 256]`, each sequence's incomplete pool by slot (normalized key, then gate).
    pub(crate) fn ring(&self) -> &Tensor {
        &self.ring
    }

    pub(crate) fn format(&self) -> LatentFormat {
        self.format
    }

    fn tier_max_blocks(&self) -> Result<i32> {
        self.tier_table
            .as_ref()
            .map_or(Ok(0), |t| int(t.max_blocks))
    }

    /// The latent buffer's address as (f16 plane, int8 plane); the plane the format does not use is 0.
    fn latent_ptrs(&self) -> Result<(u64, u64)> {
        if let Some(table) = self.tier_table {
            return Ok((table.kv_block_ptrs, table.scale_block_ptrs));
        }
        let p = aligned_ptr("latent", &self.latent, VEC_ALIGN_BYTES)?;
        Ok(match self.format {
            LatentFormat::F16 => (p, 0),
            LatentFormat::I8G64 => (0, p),
        })
    }

    fn past_ptr(&self, step: Step) -> Result<u64> {
        self.device_past(step).map_or(Ok(0), ptr)
    }

    pub(crate) fn past_device_ptr(&self, step: Step) -> Result<u64> {
        self.past_ptr(step)
    }

    pub(crate) fn bound_past_cloned(&self) -> Option<Tensor> {
        self.past.clone()
    }

    pub(crate) fn verify_scratch(&self) -> &Tensor {
        &self.verify_rows
    }

    pub(crate) fn batch(&self) -> usize {
        self.batch
    }

    pub(crate) fn capacity(&self) -> usize {
        self.cap
    }

    pub(crate) fn latent_capacity(&self) -> usize {
        self.lat_cap
    }

    pub(crate) fn dcp_size(&self) -> usize {
        self.dcp_size
    }

    pub(crate) fn dcp_rank(&self) -> usize {
        self.dcp_rank
    }

    pub(crate) fn kpool_shard_world(&self) -> usize {
        self.kpool_shard_world
    }

    pub(crate) fn kpool_shard_rank(&self) -> usize {
        self.kpool_shard_rank
    }

    pub(crate) fn kpool_local_pools(&self, global_pools: usize) -> usize {
        if self.kpool_shard_world <= 1 {
            global_pools
        } else if global_pools > self.kpool_shard_rank {
            (global_pools - 1 - self.kpool_shard_rank) / self.kpool_shard_world + 1
        } else {
            0
        }
    }

    pub(crate) fn dcp_local_rows(&self, seqlen: usize) -> usize {
        if self.dcp_size <= 1 {
            return seqlen;
        }
        let pair_tokens = 2 * KPOOL;
        let full_pairs = seqlen / pair_tokens;
        let rem = seqlen % pair_tokens;
        let tail = if self.dcp_rank == 0 {
            rem.min(KPOOL)
        } else {
            rem.saturating_sub(KPOOL)
        };
        full_pairs * KPOOL + tail
    }

    /// f16 `[batch, lat_cap, 512]`, or u8 `[batch, lat_cap, 528]` (512 int8 values, then 8 f16 scales) for int8.
    pub(crate) fn latent(&self) -> &Tensor {
        &self.latent
    }

    /// f16 `[batch, cap / 4, 128]`.
    pub(crate) fn kpool(&self) -> &Tensor {
        &self.kpool
    }

    /// Whether this is the handle of a verify pass, see [`Self::verifying`].
    pub(crate) fn verify_pass(&self) -> bool {
        self.verify
    }

    /// Sequence `seq` as a cache of one sequence over the same buffers, its past by value.
    pub(crate) fn sequence(&self, seq: usize) -> Result<Self> {
        Ok(Self {
            batch: 1,
            latent: self.latent.narrow(0, seq, 1)?,
            kpool: self.kpool.narrow(0, seq, 1)?,
            ring: self.ring.narrow(0, seq, 1)?,
            past: None,
            verify: false,
            ..self.clone()
        })
    }

    fn check(&self, step: Step) -> Result<()> {
        if step.batch != self.batch || step.total() > self.cap || step.tokens == 0 {
            candle_core::bail!(
                "glm5 mla step {step:?} does not fit a cache of {} sequences x {} tokens",
                self.batch,
                self.cap
            );
        }
        Ok(())
    }

    pub(crate) fn ragged_row(&self, past: usize) -> Result<RaggedMlaRow> {
        self.check(Step {
            batch: 1,
            tokens: 1,
            past,
        })?;
        let (latent, latent_i8) = self.latent_ptrs()?;
        Ok(RaggedMlaRow {
            latent,
            latent_i8,
            kpool: aligned_ptr("kpool", &self.kpool, VEC_ALIGN_BYTES)?,
            ring: ptr(&self.ring)?,
            past: int(past)?,
            cap: int(self.cap)?,
            lat_cap: int(self.lat_cap)?,
            pad0: self.tier_max_blocks()?,
        })
    }
}

#[derive(Clone, Copy)]
pub(crate) struct RaggedLaunch<'a> {
    pub table: &'a Tensor,
    pub byte_offset: usize,
    pub batch: usize,
    pub max_past: usize,
    pub format: LatentFormat,
    pub graph: bool,
    pub dcp_size: usize,
    pub dcp_rank: usize,
}

impl RaggedLaunch<'_> {
    pub(crate) fn step(self) -> Step {
        Step {
            batch: self.batch,
            tokens: 1,
            past: self.max_past,
        }
    }

    fn ptr(self) -> Result<u64> {
        let need = self.batch * std::mem::size_of::<RaggedMlaRow>();
        if self.batch == 0
            || self.table.dtype() != DType::U8
            || !self.table.is_contiguous()
            || !self.table.device().is_cuda()
            || self.byte_offset + need > self.table.elem_count()
        {
            candle_core::bail!(
                "glm5 mla ragged table {:?} {:?} cannot cover {need} bytes at {}",
                self.table.dtype(),
                self.table.dims(),
                self.byte_offset
            );
        }
        let p = ptr(self.table)? + self.byte_offset as u64;
        if !p.is_multiple_of(std::mem::align_of::<RaggedMlaRow>() as u64) {
            candle_core::bail!("glm5 mla ragged table pointer is unaligned");
        }
        Ok(p)
    }
}

pub(crate) fn ptr(t: &Tensor) -> Result<u64> {
    mistralrs_quant::v100_retain_capture_tensors([t])?;
    let (storage, layout) = t.storage_and_layout();
    let Storage::Cuda(storage) = &*storage else {
        candle_core::bail!("glm5 mla kernels expect CUDA tensors");
    };
    macro_rules! ptr {
        ($ty:ty) => {{
            let slice = storage.as_cuda_slice::<$ty>()?;
            slice
                .slice(layout.start_offset()..)
                .device_ptr(slice.stream())
                .0
        }};
    }
    Ok(match t.dtype() {
        DType::F16 => ptr!(half::f16),
        DType::F32 => ptr!(f32),
        DType::I32 => ptr!(i32),
        DType::U32 => ptr!(u32),
        DType::U8 => ptr!(u8),
        other => candle_core::bail!("glm5 mla kernels have no pointer for {other:?}"),
    })
}

fn aligned_ptr(what: &str, t: &Tensor, align: u64) -> Result<u64> {
    let p = ptr(t)?;
    if !p.is_multiple_of(align) {
        candle_core::bail!("glm5 mla {what} must be {align}-byte aligned");
    }
    Ok(p)
}

pub(super) fn expect(what: &str, t: &Tensor, dtype: DType, dims: &[usize]) -> Result<()> {
    if t.dtype() != dtype || t.dims() != dims || !t.is_contiguous() || !t.device().is_cuda() {
        candle_core::bail!(
            "glm5 mla {what}: expected a contiguous CUDA {dtype:?} {dims:?}, got {:?} {:?}",
            t.dtype(),
            t.dims()
        );
    }
    Ok(())
}

pub(super) fn stream(device: &Device) -> Result<i64> {
    Ok(device.as_cuda_device()?.cuda_stream().cu_stream() as i64)
}

pub(super) fn status(op: &str, code: i32) -> Result<()> {
    if code != 0 {
        candle_core::bail!("glm5 mla {op} failed with status {code}");
    }
    Ok(())
}

pub(super) fn int(v: usize) -> Result<i32> {
    i32::try_from(v).map_err(candle_core::Error::wrap)
}

/// f32 parameters of the finish kernel and the epsilons and scale it applies.
pub(crate) struct FinishWeights<'a> {
    /// `[1536]`, q_a_layernorm.
    pub q_norm: &'a Tensor,
    /// `[512]`, kv_a_layernorm.
    pub kv_norm: &'a Tensor,
    /// `[128]` each, the indexer key LayerNorm.
    pub k_norm_w: &'a Tensor,
    pub k_norm_b: &'a Tensor,
    /// `[4, 128]`, the k-pool slot bias.
    pub ape: &'a Tensor,
    pub rms_eps: f32,
    pub ln_eps: f32,
    /// Applied to weights_proj: index_head_dim^-0.5 * index_n_heads^-0.5.
    pub w_scale: f32,
}

pub(crate) struct Finished {
    /// f16 `[rows, 1536]`, the RMSNormed q latent.
    pub q_lora: Tensor,
    /// f32 `[rows, 32]`, the scaled per-head indexer weights.
    pub w_idx: Tensor,
}

/// Finishes the fused input projection `xp [rows, X_WIDTH]` of a step: writes every row's latent into the cache, its
/// indexer key and gate into the pools (each pool the step completes is compressed into the pooled keys), and returns
/// the normed q latent and the indexer head weights.
pub(crate) fn finish(
    xp: &Tensor,
    w: &FinishWeights<'_>,
    cache: &LatentCache,
    step: Step,
) -> Result<Finished> {
    let device = xp.device();
    // Safety: the finish kernel writes every scratch row before the pool and ring kernels read it.
    let scratch = if step.tokens > 1 {
        Some(unsafe { Tensor::empty((step.rows(), RING_ROW), DType::F16, device)? })
    } else {
        None
    };
    let (finished, params) = finish_launch(xp, w, cache, step, scratch.as_ref())?;
    status("finish", unsafe {
        ffi::mistralrs_v100_glm5_mla_finish(&params, stream(device)?)
    })?;
    #[cfg(test)]
    fake_quantize(cache, step)?;
    Ok(finished)
}

/// [`finish`] of a verify pass: one sequence's `step.tokens <= MAX_VERIFY_ROWS` rows, past from the device when bound.
/// Pools the rows complete are compressed, the ring stays as the pass found it and each row's key and gate are kept
/// until [`commit_verified`] picks the accepted rows.
pub(crate) type MlaCommitItem = ffi::CommitParams;

pub(crate) fn finish_verify(
    xp: &Tensor,
    w: &FinishWeights<'_>,
    cache: &LatentCache,
    step: Step,
) -> Result<Finished> {
    if !cache.verify || step.batch != 1 || step.tokens > MAX_VERIFY_ROWS {
        candle_core::bail!("glm5 mla verify takes one sequence of at most {MAX_VERIFY_ROWS} rows on a verifying cache, got {step:?}");
    }
    let (finished, params) = finish_launch(xp, w, cache, step, Some(&cache.verify_rows))?;
    status("verify finish", unsafe {
        ffi::mistralrs_v100_glm5_mla_finish_verify(&params, stream(xp.device())?)
    })?;
    #[cfg(test)]
    fake_quantize(cache, step)?;
    Ok(finished)
}

pub(crate) fn finish_verify_into(
    xp: &Tensor,
    w: &FinishWeights<'_>,
    cache: &LatentCache,
    step: Step,
    q_lora: &Tensor,
) -> Result<Tensor> {
    if !cache.verify || step.batch != 1 || step.tokens > MAX_VERIFY_ROWS {
        candle_core::bail!("glm5 mla verify takes one sequence of at most {MAX_VERIFY_ROWS} rows on a verifying cache, got {step:?}");
    }
    let (w_idx, params) = finish_launch_into(xp, w, cache, step, Some(&cache.verify_rows), q_lora)?;
    status("verify finish", unsafe {
        ffi::mistralrs_v100_glm5_mla_finish_verify(&params, stream(xp.device())?)
    })?;
    #[cfg(test)]
    fake_quantize(cache, step)?;
    Ok(w_idx)
}

pub(crate) fn prepare_commit_item(
    cache: &LatentCache,
    past: usize,
    accepted: usize,
) -> Result<MlaCommitItem> {
    if cache.batch != 1
        || accepted == 0
        || accepted > MAX_VERIFY_ROWS
        || past + accepted > cache.cap
    {
        candle_core::bail!(
            "glm5 mla cannot commit {accepted} verify rows after {past} tokens of a cache of {} x {}",
            cache.batch,
            cache.cap
        );
    }
    Ok(ffi::CommitParams {
        ring: ptr(&cache.ring)?,
        scratch: ptr(&cache.verify_rows)?,
        past: int(past)?,
        accepted: int(accepted)?,
    })
}

pub(crate) fn commit_verified_batch(items: &[MlaCommitItem], device: &Device) -> Result<()> {
    if items.is_empty() {
        return Ok(());
    }
    let st = stream(device)?;
    for chunk in items.chunks(ffi::MLA_COMMIT_BATCH_MAX) {
        let mut batch = ffi::CommitBatch {
            items: [ffi::CommitParams::EMPTY; ffi::MLA_COMMIT_BATCH_MAX],
            count: int(chunk.len())?,
        };
        batch.items[..chunk.len()].copy_from_slice(chunk);
        status("verify commit batch", unsafe {
            ffi::mistralrs_v100_glm5_mla_commit_batch(&batch, st)
        })?;
    }
    Ok(())
}

/// Makes the first `accepted` rows of the verify pass that started after `past` tokens the cache's state: the ring gets
/// what single-token steps of those rows would have left in it. Pools the rejected rows completed stay in the pooled
/// keys, unread until their pool completes again.
pub(crate) fn commit_verified(cache: &LatentCache, past: usize, accepted: usize) -> Result<()> {
    if cache.batch != 1
        || accepted == 0
        || accepted > MAX_VERIFY_ROWS
        || past + accepted > cache.cap
    {
        candle_core::bail!(
            "glm5 mla cannot commit {accepted} verify rows after {past} tokens of a cache of {} x {}",
            cache.batch,
            cache.cap
        );
    }
    let params = ffi::CommitParams {
        ring: ptr(&cache.ring)?,
        scratch: ptr(&cache.verify_rows)?,
        past: int(past)?,
        accepted: int(accepted)?,
    };
    status("verify commit", unsafe {
        ffi::mistralrs_v100_glm5_mla_commit(&params, stream(cache.ring.device())?)
    })
}

pub(crate) fn finish_tree(
    xp: &Tensor,
    w: &FinishWeights<'_>,
    cache: &LatentCache,
    step: Step,
) -> Result<Finished> {
    if !cache.verify || step.batch != 1 || step.tokens > MAX_TREE_VERIFY_ROWS {
        candle_core::bail!(
            "glm5 mla tree verify takes one sequence of at most {MAX_TREE_VERIFY_ROWS} rows, got {step:?}"
        );
    }
    let (finished, params) = finish_launch(xp, w, cache, step, Some(&cache.verify_rows))?;
    status("verify tree finish", unsafe {
        ffi::mistralrs_v100_glm5_mla_finish_tree(&params, stream(xp.device())?)
    })?;
    Ok(finished)
}

pub(crate) fn commit_tree_verified(
    cache: &LatentCache,
    ape: &Tensor,
    past: usize,
    accepted: usize,
    path: &Tensor,
) -> Result<()> {
    if cache.batch != 1
        || accepted == 0
        || accepted > MAX_TREE_VERIFY_ROWS
        || past + accepted > cache.cap
    {
        candle_core::bail!(
            "glm5 mla cannot commit {accepted} tree rows after {past} tokens of a cache of {} x {}",
            cache.batch,
            cache.cap
        );
    }
    if cache.has_evicted_cold_blocks() {
        candle_core::bail!("glm5 mla tree commit requires HBM-resident latent storage");
    }
    expect("ape", ape, DType::F32, &[KPOOL, INDEX_DIM])?;
    expect("path", path, DType::I32, &[accepted])?;
    let (latent, latent_i8) = cache.latent_ptrs()?;
    let params = ffi::CommitTreeParams {
        latent,
        latent_i8,
        kpool: ptr(&cache.kpool)?,
        ring: ptr(&cache.ring)?,
        scratch: ptr(&cache.verify_rows)?,
        ape: ptr(ape)?,
        path: ptr(path)?,
        past: int(past)?,
        accepted: int(accepted)?,
        cap: int(cache.cap)?,
        tier_max_blocks: cache.tier_max_blocks()?,
        kpool_shard_world: int(cache.kpool_shard_world)?,
        kpool_shard_rank: int(cache.kpool_shard_rank)?,
    };
    status("verify tree commit", unsafe {
        ffi::mistralrs_v100_glm5_mla_commit_tree(&params, stream(cache.ring.device())?)
    })
}

fn finish_launch(
    xp: &Tensor,
    w: &FinishWeights<'_>,
    cache: &LatentCache,
    step: Step,
    scratch: Option<&Tensor>,
) -> Result<(Finished, ffi::FinishParams)> {
    let rows = step.rows();
    let q_lora = unsafe { Tensor::empty((rows, Q_LORA), DType::F16, xp.device())? };
    let (w_idx, params) = finish_launch_into(xp, w, cache, step, scratch, &q_lora)?;
    Ok((Finished { q_lora, w_idx }, params))
}

fn finish_launch_into(
    xp: &Tensor,
    w: &FinishWeights<'_>,
    cache: &LatentCache,
    step: Step,
    scratch: Option<&Tensor>,
    q_lora: &Tensor,
) -> Result<(Tensor, ffi::FinishParams)> {
    cache.check(step)?;
    let rows = step.rows();
    expect("xp", xp, DType::F16, &[rows, X_WIDTH])?;
    expect("q_lora", q_lora, DType::F16, &[rows, Q_LORA])?;
    expect("q_norm", w.q_norm, DType::F32, &[Q_LORA])?;
    expect("kv_norm", w.kv_norm, DType::F32, &[KV_DIM])?;
    expect("k_norm_w", w.k_norm_w, DType::F32, &[INDEX_DIM])?;
    expect("k_norm_b", w.k_norm_b, DType::F32, &[INDEX_DIM])?;
    expect("ape", w.ape, DType::F32, &[KPOOL, INDEX_DIM])?;
    let device = xp.device();
    let w_idx = unsafe { Tensor::empty((rows, INDEX_HEADS), DType::F32, device)? };
    let (latent, latent_i8) = cache.latent_ptrs()?;
    let params = ffi::FinishParams {
        x: ptr(xp)?,
        q_norm: ptr(w.q_norm)?,
        kv_norm: ptr(w.kv_norm)?,
        k_norm_w: ptr(w.k_norm_w)?,
        k_norm_b: ptr(w.k_norm_b)?,
        ape: ptr(w.ape)?,
        q_lora: ptr(q_lora)?,
        latent,
        latent_i8,
        kpool: ptr(&cache.kpool)?,
        ring: ptr(&cache.ring)?,
        scratch: scratch.map_or(Ok(0), ptr)?,
        w_out: ptr(&w_idx)?,
        past: cache.past_ptr(step)?,
        ragged: 0,
        x_ld: int(X_WIDTH)?,
        rows: int(rows)?,
        s: int(step.tokens)?,
        s_prev: int(step.past)?,
        cap: int(cache.cap)?,
        rms_eps: w.rms_eps,
        ln_eps: w.ln_eps,
        w_scale: w.w_scale,
        multi_slots: [ffi::MultiVerifyMlaSlot::EMPTY; MAX_MULTI_VERIFY_SLOTS],
        n_multi_slots: 0,
        multi_max_pools: 0,
        lat_cap: int(cache.lat_cap)?,
        dcp_size: int(cache.dcp_size)?,
        dcp_rank: int(cache.dcp_rank)?,
        dcp_pad: cache.tier_max_blocks()?,
        kpool_shard_world: int(cache.kpool_shard_world)?,
        kpool_shard_rank: int(cache.kpool_shard_rank)?,
    };
    Ok((w_idx, params))
}

// Rewrites the rows the step wrote through the cache's hook; f16 caches and eager steps only.
#[cfg(test)]
fn fake_quantize(cache: &LatentCache, step: Step) -> Result<()> {
    let Some(hook) = &cache.fake_quant else {
        return Ok(());
    };
    if cache.format != LatentFormat::F16 || cache.device_past(step).is_some() || cache.dcp_size > 1
    {
        candle_core::bail!(
            "the latent fake-quant hook takes non-DCP f16 caches and eager steps only"
        );
    }
    let rows = cache
        .latent
        .narrow(1, step.past, step.tokens)?
        .contiguous()?;
    let out = (hook.0)(&rows, step.past)?;
    cache.latent.slice_set(&out, 1, step.past)
}

// Rows past one chunk of scores are cut into chunks that blocks of their own select from, then merged.
fn topk_splits(stride: usize) -> usize {
    let splits = stride.div_ceil(SPLIT_CHUNK);
    if splits > 1 && splits <= SPLIT_MAX {
        splits
    } else {
        1
    }
}

struct ScoreLaunch {
    params: ffi::ScoreParams,
    scores: Tensor,
    lengths: Tensor,
    stride: usize,
}

/// Slots per row of a step's score scratch and the tokens of a sequence that share a key tile.
#[derive(Clone, Copy)]
struct ScoreShape {
    stride: usize,
    group: i32,
}

impl ScoreShape {
    fn of(cache: &LatentCache, step: Step) -> Self {
        let base_stride = match (cache.device_past(step), DecodeBucket::of(step)) {
            (Some(_), DecodeBucket::Sparse { stride }) => stride,
            _ => (step.total() / KPOOL).max(1).div_ceil(SCORE_STRIDE_ALIGN) * SCORE_STRIDE_ALIGN,
        };
        let stride = if cache.kpool_shard_world > 1 {
            base_stride
                .div_ceil(cache.kpool_shard_world)
                .max(1)
                .div_ceil(SCORE_STRIDE_ALIGN)
                * SCORE_STRIDE_ALIGN
        } else {
            base_stride
        };
        Self {
            stride,
            group: if step.tokens.is_multiple_of(2) { 2 } else { 1 },
        }
    }
}

fn score_launch(
    qp: &Tensor,
    q_col: usize,
    w_idx: &Tensor,
    cache: &LatentCache,
    step: Step,
) -> Result<ScoreLaunch> {
    score_launch_shaped(qp, q_col, w_idx, cache, step, ScoreShape::of(cache, step))
}

fn score_launch_shaped(
    qp: &Tensor,
    q_col: usize,
    w_idx: &Tensor,
    cache: &LatentCache,
    step: Step,
    shape: ScoreShape,
) -> Result<ScoreLaunch> {
    cache.check(step)?;
    let rows = step.rows();
    let (qp_rows, width) = qp.dims2()?;
    if qp.dtype() != DType::F16
        || !qp.is_contiguous()
        || qp_rows != rows
        || q_col + INDEX_HEADS * INDEX_DIM > width
        || !(q_col * F16_BYTES).is_multiple_of(VEC_ALIGN_BYTES as usize)
        || !(width * F16_BYTES).is_multiple_of(VEC_ALIGN_BYTES as usize)
    {
        candle_core::bail!(
            "glm5 mla index queries: {:?} {:?} at column {q_col} do not fit {rows} rows",
            qp.dtype(),
            qp.dims()
        );
    }
    expect("w_idx", w_idx, DType::F32, &[rows, INDEX_HEADS])?;
    let device = qp.device();
    let ScoreShape { stride, group } = shape;
    // Safety: the score kernel writes every visible score and every length, the top-k reads nothing else.
    let scores = unsafe { Tensor::empty((rows, stride), DType::F32, device)? };
    let lengths = unsafe { Tensor::empty(rows, DType::I32, device)? };
    let params = ffi::ScoreParams {
        iq: aligned_ptr("qp", qp, VEC_ALIGN_BYTES)? + (q_col * F16_BYTES) as u64,
        w: ptr(w_idx)?,
        kpool: aligned_ptr("kpool", &cache.kpool, VEC_ALIGN_BYTES)?,
        scores: ptr(&scores)?,
        lengths: ptr(&lengths)?,
        past: cache.past_ptr(step)?,
        ragged: 0,
        iq_ld: int(width)?,
        rows: int(rows)?,
        s: int(step.tokens)?,
        s_prev: int(step.past)?,
        cap_pools: int(cache.cap / KPOOL)?,
        stride: int(stride)?,
        group,
        tree_mode: 0,
        multi_slots: [ffi::MultiVerifyMlaSlot::EMPTY; MAX_MULTI_VERIFY_SLOTS],
        n_multi_slots: 0,
        multi_pad: 0,
        kpool_shard_world: int(cache.kpool_shard_world)?,
        kpool_shard_rank: int(cache.kpool_shard_rank)?,
    };
    Ok(ScoreLaunch {
        params,
        scores,
        lengths,
        stride,
    })
}

fn top_pools(launch: &ScoreLaunch, rows: usize, device: &Device) -> Result<Tensor> {
    // Safety: the top-k writes every entry of every row.
    let selected = unsafe { Tensor::empty((rows, TOPK_POOLS), DType::I32, device)? };
    top_pools_into(launch, rows, &selected)?;
    Ok(selected)
}

// The top-k of `launch`'s `rows` rows into `selected`, i32 `[rows, 512]`.
fn top_pools_into(launch: &ScoreLaunch, rows: usize, selected: &Tensor) -> Result<()> {
    let device = selected.device();
    let splits = topk_splits(launch.stride);
    let work = if splits > 1 {
        Some(unsafe { Tensor::empty(rows * splits * 2 * TOPK_POOLS, DType::U32, device)? })
    } else {
        None
    };
    let topk = ffi::TopkParams {
        scores: ptr(&launch.scores)?,
        lengths: ptr(&launch.lengths)?,
        selected: ptr(selected)?,
        work: work.as_ref().map_or(Ok(0), ptr)?,
        rows: int(rows)?,
        stride: int(launch.stride)?,
        splits: int(splits)?,
    };
    status("top-k", unsafe {
        ffi::mistralrs_v100_glm5_mla_topk(&topk, stream(device)?)
    })
}

struct IndexerScratch {
    q_lora_stage: Tensor,
    q_stage: Tensor,
}

static INDEXER_SCRATCH: Mutex<Vec<Option<IndexerScratch>>> = Mutex::new(Vec::new());

pub(crate) fn purge_indexer_scratch(device: &Device) {
    if let candle_core::DeviceLocation::Cuda { gpu_id } = device.location() {
        if let Ok(mut guard) = INDEXER_SCRATCH.lock() {
            if gpu_id < guard.len() {
                guard[gpu_id] = None;
            }
        }
    }
}

struct ScratchLease {
    ordinal: usize,
    scratch: Option<IndexerScratch>,
}

impl ScratchLease {
    fn get(&self) -> &IndexerScratch {
        self.scratch.as_ref().expect("indexer scratch leased")
    }
}

impl Drop for ScratchLease {
    fn drop(&mut self) {
        if let Some(scratch) = self.scratch.take() {
            if let Ok(mut guard) = INDEXER_SCRATCH.lock() {
                if self.ordinal < guard.len() {
                    guard[self.ordinal] = Some(scratch);
                }
            }
        }
    }
}

fn lease_indexer_scratch(device: &Device) -> Result<ScratchLease> {
    let ordinal = match device.location() {
        candle_core::DeviceLocation::Cuda { gpu_id } => gpu_id,
        _ => candle_core::bail!("glm5 mla indexer scratch requires CUDA device"),
    };
    let existing = {
        let mut guard = INDEXER_SCRATCH.lock().map_err(|_| {
            candle_core::Error::Msg("glm5 mla indexer scratch lock poisoned".into())
        })?;
        if guard.len() <= ordinal {
            guard.resize_with(ordinal + 1, || None);
        }
        guard[ordinal].take()
    };
    let scratch = match existing {
        Some(s) => s,
        None => IndexerScratch {
            q_lora_stage: unsafe { Tensor::empty((INDEX_B_Q, Q_LORA), DType::F16, device)? },
            q_stage: unsafe { Tensor::empty((INDEX_B_Q, INDEX_Q_COLS), DType::F16, device)? },
        },
    };
    Ok(ScratchLease {
        ordinal,
        scratch: Some(scratch),
    })
}

fn validate_qp(qp: &Tensor, q_col: usize, expected_rows: usize) -> Result<usize> {
    let (qp_rows, width) = qp.dims2()?;
    if qp.dtype() != DType::F16
        || !qp.is_contiguous()
        || !qp.device().is_cuda()
        || qp_rows != expected_rows
        || q_col + INDEX_Q_COLS > width
        || !(q_col * F16_BYTES).is_multiple_of(VEC_ALIGN_BYTES as usize)
        || !(width * F16_BYTES).is_multiple_of(VEC_ALIGN_BYTES as usize)
    {
        candle_core::bail!(
            "glm5 mla index queries: {:?} {:?} at column {q_col} do not fit {expected_rows} rows",
            qp.dtype(),
            qp.dims()
        );
    }
    Ok(width)
}

pub(crate) fn wq_b_tiled(q_lora: &Tensor, row_offset: usize, wq_b: &Tensor) -> Result<Tensor> {
    let (rows, k_dim) = q_lora.dims2()?;
    if rows == 0 || k_dim != Q_LORA {
        candle_core::bail!(
            "glm5 mla wq_b_tiled expected [>0, {Q_LORA}], got {:?}",
            q_lora.dims()
        );
    }
    expect("q_lora", q_lora, DType::F16, &[rows, Q_LORA])?;
    expect("wq_b", wq_b, DType::F16, &[INDEX_Q_COLS, Q_LORA])?;
    let device = q_lora.device();
    let out = unsafe { Tensor::empty((rows, INDEX_Q_COLS), DType::F16, device)? };
    let blas = device.as_cuda_device()?.cublas_handle();
    let s = stream(device)?;
    let q_lora_ptr = aligned_ptr("q_lora", q_lora, VEC_ALIGN_BYTES)?;
    let wq_b_ptr = aligned_ptr("wq_b", wq_b, VEC_ALIGN_BYTES)?;
    let out_ptr = aligned_ptr("q_idx", &out, VEC_ALIGN_BYTES)?;
    let mut lease: Option<ScratchLease> = None;
    let (m, n, k) = (int(INDEX_Q_COLS)?, int(INDEX_B_Q)?, int(Q_LORA)?);
    let mut local_off = 0usize;
    while local_off < rows {
        let slot0 = (row_offset + local_off) % INDEX_B_Q;
        let b_q = (INDEX_B_Q - slot0).min(rows - local_off);
        let src_ptr = q_lora_ptr + (local_off * Q_LORA * F16_BYTES) as u64;
        let dst_ptr = out_ptr + (local_off * INDEX_Q_COLS * F16_BYTES) as u64;
        if slot0 == 0 && b_q == INDEX_B_Q {
            unsafe {
                gemm_ex(
                    *blas.handle(),
                    cublas_sys::cublasOperation_t::CUBLAS_OP_T,
                    cublas_sys::cublasOperation_t::CUBLAS_OP_N,
                    m,
                    n,
                    k,
                    std::ptr::from_ref(&GEMM_ALPHA).cast::<c_void>(),
                    wq_b_ptr as *const c_void,
                    cublas_sys::cudaDataType_t::CUDA_R_16F,
                    k,
                    src_ptr as *const c_void,
                    cublas_sys::cudaDataType_t::CUDA_R_16F,
                    k,
                    std::ptr::from_ref(&GEMM_BETA).cast::<c_void>(),
                    dst_ptr as *mut c_void,
                    cublas_sys::cudaDataType_t::CUDA_R_16F,
                    m,
                    cublas_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                    cublas_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                )
            }
            .w()?;
        } else {
            if lease.is_none() {
                lease = Some(lease_indexer_scratch(device)?);
            }
            let sc = lease.as_ref().expect("leased").get();
            let ql_stage_ptr = aligned_ptr("q_lora_stage", &sc.q_lora_stage, VEC_ALIGN_BYTES)?;
            let q_stage_ptr = aligned_ptr("q_stage", &sc.q_stage, VEC_ALIGN_BYTES)?;
            if slot0 > 0 {
                status("stage q_lora zero", unsafe {
                    ffi::mistralrs_v100_glm5_mla_stage_q(
                        0,
                        ql_stage_ptr,
                        0,
                        int(Q_LORA)?,
                        int(slot0)?,
                        int(Q_LORA)?,
                        s,
                    )
                })?;
            }
            status("stage q_lora", unsafe {
                ffi::mistralrs_v100_glm5_mla_stage_q(
                    src_ptr,
                    ql_stage_ptr + (slot0 * Q_LORA * F16_BYTES) as u64,
                    int(b_q)?,
                    int(Q_LORA)?,
                    int(INDEX_B_Q - slot0)?,
                    int(Q_LORA)?,
                    s,
                )
            })?;
            unsafe {
                gemm_ex(
                    *blas.handle(),
                    cublas_sys::cublasOperation_t::CUBLAS_OP_T,
                    cublas_sys::cublasOperation_t::CUBLAS_OP_N,
                    m,
                    n,
                    k,
                    std::ptr::from_ref(&GEMM_ALPHA).cast::<c_void>(),
                    wq_b_ptr as *const c_void,
                    cublas_sys::cudaDataType_t::CUDA_R_16F,
                    k,
                    ql_stage_ptr as *const c_void,
                    cublas_sys::cudaDataType_t::CUDA_R_16F,
                    k,
                    std::ptr::from_ref(&GEMM_BETA).cast::<c_void>(),
                    q_stage_ptr as *mut c_void,
                    cublas_sys::cudaDataType_t::CUDA_R_16F,
                    m,
                    cublas_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                    cublas_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                )
            }
            .w()?;
            status("unstage q_idx", unsafe {
                ffi::mistralrs_v100_glm5_mla_stage_q(
                    q_stage_ptr + (slot0 * INDEX_Q_COLS * F16_BYTES) as u64,
                    dst_ptr,
                    int(b_q)?,
                    int(INDEX_Q_COLS)?,
                    int(b_q)?,
                    int(INDEX_Q_COLS)?,
                    s,
                )
            })?;
        }
        local_off += b_q;
    }
    Ok(out)
}

struct WindowScoreRange<'a> {
    qp: &'a Tensor,
    q_col: usize,
    qp_row_base: usize,
    w_idx: &'a Tensor,
    cache: &'a LatentCache,
    step: Step,
    range: Range<usize>,
    dst_base: usize,
    selected: &'a Tensor,
    stride: usize,
}

pub(crate) fn should_use_ks_prefill_score(
    step: Step,
    has_device_past: bool,
    tree_mode: bool,
) -> bool {
    crate::models::glm5_next::mla::index_plan::should_use_ks_prefill_score(
        step.tokens,
        has_device_past,
        tree_mode,
    )
}

fn launch_index_score(
    launch: &ScoreLaunch,
    step: Step,
    has_device_past: bool,
    s: i64,
) -> Result<()> {
    if launch.params.kpool_shard_world <= 1
        && should_use_ks_prefill_score(step, has_device_past, launch.params.tree_mode != 0)
    {
        let p = &launch.params;
        let ks = ffi::PrefillScoreParams {
            iq: p.iq,
            w: p.w,
            kpool: p.kpool,
            scores: p.scores,
            lengths: p.lengths,
            past: p.past,
            iq_ld: p.iq_ld,
            rows: p.rows,
            s: p.s,
            s_prev: p.s_prev,
            cap_pools: p.cap_pools,
            stride: p.stride,
            max_visible: int(step.total() / KPOOL)?,
        };
        return status("index prefill score", unsafe {
            ffi::mistralrs_v100_glm5_mla_index_prefill_score(&ks, s)
        });
    }
    status("index score", unsafe {
        ffi::mistralrs_v100_glm5_mla_index_score(&launch.params, s)
    })
}

fn score_window_range(req: WindowScoreRange<'_>) -> Result<()> {
    let device = req.selected.device();
    let s = stream(device)?;
    for window in crate::models::glm5_next::mla::index_plan::sequence_windows(
        req.range.clone(),
        req.step.tokens,
    ) {
        let part = Step {
            batch: 1,
            tokens: window.tokens,
            past: req.step.past + window.first,
        };
        let shape = ScoreShape {
            stride: req.stride,
            group: if window.tokens.is_multiple_of(2) {
                2
            } else {
                1
            },
        };
        let launch = score_launch_shaped(
            &req.qp
                .narrow(0, window.row - req.qp_row_base, window.tokens)?,
            req.q_col,
            &req.w_idx.narrow(0, window.row, window.tokens)?,
            &req.cache.sequence(window.seq)?,
            part,
            shape,
        )?;
        launch_index_score(&launch, part, false, s)?;
        let rows = req.selected.narrow(
            0,
            req.dst_base + (window.row - req.range.start),
            window.tokens,
        )?;
        top_pools_into(&launch, window.tokens, &rows)?;
    }
    Ok(())
}

/// Scores every row's visible pools with the indexer query heads at column `q_col` of `qp [rows, width]` (32 x 128 f16) and
/// the weights `w_idx [rows, 32]`, and returns each row's top-512 pools as i32 `[rows, 512]`, ascending and -1 padded (all
/// visible pools when there are at most 512).
pub(crate) fn index_select(
    qp: &Tensor,
    q_col: usize,
    w_idx: &Tensor,
    cache: &LatentCache,
    step: Step,
) -> Result<Tensor> {
    let has_device_past = cache.device_past(step).is_some();
    if !has_device_past && step.batch > 1 && !should_use_ks_prefill_score(step, false, false) {
        cache.check(step)?;
        let rows = step.rows();
        validate_qp(qp, q_col, rows)?;
        expect("w_idx", w_idx, DType::F32, &[rows, INDEX_HEADS])?;
        let device = qp.device();
        let selected = unsafe { Tensor::empty((rows, TOPK_POOLS), DType::I32, device)? };
        let stride = ScoreShape::of(cache, step).stride;
        score_window_range(WindowScoreRange {
            qp,
            q_col,
            qp_row_base: 0,
            w_idx,
            cache,
            step,
            range: 0..rows,
            dst_base: 0,
            selected: &selected,
            stride,
        })?;
        return Ok(selected);
    }
    let launch = score_launch(qp, q_col, w_idx, cache, step)?;
    let device = qp.device();
    launch_index_score(&launch, step, has_device_past, stream(device)?)?;
    top_pools(&launch, step.rows(), device)
}

pub(crate) fn index_select_tree(
    qp: &Tensor,
    q_col: usize,
    w_idx: &Tensor,
    cache: &LatentCache,
    step: Step,
) -> Result<Tensor> {
    let stride = if cache.device_past(step).is_some() {
        (step.past / KPOOL)
            .max(1)
            .next_power_of_two()
            .max(SCORE_STRIDE_ALIGN)
    } else {
        (step.past / KPOOL).max(1).div_ceil(SCORE_STRIDE_ALIGN) * SCORE_STRIDE_ALIGN
    };
    let mut launch = score_launch_shaped(
        qp,
        q_col,
        w_idx,
        cache,
        step,
        ScoreShape { stride, group: 1 },
    )?;
    launch.params.tree_mode = 1;
    let device = qp.device();
    status("tree index score", unsafe {
        ffi::mistralrs_v100_glm5_mla_index_score(&launch.params, stream(device)?)
    })?;
    top_pools(&launch, step.rows(), device)
}

/// The q side of a selecting single-row step: q_nope (column 0 of `qp`, 256 per head) through `w_k [heads, 512, 256]` and
/// [`index_select`], the absorb and the pool scores in one launch (with more rows the two grids are large enough that one
/// shared launch is slower than two). Returns (`q_abs [1, heads, 512]`, the selected pools).
pub(crate) fn absorb_select(
    qp: &Tensor,
    q_col: usize,
    w_idx: &Tensor,
    w_k: &Tensor,
    cache: &LatentCache,
    step: Step,
) -> Result<(Tensor, Tensor)> {
    let rows = step.rows();
    if rows != 1 {
        candle_core::bail!("glm5 mla fused absorb + index score takes one row, got {rows}");
    }
    let heads = w_k.dim(0)?;
    let launch = score_launch(qp, q_col, w_idx, cache, step)?;
    let (q_abs, absorb) = head_gemv_launch(qp, 0, QK_DIM, w_k)?;
    let device = qp.device();
    status("absorb + index score", unsafe {
        ffi::mistralrs_v100_glm5_mla_qside(&launch.params, &absorb, stream(device)?)
    })?;
    Ok((
        q_abs.reshape((rows, heads, KV_DIM))?,
        top_pools(&launch, rows, device)?,
    ))
}

/// Symmetric folded front and back row ranges scored by one rank, packed into `[2 * half, 512]` for the all-gather.
pub(crate) struct RowShare {
    pub front: Range<usize>,
    pub back: Range<usize>,
    pub half: usize,
}

fn validate_row_share(cache: &LatentCache, step: Step, share: &RowShare) -> Result<()> {
    cache.check(step)?;
    if cache.device_past(step).is_some()
        || share.front.end > step.rows()
        || share.back.end > step.rows()
        || share.front.len() > share.half
        || share.back.len() > share.half
        || share.half == 0
    {
        candle_core::bail!(
            "glm5 mla halves {:?} + {:?} of {} do not fit {step:?}",
            share.front,
            share.back,
            share.half
        );
    }
    Ok(())
}

fn alloc_row_share_selected(device: &Device, share: &RowShare) -> Result<Tensor> {
    let padded = 2 * share.half;
    if share.front.len() == share.half && share.back.len() == share.half {
        unsafe { Tensor::empty((padded, TOPK_POOLS), DType::I32, device) }
    } else {
        Tensor::zeros((padded, TOPK_POOLS), DType::I32, device)
    }
}

/// [`index_select`] over `share.front` and `share.back` of a multi-token step into i32 `[2 * share.half, 512]`.
pub(crate) fn index_select_rows(
    qp: &Tensor,
    q_col: usize,
    w_idx: &Tensor,
    cache: &LatentCache,
    step: Step,
    share: RowShare,
) -> Result<Tensor> {
    validate_row_share(cache, step, &share)?;
    let device = qp.device();
    let selected = alloc_row_share_selected(device, &share)?;
    let stride = ScoreShape::of(cache, step).stride;
    for (range, dst_base) in [(share.front, 0usize), (share.back, share.half)] {
        score_window_range(WindowScoreRange {
            qp,
            q_col,
            qp_row_base: 0,
            w_idx,
            cache,
            step,
            range,
            dst_base,
            selected: &selected,
            stride,
        })?;
    }
    Ok(selected)
}

pub(crate) fn index_select_halves(
    front_q: Option<&Tensor>,
    back_q: Option<&Tensor>,
    w_idx: &Tensor,
    cache: &LatentCache,
    step: Step,
    share: RowShare,
) -> Result<Tensor> {
    validate_row_share(cache, step, &share)?;
    let rows = step.rows();
    expect("w_idx", w_idx, DType::F32, &[rows, INDEX_HEADS])?;
    let device = w_idx.device();
    let selected = alloc_row_share_selected(device, &share)?;
    let stride = ScoreShape::of(cache, step).stride;
    for (q_opt, range, dst_base) in [
        (front_q, share.front, 0usize),
        (back_q, share.back, share.half),
    ] {
        let Some(q_tensor) = q_opt else {
            continue;
        };
        let _ = validate_qp(q_tensor, 0, range.len())?;
        score_window_range(WindowScoreRange {
            qp: q_tensor,
            q_col: 0,
            qp_row_base: range.start,
            w_idx,
            cache,
            step,
            range,
            dst_base,
            selected: &selected,
            stride,
        })?;
    }
    Ok(selected)
}

pub(crate) fn unfold_row_shares(
    gathered: &Tensor,
    rows: usize,
    half: usize,
    world: usize,
) -> Result<Tensor> {
    expect(
        "gathered row shares",
        gathered,
        DType::I32,
        &[2 * world * half, TOPK_POOLS],
    )?;
    if rows == 0 || rows > 2 * world * half {
        candle_core::bail!("glm5 mla unfold rows {rows} does not fit 2 * {world} * {half}");
    }
    let device = gathered.device();
    let out = unsafe { Tensor::empty((rows, TOPK_POOLS), DType::I32, device)? };
    status("unfold row shares", unsafe {
        ffi::mistralrs_v100_glm5_mla_unfold_rows(
            aligned_ptr("gathered", gathered, VEC_ALIGN_BYTES)?,
            aligned_ptr("unfolded", &out, VEC_ALIGN_BYTES)?,
            int(rows)?,
            int(half)?,
            int(world)?,
            stream(device)?,
        )
    })?;
    Ok(out)
}

pub(crate) fn can_pack_row_shares_u16(cache: &LatentCache, step: Step) -> bool {
    super::glm5_mla_tier::can_pack_row_shares_u16_for_tokens(step.total(), cache.capacity())
}

pub(crate) fn pack_row_shares_u16(local: &Tensor) -> Result<Tensor> {
    let (rows, cols) = local.dims2()?;
    if cols != TOPK_POOLS {
        candle_core::bail!("glm5 mla pack row shares expected {TOPK_POOLS} cols, got {cols}");
    }
    expect("local row shares", local, DType::I32, &[rows, TOPK_POOLS])?;
    let device = local.device();
    let packed = unsafe { Tensor::empty((rows, PACKED_TOPK_U32), DType::U32, device)? };
    status("pack row shares u16", unsafe {
        ffi::mistralrs_v100_glm5_mla_pack_rows_u16(
            aligned_ptr("local row shares", local, VEC_ALIGN_BYTES)?,
            aligned_ptr("packed row shares", &packed, VEC_ALIGN_BYTES)?,
            int(rows)?,
            stream(device)?,
        )
    })?;
    Ok(packed)
}

pub(crate) fn unfold_row_shares_u16(
    gathered: &Tensor,
    rows: usize,
    half: usize,
    world: usize,
) -> Result<Tensor> {
    expect(
        "gathered row shares u16",
        gathered,
        DType::U32,
        &[2 * world * half, PACKED_TOPK_U32],
    )?;
    if rows == 0 || rows > 2 * world * half {
        candle_core::bail!("glm5 mla unfold u16 rows {rows} does not fit 2 * {world} * {half}");
    }
    let device = gathered.device();
    let out = unsafe { Tensor::empty((rows, TOPK_POOLS), DType::I32, device)? };
    status("unfold row shares u16", unsafe {
        ffi::mistralrs_v100_glm5_mla_unfold_rows_u16(
            aligned_ptr("gathered u16", gathered, VEC_ALIGN_BYTES)?,
            aligned_ptr("unfolded u16", &out, VEC_ALIGN_BYTES)?,
            int(rows)?,
            int(half)?,
            int(world)?,
            stream(device)?,
        )
    })?;
    Ok(out)
}

/// What a kernel of another file takes to score the row of a single-row step into `scores` (f32 `[1, slots]`): the
/// inputs of [`index_select`] by address, checked as for its own launch.
pub(super) struct RowScore {
    pub iq: u64,
    pub w: u64,
    pub kpool: u64,
    pub past: u64,
    pub s_prev: i32,
    pub cap_pools: i32,
    pub scores: Tensor,
}

pub(super) fn row_score(
    qp: &Tensor,
    q_col: usize,
    w_idx: &Tensor,
    cache: &LatentCache,
    step: Step,
    slots: usize,
) -> Result<RowScore> {
    if step.rows() != 1 {
        candle_core::bail!("glm5 mla split index score takes one row, got {step:?}");
    }
    let shape = ScoreShape {
        stride: slots,
        group: 1,
    };
    let launch = score_launch_shaped(qp, q_col, w_idx, cache, step, shape)?;
    Ok(RowScore {
        iq: launch.params.iq,
        w: launch.params.w,
        kpool: launch.params.kpool,
        past: launch.params.past,
        s_prev: launch.params.s_prev,
        cap_pools: launch.params.cap_pools,
        scores: launch.scores,
    })
}

/// The absorb of [`absorb_select`] for a kernel of another file that fuses it with a grid of its own: `out` is f16
/// `[1, heads * 512]` and [`Self::params`] the `HeadGemvParams` block of `glm5_mla.cu`.
pub(super) struct AbsorbLaunch {
    pub out: Tensor,
    params: ffi::HeadGemvParams,
}

impl AbsorbLaunch {
    pub(super) fn params(&self) -> *const std::ffi::c_void {
        std::ptr::from_ref(&self.params).cast()
    }
}

pub(super) fn absorb_launch(qp: &Tensor, w_k: &Tensor) -> Result<AbsorbLaunch> {
    let (out, params) = head_gemv_launch(qp, 0, QK_DIM, w_k)?;
    Ok(AbsorbLaunch { out, params })
}

struct AttnPlan {
    heads: usize,
    groups: usize,
    gh: usize,
    tiles_per_cta: i32,
    chunks: i32,
}

/// The rows an attention launch is planned for. The plan fixes how many tiles of a row one CTA takes, and with it the
/// order the row's partial sums merge in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AttnRows {
    /// The step's rows: more rows put more tiles on a CTA.
    Step,
    /// One row, so that every row accumulates like a single-row step.
    Single,
}

fn attn_plan(
    q_abs: &Tensor,
    cache: &LatentCache,
    sel: Option<&Tensor>,
    step: Step,
    planned: AttnRows,
) -> Result<AttnPlan> {
    cache.check(step)?;
    let rows = step.rows();
    let heads = q_abs.dim(1)?;
    if !heads_supported(heads) {
        candle_core::bail!("glm5 mla attention takes 8 or a multiple of 16 heads, got {heads}");
    }
    expect("q_abs", q_abs, DType::F16, &[rows, heads, KV_DIM])?;
    if let Some(sel) = sel {
        expect("sel", sel, DType::I32, &[rows, TOPK_POOLS])?;
    }
    let max_entries = match cache.device_past(step) {
        Some(_) => MAX_ATTN_ENTRIES,
        None => step.total().min(MAX_ATTN_ENTRIES),
    };
    let plan_rows = if cache.verify || planned == AttnRows::Single {
        1
    } else {
        rows
    };
    let gh = if heads == HALF_GROUP_HEADS
        || (heads == GROUP_HEADS && plan_rows <= HALF_GROUP_MAX_ROWS)
    {
        HALF_GROUP_HEADS
    } else {
        GROUP_HEADS
    };
    let groups = heads / gh;
    let (mut tiles_per_cta, mut chunks) = (0i32, 0i32);
    status("attention plan", unsafe {
        ffi::mistralrs_v100_glm5_mla_attn_plan(
            int(plan_rows * groups)?,
            int(max_entries)?,
            &mut tiles_per_cta,
            &mut chunks,
        )
    })?;
    Ok(AttnPlan {
        heads,
        groups,
        gh,
        tiles_per_cta,
        chunks,
    })
}

/// The f32 (max, sum, acc) state of every (row, head group, chunk) when a row runs in several chunks.
struct Partials {
    acc: Tensor,
    ml: Tensor,
}

impl Partials {
    fn new(device: &Device, rows: usize, plan: &AttnPlan) -> Result<Self> {
        let parts = rows * plan.groups * plan.chunks as usize * plan.gh;
        // Safety: every chunk writes its (max, sum), and its acc wherever that max is finite; the merges read nothing else.
        Ok(Self {
            acc: unsafe { Tensor::empty(parts * KV_DIM, DType::F32, device)? },
            ml: unsafe { Tensor::empty(parts * ML_FLOATS, DType::F32, device)? },
        })
    }
}

struct AttnArgs<'a> {
    q_abs: &'a Tensor,
    cache: &'a LatentCache,
    sel: Option<&'a Tensor>,
    step: Step,
    scale: f32,
}

fn attn_params(
    a: &AttnArgs<'_>,
    plan: &AttnPlan,
    out: Option<&Tensor>,
    lse_out: Option<&Tensor>,
    parts: Option<&Partials>,
) -> Result<ffi::AttnParams> {
    let (latent, latent_i8) = a.cache.latent_ptrs()?;
    Ok(ffi::AttnParams {
        q: aligned_ptr("q_abs", a.q_abs, VEC_ALIGN_BYTES)?,
        latent,
        latent_i8,
        sel: a.sel.map_or(Ok(0), ptr)?,
        out: out.map_or(Ok(0), |t| aligned_ptr("attention out", t, VEC_ALIGN_BYTES))?,
        part_acc: parts.map_or(Ok(0), |t| aligned_ptr("partials", &t.acc, VEC_ALIGN_BYTES))?,
        part_ml: parts.map_or(Ok(0), |t| ptr(&t.ml))?,
        past: a.cache.past_ptr(a.step)?,
        ragged: 0,
        tree_mask: 0,
        rows: int(a.step.rows())?,
        heads: int(plan.heads)?,
        groups: int(plan.groups)?,
        s: int(a.step.tokens)?,
        s_prev: int(a.step.past)?,
        cap: int(a.cache.cap)?,
        tiles_per_cta: plan.tiles_per_cta,
        chunks: plan.chunks,
        i8: i32::from(latent_i8 != 0 || a.cache.tier_table.is_some()),
        score_scale_log2: a.scale * std::f32::consts::LOG2_E,
        multi_slots: [ffi::MultiVerifyMlaSlot::EMPTY; MAX_MULTI_VERIFY_SLOTS],
        n_multi_slots: 0,
        multi_pad: a.cache.tier_max_blocks()?,
        lse_out: lse_out.map_or(Ok(0), ptr)?,
        lat_cap: int(a.cache.lat_cap)?,
        dcp_size: int(a.cache.dcp_size)?,
        dcp_rank: int(a.cache.dcp_rank)?,
        prefill_bq: prefill_bq_override(),
    })
}

/// Latent MQA attention of `q_abs [rows, heads, 512]` (q_nope absorbed into the latent, unscaled) over each row's selected
/// pools (`sel` from [`index_select`], or every complete pool when `None`) plus its incomplete pool, softmax scale `scale`.
/// Returns f16 `[rows, heads, 512]`. A verify pass is planned for one row whatever `planned` says.
pub(crate) fn attention(
    q_abs: &Tensor,
    cache: &LatentCache,
    sel: Option<&Tensor>,
    step: Step,
    scale: f32,
    planned: AttnRows,
) -> Result<Tensor> {
    let heads = q_abs.dim(1)?;
    let out = unsafe { Tensor::empty((step.rows(), heads, KV_DIM), DType::F16, q_abs.device())? };
    attention_into_with_lse(q_abs, cache, sel, step, scale, planned, &out, None)?;
    Ok(out)
}

pub(crate) fn attention_with_lse(
    q_abs: &Tensor,
    cache: &LatentCache,
    sel: Option<&Tensor>,
    step: Step,
    scale: f32,
    planned: AttnRows,
) -> Result<(Tensor, Tensor)> {
    let heads = q_abs.dim(1)?;
    let device = q_abs.device();
    let out = unsafe { Tensor::empty((step.rows(), heads, KV_DIM), DType::F16, device)? };
    let lse = unsafe { Tensor::empty((step.rows(), heads, ML_FLOATS), DType::F32, device)? };
    attention_into_with_lse(q_abs, cache, sel, step, scale, planned, &out, Some(&lse))?;
    Ok((out, lse))
}

pub(crate) fn attention_into(
    q_abs: &Tensor,
    cache: &LatentCache,
    sel: Option<&Tensor>,
    step: Step,
    scale: f32,
    planned: AttnRows,
    out: &Tensor,
) -> Result<()> {
    attention_into_with_lse(q_abs, cache, sel, step, scale, planned, out, None)
}

fn attention_into_with_lse(
    q_abs: &Tensor,
    cache: &LatentCache,
    sel: Option<&Tensor>,
    step: Step,
    scale: f32,
    planned: AttnRows,
    out: &Tensor,
    lse_out: Option<&Tensor>,
) -> Result<()> {
    let args = AttnArgs {
        q_abs,
        cache,
        sel,
        step,
        scale,
    };
    let plan = attn_plan(q_abs, cache, sel, step, planned)?;
    let device = q_abs.device();
    let rows = step.rows();
    expect(
        "attention out",
        out,
        DType::F16,
        &[rows, plan.heads, KV_DIM],
    )?;
    if let Some(lse) = lse_out {
        expect(
            "attention lse",
            lse,
            DType::F32,
            &[rows, plan.heads, ML_FLOATS],
        )?;
    }
    let parts = if plan.chunks > 1 {
        Some(Partials::new(device, rows, &plan)?)
    } else {
        None
    };
    let params = attn_params(&args, &plan, Some(out), lse_out, parts.as_ref())?;
    status("attention", unsafe {
        ffi::mistralrs_v100_glm5_mla_attn(&params, stream(device)?)
    })
}

#[cfg(test)]
pub(crate) fn attention_with_bq(
    q_abs: &Tensor,
    cache: &LatentCache,
    sel: Option<&Tensor>,
    step: Step,
    scale: f32,
    planned: AttnRows,
    bq: i32,
) -> Result<(Tensor, Tensor)> {
    let args = AttnArgs {
        q_abs,
        cache,
        sel,
        step,
        scale,
    };
    let plan = attn_plan(q_abs, cache, sel, step, planned)?;
    let device = q_abs.device();
    let rows = step.rows();
    let out = unsafe { Tensor::empty((rows, plan.heads, KV_DIM), DType::F16, device)? };
    let lse = unsafe { Tensor::empty((rows, plan.heads, ML_FLOATS), DType::F32, device)? };
    let parts = if plan.chunks > 1 {
        Some(Partials::new(device, rows, &plan)?)
    } else {
        None
    };
    let mut params = attn_params(&args, &plan, Some(&out), Some(&lse), parts.as_ref())?;
    params.prefill_bq = bq;
    status("attention with bq", unsafe {
        ffi::mistralrs_v100_glm5_mla_attn(&params, stream(device)?)
    })?;
    Ok((out, lse))
}

pub(crate) fn attention_tree(
    q_abs: &Tensor,
    cache: &LatentCache,
    sel: Option<&Tensor>,
    step: Step,
    scale: f32,
    tree_mask_u8: &Tensor,
) -> Result<Tensor> {
    if cache.dcp_size > 1 {
        candle_core::bail!("glm5 mla tree attention is not supported when DCP > 1");
    }
    let rows = step.rows();
    expect("tree_mask", tree_mask_u8, DType::U8, &[rows * 2])?;
    let args = AttnArgs {
        q_abs,
        cache,
        sel,
        step,
        scale,
    };
    let heads = q_abs.dim(1)?;
    if !heads_supported(heads) {
        candle_core::bail!("glm5 mla attention takes 8 or a multiple of 16 heads, got {heads}");
    }
    expect("q_abs", q_abs, DType::F16, &[rows, heads, KV_DIM])?;
    if let Some(sel) = sel {
        expect("sel", sel, DType::I32, &[rows, TOPK_POOLS])?;
    }
    let (gh, groups) = if heads == HALF_GROUP_HEADS {
        (HALF_GROUP_HEADS, 1)
    } else {
        (GROUP_HEADS, heads / GROUP_HEADS)
    };
    let max_entries = match cache.device_past(step) {
        Some(_) => MAX_TREE_ATTN_ENTRIES,
        None => step.total().min(MAX_TREE_ATTN_ENTRIES),
    };
    let (mut tiles_per_cta, mut chunks) = (0i32, 0i32);
    status("tree attention plan", unsafe {
        ffi::mistralrs_v100_glm5_mla_attn_plan(
            int(groups)?,
            int(max_entries)?,
            &mut tiles_per_cta,
            &mut chunks,
        )
    })?;
    let plan = AttnPlan {
        heads,
        groups,
        gh,
        tiles_per_cta,
        chunks,
    };
    let device = q_abs.device();
    let out = unsafe { Tensor::empty((rows, plan.heads, KV_DIM), DType::F16, device)? };
    let parts = if plan.chunks > 1 {
        Some(Partials::new(device, rows, &plan)?)
    } else {
        None
    };
    let mut params = attn_params(&args, &plan, Some(&out), None, parts.as_ref())?;
    params.tree_mask = aligned_ptr("tree_mask", tree_mask_u8, 2)?;
    status("tree attention", unsafe {
        ffi::mistralrs_v100_glm5_mla_attn(&params, stream(device)?)
    })?;
    Ok(out)
}

pub(crate) fn pack_sharded_topk(
    scores: &Tensor,
    local_sel: &Tensor,
    shard_world: usize,
    shard_rank: usize,
) -> Result<Tensor> {
    let (rows, stride) = scores.dims2()?;
    expect("scores", scores, DType::F32, &[rows, stride])?;
    expect("local_sel", local_sel, DType::I32, &[rows, TOPK_POOLS])?;
    let device = scores.device();
    let packed = unsafe { Tensor::empty((rows, 2 * TOPK_POOLS), DType::U32, device)? };
    status("pack sharded topk", unsafe {
        ffi::mistralrs_v100_glm5_mla_pack_sharded_topk(
            ptr(scores)?,
            ptr(local_sel)?,
            ptr(&packed)?,
            int(rows)?,
            int(stride)?,
            int(shard_world)?,
            int(shard_rank)?,
            stream(device)?,
        )
    })?;
    Ok(packed)
}

pub(crate) fn merge_sharded_topk(
    gathered: &Tensor,
    rows: usize,
    shard_world: usize,
) -> Result<Tensor> {
    expect(
        "gathered sharded topk",
        gathered,
        DType::U32,
        &[shard_world * rows, 2 * TOPK_POOLS],
    )?;
    let device = gathered.device();
    let out = unsafe { Tensor::empty((rows, TOPK_POOLS), DType::I32, device)? };
    status("merge sharded topk", unsafe {
        ffi::mistralrs_v100_glm5_mla_merge_sharded_topk(
            ptr(gathered)?,
            ptr(&out)?,
            int(rows)?,
            int(shard_world)?,
            stream(device)?,
        )
    })?;
    Ok(out)
}

pub(crate) fn index_select_sharded_local(
    qp: &Tensor,
    q_col: usize,
    w_idx: &Tensor,
    cache: &LatentCache,
    step: Step,
) -> Result<Tensor> {
    let has_device_past = cache.device_past(step).is_some();
    let launch = score_launch(qp, q_col, w_idx, cache, step)?;
    let device = qp.device();
    launch_index_score(&launch, step, has_device_past, stream(device)?)?;
    let local_sel = top_pools(&launch, step.rows(), device)?;
    pack_sharded_topk(
        &launch.scores,
        &local_sel,
        cache.kpool_shard_world,
        cache.kpool_shard_rank,
    )
}

pub(crate) fn absorb_select_sharded_local(
    qp: &Tensor,
    q_col: usize,
    w_idx: &Tensor,
    w_k: &Tensor,
    cache: &LatentCache,
    step: Step,
) -> Result<(Tensor, Tensor)> {
    let rows = step.rows();
    if rows != 1 {
        candle_core::bail!("glm5 mla fused absorb + sharded index score takes one row, got {rows}");
    }
    let heads = w_k.dim(0)?;
    let launch = score_launch(qp, q_col, w_idx, cache, step)?;
    let (q_abs, absorb) = head_gemv_launch(qp, 0, QK_DIM, w_k)?;
    let device = qp.device();
    status("absorb + sharded index score", unsafe {
        ffi::mistralrs_v100_glm5_mla_qside(&launch.params, &absorb, stream(device)?)
    })?;
    let local_sel = top_pools(&launch, rows, device)?;
    let packed = pack_sharded_topk(
        &launch.scores,
        &local_sel,
        cache.kpool_shard_world,
        cache.kpool_shard_rank,
    )?;
    Ok((q_abs.reshape((rows, heads, KV_DIM))?, packed))
}

pub(crate) fn finish_ragged(
    xp: &Tensor,
    w: &FinishWeights<'_>,
    r: RaggedLaunch<'_>,
) -> Result<Finished> {
    finish_ragged_with_shard(xp, w, r, 1, 0)
}

pub(crate) fn finish_ragged_with_shard(
    xp: &Tensor,
    w: &FinishWeights<'_>,
    r: RaggedLaunch<'_>,
    kpool_shard_world: usize,
    kpool_shard_rank: usize,
) -> Result<Finished> {
    let rows = r.batch;
    expect("xp", xp, DType::F16, &[rows, X_WIDTH])?;
    expect("q_norm", w.q_norm, DType::F32, &[Q_LORA])?;
    expect("kv_norm", w.kv_norm, DType::F32, &[KV_DIM])?;
    expect("k_norm_w", w.k_norm_w, DType::F32, &[INDEX_DIM])?;
    expect("k_norm_b", w.k_norm_b, DType::F32, &[INDEX_DIM])?;
    expect("ape", w.ape, DType::F32, &[KPOOL, INDEX_DIM])?;
    let device = xp.device();
    let q_lora = unsafe { Tensor::empty((rows, Q_LORA), DType::F16, device)? };
    let w_idx = unsafe { Tensor::empty((rows, INDEX_HEADS), DType::F32, device)? };
    let params = ffi::FinishParams {
        x: ptr(xp)?,
        q_norm: ptr(w.q_norm)?,
        kv_norm: ptr(w.kv_norm)?,
        k_norm_w: ptr(w.k_norm_w)?,
        k_norm_b: ptr(w.k_norm_b)?,
        ape: ptr(w.ape)?,
        q_lora: ptr(&q_lora)?,
        latent: 0,
        latent_i8: 0,
        kpool: 0,
        ring: 0,
        scratch: 0,
        w_out: ptr(&w_idx)?,
        past: 0,
        ragged: r.ptr()?,
        x_ld: int(X_WIDTH)?,
        rows: int(rows)?,
        s: 1,
        s_prev: 0,
        cap: 0,
        rms_eps: w.rms_eps,
        ln_eps: w.ln_eps,
        w_scale: w.w_scale,
        multi_slots: [ffi::MultiVerifyMlaSlot::EMPTY; MAX_MULTI_VERIFY_SLOTS],
        n_multi_slots: 0,
        multi_max_pools: 0,
        lat_cap: 0,
        dcp_size: int(r.dcp_size.max(1))?,
        dcp_rank: int(r.dcp_rank)?,
        dcp_pad: 0,
        kpool_shard_world: int(kpool_shard_world.max(1))?,
        kpool_shard_rank: int(kpool_shard_rank)?,
    };
    status("ragged finish", unsafe {
        ffi::mistralrs_v100_glm5_mla_finish(&params, stream(device)?)
    })?;
    Ok(Finished { q_lora, w_idx })
}

pub(crate) fn index_select_ragged(
    qp: &Tensor,
    q_col: usize,
    w_idx: &Tensor,
    r: RaggedLaunch<'_>,
) -> Result<Tensor> {
    let (launch, local_sel) = index_select_ragged_inner(qp, q_col, w_idx, r, 1, 0)?;
    let _ = launch;
    Ok(local_sel)
}

pub(crate) fn index_select_ragged_sharded_local(
    qp: &Tensor,
    q_col: usize,
    w_idx: &Tensor,
    r: RaggedLaunch<'_>,
    shard_world: usize,
    shard_rank: usize,
) -> Result<Tensor> {
    let (launch, local_sel) =
        index_select_ragged_inner(qp, q_col, w_idx, r, shard_world, shard_rank)?;
    pack_sharded_topk(&launch.scores, &local_sel, shard_world, shard_rank)
}

fn index_select_ragged_inner(
    qp: &Tensor,
    q_col: usize,
    w_idx: &Tensor,
    r: RaggedLaunch<'_>,
    kpool_shard_world: usize,
    kpool_shard_rank: usize,
) -> Result<(ScoreLaunch, Tensor)> {
    let rows = r.batch;
    let step = r.step();
    let (qp_rows, width) = qp.dims2()?;
    if qp.dtype() != DType::F16
        || !qp.is_contiguous()
        || qp_rows != rows
        || q_col + INDEX_HEADS * INDEX_DIM > width
        || !(q_col * F16_BYTES).is_multiple_of(VEC_ALIGN_BYTES as usize)
        || !(width * F16_BYTES).is_multiple_of(VEC_ALIGN_BYTES as usize)
    {
        candle_core::bail!(
            "glm5 mla ragged index queries: {:?} {:?} at column {q_col} do not fit {rows} rows",
            qp.dtype(),
            qp.dims()
        );
    }
    expect("w_idx", w_idx, DType::F32, &[rows, INDEX_HEADS])?;
    let device = qp.device();
    let base_stride = match (r.graph, DecodeBucket::of(step)) {
        (true, DecodeBucket::Sparse { stride }) => stride,
        _ => (step.total() / KPOOL).max(1).div_ceil(SCORE_STRIDE_ALIGN) * SCORE_STRIDE_ALIGN,
    };
    let world = kpool_shard_world.max(1);
    let stride = if world > 1 {
        base_stride
            .div_ceil(world)
            .max(1)
            .div_ceil(SCORE_STRIDE_ALIGN)
            * SCORE_STRIDE_ALIGN
    } else {
        base_stride
    };
    let scores = unsafe { Tensor::empty((rows, stride), DType::F32, device)? };
    let lengths = unsafe { Tensor::empty(rows, DType::I32, device)? };
    let launch = ScoreLaunch {
        params: ffi::ScoreParams {
            iq: aligned_ptr("qp", qp, VEC_ALIGN_BYTES)? + (q_col * F16_BYTES) as u64,
            w: ptr(w_idx)?,
            kpool: 0,
            scores: ptr(&scores)?,
            lengths: ptr(&lengths)?,
            past: 0,
            ragged: r.ptr()?,
            iq_ld: int(width)?,
            rows: int(rows)?,
            s: 1,
            s_prev: 0,
            cap_pools: 0,
            stride: int(stride)?,
            group: 1,
            tree_mode: 0,
            multi_slots: [ffi::MultiVerifyMlaSlot::EMPTY; MAX_MULTI_VERIFY_SLOTS],
            n_multi_slots: 0,
            multi_pad: 0,
            kpool_shard_world: int(world)?,
            kpool_shard_rank: int(kpool_shard_rank)?,
        },
        scores,
        lengths,
        stride,
    };
    status("ragged index score", unsafe {
        ffi::mistralrs_v100_glm5_mla_index_score(&launch.params, stream(device)?)
    })?;
    let sel = top_pools(&launch, rows, device)?;
    Ok((launch, sel))
}

pub(crate) fn attention_ragged(
    q_abs: &Tensor,
    sel: Option<&Tensor>,
    r: RaggedLaunch<'_>,
    scale: f32,
) -> Result<Tensor> {
    let (out, _) = attention_ragged_inner(q_abs, sel, r, scale, false)?;
    Ok(out)
}

pub(crate) fn attention_ragged_with_lse(
    q_abs: &Tensor,
    sel: Option<&Tensor>,
    r: RaggedLaunch<'_>,
    scale: f32,
) -> Result<(Tensor, Tensor)> {
    let (out, lse) = attention_ragged_inner(q_abs, sel, r, scale, true)?;
    Ok((out, lse.expect("lse requested")))
}

fn attention_ragged_inner(
    q_abs: &Tensor,
    sel: Option<&Tensor>,
    r: RaggedLaunch<'_>,
    scale: f32,
    want_lse: bool,
) -> Result<(Tensor, Option<Tensor>)> {
    let rows = r.batch;
    let step = r.step();
    let heads = q_abs.dim(1)?;
    if !heads_supported(heads) {
        candle_core::bail!("glm5 mla attention takes 8 or a multiple of 16 heads, got {heads}");
    }
    expect("q_abs", q_abs, DType::F16, &[rows, heads, KV_DIM])?;
    if let Some(sel) = sel {
        expect("sel", sel, DType::I32, &[rows, TOPK_POOLS])?;
    }
    let gh = if heads == HALF_GROUP_HEADS || (heads == GROUP_HEADS && rows <= HALF_GROUP_MAX_ROWS) {
        HALF_GROUP_HEADS
    } else {
        GROUP_HEADS
    };
    let groups = heads / gh;
    let max_entries = if r.graph {
        MAX_ATTN_ENTRIES
    } else {
        step.total().min(MAX_ATTN_ENTRIES)
    };
    let (mut tiles_per_cta, mut chunks) = (0i32, 0i32);
    status("ragged attention plan", unsafe {
        ffi::mistralrs_v100_glm5_mla_attn_plan(
            int(rows * groups)?,
            int(max_entries)?,
            &mut tiles_per_cta,
            &mut chunks,
        )
    })?;
    let plan = AttnPlan {
        heads,
        groups,
        gh,
        tiles_per_cta,
        chunks,
    };
    let device = q_abs.device();
    let out = unsafe { Tensor::empty((rows, heads, KV_DIM), DType::F16, device)? };
    let lse = if want_lse {
        Some(unsafe { Tensor::empty((rows, heads, ML_FLOATS), DType::F32, device)? })
    } else {
        None
    };
    let parts = if chunks > 1 {
        Some(Partials::new(device, rows, &plan)?)
    } else {
        None
    };
    let params = ffi::AttnParams {
        q: aligned_ptr("q_abs", q_abs, VEC_ALIGN_BYTES)?,
        latent: 0,
        latent_i8: 0,
        sel: sel.map_or(Ok(0), ptr)?,
        out: aligned_ptr("attention out", &out, VEC_ALIGN_BYTES)?,
        part_acc: parts
            .as_ref()
            .map_or(Ok(0), |t| aligned_ptr("partials", &t.acc, VEC_ALIGN_BYTES))?,
        part_ml: parts.as_ref().map_or(Ok(0), |t| ptr(&t.ml))?,
        past: 0,
        ragged: r.ptr()?,
        tree_mask: 0,
        rows: int(rows)?,
        heads: int(heads)?,
        groups: int(groups)?,
        s: 1,
        s_prev: 0,
        cap: 0,
        tiles_per_cta,
        chunks,
        i8: i32::from(r.format == LatentFormat::I8G64),
        score_scale_log2: scale * std::f32::consts::LOG2_E,
        multi_slots: [ffi::MultiVerifyMlaSlot::EMPTY; MAX_MULTI_VERIFY_SLOTS],
        n_multi_slots: 0,
        multi_pad: 0,
        lse_out: lse.as_ref().map_or(Ok(0), ptr)?,
        lat_cap: 0,
        dcp_size: int(r.dcp_size.max(1))?,
        dcp_rank: int(r.dcp_rank)?,
        prefill_bq: 0,
    };
    status("ragged attention", unsafe {
        ffi::mistralrs_v100_glm5_mla_attn(&params, stream(device)?)
    })?;
    Ok((out, lse))
}

#[derive(Clone, Copy)]
pub(crate) struct MultiVerifySlot<'a> {
    pub cache: &'a LatentCache,
    pub step: Step,
    pub row_offset: usize,
}

fn build_multi_verify_slots(
    slots: &[MultiVerifySlot<'_>],
    total_rows: usize,
) -> Result<(
    [ffi::MultiVerifyMlaSlot; MAX_MULTI_VERIFY_SLOTS],
    usize,
    usize,
    usize,
)> {
    if !(1..=MAX_MULTI_VERIFY_SLOTS).contains(&slots.len()) {
        candle_core::bail!(
            "glm5 mla multi verify takes 1..={MAX_MULTI_VERIFY_SLOTS} slots, got {}",
            slots.len()
        );
    }
    let dcp_size = slots[0].cache.dcp_size;
    let dcp_rank = slots[0].cache.dcp_rank;
    let mut out = [ffi::MultiVerifyMlaSlot::EMPTY; MAX_MULTI_VERIFY_SLOTS];
    let mut cursor = 0usize;
    let mut max_pools = 0usize;
    for (i, sl) in slots.iter().enumerate() {
        if !sl.cache.verify
            || sl.step.batch != 1
            || sl.step.tokens == 0
            || sl.step.tokens > MAX_VERIFY_ROWS
            || sl.row_offset != cursor
            || sl.cache.dcp_size != dcp_size
            || sl.cache.dcp_rank != dcp_rank
        {
            candle_core::bail!(
                "glm5 mla multi verify slot {i} invalid: offset={} expected={cursor} step={:?}",
                sl.row_offset,
                sl.step
            );
        }
        sl.cache.check(sl.step)?;
        let (latent, latent_i8) = sl.cache.latent_ptrs()?;
        out[i] = ffi::MultiVerifyMlaSlot {
            latent,
            latent_i8,
            kpool: aligned_ptr("kpool", &sl.cache.kpool, VEC_ALIGN_BYTES)?,
            ring: ptr(&sl.cache.ring)?,
            scratch: ptr(&sl.cache.verify_rows)?,
            past: sl.cache.past_ptr(sl.step)?,
            row_offset: int(sl.row_offset)?,
            rows: int(sl.step.tokens)?,
            s_prev: int(sl.step.past)?,
            cap: int(sl.cache.cap)?,
            lat_cap: int(sl.cache.lat_cap)?,
            pad0: sl.cache.tier_max_blocks()?,
        };
        cursor += sl.step.tokens;
        max_pools = max_pools.max(sl.step.tokens.div_ceil(KPOOL));
    }
    if cursor != total_rows {
        candle_core::bail!(
            "glm5 mla multi verify slots cover {cursor} rows, expected {total_rows}"
        );
    }
    Ok((out, max_pools.max(1), dcp_size, dcp_rank))
}

pub(crate) fn finish_multi_verify(
    xp: &Tensor,
    w: &FinishWeights<'_>,
    slots: &[MultiVerifySlot<'_>],
) -> Result<Finished> {
    let total_rows = xp.dim(0)?;
    expect("xp", xp, DType::F16, &[total_rows, X_WIDTH])?;
    expect("q_norm", w.q_norm, DType::F32, &[Q_LORA])?;
    expect("kv_norm", w.kv_norm, DType::F32, &[KV_DIM])?;
    expect("k_norm_w", w.k_norm_w, DType::F32, &[INDEX_DIM])?;
    expect("k_norm_b", w.k_norm_b, DType::F32, &[INDEX_DIM])?;
    expect("ape", w.ape, DType::F32, &[KPOOL, INDEX_DIM])?;
    let (multi_slots, max_pools, dcp_size, dcp_rank) = build_multi_verify_slots(slots, total_rows)?;
    let device = xp.device();
    // Safety: finish_kernel writes every row of `q_lora` and `w_idx`.
    let q_lora = unsafe { Tensor::empty((total_rows, Q_LORA), DType::F16, device)? };
    let w_idx = unsafe { Tensor::empty((total_rows, INDEX_HEADS), DType::F32, device)? };
    let shard_world = slots[0].cache.kpool_shard_world;
    let shard_rank = slots[0].cache.kpool_shard_rank;
    for sl in &slots[1..] {
        if sl.cache.kpool_shard_world != shard_world || sl.cache.kpool_shard_rank != shard_rank {
            candle_core::bail!("glm5 mla multi verify slots must share kpool shard geometry");
        }
    }
    let params = ffi::FinishParams {
        x: ptr(xp)?,
        q_norm: ptr(w.q_norm)?,
        kv_norm: ptr(w.kv_norm)?,
        k_norm_w: ptr(w.k_norm_w)?,
        k_norm_b: ptr(w.k_norm_b)?,
        ape: ptr(w.ape)?,
        q_lora: ptr(&q_lora)?,
        latent: 0,
        latent_i8: 0,
        kpool: 0,
        ring: 0,
        scratch: 0,
        w_out: ptr(&w_idx)?,
        past: 0,
        ragged: 0,
        x_ld: int(X_WIDTH)?,
        rows: int(total_rows)?,
        s: 1,
        s_prev: 0,
        cap: 0,
        rms_eps: w.rms_eps,
        ln_eps: w.ln_eps,
        w_scale: w.w_scale,
        multi_slots,
        n_multi_slots: int(slots.len())?,
        multi_max_pools: int(max_pools)?,
        lat_cap: 0,
        dcp_size: int(dcp_size)?,
        dcp_rank: int(dcp_rank)?,
        dcp_pad: 0,
        kpool_shard_world: int(shard_world)?,
        kpool_shard_rank: int(shard_rank)?,
    };
    status("finish multi verify", unsafe {
        ffi::mistralrs_v100_glm5_mla_finish_multi_verify(&params, stream(device)?)
    })?;
    #[cfg(test)]
    for sl in slots {
        fake_quantize(sl.cache, sl.step)?;
    }
    Ok(Finished { q_lora, w_idx })
}

pub(crate) fn index_select_multi_verify(
    qp: &Tensor,
    q_col: usize,
    w_idx: &Tensor,
    slots: &[MultiVerifySlot<'_>],
) -> Result<Tensor> {
    let (_launch, sel) = index_select_multi_verify_inner(qp, q_col, w_idx, slots)?;
    Ok(sel)
}

pub(crate) fn index_select_multi_verify_sharded_local(
    qp: &Tensor,
    q_col: usize,
    w_idx: &Tensor,
    slots: &[MultiVerifySlot<'_>],
) -> Result<Tensor> {
    let shard_world = slots[0].cache.kpool_shard_world;
    let shard_rank = slots[0].cache.kpool_shard_rank;
    let (launch, local_sel) = index_select_multi_verify_inner(qp, q_col, w_idx, slots)?;
    pack_sharded_topk(&launch.scores, &local_sel, shard_world, shard_rank)
}

fn index_select_multi_verify_inner(
    qp: &Tensor,
    q_col: usize,
    w_idx: &Tensor,
    slots: &[MultiVerifySlot<'_>],
) -> Result<(ScoreLaunch, Tensor)> {
    let total_rows = qp.dim(0)?;
    let width = validate_qp(qp, q_col, total_rows)?;
    expect("w_idx", w_idx, DType::F32, &[total_rows, INDEX_HEADS])?;
    let (multi_slots, _, _, _) = build_multi_verify_slots(slots, total_rows)?;
    let shard_world = slots[0].cache.kpool_shard_world;
    let shard_rank = slots[0].cache.kpool_shard_rank;
    for sl in &slots[1..] {
        if sl.cache.kpool_shard_world != shard_world || sl.cache.kpool_shard_rank != shard_rank {
            candle_core::bail!("glm5 mla multi verify slots must share kpool shard geometry");
        }
    }
    let mut max_stride = SCORE_STRIDE_ALIGN;
    let mut slot_rows = [0usize; MAX_MULTI_VERIFY_SLOTS];
    for (i, sl) in slots.iter().enumerate() {
        max_stride = max_stride.max(ScoreShape::of(sl.cache, sl.step).stride);
        slot_rows[i] = sl.step.tokens;
    }
    let group = super::glm5_mla_tier::multi_verify_index_group(&slot_rows[..slots.len()]);
    let device = qp.device();
    // Safety: score kernel writes visible pools + lengths; topk reads only `< lengths[row]`.
    let scores = unsafe { Tensor::empty((total_rows, max_stride), DType::F32, device)? };
    let lengths = unsafe { Tensor::empty(total_rows, DType::I32, device)? };
    let launch = ScoreLaunch {
        params: ffi::ScoreParams {
            iq: aligned_ptr("qp", qp, VEC_ALIGN_BYTES)? + (q_col * F16_BYTES) as u64,
            w: ptr(w_idx)?,
            kpool: 0,
            scores: ptr(&scores)?,
            lengths: ptr(&lengths)?,
            past: 0,
            ragged: 0,
            iq_ld: int(width)?,
            rows: int(total_rows)?,
            s: 1,
            s_prev: 0,
            cap_pools: 0,
            stride: int(max_stride)?,
            group: int(group)?,
            tree_mode: 0,
            multi_slots,
            n_multi_slots: int(slots.len())?,
            multi_pad: 0,
            kpool_shard_world: int(shard_world)?,
            kpool_shard_rank: int(shard_rank)?,
        },
        scores,
        lengths,
        stride: max_stride,
    };
    status("multi verify index score", unsafe {
        ffi::mistralrs_v100_glm5_mla_index_score(&launch.params, stream(device)?)
    })?;
    let sel = top_pools(&launch, total_rows, device)?;
    Ok((launch, sel))
}

pub(crate) fn attention_multi_verify(
    q_abs: &Tensor,
    slots: &[MultiVerifySlot<'_>],
    sel: Option<&Tensor>,
    scale: f32,
    planned: AttnRows,
) -> Result<Tensor> {
    let (out, _) = attention_multi_verify_inner(q_abs, slots, sel, scale, planned, false)?;
    Ok(out)
}

pub(crate) fn attention_multi_verify_with_lse(
    q_abs: &Tensor,
    slots: &[MultiVerifySlot<'_>],
    sel: Option<&Tensor>,
    scale: f32,
    planned: AttnRows,
) -> Result<(Tensor, Tensor)> {
    let (out, lse) = attention_multi_verify_inner(q_abs, slots, sel, scale, planned, true)?;
    Ok((out, lse.expect("lse requested")))
}

fn attention_multi_verify_inner(
    q_abs: &Tensor,
    slots: &[MultiVerifySlot<'_>],
    sel: Option<&Tensor>,
    scale: f32,
    planned: AttnRows,
    want_lse: bool,
) -> Result<(Tensor, Option<Tensor>)> {
    let total_rows = q_abs.dim(0)?;
    let heads = q_abs.dim(1)?;
    if !heads_supported(heads) {
        candle_core::bail!("glm5 mla attention takes 8 or a multiple of 16 heads, got {heads}");
    }
    expect("q_abs", q_abs, DType::F16, &[total_rows, heads, KV_DIM])?;
    if let Some(sel) = sel {
        expect("sel", sel, DType::I32, &[total_rows, TOPK_POOLS])?;
    }
    let first_fmt = slots.first().map(|s| s.cache.format);
    let same_format = first_fmt.is_some_and(|f| slots.iter().all(|s| s.cache.format == f));
    let device = q_abs.device();
    // Safety: attention writes every output element.
    let out = unsafe { Tensor::empty((total_rows, heads, KV_DIM), DType::F16, device)? };
    let lse = if want_lse {
        Some(unsafe { Tensor::empty((total_rows, heads, ML_FLOATS), DType::F32, device)? })
    } else {
        None
    };
    if !same_format {
        for sl in slots {
            let q_b = q_abs.narrow(0, sl.row_offset, sl.step.tokens)?;
            let sel_b = sel
                .map(|s| s.narrow(0, sl.row_offset, sl.step.tokens))
                .transpose()?;
            let out_b = out.narrow(0, sl.row_offset, sl.step.tokens)?;
            let lse_b = lse
                .as_ref()
                .map(|l| l.narrow(0, sl.row_offset, sl.step.tokens))
                .transpose()?;
            attention_into_with_lse(
                &q_b,
                sl.cache,
                sel_b.as_ref(),
                sl.step,
                scale,
                planned,
                &out_b,
                lse_b.as_ref(),
            )?;
        }
        return Ok((out, lse));
    }
    let (multi_slots, _, dcp_size, dcp_rank) = build_multi_verify_slots(slots, total_rows)?;
    let any_device_past = slots
        .iter()
        .any(|sl| sl.cache.device_past(sl.step).is_some());
    let max_entries = if any_device_past {
        MAX_ATTN_ENTRIES
    } else {
        slots
            .iter()
            .map(|sl| sl.step.total().min(MAX_ATTN_ENTRIES))
            .max()
            .unwrap_or(1)
    };
    let plan_rows = if planned == AttnRows::Single {
        1
    } else {
        total_rows
    };
    let gh = if heads == HALF_GROUP_HEADS
        || (heads == GROUP_HEADS && plan_rows <= HALF_GROUP_MAX_ROWS)
    {
        HALF_GROUP_HEADS
    } else {
        GROUP_HEADS
    };
    let groups = heads / gh;
    let (mut tiles_per_cta, mut chunks) = (0i32, 0i32);
    status("multi verify attention plan", unsafe {
        ffi::mistralrs_v100_glm5_mla_attn_plan(
            int(plan_rows * groups)?,
            int(max_entries)?,
            &mut tiles_per_cta,
            &mut chunks,
        )
    })?;
    let plan = AttnPlan {
        heads,
        groups,
        gh,
        tiles_per_cta,
        chunks,
    };
    let parts = if chunks > 1 {
        Some(Partials::new(device, total_rows, &plan)?)
    } else {
        None
    };
    let params = ffi::AttnParams {
        q: aligned_ptr("q_abs", q_abs, VEC_ALIGN_BYTES)?,
        latent: 0,
        latent_i8: 0,
        sel: sel.map_or(Ok(0), ptr)?,
        out: aligned_ptr("attention out", &out, VEC_ALIGN_BYTES)?,
        part_acc: parts
            .as_ref()
            .map_or(Ok(0), |t| aligned_ptr("partials", &t.acc, VEC_ALIGN_BYTES))?,
        part_ml: parts.as_ref().map_or(Ok(0), |t| ptr(&t.ml))?,
        past: 0,
        ragged: 0,
        tree_mask: 0,
        rows: int(total_rows)?,
        heads: int(heads)?,
        groups: int(groups)?,
        s: 1,
        s_prev: 0,
        cap: 0,
        tiles_per_cta,
        chunks,
        i8: i32::from(first_fmt == Some(LatentFormat::I8G64)),
        score_scale_log2: scale * std::f32::consts::LOG2_E,
        multi_slots,
        n_multi_slots: int(slots.len())?,
        multi_pad: 0,
        lse_out: lse.as_ref().map_or(Ok(0), ptr)?,
        lat_cap: 0,
        dcp_size: int(dcp_size)?,
        dcp_rank: int(dcp_rank)?,
        prefill_bq: 0,
    };
    status("multi verify attention", unsafe {
        ffi::mistralrs_v100_glm5_mla_attn(&params, stream(device)?)
    })?;
    Ok((out, lse))
}

fn head_gemv_launch(
    x: &Tensor,
    x_col: usize,
    x_head_stride: usize,
    w: &Tensor,
) -> Result<(Tensor, ffi::HeadGemvParams)> {
    let (tokens, width) = x.dims2()?;
    let (heads, n, k) = w.dims3()?;
    if x.dtype() != DType::F16
        || w.dtype() != DType::F16
        || !x.is_contiguous()
        || !w.is_contiguous()
        || tokens == 0
        || tokens > GEMV_MAX_TOKENS
        || !HEAD_GEMV_K.contains(&k)
        || heads == 0
        || x_col + (heads - 1) * x_head_stride + k > width
        || !(x_col * F16_BYTES).is_multiple_of(VEC_ALIGN_BYTES as usize)
        || !(x_head_stride * F16_BYTES).is_multiple_of(VEC_ALIGN_BYTES as usize)
        || !(width * F16_BYTES).is_multiple_of(VEC_ALIGN_BYTES as usize)
    {
        candle_core::bail!(
            "glm5 mla head GEMV cannot take x {:?} {:?} (column {x_col}, head stride {x_head_stride}) and w {:?} {:?}",
            x.dtype(),
            x.dims(),
            w.dtype(),
            w.dims()
        );
    }
    // Safety: the kernel writes every output element.
    let y = unsafe { Tensor::empty((tokens, heads * n), DType::F16, x.device())? };
    let params = ffi::HeadGemvParams {
        x: aligned_ptr("gemv x", x, VEC_ALIGN_BYTES)? + (x_col * F16_BYTES) as u64,
        w: aligned_ptr("gemv w", w, VEC_ALIGN_BYTES)?,
        y: ptr(&y)?,
        x_ld: int(width)?,
        x_hs: int(x_head_stride)?,
        y_ld: int(heads * n)?,
        heads: int(heads)?,
        n: int(n)?,
        k: int(k)?,
        tokens: int(tokens)?,
    };
    Ok((y, params))
}

/// `y[t][h * n + j] = w[h][j] . x[t][x_col + h * x_head_stride ..][..k]` for `x [tokens, width]` f16 with at most
/// [`GEMV_MAX_TOKENS`] rows and `w [heads, n, k]` f16, k 256 or 512. Returns f16 `[tokens, heads * n]`.
pub(crate) fn head_gemv(
    x: &Tensor,
    x_col: usize,
    x_head_stride: usize,
    w: &Tensor,
) -> Result<Tensor> {
    let (y, params) = head_gemv_launch(x, x_col, x_head_stride, w)?;
    status("head GEMV", unsafe {
        ffi::mistralrs_v100_glm5_mla_head_gemv(&params, stream(x.device())?)
    })?;
    Ok(y)
}

const F32_BYTES: usize = 4;
#[cfg(all(feature = "nccl", unix))]
const DCP_TASK_SLOTS: usize = 64;
#[cfg(feature = "nccl")]
const DCP_WORLD_TP8: usize = 8;
#[cfg(feature = "nccl")]
const DCP_ISLAND_LANES: usize = 4;
#[cfg(feature = "nccl")]
const DCP_RECORD_BYTES: usize = 24;
#[cfg(all(feature = "nccl", unix))]
const DCP_PAGE_BYTES: usize = 4096;

struct DcpInProcHost {
    id: u64,
    host_ptr: *mut c_void,
    context: Arc<candle_core::cuda_backend::cudarc::driver::CudaContext>,
}

unsafe impl Send for DcpInProcHost {}
unsafe impl Sync for DcpInProcHost {}

impl DcpInProcHost {
    fn alloc(device: &Device) -> Result<Arc<Self>> {
        static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let ctx = device.as_cuda_device()?.cuda_stream().context().clone();
        ctx.bind_to_thread().map_err(candle_core::Error::wrap)?;
        let bytes = unsafe { ffi::mistralrs_v100_glm5_mla_dcp_bridge_bytes() };
        let mut host_ptr: *mut c_void = std::ptr::null_mut();
        status("dcp host alloc", unsafe {
            ffi::mistralrs_v100_glm5_mla_dcp_host_alloc(
                bytes,
                1,
                &mut host_ptr,
                std::ptr::null_mut(),
            )
        })?;
        let id = NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let arc = Arc::new(Self {
            id,
            host_ptr,
            context: ctx,
        });
        dcp_inproc_registry()
            .lock()
            .expect("dcp inproc registry poisoned")
            .insert(id, Arc::downgrade(&arc));
        Ok(arc)
    }

    #[cfg(feature = "nccl")]
    fn find(id: u64) -> Option<Arc<Self>> {
        dcp_inproc_registry().lock().ok()?.get(&id)?.upgrade()
    }

    fn dev_ptr(&self, device: &Device) -> Result<*mut c_void> {
        let ctx = device.as_cuda_device()?.cuda_stream().context().clone();
        ctx.bind_to_thread().map_err(candle_core::Error::wrap)?;
        let mut dev_ptr: *mut c_void = std::ptr::null_mut();
        status("dcp host dev ptr", unsafe {
            ffi::mistralrs_v100_glm5_mla_dcp_host_dev_ptr(self.host_ptr, &mut dev_ptr)
        })?;
        Ok(dev_ptr)
    }
}

impl Drop for DcpInProcHost {
    fn drop(&mut self) {
        if let Ok(mut reg) = dcp_inproc_registry().lock() {
            reg.remove(&self.id);
        }
        let _ = self.context.bind_to_thread();
        unsafe {
            let _ = ffi::mistralrs_v100_glm5_mla_dcp_host_free(self.host_ptr);
        }
    }
}

fn dcp_inproc_registry(
) -> &'static Mutex<std::collections::HashMap<u64, std::sync::Weak<DcpInProcHost>>> {
    static REG: std::sync::OnceLock<
        Mutex<std::collections::HashMap<u64, std::sync::Weak<DcpInProcHost>>>,
    > = std::sync::OnceLock::new();
    REG.get_or_init(Default::default)
}

struct DcpScratchBuf {
    dev_ptr: *mut c_void,
    context: Arc<candle_core::cuda_backend::cudarc::driver::CudaContext>,
}

unsafe impl Send for DcpScratchBuf {}
unsafe impl Sync for DcpScratchBuf {}

impl DcpScratchBuf {
    fn alloc(device: &Device) -> Result<Self> {
        let ctx = device.as_cuda_device()?.cuda_stream().context().clone();
        ctx.bind_to_thread().map_err(candle_core::Error::wrap)?;
        let mut dev_ptr: *mut c_void = std::ptr::null_mut();
        status("dcp scratch alloc", unsafe {
            ffi::mistralrs_v100_glm5_mla_dcp_scratch_alloc(&mut dev_ptr)
        })?;
        Ok(Self {
            dev_ptr,
            context: ctx,
        })
    }
}

impl Drop for DcpScratchBuf {
    fn drop(&mut self) {
        let _ = self.context.bind_to_thread();
        unsafe {
            let _ = ffi::mistralrs_v100_glm5_mla_dcp_scratch_free(self.dev_ptr);
        }
    }
}

#[cfg(all(feature = "nccl", unix))]
struct DcpShmRegion {
    ptr: *mut c_void,
    len: usize,
    dev_ptr: Option<*mut c_void>,
    context: Arc<candle_core::cuda_backend::cudarc::driver::CudaContext>,
}

#[cfg(all(feature = "nccl", unix))]
unsafe impl Send for DcpShmRegion {}
#[cfg(all(feature = "nccl", unix))]
unsafe impl Sync for DcpShmRegion {}

#[cfg(all(feature = "nccl", unix))]
impl Drop for DcpShmRegion {
    fn drop(&mut self) {
        if self.dev_ptr.is_some() {
            let _ = self.context.bind_to_thread();
            unsafe {
                let _ =
                    candle_core::cuda_backend::cudarc::driver::sys::cuMemHostUnregister(self.ptr);
            }
        }
        unsafe {
            let _ = libc::munmap(self.ptr, self.len);
        }
    }
}

#[cfg(all(feature = "nccl", unix))]
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct DcpTaskBuf([u64; 8]);

#[cfg(all(feature = "nccl", unix))]
struct DcpShmDmaState {
    shm: DcpShmRegion,
    tx_host: *mut c_void,
    rx_host: *mut c_void,
    d2h_event: *mut c_void,
    v_remote: Tensor,
    lse_remote: Tensor,
    tasks: Mutex<(Box<[DcpTaskBuf; DCP_TASK_SLOTS]>, Box<u32>, usize)>,
    context: Arc<candle_core::cuda_backend::cudarc::driver::CudaContext>,
}

#[cfg(all(feature = "nccl", unix))]
unsafe impl Send for DcpShmDmaState {}
#[cfg(all(feature = "nccl", unix))]
unsafe impl Sync for DcpShmDmaState {}

#[cfg(all(feature = "nccl", unix))]
impl Drop for DcpShmDmaState {
    fn drop(&mut self) {
        let _ = self.context.bind_to_thread();
        unsafe {
            let _ = ffi::mistralrs_v100_glm5_mla_dcp_event_destroy(self.d2h_event);
            let _ = ffi::mistralrs_v100_glm5_mla_dcp_host_free(self.tx_host);
            let _ = ffi::mistralrs_v100_glm5_mla_dcp_host_free(self.rx_host);
        }
    }
}

enum DcpTransport {
    MappedBridge {
        _inproc: Option<Arc<DcpInProcHost>>,
        #[cfg(all(feature = "nccl", unix))]
        _shm: Option<DcpShmRegion>,
        bridge_dev: *mut c_void,
        scratch: DcpScratchBuf,
    },
    #[cfg(all(feature = "nccl", unix))]
    ShmDma(DcpShmDmaState),
}

unsafe impl Send for DcpTransport {}
unsafe impl Sync for DcpTransport {}

/// Cross-island `(r, r ^ 4)` exchange and exact base-2 LSE merge for `DCP=2` MLA.
pub(crate) struct DcpPairComm {
    island: usize,
    max_rows: usize,
    transport: DcpTransport,
}

#[cfg(feature = "nccl")]
struct CachedDcpComm {
    comm: std::sync::Weak<mistralrs_quant::Comm>,
    ordinal: usize,
    pair: Option<Arc<DcpPairComm>>,
}

#[cfg(feature = "nccl")]
static DCP_COMM_CACHE: std::sync::OnceLock<Mutex<Vec<CachedDcpComm>>> = std::sync::OnceLock::new();

impl DcpPairComm {
    pub(crate) fn dcp_rank(&self) -> usize {
        self.island
    }

    pub(crate) fn new_inproc_pair(dev0: &Device, dev1: &Device) -> Result<(Arc<Self>, Arc<Self>)> {
        let host = DcpInProcHost::alloc(dev0)?;
        let b0 = host.dev_ptr(dev0)?;
        let b1 = host.dev_ptr(dev1)?;
        let s0 = DcpScratchBuf::alloc(dev0)?;
        let s1 = DcpScratchBuf::alloc(dev1)?;
        let max_rows = unsafe { ffi::mistralrs_v100_glm5_mla_dcp_max_rows() };
        let p0 = Arc::new(Self {
            island: 0,
            max_rows,
            transport: DcpTransport::MappedBridge {
                _inproc: Some(Arc::clone(&host)),
                #[cfg(all(feature = "nccl", unix))]
                _shm: None,
                bridge_dev: b0,
                scratch: s0,
            },
        });
        let p1 = Arc::new(Self {
            island: 1,
            max_rows,
            transport: DcpTransport::MappedBridge {
                _inproc: Some(host),
                #[cfg(all(feature = "nccl", unix))]
                _shm: None,
                bridge_dev: b1,
                scratch: s1,
            },
        });
        Ok((p0, p1))
    }

    pub(crate) fn for_comm(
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
            if !crate::v100::enabled() || !device.is_cuda() || comm.world_size() != DCP_WORLD_TP8 {
                return Ok(None);
            }
            let mistralrs_quant::Comm::Nccl(nccl_comm) = comm.as_ref() else {
                return Ok(None);
            };
            let cuda = device.as_cuda_device()?;
            let ordinal = cuda.cuda_stream().context().ordinal();
            let cache = DCP_COMM_CACHE.get_or_init(|| Mutex::new(Vec::new()));
            {
                let mut entries = cache.lock().expect("dcp comm cache poisoned");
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
                let mut entries = cache.lock().expect("dcp comm cache poisoned");
                entries.push(CachedDcpComm {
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
        record: &[u8; DCP_RECORD_BYTES],
    ) -> Result<Vec<[u8; DCP_RECORD_BYTES]>> {
        let s = device.as_cuda_device()?.cuda_stream();
        let send = s
            .clone_htod(record.as_slice())
            .map_err(candle_core::Error::wrap)?;
        let mut recv = s
            .alloc_zeros::<u8>(DCP_RECORD_BYTES * comm.world_size())
            .map_err(candle_core::Error::wrap)?;
        comm.all_gather(&send, &mut recv)
            .map_err(|e| candle_core::Error::debug(e.0))?;
        let all = s.clone_dtoh(&recv).map_err(candle_core::Error::wrap)?;
        Ok(all
            .chunks_exact(DCP_RECORD_BYTES)
            .map(|c| {
                let mut arr = [0u8; DCP_RECORD_BYTES];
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
        let island = rank / DCP_ISLAND_LANES;
        let lane = rank & (DCP_ISLAND_LANES - 1);
        let peer_rank = rank ^ DCP_ISLAND_LANES;
        let pid = std::process::id();
        let mut probe = [0u8; DCP_RECORD_BYTES];
        probe[0..4].copy_from_slice(&pid.to_le_bytes());
        probe[4..8].copy_from_slice(&(lane as u32).to_le_bytes());
        probe[8..12].copy_from_slice(&(island as u32).to_le_bytes());
        let peers = Self::gather_records(comm, device, &probe)?;
        let peer_pid = u32::from_le_bytes(peers[peer_rank][0..4].try_into().unwrap());
        let max_rows = unsafe { ffi::mistralrs_v100_glm5_mla_dcp_max_rows() };

        if peer_pid == pid {
            let own_host = if island == 0 {
                Some(DcpInProcHost::alloc(device)?)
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
                None => DcpInProcHost::find(bridge_id).ok_or_else(|| {
                    candle_core::Error::Msg("missing in-process MLA DCP bridge".into())
                })?,
            };
            let bridge_dev = shared_host.dev_ptr(device)?;
            let scratch = DcpScratchBuf::alloc(device)?;
            let _ = Self::gather_records(comm, device, &probe)?;
            return Ok(Some(Self {
                island,
                max_rows,
                transport: DcpTransport::MappedBridge {
                    _inproc: Some(shared_host),
                    #[cfg(unix)]
                    _shm: None,
                    bridge_dev,
                    scratch,
                },
            }));
        }

        #[cfg(not(unix))]
        {
            candle_core::bail!("multi-process MLA DCP=2 requires Unix /dev/shm");
        }
        #[cfg(unix)]
        {
            static SHM_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
            let bridge_bytes = unsafe { ffi::mistralrs_v100_glm5_mla_dcp_bridge_bytes() };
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
                let name = format!("/mistralrs_mla_dcp_{pid}_{lane}_{token:016x}\0");
                shm_name_c = name.into_bytes();
                let fd = unsafe {
                    libc::shm_open(
                        shm_name_c.as_ptr().cast(),
                        libc::O_CREAT | libc::O_EXCL | libc::O_RDWR,
                        0o600,
                    )
                };
                if fd < 0 {
                    candle_core::bail!("MLA DCP shm_open create failed");
                }
                if unsafe { libc::ftruncate(fd, bridge_bytes as libc::off_t) } != 0 {
                    unsafe {
                        let _ = libc::close(fd);
                        let _ = libc::shm_unlink(shm_name_c.as_ptr().cast());
                    }
                    candle_core::bail!("MLA DCP ftruncate failed");
                }
                let ptr = unsafe {
                    libc::mmap(
                        std::ptr::null_mut(),
                        bridge_bytes,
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
                    }
                    candle_core::bail!("MLA DCP creator mmap failed");
                }
                #[cfg(target_os = "linux")]
                unsafe {
                    let _ = libc::madvise(ptr, bridge_bytes, libc::MADV_NOHUGEPAGE);
                }
                unsafe {
                    std::ptr::write_bytes(ptr.cast::<u8>(), 0, bridge_bytes);
                }
                ptr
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
                let name = format!("/mistralrs_mla_dcp_{owner_pid}_{lane}_{owner_tok:016x}\0");
                let fd = unsafe { libc::shm_open(name.as_ptr().cast(), libc::O_RDWR, 0o600) };
                if fd < 0 {
                    candle_core::bail!("MLA DCP peer shm_open failed");
                }
                let ptr = unsafe {
                    libc::mmap(
                        std::ptr::null_mut(),
                        bridge_bytes,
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
                    candle_core::bail!("MLA DCP peer mmap failed");
                }
                #[cfg(target_os = "linux")]
                unsafe {
                    let _ = libc::madvise(ptr, bridge_bytes, libc::MADV_NOHUGEPAGE);
                }
                for off in (0..bridge_bytes).step_by(DCP_PAGE_BYTES) {
                    unsafe {
                        let b = std::sync::atomic::AtomicU8::from_ptr(ptr.cast::<u8>().add(off));
                        b.fetch_or(0, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                ptr
            };

            let _ = Self::gather_records(comm, device, &probe)?;
            if island == 0 && !shm_name_c.is_empty() {
                unsafe {
                    let _ = libc::shm_unlink(shm_name_c.as_ptr().cast());
                }
            }

            let ctx = device.as_cuda_device()?.cuda_stream().context().clone();
            ctx.bind_to_thread().map_err(candle_core::Error::wrap)?;
            if crate::v100::glm5_next_mhc::host_iommu_allows_shm_devicemap() {
                use candle_core::cuda_backend::cudarc::driver::sys;
                let flags = sys::CU_MEMHOSTREGISTER_PORTABLE | sys::CU_MEMHOSTREGISTER_DEVICEMAP;
                let reg = unsafe { sys::cuMemHostRegister_v2(shm_ptr, bridge_bytes, flags) };
                if reg == sys::CUresult::CUDA_SUCCESS {
                    let mut dev_ptr: sys::CUdeviceptr = 0;
                    let gp = unsafe { sys::cuMemHostGetDevicePointer_v2(&mut dev_ptr, shm_ptr, 0) };
                    if gp == sys::CUresult::CUDA_SUCCESS {
                        let scratch = DcpScratchBuf::alloc(device)?;
                        return Ok(Some(Self {
                            island,
                            max_rows,
                            transport: DcpTransport::MappedBridge {
                                _inproc: None,
                                _shm: Some(DcpShmRegion {
                                    ptr: shm_ptr,
                                    len: bridge_bytes,
                                    dev_ptr: Some(dev_ptr as *mut c_void),
                                    context: ctx,
                                }),
                                bridge_dev: dev_ptr as *mut c_void,
                                scratch,
                            },
                        }));
                    }
                    unsafe {
                        let _ = sys::cuMemHostUnregister(shm_ptr);
                    }
                }
            }

            let slot_bytes =
                max_rows * (GROUP_HEADS * V_DIM * F16_BYTES + GROUP_HEADS * ML_FLOATS * F32_BYTES);
            let mut tx_host: *mut c_void = std::ptr::null_mut();
            let mut rx_host: *mut c_void = std::ptr::null_mut();
            let mut d2h_event: *mut c_void = std::ptr::null_mut();
            status("dcp tx host alloc", unsafe {
                ffi::mistralrs_v100_glm5_mla_dcp_host_alloc(
                    slot_bytes,
                    0,
                    &mut tx_host,
                    std::ptr::null_mut(),
                )
            })?;
            status("dcp rx host alloc", unsafe {
                ffi::mistralrs_v100_glm5_mla_dcp_host_alloc(
                    slot_bytes,
                    0,
                    &mut rx_host,
                    std::ptr::null_mut(),
                )
            })?;
            status("dcp event create", unsafe {
                ffi::mistralrs_v100_glm5_mla_dcp_event_create(&mut d2h_event)
            })?;
            let v_remote =
                unsafe { Tensor::empty((max_rows, GROUP_HEADS * V_DIM), DType::F16, device)? };
            let lse_remote =
                unsafe { Tensor::empty((max_rows, GROUP_HEADS, ML_FLOATS), DType::F32, device)? };
            Ok(Some(Self {
                island,
                max_rows,
                transport: DcpTransport::ShmDma(DcpShmDmaState {
                    shm: DcpShmRegion {
                        ptr: shm_ptr,
                        len: bridge_bytes,
                        dev_ptr: None,
                        context: Arc::clone(&ctx),
                    },
                    tx_host,
                    rx_host,
                    d2h_event,
                    v_remote,
                    lse_remote,
                    tasks: Mutex::new((
                        Box::new([DcpTaskBuf([0u64; 8]); DCP_TASK_SLOTS]),
                        Box::new(0u32),
                        0usize,
                    )),
                    context: ctx,
                }),
            }))
        }
    }

    pub(crate) fn merge_v(
        &self,
        v_local: &Tensor,
        lse_local: &Tensor,
        heads: usize,
    ) -> Result<Tensor> {
        let (rows, v_cols) = v_local.dims2()?;
        if rows == 0 || heads == 0 || heads > GROUP_HEADS || v_cols != heads * V_DIM {
            candle_core::bail!(
                "MLA DCP merge expected v_local [>0, {}], got {:?} for {heads} heads",
                heads * V_DIM,
                v_local.dims()
            );
        }
        expect("dcp v_local", v_local, DType::F16, &[rows, v_cols])?;
        expect(
            "dcp lse_local",
            lse_local,
            DType::F32,
            &[rows, heads, ML_FLOATS],
        )?;
        let device = v_local.device();
        let v_out = unsafe { Tensor::empty((rows, v_cols), DType::F16, device)? };
        let v_loc_base = aligned_ptr("dcp v_local", v_local, VEC_ALIGN_BYTES)?;
        let lse_loc_base = ptr(lse_local)?;
        let v_out_base = aligned_ptr("dcp v_out", &v_out, VEC_ALIGN_BYTES)?;
        let st = stream(device)?;
        let v_row_bytes = (v_cols * F16_BYTES) as u64;
        let lse_row_bytes = (heads * ML_FLOATS * F32_BYTES) as u64;

        let mut off = 0usize;
        while off < rows {
            let chunk = self.max_rows.min(rows - off);
            let v_loc_p = (v_loc_base + off as u64 * v_row_bytes) as *const c_void;
            let lse_loc_p = (lse_loc_base + off as u64 * lse_row_bytes) as *const c_void;
            let v_out_p = (v_out_base + off as u64 * v_row_bytes) as *mut c_void;
            match &self.transport {
                DcpTransport::MappedBridge {
                    bridge_dev,
                    scratch,
                    ..
                } => {
                    status("dcp2 merge bridge", unsafe {
                        ffi::mistralrs_v100_glm5_mla_dcp2_merge_bridge(
                            v_loc_p,
                            lse_loc_p,
                            v_out_p,
                            *bridge_dev,
                            scratch.dev_ptr,
                            int(chunk)?,
                            int(heads)?,
                            int(self.island)?,
                            st,
                        )
                    })?;
                }
                #[cfg(all(feature = "nccl", unix))]
                DcpTransport::ShmDma(dma) => {
                    let v_rem_p =
                        aligned_ptr("dcp v_remote", &dma.v_remote, VEC_ALIGN_BYTES)? as *mut c_void;
                    let lse_rem_p = ptr(&dma.lse_remote)? as *mut c_void;
                    let (task_ptr, seq_ptr) = {
                        let mut guard = dma.tasks.lock().expect("dcp dma task lock poisoned");
                        let idx = guard.2 % DCP_TASK_SLOTS;
                        guard.2 = guard.2.wrapping_add(1);
                        let t_ptr = std::ptr::from_mut(&mut guard.0[idx]).cast::<c_void>();
                        let s_ptr = std::ptr::from_mut(&mut *guard.1);
                        (t_ptr, s_ptr)
                    };
                    status("dcp2 dma exchange", unsafe {
                        ffi::mistralrs_v100_glm5_mla_dcp_dma_exchange(
                            v_loc_p,
                            lse_loc_p,
                            v_rem_p,
                            lse_rem_p,
                            v_out_p,
                            dma.tx_host,
                            dma.rx_host,
                            dma.shm.ptr,
                            dma.d2h_event,
                            task_ptr,
                            seq_ptr,
                            int(chunk)?,
                            int(heads)?,
                            int(self.island)?,
                            st,
                        )
                    })?;
                }
            }
            off += chunk;
        }
        Ok(v_out)
    }
}

#[cfg(test)]
mod prefill_bq_tests {
    use super::*;

    fn max_abs_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
        let av = a.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let bv = b.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(av.len(), bv.len());
        let mut worst = 0f32;
        for (&x, &y) in av.iter().zip(&bv) {
            if x == y {
                continue;
            }
            let d = (x - y).abs();
            if d.is_nan() {
                return Ok(f32::INFINITY);
            }
            worst = worst.max(d);
        }
        Ok(worst)
    }

    fn build_sparse_sel(dev: &Device, rows: usize, past: usize, seed: u64) -> Result<Tensor> {
        let mut s = seed;
        let mut next_u32 = || -> u32 {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 33) as u32
        };
        let mut data = vec![-1i32; rows * TOPK_POOLS];
        for r in 0..rows {
            let vis = (past + r + 1) / KPOOL;
            let row = &mut data[r * TOPK_POOLS..(r + 1) * TOPK_POOLS];
            if vis <= TOPK_POOLS {
                for (i, slot) in row.iter_mut().enumerate().take(vis) {
                    *slot = i as i32;
                }
            } else {
                let base = (r / 4) * 3;
                let keep_shared = TOPK_POOLS - 16;
                let mut chosen = Vec::with_capacity(TOPK_POOLS);
                for i in 0..keep_shared {
                    chosen.push(((base + i) % vis) as i32);
                }
                while chosen.len() < TOPK_POOLS {
                    let cand = (next_u32() as usize % vis) as i32;
                    if !chosen.contains(&cand) {
                        chosen.push(cand);
                    }
                }
                chosen.sort_unstable();
                for (i, &p) in chosen.iter().enumerate() {
                    row[i] = p;
                }
            }
        }
        Tensor::from_vec(data, (rows, TOPK_POOLS), dev)
    }

    fn fill_synth_cache(
        dev: &Device,
        total: usize,
        fmt: LatentFormat,
        dcp_size: usize,
        dcp_rank: usize,
    ) -> Result<LatentCache> {
        let mut cache = LatentCache::new_with_dcp(dev, 1, total, fmt, dcp_size, dcp_rank)?;
        let cap = cache.lat_cap;
        cache.latent = match fmt {
            LatentFormat::F16 => {
                Tensor::randn(0f32, 0.25, (1, cap, KV_DIM), dev)?.to_dtype(DType::F16)?
            }
            LatentFormat::I8G64 => {
                let scale_bytes = half::f16::from_f32(0.01).to_le_bytes();
                let groups = KV_DIM / LATENT_GROUP;
                let mut raw = vec![0u8; cap * LATENT_I8_ROW_BYTES];
                let mut s = 0x51a4_1864u64;
                for row in 0..cap {
                    let dst = &mut raw[row * LATENT_I8_ROW_BYTES..(row + 1) * LATENT_I8_ROW_BYTES];
                    for b in dst[..KV_DIM].iter_mut() {
                        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                        let v = (((s >> 40) as i32 % 201) - 100) as i8;
                        *b = v as u8;
                    }
                    for g in 0..groups {
                        dst[KV_DIM + g * 2] = scale_bytes[0];
                        dst[KV_DIM + g * 2 + 1] = scale_bytes[1];
                    }
                }
                Tensor::from_vec(raw, (1, cap, LATENT_I8_ROW_BYTES), dev)?
            }
        };
        Ok(cache)
    }

    #[test]
    fn prefill_bq4_matches_bq2_and_bq1_for_8_and_16_heads() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        dev.set_seed(0x51a4_2026)?;
        let scale = (256f32).powf(-0.5);

        for fmt in [LatentFormat::F16, LatentFormat::I8G64] {
            for (heads, dcp_size, dcp_rank) in [
                (HALF_GROUP_HEADS, 1usize, 0usize),
                (GROUP_HEADS, 1usize, 0usize),
                (GROUP_HEADS, 2usize, 0usize),
                (GROUP_HEADS, 2usize, 1usize),
            ] {
                for (past, tokens, sparse) in [
                    (0usize, 21usize, false),
                    (2500usize, 161usize, true),
                    (2501usize, 162usize, true),
                    (2502usize, 163usize, true),
                    (2503usize, 164usize, true),
                ] {
                    let cache = fill_synth_cache(&dev, past + tokens, fmt, dcp_size, dcp_rank)?;
                    let q_abs = Tensor::randn(0f32, 0.25, (tokens, heads, KV_DIM), &dev)?
                        .to_dtype(DType::F16)?;
                    let sel = if sparse {
                        Some(build_sparse_sel(&dev, tokens, past, 0x99a0 + past as u64)?)
                    } else {
                        None
                    };
                    let step = Step {
                        batch: 1,
                        tokens,
                        past,
                    };
                    let (out1, lse1) = attention_with_bq(
                        &q_abs,
                        &cache,
                        sel.as_ref(),
                        step,
                        scale,
                        AttnRows::Step,
                        1,
                    )?;
                    let (out2, lse2) = attention_with_bq(
                        &q_abs,
                        &cache,
                        sel.as_ref(),
                        step,
                        scale,
                        AttnRows::Step,
                        2,
                    )?;
                    let (out4, lse4) = attention_with_bq(
                        &q_abs,
                        &cache,
                        sel.as_ref(),
                        step,
                        scale,
                        AttnRows::Step,
                        4,
                    )?;
                    let d2 = max_abs_diff(&out2, &out1)?;
                    let d4 = max_abs_diff(&out4, &out1)?;
                    let dl2 = max_abs_diff(&lse2, &lse1)?;
                    let dl4 = max_abs_diff(&lse4, &lse1)?;
                    assert!(
                        d2 < 3e-3 && dl2 < 2e-2,
                        "BQ2 mismatch fmt={fmt:?} h={heads} dcp={dcp_rank}/{dcp_size} past={past} s={tokens}: out={d2} lse={dl2}"
                    );
                    assert!(
                        d4 < 3e-3 && dl4 < 2e-2,
                        "BQ4 mismatch fmt={fmt:?} h={heads} dcp={dcp_rank}/{dcp_size} past={past} s={tokens}: out={d4} lse={dl4}"
                    );
                }
            }
        }
        Ok(())
    }
}
