//! MTP speculative decoding for Qwen4-Exp using the checkpoint's built-in head.

#[cfg(all(feature = "cuda", feature = "v100"))]
use std::collections::HashSet;
use std::sync::{atomic::Ordering, Mutex};
#[cfg(feature = "cuda")]
use std::{
    collections::{HashMap, VecDeque},
    sync::Arc,
};

#[cfg(feature = "cuda")]
use candle_core::cuda_backend::cudarc::driver::CudaStream;
#[cfg(feature = "cuda")]
use candle_core::Var;
use candle_core::{DType, Device, IndexOp, Result, Tensor};

#[cfg(feature = "v100")]
use super::dflash2::{
    self, QwenDFlashConfig, QwenDFlashHeadShard, QwenDFlashProposeInputs, QwenDFlashProposeSlot,
    QwenDFlashProposer, QwenDFlashSamplingSlot,
};
use super::{
    mtp::{MtpRawTailCall, MtpRawTailMode, Qwen4ExpMtpHead},
    Qwen4ExpModel,
};
#[cfg(all(feature = "cuda", feature = "v100"))]
use crate::speculative::builtin_mtp::CHAIN_ROW_PARAM_STRIDE;
#[cfg(feature = "cuda")]
use crate::speculative::builtin_mtp::{MtpChainProposeArgs, MtpChainProposeOut, MtpChainSampling};
use crate::speculative::{
    autotuner::{AUTO_DEPTHS, AUTO_MAX_DEPTH},
    builtin_mtp::{
        capture_hidden, BuiltinMtpHost, MtpAttentionInputs, MtpDraftOutput, MtpStepGraphArgs,
        BUILTIN_MTP_PREFIX_REPLAY,
    },
    driver::{is_sharded_verify_full_logits_request, ShardedVerifyFullLogits},
    hybrid_state::{SpecCapture, SpecGraphState},
    MtpRuntimeConfig, SpeculativeAttachInfo, SpeculativeBatchObservation, SpeculativeBatchPlan,
    SpeculativeCommitRow, SpeculativeConfig, SpeculativeGraphPlan, SpeculativeGraphState,
    SpeculativePrefillCtx, SpeculativePrefixReplay, SpeculativeProposalBatch,
    SpeculativeProposeBatchCtx, SpeculativeProposePreparation, SpeculativeProposePrepareCtx,
    SpeculativeTargetMixin,
};
#[cfg(feature = "v100")]
use crate::speculative::{
    driver::{
        is_greedy_chain_prep_request, is_sparse_chain_prep_request,
        take_greedy_chain_verify_request, take_sparse_chain_verify_request,
    },
    verifier::{can_greedy_device_verify, sparse_rejection_plan},
    MtpDraftSamplingMethod, SpeculativeTapRouting,
};
#[cfg(feature = "cuda")]
use crate::{
    attention::AttentionMask,
    get_mut_arcmutex,
    pipeline::{
        cuda_graph::{
            disable_event_tracking_for_capture, end_cuda_capture_discard,
            prepare_cuda_graph_memory_pool, restore_event_tracking_after_capture,
            trim_cuda_graph_memory, CudaGraphHandle, CudaGraphHostStaging,
        },
        text_models_inputs_processor::{
            FlashParams, PagedAttentionInputMetadata, PagedAttentionMeta,
        },
    },
};

const MTP_MULTI_BATCH_MAX_DEPTH: usize = 4;
const MTP5_EMA_ENV: &str = "MISTRALRS_V100_MTP5_EMA";
const MTP5_EMA_ALPHA: f64 = 0.25;
const MTP5_EMA_STREAK_REQUIRED: u32 = 4;
const MTP5_EMA_HTP8_UP: f64 = 0.82;
const MTP5_EMA_HTP8_DOWN: f64 = 0.76;
const MTP5_EMA_TP4_UP: f64 = 0.86;
const MTP5_EMA_TP4_DOWN: f64 = 0.80;

#[cfg(feature = "cuda")]
const GROUPED_VERIFY_GRAPH_MAX_BATCH: usize = 16;
#[cfg(feature = "cuda")]
const VERIFY_GRAPH_DEPTH5_MAX_BATCH: usize = 12;
#[cfg(feature = "cuda")]
const VERIFY_GRAPH_DEPTH7_MAX_BATCH: usize = 8;
#[cfg(feature = "cuda")]
const MAX_MTP_GRAPH_ROWS: usize = 80;
#[cfg(feature = "cuda")]
const MAX_MTP_STEP_GRAPH_ENTRIES: usize = 2;
#[cfg(all(feature = "cuda", feature = "v100"))]
const MAX_MTP_CHAIN_GRAPH_ENTRIES: usize = 12;
#[cfg(all(feature = "cuda", feature = "v100"))]
const MTP_CHAIN_BATCH_BUCKETS: [usize; 4] = [1, 4, 8, 16];
#[cfg(all(feature = "cuda", feature = "v100"))]
const MTP_GREEDY_ROW_PARAMS: [f32; CHAIN_ROW_PARAM_STRIDE] = [1.0, 1.0, 1.0, 0.0];
#[cfg(feature = "v100")]
const W4_HEAD_N_ALIGN: usize = 16;
#[cfg(feature = "cuda")]
const MIN_MTP_GRAPH_BUCKET_BLOCKS: usize = 2048;
#[cfg(feature = "cuda")]
const MROPE_DIMS: usize = 3;

fn mtp5_ema_env_enabled() -> bool {
    !matches!(
        std::env::var(MTP5_EMA_ENV).ok().as_deref(),
        Some("0") | Some("false") | Some("off")
    )
}

// Deterministic B=1 acceptance EMA for K=4 <-> K=5 hysteresis; no wall clock so TP/HTP8 ranks stay lockstep.
pub(super) struct Mtp5EmaDepthController {
    enabled: bool,
    up_threshold: f64,
    down_threshold: f64,
    ema_accept: Option<f64>,
    active_depth: usize,
    streak: u32,
}

impl Mtp5EmaDepthController {
    pub(super) fn new(hierarchical_tp8: bool) -> Self {
        Self::with_enabled(hierarchical_tp8, mtp5_ema_env_enabled())
    }

    fn with_enabled(hierarchical_tp8: bool, enabled: bool) -> Self {
        let (up_threshold, down_threshold) = if hierarchical_tp8 {
            (MTP5_EMA_HTP8_UP, MTP5_EMA_HTP8_DOWN)
        } else {
            (MTP5_EMA_TP4_UP, MTP5_EMA_TP4_DOWN)
        };
        Self {
            enabled,
            up_threshold,
            down_threshold,
            ema_accept: None,
            active_depth: 5,
            streak: 0,
        }
    }

    pub(super) fn reset(&mut self) {
        self.ema_accept = None;
        self.active_depth = 5;
        self.streak = 0;
    }

    fn single_batch_depth(&self, max_n: usize) -> usize {
        if max_n <= MTP_MULTI_BATCH_MAX_DEPTH || !self.enabled {
            return max_n;
        }
        self.active_depth.min(max_n)
    }

    fn observe(&mut self, obs: SpeculativeBatchObservation) {
        if !self.enabled || obs.batch_size != 1 || obs.proposed_drafts == 0 {
            return;
        }
        let rate = (obs.accepted_drafts as f64) / (obs.proposed_drafts as f64);
        let ema = match self.ema_accept {
            Some(prev) => prev + MTP5_EMA_ALPHA * (rate - prev),
            None => rate,
        };
        self.ema_accept = Some(ema);
        if self.active_depth > MTP_MULTI_BATCH_MAX_DEPTH {
            if ema <= self.down_threshold {
                self.streak += 1;
                if self.streak >= MTP5_EMA_STREAK_REQUIRED {
                    tracing::debug!(
                        from = self.active_depth,
                        to = MTP_MULTI_BATCH_MAX_DEPTH,
                        ema,
                        "MTP5 EMA downgraded B=1 depth"
                    );
                    self.active_depth = MTP_MULTI_BATCH_MAX_DEPTH;
                    self.streak = 0;
                }
            } else {
                self.streak = 0;
            }
        } else if ema >= self.up_threshold {
            self.streak += 1;
            if self.streak >= MTP5_EMA_STREAK_REQUIRED {
                tracing::debug!(
                    from = self.active_depth,
                    to = 5usize,
                    ema,
                    "MTP5 EMA upgraded B=1 depth"
                );
                self.active_depth = 5;
                self.streak = 0;
            }
        } else {
            self.streak = 0;
        }
    }
}

fn b_aware_depth(configured_n: usize, batch_size: usize, single_batch_depth: usize) -> usize {
    if configured_n <= MTP_MULTI_BATCH_MAX_DEPTH {
        return configured_n;
    }
    if batch_size > 1 {
        MTP_MULTI_BATCH_MAX_DEPTH
    } else {
        single_batch_depth.min(configured_n)
    }
}

fn build_speculative_graph_plans(n: usize, candidates: &[usize]) -> Vec<SpeculativeGraphPlan> {
    if n == 0 {
        return Vec::new();
    }
    let depths = if !candidates.is_empty() {
        candidates.to_vec()
    } else if n > MTP_MULTI_BATCH_MAX_DEPTH {
        vec![n, MTP_MULTI_BATCH_MAX_DEPTH]
    } else {
        vec![n]
    };
    depths
        .into_iter()
        .map(|depth| {
            #[cfg(feature = "cuda")]
            let max_batch = Some(if depth > MTP_MULTI_BATCH_MAX_DEPTH {
                1
            } else {
                max_verify_graph_batch(depth)
            });
            #[cfg(not(feature = "cuda"))]
            let max_batch = None;
            SpeculativeGraphPlan::new(depth, max_batch)
        })
        .collect()
}

#[cfg(all(feature = "cuda", feature = "v100"))]
fn mtp_chain_batch_bucket(batch: usize) -> Option<usize> {
    if batch == 0 {
        return None;
    }
    MTP_CHAIN_BATCH_BUCKETS
        .iter()
        .copied()
        .find(|&b| b >= batch)
}

#[cfg(all(feature = "cuda", feature = "v100"))]
fn slice_chain_output(
    real_batch: usize,
    padded_batch: usize,
    all_drafts: &Tensor,
    cand_ids: Option<&Tensor>,
    cand_probs: Option<&Tensor>,
) -> Result<MtpChainProposeOut> {
    let copy_rows = |t: &Tensor| -> Result<Tensor> {
        if real_batch < padded_batch {
            t.narrow(0, 0, real_batch)?.copy()
        } else {
            t.copy()
        }
    };
    let tokens = copy_rows(all_drafts)?;
    let sparse = match (cand_ids, cand_probs) {
        (Some(ids), Some(probs)) => Some((copy_rows(ids)?, copy_rows(probs)?)),
        _ => None,
    };
    Ok(MtpChainProposeOut { tokens, sparse })
}

#[cfg(feature = "cuda")]
fn slot_for_context_len(table: &[usize], ctx_len: usize, block_size: usize) -> Result<i64> {
    if ctx_len == 0 {
        return Ok(crate::paged_attention::_PAD_SLOT_ID);
    }
    let block_pos = ctx_len - 1;
    let block_number = *table.get(block_pos / block_size).ok_or_else(|| {
        candle_core::Error::Msg(format!(
            "paged rows block table is too small: position={block_pos}, block_size={block_size}, table_len={}",
            table.len()
        ))
    })?;
    let slot = block_number * block_size + block_pos % block_size;
    i64::try_from(slot).map_err(candle_core::Error::wrap)
}

#[cfg(feature = "cuda")]
fn make_mtp_paged_metadata(
    location: candle_core::DeviceLocation,
    block_size: usize,
    block_tables: Tensor,
    context_lens: Tensor,
    slot_mappings: Tensor,
) -> PagedAttentionInputMetadata {
    PagedAttentionInputMetadata {
        block_tables: Some(HashMap::from([(location, block_tables)])),
        context_lens: Some(HashMap::from([(location, context_lens)])),
        block_size: Some(block_size),
        paged_context_lens_cpu: None,
        full_paged_context_lens_cpu: None,
        slot_mappings: HashMap::from([(location, slot_mappings)]),
        max_context_len: None,
        full_block_tables: None,
        full_context_lens: None,
        full_max_context_len: None,
        is_first_prompt_chunk: false,
        is_final_prompt_chunk: true,
        needs_logits: true,
        prompt_chunk_attention_policy:
            crate::paged_attention::block_hash::MultimodalAttentionPolicy::Causal,
        has_noncausal_mm_context: false,
        prefix_gather_workspace_limit: None,
        mm_prefix_ranges: None,
        full_mm_prefix_ranges: None,
        prefill_attention_heads: 1,
        prefill_key_value_heads: 1,
        prefill_head_dim: 1,
        flashinfer: None,
        rope_positions: None,
        num_cached_tokens: None,
        query_lens: None,
        cu_seqlens_q: None,
        cu_seqlens_kv: None,
        decode_rows: None,
        kvmem_forward: None,
    }
}

#[cfg(feature = "cuda")]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct MtpGraphKey {
    rows: usize,
    out_rows: usize,
    select_last: bool,
    bucket_blocks: usize,
    block_size: usize,
    draft_head_ptr: usize,
    key_cache_ptr: usize,
    value_cache_ptr: usize,
}

#[cfg(feature = "cuda")]
struct MtpGraphStepCtx<'a> {
    model: &'a Qwen4ExpModel,
    head: &'a Arc<dyn mistralrs_quant::QuantMethod>,
    args: MtpStepGraphArgs<'a>,
}

#[cfg(feature = "cuda")]
struct MtpGraphEntry {
    tokens: Var,
    target_hidden: Var,
    positions: Var,
    block_tables: Var,
    context_lens: Var,
    slot_mappings: Var,
    last_idx: Option<Var>,
    logits: Var,
    chain_hidden: Var,
    host_staging: CudaGraphHostStaging,
    graph: CudaGraphHandle,
}

#[cfg(feature = "cuda")]
impl MtpGraphEntry {
    fn release(self) -> Arc<CudaStream> {
        let Self {
            tokens,
            target_hidden,
            positions,
            block_tables,
            context_lens,
            slot_mappings,
            last_idx,
            logits,
            chain_hidden,
            host_staging,
            graph,
        } = self;
        let stream = graph.stream().clone();
        let _ = stream.synchronize();
        drop((
            host_staging,
            logits,
            chain_hidden,
            last_idx,
            slot_mappings,
            context_lens,
            block_tables,
            positions,
            target_hidden,
            tokens,
        ));
        let _ = stream.synchronize();
        drop(graph);
        stream
    }
}

#[cfg(all(feature = "cuda", feature = "v100"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum MtpChainSamplingKey {
    AllGreedy,
    Sparse { q_width: usize },
}

#[cfg(all(feature = "cuda", feature = "v100"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct MtpChainGraphKey {
    batch: usize,
    n_predict: usize,
    pad_width: usize,
    sampling: MtpChainSamplingKey,
    bucket_blocks: usize,
    block_size: usize,
    draft_head_ptr: usize,
    key_cache_ptr: usize,
    value_cache_ptr: usize,
}

#[cfg(all(feature = "cuda", feature = "v100"))]
struct MtpChainGraphCtx<'a> {
    model: &'a Qwen4ExpModel,
    head: &'a Arc<dyn mistralrs_quant::QuantMethod>,
    args: MtpChainProposeArgs<'a>,
}

#[cfg(all(feature = "cuda", feature = "v100"))]
struct MtpChainGraphEntry {
    refresh_tokens: Var,
    refresh_target_hidden: Var,
    refresh_positions: Var,
    refresh_block_tables: Var,
    refresh_context_lens: Var,
    refresh_slot_mappings: Var,
    last_idx: Var,
    chain_block_tables: Option<Var>,
    chain_context_lens: Option<Var>,
    chain_slot_mappings: Option<Var>,
    row_params: Option<Var>,
    uniforms: Option<Var>,
    _next_tokens: Option<Var>,
    all_drafts: Var,
    cand_ids: Option<Var>,
    cand_probs: Option<Var>,
    host_staging: CudaGraphHostStaging,
    graph: CudaGraphHandle,
}

#[cfg(all(feature = "cuda", feature = "v100"))]
impl MtpChainGraphEntry {
    fn release(self) -> Arc<CudaStream> {
        let Self {
            refresh_tokens,
            refresh_target_hidden,
            refresh_positions,
            refresh_block_tables,
            refresh_context_lens,
            refresh_slot_mappings,
            last_idx,
            chain_block_tables,
            chain_context_lens,
            chain_slot_mappings,
            row_params,
            uniforms,
            _next_tokens,
            all_drafts,
            cand_ids,
            cand_probs,
            host_staging,
            graph,
        } = self;
        let stream = graph.stream().clone();
        let _ = stream.synchronize();
        drop((
            host_staging,
            cand_probs,
            cand_ids,
            all_drafts,
            _next_tokens,
            uniforms,
            row_params,
            chain_slot_mappings,
            chain_context_lens,
            chain_block_tables,
            last_idx,
            refresh_slot_mappings,
            refresh_context_lens,
            refresh_block_tables,
            refresh_positions,
            refresh_target_hidden,
            refresh_tokens,
        ));
        let _ = stream.synchronize();
        drop(graph);
        stream
    }
}

#[cfg(feature = "cuda")]
fn touch_lru_key<K: Copy + Eq>(order: &mut VecDeque<K>, key: K) {
    if order.back() == Some(&key) {
        return;
    }
    if let Some(pos) = order.iter().position(|&k| k == key) {
        order.remove(pos);
    }
    order.push_back(key);
}

#[cfg(feature = "cuda")]
fn same_step_shape(a: &MtpGraphKey, b: &MtpGraphKey) -> bool {
    a.rows == b.rows
        && a.out_rows == b.out_rows
        && a.select_last == b.select_last
        && a.block_size == b.block_size
        && a.draft_head_ptr == b.draft_head_ptr
        && a.key_cache_ptr == b.key_cache_ptr
        && a.value_cache_ptr == b.value_cache_ptr
}

#[cfg(all(feature = "cuda", feature = "v100"))]
fn same_chain_shape(a: &MtpChainGraphKey, b: &MtpChainGraphKey) -> bool {
    a.batch == b.batch
        && a.n_predict == b.n_predict
        && a.pad_width == b.pad_width
        && a.sampling == b.sampling
        && a.block_size == b.block_size
        && a.draft_head_ptr == b.draft_head_ptr
        && a.key_cache_ptr == b.key_cache_ptr
        && a.value_cache_ptr == b.value_cache_ptr
}

#[cfg(feature = "cuda")]
fn trim_released_streams(streams: Vec<Arc<CudaStream>>) {
    let mut unique: Vec<Arc<CudaStream>> = Vec::new();
    for stream in streams {
        if !unique
            .iter()
            .any(|known| known.context().cu_device() == stream.context().cu_device())
        {
            unique.push(stream);
        }
    }
    for stream in unique {
        let _ = trim_cuda_graph_memory(&stream);
    }
}

#[cfg(feature = "cuda")]
#[derive(Default)]
pub(super) struct MtpGraphCache {
    warmed_up: HashMap<MtpGraphKey, (usize, DType)>,
    entries: HashMap<MtpGraphKey, MtpGraphEntry>,
    order: VecDeque<MtpGraphKey>,
    block_tables_host: Vec<u32>,
    slot_mappings_host: Vec<i64>,
    #[cfg(feature = "v100")]
    chain_warmed_up: HashSet<MtpChainGraphKey>,
    #[cfg(feature = "v100")]
    chain_entries: HashMap<MtpChainGraphKey, MtpChainGraphEntry>,
    #[cfg(feature = "v100")]
    chain_order: VecDeque<MtpChainGraphKey>,
    #[cfg(feature = "v100")]
    chain_block_tables_host: Vec<u32>,
    #[cfg(feature = "v100")]
    chain_context_lens_host: Vec<u32>,
    #[cfg(feature = "v100")]
    chain_slot_mappings_host: Vec<i64>,
    #[cfg(feature = "v100")]
    refresh_tokens_host: Vec<u32>,
    #[cfg(feature = "v100")]
    refresh_context_lens_host: Vec<u32>,
    #[cfg(feature = "v100")]
    last_idx_host: Vec<u32>,
    #[cfg(feature = "v100")]
    row_params_host: Vec<f32>,
    #[cfg(feature = "v100")]
    uniforms_host: Vec<f32>,
}

#[cfg(feature = "cuda")]
impl MtpGraphCache {
    fn clear(&mut self) {
        let mut streams = Vec::new();
        #[cfg(feature = "v100")]
        {
            self.chain_warmed_up.clear();
            self.chain_order.clear();
            for (_, entry) in self.chain_entries.drain() {
                streams.push(entry.release());
            }
        }
        self.warmed_up.clear();
        self.order.clear();
        for (_, entry) in self.entries.drain() {
            streams.push(entry.release());
        }
        if !streams.is_empty() {
            trim_released_streams(streams);
        }
    }

    fn evict_lru(&mut self, max_entries: usize) -> usize {
        if max_entries == 0 {
            return 0;
        }
        if max_entries == usize::MAX {
            let mut evicted = self.entries.len();
            #[cfg(feature = "v100")]
            {
                evicted += self.chain_entries.len();
            }
            self.clear();
            return evicted;
        }
        let mut streams = Vec::new();
        let mut evicted = 0usize;
        #[cfg(feature = "v100")]
        while evicted < max_entries {
            let Some(oldest) = self.chain_order.pop_front() else {
                break;
            };
            if let Some(entry) = self.chain_entries.remove(&oldest) {
                streams.push(entry.release());
                evicted += 1;
            }
        }
        while evicted < max_entries {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            if let Some(entry) = self.entries.remove(&oldest) {
                streams.push(entry.release());
                evicted += 1;
            }
        }
        if !streams.is_empty() {
            trim_released_streams(streams);
        }
        evicted
    }

    fn prepare_step_slot(&mut self, key: &MtpGraphKey, will_capture: bool) {
        let mut streams = Vec::new();
        let stale: Vec<MtpGraphKey> = self
            .order
            .iter()
            .copied()
            .filter(|existing| *existing != *key && same_step_shape(existing, key))
            .collect();
        for old in stale {
            self.order.retain(|&k| k != old);
            if let Some(entry) = self.entries.remove(&old) {
                streams.push(entry.release());
            }
        }
        if will_capture {
            while self.entries.len() >= MAX_MTP_STEP_GRAPH_ENTRIES {
                let Some(oldest) = self.order.pop_front() else {
                    break;
                };
                if let Some(entry) = self.entries.remove(&oldest) {
                    streams.push(entry.release());
                }
            }
        }
        if !streams.is_empty() {
            trim_released_streams(streams);
        }
    }

    #[cfg(feature = "v100")]
    fn prepare_chain_slot(&mut self, key: &MtpChainGraphKey, will_capture: bool) {
        let mut streams = Vec::new();
        let stale: Vec<MtpChainGraphKey> = self
            .chain_order
            .iter()
            .copied()
            .filter(|existing| *existing != *key && same_chain_shape(existing, key))
            .collect();
        for old in stale {
            self.chain_order.retain(|&k| k != old);
            if let Some(entry) = self.chain_entries.remove(&old) {
                streams.push(entry.release());
            }
        }
        if will_capture {
            self.order.clear();
            for (_, entry) in self.entries.drain() {
                streams.push(entry.release());
            }
            while self.chain_entries.len() >= MAX_MTP_CHAIN_GRAPH_ENTRIES {
                let Some(oldest) = self.chain_order.pop_front() else {
                    break;
                };
                if let Some(entry) = self.chain_entries.remove(&oldest) {
                    streams.push(entry.release());
                }
            }
        }
        if !streams.is_empty() {
            trim_released_streams(streams);
        }
    }

    fn try_step(&mut self, ctx: MtpGraphStepCtx<'_>) -> Result<Option<(Tensor, Tensor)>> {
        if !crate::pipeline::cuda_graph::cuda_decode_graphs_enabled() {
            return Ok(None);
        }
        let MtpGraphStepCtx { model, head, args } = ctx;
        let MtpStepGraphArgs {
            seq_ids,
            context_lens,
            tokens,
            last_row_indices,
            positions,
            target_hidden,
            kv_cache,
            paged_meta,
        } = args;
        let mtp = model.mtp_head()?;
        let device = mtp.device();
        let rows = seq_ids.len();
        let out_rows = last_row_indices.map_or(rows, <[u32]>::len);
        if !device.is_cuda()
            || paged_meta.sliding_window.is_some()
            || rows == 0
            || rows > MAX_MTP_GRAPH_ROWS
            || out_rows == 0
            || out_rows > rows
            || context_lens.len() != rows
            || tokens.len() != rows
        {
            return Ok(None);
        }
        let select_last = last_row_indices.is_some();
        let block_size = paged_meta.block_size;

        let bucket_blocks = {
            let kv_mgr = get_mut_arcmutex!(paged_meta.kv_cache_manager);
            let mut max_blocks = 1usize;
            for &seq_id in seq_ids {
                let table = kv_mgr.get_block_ids(seq_id).ok_or_else(|| {
                    candle_core::Error::Msg(format!(
                        "sequence {seq_id} has no paged attention blocks"
                    ))
                })?;
                max_blocks = max_blocks.max(table.len());
            }
            let bucket_blocks = max_blocks
                .next_power_of_two()
                .max(MIN_MTP_GRAPH_BUCKET_BLOCKS);
            self.block_tables_host.clear();
            self.block_tables_host.resize(rows * bucket_blocks, 0);
            self.slot_mappings_host.clear();
            self.slot_mappings_host.reserve(rows);
            for (row, (&seq_id, &ctx_len_u32)) in
                seq_ids.iter().zip(context_lens.iter()).enumerate()
            {
                let table = kv_mgr.get_block_ids(seq_id).ok_or_else(|| {
                    candle_core::Error::Msg(format!(
                        "sequence {seq_id} has no paged attention blocks"
                    ))
                })?;
                let dst = &mut self.block_tables_host[row * bucket_blocks..][..table.len()];
                for (d, &b) in dst.iter_mut().zip(table.iter()) {
                    *d = u32::try_from(b).map_err(candle_core::Error::wrap)?;
                }
                let slot = slot_for_context_len(table, ctx_len_u32 as usize, block_size)?;
                self.slot_mappings_host.push(slot);
            }
            bucket_blocks
        };

        let key = MtpGraphKey {
            rows,
            out_rows,
            select_last,
            bucket_blocks,
            block_size,
            draft_head_ptr: Arc::as_ptr(head) as *const () as usize,
            key_cache_ptr: crate::cuda::qwen4_exp::dev_ptr(&kv_cache.0)? as usize,
            value_cache_ptr: crate::cuda::qwen4_exp::dev_ptr(&kv_cache.1)? as usize,
        };

        let dtype = mtp.dtype();
        let target_hidden = target_hidden
            .to_device(device)?
            .to_dtype(dtype)?
            .contiguous()?;
        let positions = positions
            .to_device(device)?
            .to_dtype(DType::F32)?
            .contiguous()?;
        let location = device.location();
        let Device::Cuda(cuda_device) = device else {
            return Ok(None);
        };
        let _htod_cache_guard = cuda_device.enable_cuda_graph_htod_cache();

        if self.entries.contains_key(&key) {
            touch_lru_key(&mut self.order, key);
            let entry = self.entries.get_mut(&key).expect("checked MTP graph entry");
            let block_tables_host = &self.block_tables_host;
            let slot_mappings_host = &self.slot_mappings_host;
            let tokens_var = &entry.tokens;
            let block_tables_var = &entry.block_tables;
            let context_lens_var = &entry.context_lens;
            let slot_mappings_var = &entry.slot_mappings;
            let last_idx_var = entry.last_idx.as_ref();
            entry.host_staging.update(|staging| {
                staging.copy_from_u32_slice("tokens", location, tokens, tokens_var)?;
                staging.copy_from_u32_slice(
                    "block_tables",
                    location,
                    block_tables_host,
                    block_tables_var,
                )?;
                staging.copy_from_u32_slice(
                    "context_lens",
                    location,
                    context_lens,
                    context_lens_var,
                )?;
                staging.copy_from_i64_slice(
                    "slot_mappings",
                    location,
                    slot_mappings_host,
                    slot_mappings_var,
                )?;
                if let (Some(indices), Some(last_var)) = (last_row_indices, last_idx_var) {
                    staging.copy_from_u32_slice("last_idx", location, indices, last_var)?;
                }
                Ok(())
            })?;
            entry.host_staging.order_before_graph()?;
            crate::cuda::graph::copy_tensor(&target_hidden, entry.target_hidden.as_tensor())?;
            crate::cuda::graph::copy_tensor(&positions, entry.positions.as_tensor())?;
            entry.graph.launch()?;
            entry.host_staging.record_graph_complete()?;
            return Ok(Some((
                entry.logits.as_detached_tensor(),
                entry.chain_hidden.as_detached_tensor(),
            )));
        }

        let warmed = self.warmed_up.get(&key).copied();
        self.prepare_step_slot(&key, warmed.is_some());

        let hc_hidden = mtp.hc() * mtp.hidden();
        let tokens_var = Var::zeros((1, rows), DType::U32, device)?;
        let target_hidden_var = Var::zeros((1, rows, hc_hidden), dtype, device)?;
        let positions_var = Var::zeros((MROPE_DIMS, 1, rows), DType::F32, device)?;
        let block_tables_var = Var::zeros((rows, bucket_blocks), DType::U32, device)?;
        let context_lens_var = Var::zeros((rows,), DType::U32, device)?;
        let slot_mappings_var = Var::zeros((rows,), DType::I64, device)?;
        let last_idx_var = select_last
            .then(|| Var::zeros((out_rows,), DType::U32, device))
            .transpose()?;

        let stream = cuda_device.cuda_stream();
        let mut host_staging = CudaGraphHostStaging::new(stream.clone())?;
        {
            let block_tables_host = &self.block_tables_host;
            let slot_mappings_host = &self.slot_mappings_host;
            let last_var_ref = last_idx_var.as_ref();
            host_staging.update(|staging| {
                staging.copy_from_u32_slice("tokens", location, tokens, &tokens_var)?;
                staging.copy_from_u32_slice(
                    "block_tables",
                    location,
                    block_tables_host,
                    &block_tables_var,
                )?;
                staging.copy_from_u32_slice(
                    "context_lens",
                    location,
                    context_lens,
                    &context_lens_var,
                )?;
                staging.copy_from_i64_slice(
                    "slot_mappings",
                    location,
                    slot_mappings_host,
                    &slot_mappings_var,
                )?;
                if let (Some(indices), Some(last_var)) = (last_row_indices, last_var_ref) {
                    staging.copy_from_u32_slice("last_idx", location, indices, last_var)?;
                }
                Ok(())
            })?;
        }
        host_staging.order_before_graph()?;
        crate::cuda::graph::copy_tensor(&target_hidden, target_hidden_var.as_tensor())?;
        crate::cuda::graph::copy_tensor(&positions, positions_var.as_tensor())?;

        let graph_tokens = tokens_var.as_detached_tensor();
        let graph_target_hidden = target_hidden_var.as_detached_tensor();
        let graph_positions = positions_var.as_detached_tensor();
        let graph_last_idx = last_idx_var.as_ref().map(Var::as_detached_tensor);
        let metadata = make_mtp_paged_metadata(
            location,
            block_size,
            block_tables_var.as_detached_tensor(),
            context_lens_var.as_detached_tensor(),
            slot_mappings_var.as_detached_tensor(),
        );
        let flash_params = FlashParams::empty(false);
        let run_step = || -> Result<(Tensor, Tensor)> {
            let embeds = model.text.embed_tokens(&graph_tokens)?.to_dtype(dtype)?;
            let attention = MtpAttentionInputs {
                kv_cache: kv_cache.clone(),
                metadata: &metadata,
                attention_mask: &AttentionMask::None,
                flash_params: &flash_params,
                chunk_ranges: None,
            };
            let out = mtp.forward(&embeds, &graph_target_hidden, &graph_positions, attention)?;
            let (logits_hidden, chain_hidden) = if let Some(last_idx) = &graph_last_idx {
                let raw_chain = out
                    .chain_hidden
                    .unwrap_or_else(|| out.logits_hidden.clone());
                (
                    out.logits_hidden
                        .contiguous()?
                        .index_select(last_idx, 1)?
                        .contiguous()?,
                    raw_chain
                        .contiguous()?
                        .index_select(last_idx, 1)?
                        .contiguous()?,
                )
            } else {
                (
                    out.logits_hidden.clone(),
                    out.chain_hidden.unwrap_or(out.logits_hidden).contiguous()?,
                )
            };
            let logits = model
                .text
                .lm_head_forward(&**head, &logits_hidden)?
                .reshape((out_rows, ()))?
                .contiguous()?;
            Ok((logits, chain_hidden))
        };

        let Some((vocab_size, logits_dtype)) = warmed else {
            let (logits, chain_hidden) = run_step()?;
            self.warmed_up.insert(key, (logits.dim(1)?, logits.dtype()));
            return Ok(Some((logits, chain_hidden)));
        };

        let logits_var = Var::zeros((out_rows, vocab_size), logits_dtype, device)?;
        let chain_hidden_var = Var::zeros((1, out_rows, hc_hidden), dtype, device)?;

        let graph = {
            device.synchronize()?;
            let _memory_pool_guard = prepare_cuda_graph_memory_pool(&stream)?;
            #[cfg(feature = "v100")]
            let _gguf_scope = mistralrs_quant::V100GgufCaptureScope::new(&stream)?;
            let restore = disable_event_tracking_for_capture(&stream);
            if let Err(err) = stream.begin_capture(
                candle_core::cuda::cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED,
            ) {
                restore_event_tracking_after_capture(&stream, restore);
                return Err(candle_core::Error::msg(err.to_string())
                    .context("MTP CUDA graph begin capture failed"));
            }

            let captured = (|| -> Result<()> {
                let (logits, chain_hidden) = run_step()?;
                crate::cuda::graph::copy_tensor(&logits, logits_var.as_tensor())?;
                crate::cuda::graph::copy_tensor(&chain_hidden, chain_hidden_var.as_tensor())
            })();

            if let Err(err) = captured {
                end_cuda_capture_discard(&stream);
                restore_event_tracking_after_capture(&stream, restore);
                return Err(err);
            }
            let graph = match CudaGraphHandle::end_capture(&stream) {
                Ok(Some(graph)) => graph,
                Ok(None) => {
                    restore_event_tracking_after_capture(&stream, restore);
                    return Ok(None);
                }
                Err(err) => {
                    restore_event_tracking_after_capture(&stream, restore);
                    return Err(err);
                }
            };
            restore_event_tracking_after_capture(&stream, restore);

            graph.upload()?;
            graph
        };
        graph.launch()?;
        host_staging.record_graph_complete()?;
        let out_logits = logits_var.as_detached_tensor();
        let out_chain_hidden = chain_hidden_var.as_detached_tensor();
        self.entries.insert(
            key,
            MtpGraphEntry {
                tokens: tokens_var,
                target_hidden: target_hidden_var,
                positions: positions_var,
                block_tables: block_tables_var,
                context_lens: context_lens_var,
                slot_mappings: slot_mappings_var,
                last_idx: last_idx_var,
                logits: logits_var,
                chain_hidden: chain_hidden_var,
                host_staging,
                graph,
            },
        );
        touch_lru_key(&mut self.order, key);
        Ok(Some((out_logits, out_chain_hidden)))
    }

    #[cfg(feature = "v100")]
    fn try_propose_chain(
        &mut self,
        ctx: MtpChainGraphCtx<'_>,
    ) -> Result<Option<MtpChainProposeOut>> {
        if !crate::pipeline::cuda_graph::cuda_decode_graphs_enabled() {
            return Ok(None);
        }
        let MtpChainGraphCtx { model, head, args } = ctx;
        let MtpChainProposeArgs {
            seq_ids,
            base_lens,
            n_predict,
            pad_width,
            refresh_tokens,
            refresh_context_lens,
            last_row_indices,
            refresh_positions,
            refresh_target_hidden,
            sampling,
            kv_cache,
            paged_meta,
        } = args;
        let mtp = model.mtp_head()?;
        let device = mtp.device();
        let real_batch = seq_ids.len();
        let real_refresh_rows = real_batch.saturating_mul(pad_width);
        let Some(batch) = mtp_chain_batch_bucket(real_batch) else {
            return Ok(None);
        };
        let refresh_rows = batch.saturating_mul(pad_width);
        if !device.is_cuda()
            || paged_meta.sliding_window.is_some()
            || n_predict == 0
            || pad_width == 0
            || refresh_rows > MAX_MTP_GRAPH_ROWS
            || base_lens.len() != real_batch
            || last_row_indices.len() != real_batch
            || refresh_tokens.len() != real_refresh_rows
            || refresh_context_lens.len() != real_refresh_rows
        {
            return Ok(None);
        }

        let sampling_key = match sampling {
            MtpChainSampling::AllGreedy => MtpChainSamplingKey::AllGreedy,
            MtpChainSampling::Sparse {
                q_width,
                row_params,
                uniforms,
            } => {
                if q_width == 0
                    || row_params.len() != real_batch * CHAIN_ROW_PARAM_STRIDE
                    || uniforms.len() != n_predict * real_batch
                {
                    return Ok(None);
                }
                MtpChainSamplingKey::Sparse { q_width }
            }
        };

        self.refresh_tokens_host.clear();
        self.refresh_tokens_host.extend_from_slice(refresh_tokens);
        self.refresh_tokens_host.resize(refresh_rows, 0);
        self.refresh_context_lens_host.clear();
        self.refresh_context_lens_host
            .extend_from_slice(refresh_context_lens);
        self.refresh_context_lens_host.resize(refresh_rows, 0);
        self.last_idx_host.clear();
        self.last_idx_host.extend_from_slice(last_row_indices);
        self.last_idx_host.resize(batch, last_row_indices[0]);
        if let MtpChainSampling::Sparse {
            row_params,
            uniforms,
            ..
        } = sampling
        {
            self.row_params_host.clear();
            self.row_params_host.extend_from_slice(row_params);
            for _ in real_batch..batch {
                self.row_params_host
                    .extend_from_slice(&MTP_GREEDY_ROW_PARAMS);
            }
            self.uniforms_host.clear();
            self.uniforms_host.reserve(n_predict * batch);
            for s in 0..n_predict {
                let row_slice = &uniforms[s * real_batch..(s + 1) * real_batch];
                self.uniforms_host.extend_from_slice(row_slice);
                self.uniforms_host
                    .resize(self.uniforms_host.len() + (batch - real_batch), 0.0);
            }
        }

        let block_size = paged_meta.block_size;
        let n_chain = n_predict.saturating_sub(1);
        let bucket_blocks = {
            let kv_mgr = get_mut_arcmutex!(paged_meta.kv_cache_manager);
            let mut max_blocks = 1usize;
            for &seq_id in seq_ids {
                let table = kv_mgr.get_block_ids(seq_id).ok_or_else(|| {
                    candle_core::Error::Msg(format!(
                        "sequence {seq_id} has no paged attention blocks"
                    ))
                })?;
                max_blocks = max_blocks.max(table.len());
            }
            let bucket_blocks = max_blocks
                .next_power_of_two()
                .max(MIN_MTP_GRAPH_BUCKET_BLOCKS);
            self.block_tables_host
                .resize(refresh_rows * bucket_blocks, 0);
            self.slot_mappings_host.clear();
            self.slot_mappings_host.reserve(refresh_rows);
            self.chain_block_tables_host.clear();
            self.chain_context_lens_host.clear();
            self.chain_slot_mappings_host.clear();
            if n_chain > 0 {
                self.chain_block_tables_host
                    .resize(batch * bucket_blocks, 0);
                self.chain_context_lens_host.reserve(n_chain * batch);
                self.chain_slot_mappings_host.reserve(n_chain * batch);
            }
            for (b, &seq_id) in seq_ids.iter().enumerate() {
                let table = kv_mgr.get_block_ids(seq_id).ok_or_else(|| {
                    candle_core::Error::Msg(format!(
                        "sequence {seq_id} has no paged attention blocks"
                    ))
                })?;
                let row0 = b * pad_width * bucket_blocks;
                for (d, &blk) in self.block_tables_host[row0..][..table.len()]
                    .iter_mut()
                    .zip(table.iter())
                {
                    *d = u32::try_from(blk).map_err(candle_core::Error::wrap)?;
                }
                self.block_tables_host[row0 + table.len()..row0 + bucket_blocks].fill(0);
                for r in 0..pad_width {
                    let row = b * pad_width + r;
                    if r > 0 {
                        self.block_tables_host
                            .copy_within(row0..row0 + bucket_blocks, row * bucket_blocks);
                    }
                    let ctx_len = refresh_context_lens[row] as usize;
                    self.slot_mappings_host
                        .push(slot_for_context_len(table, ctx_len, block_size)?);
                }
                if n_chain > 0 {
                    self.chain_block_tables_host[b * bucket_blocks..(b + 1) * bucket_blocks]
                        .copy_from_slice(&self.block_tables_host[row0..row0 + bucket_blocks]);
                }
            }
            for row in real_refresh_rows..refresh_rows {
                self.block_tables_host
                    .copy_within(0..bucket_blocks, row * bucket_blocks);
            }
            self.slot_mappings_host
                .resize(refresh_rows, crate::paged_attention::_PAD_SLOT_ID);
            if n_chain > 0 {
                for b in real_batch..batch {
                    self.chain_block_tables_host
                        .copy_within(0..bucket_blocks, b * bucket_blocks);
                }
                for s in 0..n_chain {
                    for (b, &seq_id) in seq_ids.iter().enumerate() {
                        let table = kv_mgr.get_block_ids(seq_id).ok_or_else(|| {
                            candle_core::Error::Msg(format!(
                                "sequence {seq_id} has no paged attention blocks"
                            ))
                        })?;
                        let ctx_len = base_lens[b] + s + 1;
                        self.chain_context_lens_host
                            .push(u32::try_from(ctx_len).map_err(candle_core::Error::wrap)?);
                        self.chain_slot_mappings_host
                            .push(slot_for_context_len(table, ctx_len, block_size)?);
                    }
                    for _ in real_batch..batch {
                        self.chain_context_lens_host.push(0);
                        self.chain_slot_mappings_host
                            .push(crate::paged_attention::_PAD_SLOT_ID);
                    }
                }
            }
            bucket_blocks
        };

        let key = MtpChainGraphKey {
            batch,
            n_predict,
            pad_width,
            sampling: sampling_key,
            bucket_blocks,
            block_size,
            draft_head_ptr: Arc::as_ptr(head) as *const () as usize,
            key_cache_ptr: crate::cuda::qwen4_exp::dev_ptr(&kv_cache.0)? as usize,
            value_cache_ptr: crate::cuda::qwen4_exp::dev_ptr(&kv_cache.1)? as usize,
        };

        let dtype = mtp.dtype();
        let pad_refresh_rows = refresh_rows - real_refresh_rows;
        let target_hidden = refresh_target_hidden.to_device(device)?.to_dtype(dtype)?;
        let target_hidden = if pad_refresh_rows > 0 {
            target_hidden.pad_with_zeros(1, 0, pad_refresh_rows)?
        } else {
            target_hidden.contiguous()?
        };
        let positions = refresh_positions.to_device(device)?.to_dtype(DType::F32)?;
        let positions = if pad_refresh_rows > 0 {
            positions.pad_with_zeros(2, 0, pad_refresh_rows)?
        } else {
            positions.contiguous()?
        };
        let location = device.location();
        let Device::Cuda(cuda_device) = device else {
            return Ok(None);
        };
        let _htod_cache_guard = cuda_device.enable_cuda_graph_htod_cache();

        if self.chain_entries.contains_key(&key) {
            touch_lru_key(&mut self.chain_order, key);
            let entry = self
                .chain_entries
                .get_mut(&key)
                .expect("checked MTP chain graph entry");
            let refresh_tok = &self.refresh_tokens_host;
            let refresh_bt = &self.block_tables_host;
            let refresh_cl = &self.refresh_context_lens_host;
            let refresh_sm = &self.slot_mappings_host;
            let last_idx = &self.last_idx_host;
            let chain_bt = &self.chain_block_tables_host;
            let chain_cl = &self.chain_context_lens_host;
            let chain_sm = &self.chain_slot_mappings_host;
            let row_params_h = &self.row_params_host;
            let uniforms_h = &self.uniforms_host;
            let refresh_tokens_var = &entry.refresh_tokens;
            let refresh_bt_var = &entry.refresh_block_tables;
            let refresh_cl_var = &entry.refresh_context_lens;
            let refresh_sm_var = &entry.refresh_slot_mappings;
            let last_idx_var = &entry.last_idx;
            let chain_bt_var = entry.chain_block_tables.as_ref();
            let chain_cl_var = entry.chain_context_lens.as_ref();
            let chain_sm_var = entry.chain_slot_mappings.as_ref();
            let row_params_var = entry.row_params.as_ref();
            let uniforms_var = entry.uniforms.as_ref();
            entry.host_staging.update(|staging| {
                staging.copy_from_u32_slice(
                    "refresh_tokens",
                    location,
                    refresh_tok,
                    refresh_tokens_var,
                )?;
                staging.copy_from_u32_slice(
                    "refresh_block_tables",
                    location,
                    refresh_bt,
                    refresh_bt_var,
                )?;
                staging.copy_from_u32_slice(
                    "refresh_context_lens",
                    location,
                    refresh_cl,
                    refresh_cl_var,
                )?;
                staging.copy_from_i64_slice(
                    "refresh_slot_mappings",
                    location,
                    refresh_sm,
                    refresh_sm_var,
                )?;
                staging.copy_from_u32_slice("last_idx", location, last_idx, last_idx_var)?;
                if let (Some(bt_var), Some(cl_var), Some(sm_var)) =
                    (chain_bt_var, chain_cl_var, chain_sm_var)
                {
                    staging.copy_from_u32_slice(
                        "chain_block_tables",
                        location,
                        chain_bt,
                        bt_var,
                    )?;
                    staging.copy_from_u32_slice(
                        "chain_context_lens",
                        location,
                        chain_cl,
                        cl_var,
                    )?;
                    staging.copy_from_i64_slice(
                        "chain_slot_mappings",
                        location,
                        chain_sm,
                        sm_var,
                    )?;
                }
                if matches!(sampling_key, MtpChainSamplingKey::Sparse { .. }) {
                    staging.copy_from_f32_slice(
                        "row_params",
                        location,
                        row_params_h,
                        row_params_var.expect("sparse chain entry missing row_params"),
                    )?;
                    staging.copy_from_f32_slice(
                        "uniforms",
                        location,
                        uniforms_h,
                        uniforms_var.expect("sparse chain entry missing uniforms"),
                    )?;
                }
                Ok(())
            })?;
            entry.host_staging.order_before_graph()?;
            crate::cuda::graph::copy_tensor(
                &target_hidden,
                entry.refresh_target_hidden.as_tensor(),
            )?;
            crate::cuda::graph::copy_tensor(&positions, entry.refresh_positions.as_tensor())?;
            entry.graph.launch()?;
            entry.host_staging.record_graph_complete()?;
            return slice_chain_output(
                real_batch,
                batch,
                entry.all_drafts.as_tensor(),
                entry.cand_ids.as_ref().map(Var::as_tensor),
                entry.cand_probs.as_ref().map(Var::as_tensor),
            )
            .map(Some);
        }

        let warmed = self.chain_warmed_up.contains(&key);
        self.prepare_chain_slot(&key, warmed);

        let hc_hidden = mtp.hc() * mtp.hidden();
        let refresh_tokens_var = Var::zeros((1, refresh_rows), DType::U32, device)?;
        let refresh_target_hidden_var = Var::zeros((1, refresh_rows, hc_hidden), dtype, device)?;
        let refresh_positions_var = Var::zeros((MROPE_DIMS, 1, refresh_rows), DType::F32, device)?;
        let refresh_block_tables_var =
            Var::zeros((refresh_rows, bucket_blocks), DType::U32, device)?;
        let refresh_context_lens_var = Var::zeros((refresh_rows,), DType::U32, device)?;
        let refresh_slot_mappings_var = Var::zeros((refresh_rows,), DType::I64, device)?;
        let last_idx_var = Var::zeros((batch,), DType::U32, device)?;

        let (chain_block_tables_var, chain_context_lens_var, chain_slot_mappings_var) =
            if n_chain > 0 {
                (
                    Some(Var::zeros((batch, bucket_blocks), DType::U32, device)?),
                    Some(Var::zeros((n_chain, batch), DType::U32, device)?),
                    Some(Var::zeros((n_chain, batch), DType::I64, device)?),
                )
            } else {
                (None, None, None)
            };

        let sparse_q_width = match sampling_key {
            MtpChainSamplingKey::AllGreedy => None,
            MtpChainSamplingKey::Sparse { q_width } => Some(q_width),
        };
        let row_params_var = sparse_q_width
            .map(|_| Var::zeros((batch, CHAIN_ROW_PARAM_STRIDE), DType::F32, device))
            .transpose()?;
        let uniforms_var = sparse_q_width
            .map(|_| Var::zeros((n_predict, batch), DType::F32, device))
            .transpose()?;
        let next_tokens_var = sparse_q_width
            .map(|_| Var::zeros((1, batch), DType::U32, device))
            .transpose()?;
        let all_drafts_var = Var::zeros((batch, n_predict), DType::U32, device)?;
        let cand_ids_var = sparse_q_width
            .map(|q_width| Var::zeros((batch, n_predict, q_width), DType::U32, device))
            .transpose()?;
        let cand_probs_var = sparse_q_width
            .map(|q_width| Var::zeros((batch, n_predict, q_width), DType::F32, device))
            .transpose()?;

        let stream = cuda_device.cuda_stream();
        let mut host_staging = CudaGraphHostStaging::new(stream.clone())?;
        {
            let refresh_tok = &self.refresh_tokens_host;
            let refresh_bt = &self.block_tables_host;
            let refresh_cl = &self.refresh_context_lens_host;
            let refresh_sm = &self.slot_mappings_host;
            let last_idx = &self.last_idx_host;
            let chain_bt = &self.chain_block_tables_host;
            let chain_cl = &self.chain_context_lens_host;
            let chain_sm = &self.chain_slot_mappings_host;
            let row_params_h = &self.row_params_host;
            let uniforms_h = &self.uniforms_host;
            let chain_bt_ref = chain_block_tables_var.as_ref();
            let chain_cl_ref = chain_context_lens_var.as_ref();
            let chain_sm_ref = chain_slot_mappings_var.as_ref();
            let row_params_ref = row_params_var.as_ref();
            let uniforms_ref = uniforms_var.as_ref();
            host_staging.update(|staging| {
                staging.copy_from_u32_slice(
                    "refresh_tokens",
                    location,
                    refresh_tok,
                    &refresh_tokens_var,
                )?;
                staging.copy_from_u32_slice(
                    "refresh_block_tables",
                    location,
                    refresh_bt,
                    &refresh_block_tables_var,
                )?;
                staging.copy_from_u32_slice(
                    "refresh_context_lens",
                    location,
                    refresh_cl,
                    &refresh_context_lens_var,
                )?;
                staging.copy_from_i64_slice(
                    "refresh_slot_mappings",
                    location,
                    refresh_sm,
                    &refresh_slot_mappings_var,
                )?;
                staging.copy_from_u32_slice("last_idx", location, last_idx, &last_idx_var)?;
                if let (Some(bt_var), Some(cl_var), Some(sm_var)) =
                    (chain_bt_ref, chain_cl_ref, chain_sm_ref)
                {
                    staging.copy_from_u32_slice(
                        "chain_block_tables",
                        location,
                        chain_bt,
                        bt_var,
                    )?;
                    staging.copy_from_u32_slice(
                        "chain_context_lens",
                        location,
                        chain_cl,
                        cl_var,
                    )?;
                    staging.copy_from_i64_slice(
                        "chain_slot_mappings",
                        location,
                        chain_sm,
                        sm_var,
                    )?;
                }
                if matches!(sampling_key, MtpChainSamplingKey::Sparse { .. }) {
                    staging.copy_from_f32_slice(
                        "row_params",
                        location,
                        row_params_h,
                        row_params_ref.expect("sparse row_params"),
                    )?;
                    staging.copy_from_f32_slice(
                        "uniforms",
                        location,
                        uniforms_h,
                        uniforms_ref.expect("sparse uniforms"),
                    )?;
                }
                Ok(())
            })?;
        }
        host_staging.order_before_graph()?;
        crate::cuda::graph::copy_tensor(&target_hidden, refresh_target_hidden_var.as_tensor())?;
        crate::cuda::graph::copy_tensor(&positions, refresh_positions_var.as_tensor())?;

        let graph_refresh_tokens = refresh_tokens_var.as_detached_tensor();
        let graph_refresh_target_hidden = refresh_target_hidden_var.as_detached_tensor();
        let graph_refresh_positions = refresh_positions_var.as_detached_tensor();
        let graph_last_idx = last_idx_var.as_detached_tensor();
        let refresh_metadata = make_mtp_paged_metadata(
            location,
            block_size,
            refresh_block_tables_var.as_detached_tensor(),
            refresh_context_lens_var.as_detached_tensor(),
            refresh_slot_mappings_var.as_detached_tensor(),
        );
        let mut chain_metadatas = Vec::with_capacity(n_chain);
        if let (Some(bt_var), Some(cl_var), Some(sm_var)) = (
            chain_block_tables_var.as_ref(),
            chain_context_lens_var.as_ref(),
            chain_slot_mappings_var.as_ref(),
        ) {
            let graph_chain_bt = bt_var.as_detached_tensor();
            let graph_chain_cl = cl_var.as_detached_tensor();
            let graph_chain_sm = sm_var.as_detached_tensor();
            for s in 0..n_chain {
                chain_metadatas.push(make_mtp_paged_metadata(
                    location,
                    block_size,
                    graph_chain_bt.clone(),
                    graph_chain_cl.i(s)?,
                    graph_chain_sm.i(s)?,
                ));
            }
        }
        let graph_row_params = row_params_var.as_ref().map(Var::as_detached_tensor);
        let graph_uniforms = uniforms_var.as_ref().map(Var::as_detached_tensor);
        let graph_next_tokens = next_tokens_var.as_ref().map(Var::as_detached_tensor);
        let graph_all_drafts = all_drafts_var.as_detached_tensor();
        let graph_cand_ids = cand_ids_var.as_ref().map(Var::as_detached_tensor);
        let graph_cand_probs = cand_probs_var.as_ref().map(Var::as_detached_tensor);
        let flash_params = FlashParams::empty(false);

        let run_chain = || -> Result<()> {
            let refresh_embeds = model
                .text
                .embed_tokens(&graph_refresh_tokens)?
                .to_dtype(dtype)?;
            let refresh_out = mtp.forward(
                &refresh_embeds,
                &graph_refresh_target_hidden,
                &graph_refresh_positions,
                MtpAttentionInputs {
                    kv_cache: kv_cache.clone(),
                    metadata: &refresh_metadata,
                    attention_mask: &AttentionMask::None,
                    flash_params: &flash_params,
                    chunk_ranges: None,
                },
            )?;
            let mut logits_hidden = refresh_out
                .logits_hidden
                .contiguous()?
                .index_select(&graph_last_idx, 1)?
                .contiguous()?;
            let mut chain_hidden = refresh_out
                .chain_hidden
                .unwrap_or(refresh_out.logits_hidden)
                .contiguous()?
                .index_select(&graph_last_idx, 1)?
                .contiguous()?;
            let mut chain_positions = graph_refresh_positions
                .index_select(&graph_last_idx, 2)?
                .contiguous()?;

            let mut greedy_cols = match sampling_key {
                MtpChainSamplingKey::AllGreedy => Vec::with_capacity(n_predict),
                MtpChainSamplingKey::Sparse { .. } => Vec::new(),
            };

            for step in 0..n_predict {
                let next_tokens = match sampling_key {
                    MtpChainSamplingKey::AllGreedy => {
                        let step_ids = model
                            .text
                            .lm_head_sharded_argmax(&**head, &logits_hidden)?
                            .reshape((batch,))?
                            .contiguous()?;
                        greedy_cols.push(step_ids.clone());
                        step_ids.reshape((1, batch))?
                    }
                    MtpChainSamplingKey::Sparse { q_width } => {
                        let packed = model
                            .text
                            .lm_head_sharded_topk_packed(&**head, &logits_hidden, q_width)?
                            .reshape((batch, 2 * q_width))?
                            .contiguous()?;
                        let step_uniforms =
                            graph_uniforms.as_ref().expect("sparse uniforms").i(step)?;
                        let next_toks = graph_next_tokens.as_ref().expect("sparse next_tokens");
                        super::text::sample_mtp_ranked_step_into(
                            &packed,
                            graph_row_params.as_ref().expect("sparse row_params"),
                            &step_uniforms,
                            next_toks,
                            &graph_all_drafts,
                            graph_cand_ids.as_ref().expect("sparse cand_ids"),
                            graph_cand_probs.as_ref().expect("sparse cand_probs"),
                            step,
                        )?;
                        next_toks.clone()
                    }
                };
                if step + 1 == n_predict {
                    break;
                }
                chain_positions = (chain_positions + 1.0)?;
                let chain_embeds = model.text.embed_tokens(&next_tokens)?.to_dtype(dtype)?;
                let step_out = mtp.forward(
                    &chain_embeds,
                    &chain_hidden,
                    &chain_positions,
                    MtpAttentionInputs {
                        kv_cache: kv_cache.clone(),
                        metadata: &chain_metadatas[step],
                        attention_mask: &AttentionMask::None,
                        flash_params: &flash_params,
                        chunk_ranges: None,
                    },
                )?;
                logits_hidden = step_out.logits_hidden.clone();
                chain_hidden = step_out
                    .chain_hidden
                    .unwrap_or(step_out.logits_hidden)
                    .contiguous()?;
            }

            if matches!(sampling_key, MtpChainSamplingKey::AllGreedy) {
                let stacked = if n_predict == 1 {
                    greedy_cols
                        .pop()
                        .expect("non-empty greedy draft")
                        .reshape((batch, 1))?
                } else {
                    Tensor::stack(&greedy_cols, 1)?.contiguous()?
                };
                crate::cuda::graph::copy_tensor(&stacked, all_drafts_var.as_tensor())?;
            }
            Ok(())
        };

        if !warmed {
            run_chain()?;
            self.chain_warmed_up.insert(key);
            return slice_chain_output(
                real_batch,
                batch,
                all_drafts_var.as_tensor(),
                cand_ids_var.as_ref().map(Var::as_tensor),
                cand_probs_var.as_ref().map(Var::as_tensor),
            )
            .map(Some);
        }

        let graph = {
            device.synchronize()?;
            let _memory_pool_guard = prepare_cuda_graph_memory_pool(&stream)?;
            let _gguf_scope = mistralrs_quant::V100GgufCaptureScope::new(&stream)?;
            let restore = disable_event_tracking_for_capture(&stream);
            if let Err(err) = stream.begin_capture(
                candle_core::cuda::cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED,
            ) {
                restore_event_tracking_after_capture(&stream, restore);
                return Err(candle_core::Error::msg(err.to_string())
                    .context("MTP chain CUDA graph begin capture failed"));
            }

            if let Err(err) = run_chain() {
                end_cuda_capture_discard(&stream);
                restore_event_tracking_after_capture(&stream, restore);
                return Err(err);
            }
            let graph = match CudaGraphHandle::end_capture(&stream) {
                Ok(Some(graph)) => graph,
                Ok(None) => {
                    restore_event_tracking_after_capture(&stream, restore);
                    return Ok(None);
                }
                Err(err) => {
                    restore_event_tracking_after_capture(&stream, restore);
                    return Err(err);
                }
            };
            restore_event_tracking_after_capture(&stream, restore);

            graph.upload()?;
            graph
        };
        graph.launch()?;
        host_staging.record_graph_complete()?;
        let out = slice_chain_output(
            real_batch,
            batch,
            all_drafts_var.as_tensor(),
            cand_ids_var.as_ref().map(Var::as_tensor),
            cand_probs_var.as_ref().map(Var::as_tensor),
        )?;
        self.chain_entries.insert(
            key,
            MtpChainGraphEntry {
                refresh_tokens: refresh_tokens_var,
                refresh_target_hidden: refresh_target_hidden_var,
                refresh_positions: refresh_positions_var,
                refresh_block_tables: refresh_block_tables_var,
                refresh_context_lens: refresh_context_lens_var,
                refresh_slot_mappings: refresh_slot_mappings_var,
                last_idx: last_idx_var,
                chain_block_tables: chain_block_tables_var,
                chain_context_lens: chain_context_lens_var,
                chain_slot_mappings: chain_slot_mappings_var,
                row_params: row_params_var,
                uniforms: uniforms_var,
                _next_tokens: next_tokens_var,
                all_drafts: all_drafts_var,
                cand_ids: cand_ids_var,
                cand_probs: cand_probs_var,
                host_staging,
                graph,
            },
        );
        touch_lru_key(&mut self.chain_order, key);
        Ok(Some(out))
    }
}

#[cfg(feature = "cuda")]
fn max_verify_graph_batch(depth: usize) -> usize {
    match depth {
        3 | 4 => GROUPED_VERIFY_GRAPH_MAX_BATCH,
        5 => VERIFY_GRAPH_DEPTH5_MAX_BATCH,
        7 => VERIFY_GRAPH_DEPTH7_MAX_BATCH,
        _ => (crate::moe::GROUPED_PREFILL_MIN_TOKENS - 1) / (1 + depth),
    }
}

pub(super) enum MtpRawTailScope {
    Prefill {
        owners: Vec<(usize, u32)>,
        capacity: usize,
        is_final_prompt_chunk: bool,
        chunk_ranges: Vec<(usize, usize)>,
    },
    Propose {
        owners: Vec<(usize, u32)>,
        base_lens: Vec<usize>,
        capacity: usize,
        call_idx: usize,
    },
}

struct MtpRawTailScopeGuard<'a> {
    slot: &'a Mutex<Option<MtpRawTailScope>>,
}

impl Drop for MtpRawTailScopeGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.slot.lock() {
            *guard = None;
        }
    }
}

impl Qwen4ExpModel {
    fn mtp_n_predict(&self) -> usize {
        self.mtp_n_predict.load(Ordering::Relaxed)
    }

    #[cfg(feature = "v100")]
    fn dflash_proposer(&self) -> Option<Arc<QwenDFlashProposer>> {
        self.dflash
            .lock()
            .expect("dflash proposer poisoned")
            .clone()
    }

    fn has_dflash(&self) -> bool {
        #[cfg(feature = "v100")]
        {
            self.dflash
                .lock()
                .expect("dflash proposer poisoned")
                .is_some()
        }
        #[cfg(not(feature = "v100"))]
        {
            false
        }
    }

    fn mtp_head(&self) -> Result<&Qwen4ExpMtpHead> {
        self.text
            .mtp
            .as_ref()
            .ok_or_else(|| candle_core::Error::msg("Qwen4-Exp MTP head is not loaded"))
    }

    fn mtp_graphs_disabled_for_host_kv(&self) -> bool {
        self.text.has_cold_qsa_tier() || crate::v100::qsa_cold_tier::host_kv_enabled()
    }

    fn enter_mtp_raw_tail_scope(&self, scope: MtpRawTailScope) -> MtpRawTailScopeGuard<'_> {
        *self
            .mtp_raw_tail_scope
            .lock()
            .expect("mtp raw-tail scope poisoned") = Some(scope);
        MtpRawTailScopeGuard {
            slot: &self.mtp_raw_tail_scope,
        }
    }

    fn resolve_mtp_owners(
        &self,
        seq_ids: &[usize],
        sequences: Option<&[&crate::sequence::Sequence]>,
    ) -> Result<(Vec<(usize, u32)>, usize)> {
        let hybrid = self.text.cache.hybrid();
        let capacity = hybrid.recurrent_capacity();
        let mut fallback_slots: Option<Vec<(usize, u32)>> = None;
        let mut owners = Vec::with_capacity(seq_ids.len());
        for (idx, &seq_id) in seq_ids.iter().enumerate() {
            let slot_from_seq = sequences
                .and_then(|seqs| seqs.get(idx))
                .and_then(|seq| seq.recurrent_state_idx())
                .map(|slot| u32::try_from(slot).map_err(candle_core::Error::wrap))
                .transpose()?;
            let slot = match slot_from_seq {
                Some(slot) => slot,
                None => {
                    let current = match &fallback_slots {
                        Some(current) => current,
                        None => {
                            fallback_slots = Some(hybrid.current_sequence_slots()?);
                            fallback_slots.as_ref().expect("populated above")
                        }
                    };
                    current
                        .iter()
                        .find_map(|&(owner, slot)| (owner == seq_id).then_some(slot))
                        .ok_or_else(|| {
                            candle_core::Error::msg(format!(
                                "MTP raw-tail missing recurrent slot for sequence {seq_id}"
                            ))
                        })?
                }
            };
            owners.push((seq_id, slot));
        }
        Ok((owners, capacity))
    }
}

impl BuiltinMtpHost for Qwen4ExpModel {
    fn mtp_device(&self) -> &Device {
        self.mtp_head().expect("MTP head is loaded").device()
    }

    fn mtp_dtype(&self) -> DType {
        self.mtp_head().expect("MTP head is loaded").dtype()
    }

    fn mtp_kv_layer_idx(&self) -> usize {
        self.mtp_head().expect("MTP head is loaded").kv_layer_idx()
    }

    fn mtp_embed_tokens(&self, tokens: &Tensor) -> Result<Tensor> {
        self.text.embed_tokens(tokens)
    }

    fn mtp_forward(
        &self,
        input_embeds: &Tensor,
        target_hidden: &Tensor,
        positions: &Tensor,
        attention: MtpAttentionInputs<'_>,
    ) -> Result<MtpDraftOutput> {
        let mtp = self.mtp_head()?;
        let scope_snapshot = if self.text.mtp_raw_tail_enabled {
            let mut guard = self
                .mtp_raw_tail_scope
                .lock()
                .expect("mtp raw-tail scope poisoned");
            match guard.as_mut() {
                Some(MtpRawTailScope::Propose {
                    owners,
                    base_lens,
                    capacity,
                    call_idx,
                }) => {
                    let idx = *call_idx;
                    *call_idx += 1;
                    Some((
                        owners.clone(),
                        *capacity,
                        (idx == 0).then(|| base_lens.clone()),
                    ))
                }
                _ => None,
            }
        } else {
            None
        };
        let raw_tail = scope_snapshot
            .as_ref()
            .map(|(owners, capacity, base_lens)| {
                let mode = match base_lens {
                    Some(base_lens) => MtpRawTailMode::Refresh { base_lens },
                    None => MtpRawTailMode::Chain,
                };
                MtpRawTailCall {
                    owners,
                    capacity: *capacity,
                    mode,
                }
            });
        mtp.forward_with_raw_tail(
            input_embeds,
            target_hidden,
            positions,
            attention,
            raw_tail.as_ref(),
        )
    }

    fn mtp_prefill_kv_only(
        &self,
        input_embeds: &Tensor,
        target_hidden: &Tensor,
        positions: &Tensor,
        attention: MtpAttentionInputs<'_>,
    ) -> Result<()> {
        let mtp = self.mtp_head()?;
        let scope_snapshot = if self.text.mtp_raw_tail_enabled {
            let guard = self
                .mtp_raw_tail_scope
                .lock()
                .expect("mtp raw-tail scope poisoned");
            match guard.as_ref() {
                Some(MtpRawTailScope::Prefill {
                    owners,
                    capacity,
                    is_final_prompt_chunk,
                    chunk_ranges,
                }) => Some((
                    owners.clone(),
                    *capacity,
                    *is_final_prompt_chunk,
                    chunk_ranges.clone(),
                )),
                _ => None,
            }
        } else {
            None
        };
        let raw_tail = scope_snapshot
            .as_ref()
            .map(
                |(owners, capacity, is_final, chunk_ranges)| MtpRawTailCall {
                    owners,
                    capacity: *capacity,
                    mode: MtpRawTailMode::Prefill {
                        is_final_prompt_chunk: *is_final,
                        chunk_ranges,
                    },
                },
            );
        mtp.prefill_kv_only_with_raw_tail(
            input_embeds,
            target_hidden,
            positions,
            attention,
            raw_tail.as_ref(),
        )
    }

    fn mtp_prefill_needs_causal_mask(&self) -> bool {
        !self.text.raw_tail_enabled
            || self.text.cfg.sliding_window.is_some()
            || !self.text.device.is_cuda()
    }

    fn mtp_draft_logits(&self, hidden: &Tensor) -> Result<Tensor> {
        let draft_head = self.draft_lm_head.lock().expect("draft lm_head poisoned");
        let head = draft_head.as_ref().unwrap_or_else(|| self.text.lm_head());
        self.text.lm_head_forward(&**head, hidden)?.squeeze(0)
    }

    #[cfg(feature = "cuda")]
    fn mtp_try_step_graph(&self, args: MtpStepGraphArgs<'_>) -> Result<Option<(Tensor, Tensor)>> {
        if self.mtp_graphs_disabled_for_host_kv() {
            return Ok(None);
        }
        let head = self
            .draft_lm_head
            .lock()
            .expect("draft lm_head poisoned")
            .clone()
            .unwrap_or_else(|| self.text.lm_head().clone());
        let mut graphs = self.mtp_graphs.lock().expect("mtp graphs poisoned");
        graphs.try_step(MtpGraphStepCtx {
            model: self,
            head: &head,
            args,
        })
    }

    #[cfg(feature = "cuda")]
    fn mtp_supports_propose_chain(
        &self,
        batch: usize,
        pad_width: usize,
        paged_meta: &PagedAttentionMeta,
    ) -> bool {
        #[cfg(feature = "v100")]
        {
            if self.mtp_graphs_disabled_for_host_kv() {
                return false;
            }
            let Some(padded_batch) = mtp_chain_batch_bucket(batch) else {
                return false;
            };
            crate::pipeline::cuda_graph::cuda_decode_graphs_enabled()
                && paged_meta.sliding_window.is_none()
                && pad_width > 0
                && padded_batch.saturating_mul(pad_width) <= MAX_MTP_GRAPH_ROWS
                && self.mtp_head().is_ok_and(|mtp| mtp.device().is_cuda())
        }
        #[cfg(not(feature = "v100"))]
        {
            let _ = (batch, pad_width, paged_meta);
            false
        }
    }

    #[cfg(feature = "cuda")]
    fn mtp_try_propose_chain(
        &self,
        args: MtpChainProposeArgs<'_>,
    ) -> Result<Option<MtpChainProposeOut>> {
        #[cfg(feature = "v100")]
        {
            if self.mtp_graphs_disabled_for_host_kv() {
                return Ok(None);
            }
            let head = self
                .draft_lm_head
                .lock()
                .expect("draft lm_head poisoned")
                .clone()
                .unwrap_or_else(|| self.text.lm_head().clone());
            let mut graphs = self.mtp_graphs.lock().expect("mtp graphs poisoned");
            graphs.try_propose_chain(MtpChainGraphCtx {
                model: self,
                head: &head,
                args,
            })
        }
        #[cfg(not(feature = "v100"))]
        {
            let _ = args;
            Ok(None)
        }
    }

    fn mtp_spec_capture(&self) -> Option<SpecCapture> {
        self.text.last_spec_capture()
    }

    fn mtp_full_capture(&self) -> Option<SpecCapture> {
        self.text.last_full_capture()
    }
}

impl SpeculativeTargetMixin for Qwen4ExpModel {
    fn attach_speculative(
        &mut self,
        config: SpeculativeConfig,
    ) -> Result<Option<SpeculativeAttachInfo>> {
        self.attach_speculative_with_runtime(config, MtpRuntimeConfig::default())
    }

    fn attach_speculative_with_runtime(
        &mut self,
        config: SpeculativeConfig,
        _runtime: MtpRuntimeConfig,
    ) -> Result<Option<SpeculativeAttachInfo>> {
        let SpeculativeConfig::Mtp(config) = config else {
            self.mtp_n_predict.store(0, Ordering::Relaxed);
            self.mtp5_ema.lock().expect("mtp5 ema poisoned").reset();
            #[cfg(feature = "v100")]
            {
                *self.dflash.lock().expect("dflash proposer poisoned") = None;
            }
            self.text.set_dflash_tap_layers(Vec::new());
            self.text.set_store_spec_hidden(false);
            return Ok(None);
        };
        if !config.is_builtin() {
            #[cfg(feature = "v100")]
            {
                let dir = config.resolve_path()?;
                let dflash_cfg = QwenDFlashConfig::read(&dir)?;
                let max_drafts = dflash_cfg.block_size.saturating_sub(1);
                let n_predict = config.n_predict.unwrap_or(max_drafts);
                if n_predict == 0 || n_predict > max_drafts {
                    candle_core::bail!(
                        "Qwen DFlash2 n_predict {n_predict} must be in 1..={max_drafts}."
                    );
                }
                let mask_id = Tensor::new(&[dflash_cfg.mask_token_id], &self.text.device)?;
                let mask_embed = self.text.embed_tokens(&mask_id)?;
                let mut drafter = QwenDFlashProposer::load(
                    &config,
                    &self.text.device,
                    self.text.drafter_comm(),
                    mask_embed,
                )?;
                let mut attached_w4_head = false;
                if config.draft_lm_head_isq.is_none()
                    && dflash2::draft_head_w4_enabled(&self.text.device)
                {
                    let lm_head = self.text.lm_head();
                    let weight_f16 = match lm_head.unquant_weight_bias() {
                        Some((w, None)) => Some(w.to_dtype(DType::F16)?.contiguous()?),
                        Some((_, Some(_))) => None,
                        None => lm_head
                            .dequantize_w()
                            .ok()
                            .and_then(|w| w.to_dtype(DType::F16).ok())
                            .and_then(|w| w.contiguous().ok()),
                    };
                    if let Some(w_f16) = weight_f16 {
                        if let Ok((n, k)) = w_f16.dims2() {
                            if n >= dflash2::CANDIDATES
                                && n.is_multiple_of(W4_HEAD_N_ALIGN)
                                && k == drafter.hidden_size()
                                && k.is_multiple_of(crate::v100::glm5_drafter::W4_GROUP)
                            {
                                let w4 =
                                    crate::v100::glm5_drafter::DrafterW4Weight::quantize(&w_f16)?;
                                let peers = self
                                    .text
                                    .drafter_comm()
                                    .and_then(|comm| comm.v100_gather_peers());
                                drafter = drafter.with_draft_head_w4(w4, peers);
                                attached_w4_head = true;
                            }
                        }
                    }
                }
                let drafter = Arc::new(drafter);
                self.mtp_n_predict.store(n_predict, Ordering::Relaxed);
                self.mtp_auto_depth.store(false, Ordering::Relaxed);
                self.mtp5_ema.lock().expect("mtp5 ema poisoned").reset();
                self.text
                    .set_dflash_tap_layers(drafter.tap_layers().to_vec());
                self.text
                    .set_gdn_fast_ring_target_lanes(n_predict.saturating_add(2));
                self.text.enable_gdn_fast_ring_for_spec()?;
                self.text.set_store_spec_hidden(true);
                let draft_head = if attached_w4_head {
                    None
                } else {
                    match config.draft_lm_head_isq {
                        Some(ty) => Some(self.text.lm_head().clone().apply_isq(
                            Some(ty),
                            self.text.device.clone(),
                            &std::sync::atomic::AtomicUsize::new(0),
                            None,
                            mistralrs_quant::QuantizeOntoGuard::new(),
                        )?),
                        None if self.text.lm_head().unquant_weight_bias().is_some() => Some(
                            mistralrs_quant::v100_quantize_linear_w8(self.text.lm_head().clone())?,
                        ),
                        None => None,
                    }
                };
                *self.draft_lm_head.lock().expect("draft lm_head poisoned") = draft_head;
                #[cfg(feature = "cuda")]
                self.mtp_graphs.lock().expect("mtp graphs poisoned").clear();
                let label = format!("DFlash2 block{}", drafter.block_size());
                *self.dflash.lock().expect("dflash proposer poisoned") = Some(drafter);
                return Ok(Some(SpeculativeAttachInfo::mtp(label, n_predict)));
            }
            #[cfg(not(feature = "v100"))]
            candle_core::bail!("Qwen4-Exp supports only its built-in MTP head as a drafter.");
        }
        #[cfg(feature = "v100")]
        {
            *self.dflash.lock().expect("dflash proposer poisoned") = None;
        }
        self.text.set_dflash_tap_layers(Vec::new());
        if self.text.mtp.is_none() {
            candle_core::bail!(
                "The built-in MTP head was not loaded; pass `--mtp` when loading the model."
            );
        }
        let n_predict = config.n_predict.unwrap_or(AUTO_MAX_DEPTH);
        if n_predict == 0 {
            candle_core::bail!("MTP n_predict must be at least 1.");
        }
        self.mtp_n_predict.store(n_predict, Ordering::Relaxed);
        self.mtp_auto_depth
            .store(config.n_predict.is_none(), Ordering::Relaxed);
        self.mtp5_ema.lock().expect("mtp5 ema poisoned").reset();
        #[cfg(feature = "v100")]
        self.text
            .set_gdn_fast_ring_target_lanes(n_predict.saturating_add(2));
        self.text.set_store_spec_hidden(true);
        let draft_head = match config.draft_lm_head_isq {
            Some(ty) => Some(self.text.lm_head().clone().apply_isq(
                Some(ty),
                self.text.device.clone(),
                &std::sync::atomic::AtomicUsize::new(0),
                None,
                mistralrs_quant::QuantizeOntoGuard::new(),
            )?),
            #[cfg(feature = "v100")]
            None if self.text.lm_head().unquant_weight_bias().is_some() => Some(
                mistralrs_quant::v100_quantize_linear_w8(self.text.lm_head().clone())?,
            ),
            None => None,
        };
        *self.draft_lm_head.lock().expect("draft lm_head poisoned") = draft_head;
        #[cfg(feature = "cuda")]
        self.mtp_graphs.lock().expect("mtp graphs poisoned").clear();
        Ok(Some(SpeculativeAttachInfo::mtp(
            "built-in".to_string(),
            n_predict,
        )))
    }

    fn has_speculative_proposer(&self) -> bool {
        self.mtp_n_predict() > 0
    }

    fn supports_speculative_prompt_bootstrap(&self) -> bool {
        self.mtp_n_predict() > 0
    }

    fn speculative_prefix_replay(&self) -> SpeculativePrefixReplay {
        if self.mtp_n_predict() == 0 {
            return SpeculativePrefixReplay::NotRequired;
        }
        #[cfg(feature = "v100")]
        if self.has_dflash() {
            return SpeculativePrefixReplay::Suffix(dflash2::WINDOW);
        }
        BUILTIN_MTP_PREFIX_REPLAY
    }

    fn supports_recurrent_speculative_transitions(&self) -> bool {
        self.text.supports_recurrent_speculative_transitions()
    }

    fn speculative_verify_mutates_recurrent_state(&self) -> bool {
        self.text.speculative_verify_mutates_recurrent_state()
    }

    fn reserve_recurrent_speculative_transition_storage(&self) -> Result<bool> {
        self.text.reserve_recurrent_transition_storage()
    }

    fn apply_recurrent_speculative_transitions_for_current_batch(&self) -> Result<bool> {
        self.text.apply_current_recurrent_transitions()
    }

    fn flush_recurrent_state_for_current_batch(&self) -> Result<()> {
        self.text.flush_current_recurrent_state()
    }

    fn flush_recurrent_speculative_transitions(&self, seq_ids: &[usize]) -> Result<()> {
        self.text.flush_recurrent_transitions_for_sequences(seq_ids)
    }

    fn speculative_plan(&self, batch_size: usize) -> Option<SpeculativeBatchPlan> {
        let n = self.mtp_n_predict();
        if n == 0 {
            return None;
        }
        #[cfg(feature = "v100")]
        if self.has_dflash() {
            let depth = if batch_size <= dflash2::BLOCK_ROWS {
                n
            } else {
                n.min(MTP_MULTI_BATCH_MAX_DEPTH)
            };
            return Some(SpeculativeBatchPlan::new(depth).without_target_hiddens());
        }
        let single_depth = if self.mtp_auto_depth.load(Ordering::Relaxed) {
            n
        } else {
            self.mtp5_ema
                .lock()
                .expect("mtp5 ema poisoned")
                .single_batch_depth(n)
        };
        let depth = b_aware_depth(n, batch_size, single_depth);
        Some(SpeculativeBatchPlan::new(depth).without_target_hiddens())
    }

    fn speculative_observe(&self, observation: SpeculativeBatchObservation) {
        if self.has_dflash() {
            return;
        }
        if self.mtp_n_predict() > MTP_MULTI_BATCH_MAX_DEPTH
            && !self.mtp_auto_depth.load(Ordering::Relaxed)
        {
            self.mtp5_ema
                .lock()
                .expect("mtp5 ema poisoned")
                .observe(observation);
        }
    }

    fn speculative_depth_candidates(&self) -> Vec<usize> {
        if !self.has_dflash() && self.mtp_auto_depth.load(Ordering::Relaxed) {
            AUTO_DEPTHS.to_vec()
        } else {
            Vec::new()
        }
    }

    fn speculative_graph_plans(&self) -> Vec<SpeculativeGraphPlan> {
        if self.has_dflash() {
            let n = self.mtp_n_predict();
            if n == 0 {
                return Vec::new();
            }
            let mut depths = vec![n];
            if n > MTP_MULTI_BATCH_MAX_DEPTH {
                depths.push(MTP_MULTI_BATCH_MAX_DEPTH);
            }
            return depths
                .into_iter()
                .map(|depth| {
                    #[cfg(feature = "cuda")]
                    let max_batch = Some(max_verify_graph_batch(depth));
                    #[cfg(not(feature = "cuda"))]
                    let max_batch = None;
                    SpeculativeGraphPlan::new(depth, max_batch)
                })
                .collect();
        }
        let candidates = self.speculative_depth_candidates();
        build_speculative_graph_plans(self.mtp_n_predict(), &candidates)
    }

    fn evict_speculative_cuda_graphs(&self, max_entries: usize) -> usize {
        if max_entries == usize::MAX {
            self.text.clear_spec_captures();
            self.text.purge_cold_qsa_scratch();
        }
        #[cfg(feature = "v100")]
        let dflash_evicted = self
            .dflash_proposer()
            .map_or(0, |d| d.evict_cuda_graphs(max_entries));
        #[cfg(not(feature = "v100"))]
        let dflash_evicted = 0;
        #[cfg(feature = "cuda")]
        {
            dflash_evicted
                + self
                    .mtp_graphs
                    .lock()
                    .expect("mtp graphs poisoned")
                    .evict_lru(max_entries)
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = max_entries;
            dflash_evicted
        }
    }

    fn take_speculative_graph_state(&self) -> Option<Box<dyn SpeculativeGraphState>> {
        self.text
            .take_spec_graph_state()
            .map(|state| Box::new(state) as Box<dyn SpeculativeGraphState>)
    }

    fn install_speculative_graph_state(&self, state: &dyn SpeculativeGraphState) -> Result<()> {
        let state = state
            .as_any()
            .downcast_ref::<SpecGraphState>()
            .ok_or_else(|| {
                candle_core::Error::msg("foreign speculative graph state for Qwen4-Exp")
            })?;
        self.text.install_spec_graph_state(state)
    }

    fn speculative_prepare_propose(
        &mut self,
        ctx: SpeculativeProposePrepareCtx<'_>,
    ) -> Result<Option<Box<dyn SpeculativeProposePreparation>>> {
        if is_sharded_verify_full_logits_request(&ctx) {
            return Ok(self
                .text
                .verify_full_logits_from_capture()?
                .map(|logits| Box::new(ShardedVerifyFullLogits(logits)) as _));
        }
        #[cfg(feature = "v100")]
        if is_greedy_chain_prep_request(&ctx) || is_sparse_chain_prep_request(&ctx) {
            let is_sparse = is_sparse_chain_prep_request(&ctx);
            let Some(drafter) = self.dflash_proposer() else {
                return Ok(None);
            };
            let Some(capture) = self.text.last_spec_capture() else {
                return Ok(None);
            };
            if capture.taps.len() != drafter.tap_layers().len() {
                return Ok(None);
            }
            let (capture_batch, source_rows, _) = capture.taps[0].dims3()?;
            let hidden_size = drafter.hidden_size();
            let flat_taps: Vec<Tensor> = capture
                .taps
                .iter()
                .map(|t| {
                    t.contiguous()?
                        .reshape((capture_batch * source_rows, hidden_size))
                })
                .collect::<Result<Vec<_>>>()?;
            let tap_refs: [&Tensor; 5] = [
                &flat_taps[0],
                &flat_taps[1],
                &flat_taps[2],
                &flat_taps[3],
                &flat_taps[4],
            ];
            let draft_head = self.draft_lm_head.lock().expect("draft lm_head poisoned");
            let head = draft_head.as_ref().unwrap_or_else(|| self.text.lm_head());
            if is_sparse {
                let Some(req) = take_sparse_chain_verify_request() else {
                    return Ok(None);
                };
                return Ok(drafter
                    .try_chain_sparse_b1(&dflash2::SparseChainInputs {
                        seq_id: req.seq_id,
                        base_len: req.base_len,
                        staged_len: req.staged_len,
                        vocab_bound: req.vocab_bound,
                        packed_logits: &req.packed_logits,
                        prev_drafts: &req.prev_drafts,
                        q_token_ids: req.q_token_ids.as_ref(),
                        q_probs: req.q_probs.as_ref(),
                        sampling: req.sampling,
                        seq_rng: &req.seq_rng,
                        taps: &tap_refs,
                        source_rows,
                        head: &**head,
                    })?
                    .map(|handle| Box::new(handle) as Box<dyn SpeculativeProposePreparation>));
            }
            let Some(req) = take_greedy_chain_verify_request() else {
                return Ok(None);
            };
            return Ok(drafter
                .try_chain_greedy_b1(&dflash2::GreedyChainInputs {
                    seq_id: req.seq_id,
                    base_len: req.base_len,
                    staged_len: req.staged_len,
                    vocab_bound: req.vocab_bound,
                    packed_logits: &req.packed_logits,
                    prev_drafts: &req.prev_drafts,
                    taps: &tap_refs,
                    source_rows,
                    head: &**head,
                })?
                .map(|handle| Box::new(handle) as Box<dyn SpeculativeProposePreparation>));
        }
        Ok(None)
    }

    fn speculative_propose(
        &mut self,
        ctx: SpeculativeProposeBatchCtx<'_>,
    ) -> Result<Option<SpeculativeProposalBatch>> {
        #[cfg(feature = "v100")]
        if let Some(drafter) = self.dflash_proposer() {
            use rand::Rng;

            let steps = ctx.proposal_len.min(dflash2::DRAFTS);
            let allow_stochastic =
                drafter.draft_sampling_method() != MtpDraftSamplingMethod::Greedy;
            if let Some(ready) = ctx
                .preparation
                .and_then(|p| p.as_any().downcast_ref::<dflash2::ChainedProposeReady>())
            {
                let expected_sampling_key = if allow_stochastic
                    && ctx.sequences.len() == 1
                    && !can_greedy_device_verify(ctx.sequences[0])
                {
                    sparse_rejection_plan(ctx.sequences[0]).map(|sp| {
                        (
                            sp.inverse_temperature.to_bits(),
                            sp.top_k,
                            sp.top_p.to_bits(),
                            sp.min_p.to_bits(),
                        )
                    })
                } else {
                    None
                };
                if ctx.seq_ids == [ready.seq_id]
                    && ctx.sampled_tokens == [ready.bonus]
                    && ctx.base_lens == [ready.next_base_len]
                    && ctx.target_rows == [(0, ready.keep_rows)]
                    && steps == ready.steps
                    && steps == ctx.proposal_len
                    && ready.sampling_key == expected_sampling_key
                {
                    return Ok(Some(dflash2::finalize_chained_propose(ready)?));
                }
            }

            let capture = match self.text.last_spec_capture() {
                Some(cap) if cap.taps.len() == drafter.tap_layers().len() => cap,
                _ => return Ok(None),
            };
            let (capture_batch, source_rows, _) = capture.taps[0].dims3()?;
            let hidden_size = drafter.hidden_size();
            let flat_taps: Vec<Tensor> = capture
                .taps
                .iter()
                .map(|t| {
                    t.contiguous()?
                        .reshape((capture_batch * source_rows, hidden_size))
                })
                .collect::<Result<Vec<_>>>()?;
            let tap_refs: [&Tensor; 5] = [
                &flat_taps[0],
                &flat_taps[1],
                &flat_taps[2],
                &flat_taps[3],
                &flat_taps[4],
            ];
            let mut slots = Vec::with_capacity(ctx.seq_ids.len());
            for (i, &seq_id) in ctx.seq_ids.iter().enumerate() {
                let (batch_idx, count) = ctx.target_rows[i];
                let seq = ctx.sequences[i];
                let sampling = if allow_stochastic && !can_greedy_device_verify(seq) {
                    sparse_rejection_plan(seq).map(|sp| {
                        let seq_rng = seq.sampling_rng(&ctx.rng);
                        let mut guard = seq_rng
                            .lock()
                            .expect("could not lock sequence sampling rng");
                        let uniforms: Vec<f32> =
                            (0..steps).map(|_| guard.random::<f32>()).collect();
                        QwenDFlashSamplingSlot {
                            inv_temp: sp.inverse_temperature,
                            top_k: sp.top_k,
                            top_p: sp.top_p,
                            min_p: sp.min_p,
                            uniforms,
                        }
                    })
                } else {
                    None
                };
                slots.push(QwenDFlashProposeSlot {
                    seq_id,
                    anchor: ctx.sampled_tokens[i],
                    batch_idx,
                    base_len: ctx.base_lens[i],
                    count,
                    sampling,
                });
            }
            let draft_head = self.draft_lm_head.lock().expect("draft lm_head poisoned");
            let head = draft_head.as_ref().unwrap_or_else(|| self.text.lm_head());
            let head_shard =
                self.text
                    .lm_head_shard_info()
                    .map(|(ar, rank, world_size, local_vocab)| QwenDFlashHeadShard {
                        all_reduce: ar,
                        rank,
                        world_size,
                        local_vocab,
                    });
            let embed_fn = |ids: &Tensor| self.text.embed_tokens(ids);
            let batch = drafter.propose_batch(&QwenDFlashProposeInputs {
                taps: &tap_refs,
                source_rows,
                slots: &slots,
                embed_fn: &embed_fn,
                steps,
                head: &**head,
                head_shard,
                use_graphs: crate::pipeline::cuda_graph::cuda_decode_graphs_enabled(),
            })?;
            return Ok(Some(batch));
        }
        let _raw_tail_guard = if self.text.mtp_raw_tail_enabled {
            let (owners, capacity) = self.resolve_mtp_owners(ctx.seq_ids, Some(ctx.sequences))?;
            Some(self.enter_mtp_raw_tail_scope(MtpRawTailScope::Propose {
                owners,
                base_lens: ctx.base_lens.to_vec(),
                capacity,
                call_idx: 0,
            }))
        } else {
            None
        };
        self.mtp_proposer.propose(self, ctx, self.mtp_n_predict())
    }

    fn release_speculative_sequences(&mut self, seq_ids: &[usize]) -> Result<()> {
        #[cfg(feature = "cuda")]
        if !seq_ids.is_empty() {
            crate::pipeline::cuda_graph::invalidate_b1_spec_input_ready();
        }
        let flush_result = self.text.flush_recurrent_transitions_for_sequences(seq_ids);
        #[cfg(feature = "v100")]
        if let Some(drafter) = self.dflash_proposer() {
            drafter.release_sequences(seq_ids);
        }
        self.mtp_proposer.release_sequences(seq_ids);
        flush_result
    }

    fn speculative_target_hiddens(&self, rows: &[(usize, usize)]) -> Result<Option<Tensor>> {
        let Some(capture) = self.text.last_spec_capture() else {
            return Ok(None);
        };
        let hidden = capture_hidden(&capture)?;
        let gathered = rows
            .iter()
            .map(|(batch_idx, row)| hidden.i((*batch_idx, *row)))
            .collect::<Result<Vec<_>>>()?;
        Ok(Some(Tensor::stack(&gathered, 0)?))
    }

    fn speculative_prefill(&mut self, ctx: SpeculativePrefillCtx<'_>) -> Result<()> {
        if self.mtp_n_predict() == 0 {
            return Ok(());
        }
        #[cfg(feature = "v100")]
        if let Some(drafter) = self.dflash_proposer() {
            let Some(capture) = self.text.last_full_capture() else {
                return Ok(());
            };
            if capture.taps.len() != drafter.tap_layers().len() {
                return Ok(());
            }
            let (capture_batch, capture_rows, _) = capture.taps[0].dims3()?;
            let routing = SpeculativeTapRouting::new(
                ctx.capture_layout(),
                capture_batch,
                capture_rows,
                ctx.batch_indices,
                ctx.chunk_ranges,
            )?;
            let hidden_size = drafter.hidden_size();
            let flat_taps: Vec<Tensor> = capture
                .taps
                .iter()
                .map(|t| {
                    t.contiguous()?
                        .reshape((capture_batch * capture_rows, hidden_size))
                })
                .collect::<Result<Vec<_>>>()?;
            let tap_refs: [&Tensor; 5] = [
                &flat_taps[0],
                &flat_taps[1],
                &flat_taps[2],
                &flat_taps[3],
                &flat_taps[4],
            ];
            let spans: Vec<(usize, usize, usize)> = routing
                .spans()
                .iter()
                .zip(ctx.chunk_ranges)
                .map(|(span, &(start_pos, _))| {
                    let src_start =
                        span.capture_batch_idx() * capture_rows + span.capture_row_start();
                    (src_start, span.rows(), start_pos)
                })
                .collect();
            return drafter.prefill_append(&tap_refs, ctx.seq_ids, &spans);
        }
        let _raw_tail_guard = if self.text.mtp_raw_tail_enabled {
            let (owners, capacity) = self.resolve_mtp_owners(ctx.seq_ids, None)?;
            Some(self.enter_mtp_raw_tail_scope(MtpRawTailScope::Prefill {
                owners,
                capacity,
                is_final_prompt_chunk: ctx.is_final_prompt_chunk,
                chunk_ranges: ctx.chunk_ranges.to_vec(),
            }))
        } else {
            None
        };
        self.mtp_proposer.prefill(self, ctx)
    }

    fn speculative_commit(&mut self, rows: &[SpeculativeCommitRow]) -> Result<()> {
        let rejected = rows
            .iter()
            .filter(|row| !row.accepted_all)
            .map(|row| (row.batch_idx, row.keep_rows))
            .collect::<Vec<_>>();
        let transition_log = self.text.cache.hybrid().uses_recurrent_transition_log();
        let result = match transition_log {
            true => self.text.stage_recurrent_prefixes(rows),
            false => Ok(false),
        }
        .and_then(|staged| match staged {
            true => self.text.rollback_ple_prefixes(&rejected),
            false => self.text.replay_recurrent_prefixes(&rejected),
        });
        self.text.clear_speculative_stash();
        result
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::{max_verify_graph_batch, slot_for_context_len};

    #[test]
    fn grouped_verify_graphs_cover_depths_three_and_four_through_batch_sixteen() {
        use crate::speculative::SpeculativeGraphPlan;

        for depth in [3, 4] {
            assert_eq!(max_verify_graph_batch(depth), 16);
            assert!(16 * (depth + 1) <= super::MAX_MTP_GRAPH_ROWS);
            let plans = [SpeculativeGraphPlan::new(
                depth,
                Some(max_verify_graph_batch(depth)),
            )];
            for batch in [7, 8, 15, 16] {
                assert!(SpeculativeGraphPlan::allows(&plans, depth + 1, batch));
            }
            assert!(!SpeculativeGraphPlan::allows(&plans, depth + 1, 17));
        }
        for (depth, max_batch) in [(1, 15), (2, 10), (5, 12), (6, 4), (7, 8), (15, 1), (31, 0)] {
            assert_eq!(max_verify_graph_batch(depth), max_batch);
        }
    }

    #[test]
    fn slot_for_context_len_masks_zero_len_rows_to_pad_slot() {
        let table = [10usize, 20, 30];
        assert_eq!(
            slot_for_context_len(&table, 0, 16).unwrap(),
            crate::paged_attention::_PAD_SLOT_ID
        );
        assert_eq!(slot_for_context_len(&table, 1, 16).unwrap(), 160);
        assert_eq!(slot_for_context_len(&table, 16, 16).unwrap(), 175);
        assert_eq!(slot_for_context_len(&table, 17, 16).unwrap(), 320);
    }

    #[test]
    fn lru_key_touch_and_stale_bucket_matching_are_deterministic() {
        use std::collections::VecDeque;

        let mut order = VecDeque::from([1u32, 2, 3]);
        super::touch_lru_key(&mut order, 3);
        assert_eq!(order.iter().copied().collect::<Vec<_>>(), vec![1, 2, 3]);
        super::touch_lru_key(&mut order, 1);
        assert_eq!(order.iter().copied().collect::<Vec<_>>(), vec![2, 3, 1]);
        super::touch_lru_key(&mut order, 4);
        assert_eq!(order.iter().copied().collect::<Vec<_>>(), vec![2, 3, 1, 4]);

        let base = super::MtpGraphKey {
            rows: 5,
            out_rows: 1,
            select_last: true,
            bucket_blocks: 64,
            block_size: 32,
            draft_head_ptr: 11,
            key_cache_ptr: 22,
            value_cache_ptr: 33,
        };
        let grown = super::MtpGraphKey {
            bucket_blocks: 512,
            ..base
        };
        let other_rows = super::MtpGraphKey { rows: 10, ..base };
        assert!(super::same_step_shape(&base, &grown));
        assert!(!super::same_step_shape(&base, &other_rows));

        #[cfg(feature = "v100")]
        {
            let chain_base = super::MtpChainGraphKey {
                batch: 8,
                n_predict: 4,
                pad_width: 5,
                sampling: super::MtpChainSamplingKey::AllGreedy,
                bucket_blocks: 64,
                block_size: 32,
                draft_head_ptr: 11,
                key_cache_ptr: 22,
                value_cache_ptr: 33,
            };
            let chain_grown = super::MtpChainGraphKey {
                bucket_blocks: 512,
                ..chain_base
            };
            let chain_sparse = super::MtpChainGraphKey {
                sampling: super::MtpChainSamplingKey::Sparse { q_width: 32 },
                ..chain_base
            };
            assert!(super::same_chain_shape(&chain_base, &chain_grown));
            assert!(!super::same_chain_shape(&chain_base, &chain_sparse));
            assert_eq!(super::mtp_chain_batch_bucket(0), None);
            assert_eq!(super::mtp_chain_batch_bucket(1), Some(1));
            for batch in 2..=4 {
                assert_eq!(super::mtp_chain_batch_bucket(batch), Some(4));
            }
            for batch in 5..=8 {
                assert_eq!(super::mtp_chain_batch_bucket(batch), Some(8));
            }
            for batch in 9..=16 {
                assert_eq!(super::mtp_chain_batch_bucket(batch), Some(16));
            }
            assert_eq!(super::mtp_chain_batch_bucket(17), None);
        }
    }
}

#[cfg(test)]
mod mtp5_policy_tests {
    use super::{b_aware_depth, build_speculative_graph_plans, Mtp5EmaDepthController};
    use crate::speculative::SpeculativeBatchObservation;

    fn obs(
        batch_size: usize,
        proposal_len: usize,
        accepted_drafts: usize,
    ) -> SpeculativeBatchObservation {
        SpeculativeBatchObservation {
            batch_size,
            proposal_len,
            accepted_drafts,
            sequences: batch_size,
            proposed_drafts: batch_size * proposal_len,
        }
    }

    #[test]
    fn b_aware_clamps_mtp5_for_multi_batch_only() {
        assert_eq!(b_aware_depth(4, 1, 4), 4);
        assert_eq!(b_aware_depth(4, 8, 4), 4);
        assert_eq!(b_aware_depth(4, 16, 4), 4);
        assert_eq!(b_aware_depth(5, 1, 5), 5);
        assert_eq!(b_aware_depth(5, 1, 4), 4);
        assert_eq!(b_aware_depth(5, 2, 5), 4);
        assert_eq!(b_aware_depth(5, 8, 5), 4);
        assert_eq!(b_aware_depth(5, 16, 5), 4);
    }

    #[test]
    fn mtp5_graph_plans_pair_depth5_single_batch_with_depth4_grouped() {
        let plans = build_speculative_graph_plans(5, &[]);
        assert_eq!(plans.len(), 2);
        assert_eq!(plans[0].proposal_len, 5);
        assert_eq!(plans[1].proposal_len, 4);
        #[cfg(feature = "cuda")]
        {
            assert_eq!(plans[0].max_batch_size, Some(1));
            assert_eq!(plans[1].max_batch_size, Some(16));
        }
        let mtp4 = build_speculative_graph_plans(4, &[]);
        assert_eq!(mtp4.len(), 1);
        assert_eq!(mtp4[0].proposal_len, 4);
        #[cfg(feature = "cuda")]
        assert_eq!(mtp4[0].max_batch_size, Some(16));
    }

    #[test]
    fn mtp5_ema_hysteresis_switches_deterministically_and_ignores_multi_batch() {
        let mut htp8 = Mtp5EmaDepthController::with_enabled(true, true);
        assert_eq!(htp8.single_batch_depth(5), 5);

        // Multi-batch observations must never move the B=1 controller.
        for _ in 0..10 {
            htp8.observe(obs(4, 4, 0));
        }
        assert_eq!(htp8.single_batch_depth(5), 5);

        // 3 consecutive low-acceptance steps stay at 5; the 4th drops to 4.
        for _ in 0..3 {
            htp8.observe(obs(1, 5, 2));
            assert_eq!(htp8.single_batch_depth(5), 5);
        }
        htp8.observe(obs(1, 5, 2));
        assert_eq!(htp8.single_batch_depth(5), 4);

        // Sustained high acceptance recovers back to 5 after EMA crosses 0.82 for 4 steps.
        for _ in 0..12 {
            htp8.observe(obs(1, 4, 4));
        }
        assert_eq!(htp8.single_batch_depth(5), 5);

        // TP4 requires higher acceptance (0.86) than HTP8 (0.82); 0.84 stays at 4 on TP4.
        let mut tp4 = Mtp5EmaDepthController::with_enabled(false, true);
        for _ in 0..4 {
            tp4.observe(obs(1, 5, 2));
        }
        assert_eq!(tp4.single_batch_depth(5), 4);
        for _ in 0..20 {
            tp4.observe(SpeculativeBatchObservation {
                batch_size: 1,
                proposal_len: 4,
                accepted_drafts: 84,
                sequences: 1,
                proposed_drafts: 100,
            });
        }
        assert_eq!(tp4.single_batch_depth(5), 4);

        // Disabled EMA locks B=1 strictly at configured depth 5.
        let mut fixed = Mtp5EmaDepthController::with_enabled(true, false);
        for _ in 0..10 {
            fixed.observe(obs(1, 5, 0));
        }
        assert_eq!(fixed.single_batch_depth(5), 5);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn dflash2_depth7_verify_graph_supports_b8() {
        assert_eq!(super::max_verify_graph_batch(7), 8);
    }
}
