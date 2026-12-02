use crate::{
    distributed,
    paged_attention::{
        block_hash::{
            adapter_generation_key, clamp_prefix_cache_hit_len,
            compute_block_hashes_with_lookahead, BlockHash, MultiModalFeature,
        },
        block_pool::PrefixBlockRetentionRevocationMonitor,
        kv_cache_manager::SwappedPagedStore,
        KVCacheManager, L2PrefixCache, PagedAttentionScheduler, PagedAttentionSchedulerConfig,
        PagedL2Io, PagedL2KvSource, PagedL2Runtime, WaitingL2Candidate,
    },
    pipeline::{
        execution::StepSubmissionKind,
        llg::{constraint_from_llg_grammar, llg_grammar_from_constraint},
        prompt_chunks::{effective_recurrent_prefix_boundary, CheckpointMargin},
        text_models_inputs_processor::PagedAttentionMeta,
        CacheBackendMetadata, CacheInstruction, DecodeGraphPrecaptureCtx, StepLookahead,
        StepSubmission, RECURRENT_GRAPH_PAD_SLOTS,
    },
    prefix_cacher::{PagedPrefixCheckpoint, PrefixCacheManagerV2},
    scheduler::{
        modality_signature, DefaultSchedulerMethod, PagedPrefixCacheValidation,
        PagedPrefixCacheValidator, Scheduler, SchedulerOutput,
    },
    search::{self, rag::SearchPipeline},
    sequence::{clamp_prefix_cache_len_for_mm_features, SeqStepType, StopReason},
    speculative::{SpeculativePrefixCheckpointPolicy, SpeculativePrefixReplay},
    tools, SchedulerConfig, DEBUG,
};
use llguidance::ParserFactory;
pub use logger::IntervalLogger;
use mistralrs_quant::RingConfig;
use rand::{RngCore, SeedableRng};
use rand_isaac::Isaac64Rng;
use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, HashSet},
    fmt,
    io::{BufWriter, Write},
    net::TcpListener,
    ops::Deref,
    str::FromStr,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, LazyLock,
    },
    time::{Duration, Instant},
};
use tokio::{
    select,
    sync::{
        mpsc::{error::TryRecvError, Receiver, Sender, UnboundedReceiver},
        Mutex, Notify,
    },
    task::JoinHandle,
};

use crate::{
    get_mut_arcmutex, handle_pipeline_forward_error,
    pipeline::{ModelCategory, Pipeline},
    request::Request,
    response::{
        ChatCompletionResponse, Choice, CompletionChoice, CompletionResponse, ResponseMessage,
    },
    sequence::{SequenceRecognizer, SequenceState},
    Constraint,
};

mod active_ram;
mod add_request;
mod admission;
pub(crate) mod agentic_loop;
mod cluster_vram;
#[cfg(any(feature = "cuda", test))]
mod cuda_decode;
#[cfg(feature = "cuda")]
mod cuda_memory;
pub use agentic_loop::DEFAULT_MAX_TOOL_ROUNDS;
pub(crate) mod agentic_session;
mod file_tools;
mod logger;
pub(crate) mod prefill_token_cache;
pub(crate) mod prefill_trace;
mod stall;
mod tool_dispatch;
pub(crate) use stall::{engine_stall, spawn_stall_monitor, EngineProgress, StallPolicy};
pub use stall::{EnginePhase, EngineStall};

const PAGED_RECURRENT_PREFIX_VALIDATION_METRIC: &str =
    "mistralrs_paged_recurrent_prefix_validation_total";
const PREFIX_CACHE_TOKENS_HIT_METRIC: &str = "mistralrs_prefix_cache_tokens_hit_total";
const DEFAULT_SCHEDULER_RELEASE_KEEP_BYTES: usize = 256 * 1024 * 1024;
const IDLE_WAVE_COALESCE: Duration = Duration::from_millis(6);
const MIXED_DECODE_BURST_ENV: &str = "GLM5_MIXED_DECODE_BURST";
const DEFAULT_MIXED_DECODE_BURST: usize = 3;
const MIN_MIXED_DECODE_BURST: usize = 1;
const MAX_MIXED_DECODE_BURST: usize = 32;
const PP_PREFILL_BURST_TOKENS_ENV: &str = "GLM5_PP_PREFILL_BURST_TOKENS";
const DEFAULT_PP_PREFILL_BURST_TOKENS: usize = 8192;
const MIN_PP_PREFILL_BURST_TOKENS: usize = 1;
const MAX_PP_PREFILL_BURST_TOKENS: usize = 65_536;
const MAX_PP_PREFILL_BURST_CHUNKS: usize = 16;
#[cfg(feature = "cuda")]
const DEFAULT_SCHEDULER_PROMPT_WORKSPACE_BYTES: usize = 512 * 1024 * 1024;
#[cfg(feature = "cuda")]
const V100_PREFILL_EXTRA_BYTES_PER_TOKEN: usize = 48 * 1024;
#[cfg(feature = "cuda")]
const MIN_DOWNSHIFT_PREFILL_CHUNK: usize = 256;

fn parse_mixed_decode_burst(raw: Option<&str>) -> usize {
    raw.map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(|s| s.parse::<usize>().ok())
        .map_or(DEFAULT_MIXED_DECODE_BURST, |n| {
            n.clamp(MIN_MIXED_DECODE_BURST, MAX_MIXED_DECODE_BURST)
        })
}

fn configured_mixed_decode_burst() -> usize {
    static BURST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BURST.get_or_init(|| {
        parse_mixed_decode_burst(std::env::var(MIXED_DECODE_BURST_ENV).ok().as_deref())
    })
}

fn parse_pp_prefill_burst_tokens(raw: Option<&str>) -> usize {
    raw.map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(|s| s.parse::<usize>().ok())
        .map_or(DEFAULT_PP_PREFILL_BURST_TOKENS, |n| {
            n.clamp(MIN_PP_PREFILL_BURST_TOKENS, MAX_PP_PREFILL_BURST_TOKENS)
        })
}

fn configured_pp_prefill_burst_tokens() -> usize {
    static BURST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BURST.get_or_init(|| {
        parse_pp_prefill_burst_tokens(std::env::var(PP_PREFILL_BURST_TOKENS_ENV).ok().as_deref())
    })
}

struct PpPrefillBurstState {
    target_tokens: usize,
    started_fresh_prompt: bool,
    chunks: usize,
    stage0_tokens: usize,
}

impl PpPrefillBurstState {
    fn new(target_tokens: usize, started_fresh_prompt: bool) -> Self {
        Self {
            target_tokens,
            started_fresh_prompt,
            chunks: 0,
            stage0_tokens: 0,
        }
    }

    // Pure lockstep predicate (identical on Stage 0 and Stage 1) deciding whether to overlap another chunk.
    fn should_continue(&mut self, processed: usize, cached_tokens: usize, finished: bool) -> bool {
        if finished || processed == 0 {
            return false;
        }
        self.chunks += 1;
        let computed = processed.saturating_sub(cached_tokens);
        // Chunk 0 on a fresh uncached prompt may claim warm_next in 0 ms on Stage 0; keep filling Stage 0 behind it.
        if !(self.chunks == 1 && self.started_fresh_prompt && cached_tokens == 0) {
            self.stage0_tokens = self.stage0_tokens.saturating_add(computed);
        }
        self.stage0_tokens < self.target_tokens && self.chunks < MAX_PP_PREFILL_BURST_CHUNKS
    }
}

fn record_paged_recurrent_prefix_validation(outcome: &'static str, reason: &'static str) {
    metrics::counter!(
        PAGED_RECURRENT_PREFIX_VALIDATION_METRIC,
        "outcome" => outcome,
        "reason" => reason
    )
    .increment(1);
}

#[cfg(feature = "cuda")]
use self::cuda_decode::CudaDecodeCompletionWorker;
#[cfg(feature = "cuda")]
use crate::paged_attention::block_hash::MultimodalAttentionPolicy;
#[cfg(feature = "cuda")]
use crate::pipeline::execution::{
    submit_decode_tail, CudaDecodeTail, CudaStepCompletion, CudaStepSubmission, CudaTailSubmission,
};
#[cfg(feature = "cuda")]
use crate::response::Response;
#[cfg(feature = "cuda")]
use crate::sequence::Sequence;

pub enum EngineInstruction {
    Terminate,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
/// Embedding model used for ranking web search results internally.
pub enum SearchEmbeddingModel {
    #[default]
    #[serde(rename = "embedding_gemma")]
    EmbeddingGemma300M,
}

impl SearchEmbeddingModel {
    pub fn hf_model_id(&self) -> &'static str {
        match self {
            Self::EmbeddingGemma300M => "google/embeddinggemma-300m",
        }
    }

    pub fn variants() -> &'static [&'static str] {
        &["embedding_gemma"]
    }
}

impl fmt::Display for SearchEmbeddingModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmbeddingGemma300M => f.write_str("embedding_gemma"),
        }
    }
}

impl FromStr for SearchEmbeddingModel {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "embedding_gemma" => Ok(Self::EmbeddingGemma300M),
            other => Err(format!(
                "Unknown search embedding model `{other}`. Supported values: {}",
                Self::variants().join(", ")
            )),
        }
    }
}

const SEED: u64 = 0;
/// Terminate all sequences on the next scheduling step. Be sure to reset this.
/// This is a global flag for terminating all engines at once (e.g., Ctrl+C).
pub static TERMINATE_ALL_NEXT_STEP: AtomicBool = AtomicBool::new(false);

/// Engine-specific termination flags, per Engine thread ID.
static ENGINE_TERMINATE_FLAGS: LazyLock<
    std::sync::Mutex<HashMap<std::thread::ThreadId, Arc<AtomicBool>>>,
> = LazyLock::new(|| std::sync::Mutex::new(HashMap::new()));

/// Get or create a termination flag for the current engine thread.
pub fn get_engine_terminate_flag() -> Arc<AtomicBool> {
    let thread_id = std::thread::current().id();
    let mut flags = ENGINE_TERMINATE_FLAGS.lock().unwrap();
    flags
        .entry(thread_id)
        .or_insert_with(|| Arc::new(AtomicBool::new(false)))
        .clone()
}

/// Check if the current engine should terminate sequences.
pub fn should_terminate_engine_sequences() -> bool {
    // Check global flag first
    if TERMINATE_ALL_NEXT_STEP.load(Ordering::SeqCst) {
        return true;
    }
    // Then check engine-specific flag
    let thread_id = std::thread::current().id();
    if let Ok(flags) = ENGINE_TERMINATE_FLAGS.lock() {
        if let Some(flag) = flags.get(&thread_id) {
            return flag.load(Ordering::SeqCst);
        }
    }
    false
}

/// Reset termination flags for the current engine.
pub fn reset_engine_terminate_flag() {
    let thread_id = std::thread::current().id();
    if let Ok(flags) = ENGINE_TERMINATE_FLAGS.lock() {
        if let Some(flag) = flags.get(&thread_id) {
            flag.store(false, Ordering::SeqCst);
        }
    }
}

/// Engine instructions, per Engine (MistralRs) ID.
pub static ENGINE_INSTRUCTIONS: LazyLock<
    std::sync::Mutex<HashMap<usize, Option<EngineInstruction>>>,
> = LazyLock::new(|| std::sync::Mutex::new(HashMap::new()));

pub struct Engine {
    tx: Sender<Request>,
    rx: Arc<Mutex<Receiver<Request>>>,
    pipeline: Arc<Mutex<dyn Pipeline>>,
    search_pipeline: Arc<Mutex<Option<SearchPipeline>>>,
    search_callback: Option<Arc<search::SearchCallback>>,
    tool_callbacks: tools::ToolCallbacksWithTools,
    scheduler: Arc<Mutex<dyn Scheduler>>,
    paged_scheduler: Option<Arc<Mutex<PagedAttentionScheduler>>>,
    max_active_sequences: usize,
    has_paged_attention: bool,
    active_ram_enabled: bool,
    id: Arc<Mutex<usize>>,
    no_kv_cache: bool,
    prefix_cacher: Arc<Mutex<PrefixCacheManagerV2>>,
    swapped_paged_store: Arc<std::sync::Mutex<SwappedPagedStore>>,
    paged_block_retention_monitor: Option<PrefixBlockRetentionRevocationMonitor>,
    paged_l2_runtime: Option<Arc<PagedL2Runtime>>,
    is_debug: bool,
    disable_eos_stop: bool,
    throughput_logging_enabled: bool,
    logger: Arc<IntervalLogger>,
    handles: Arc<Mutex<Vec<JoinHandle<()>>>>,
    pending_notify: Arc<Notify>,
    pub(crate) session_store: Arc<std::sync::Mutex<agentic_session::AgenticSessionStore>>,
    pub(crate) file_store: crate::files::FileStore,
    // Re-runs the decode graph precapture after the recurrent pool grows and drops every graph
    pub(crate) graph_precapture_ctx: Option<DecodeGraphPrecaptureCtx>,
    replica_writers: std::sync::Mutex<Option<distributed::ReplicaWriters>>,
    replica_role: distributed::ReplicaRole,
    replica_steps: Mutex<Option<UnboundedReceiver<crate::distributed::ReplicaMessage>>>,
    // Prompts the leader sent with the step being dispatched, by request id.
    replica_prompts: std::sync::Mutex<HashMap<usize, distributed::PromptFrame>>,
    replica_seed_rng: std::sync::Mutex<Isaac64Rng>,
    progress: Arc<EngineProgress>,
    #[cfg(feature = "cuda")]
    cuda_decode_enabled: bool,
}

#[cfg(feature = "cuda")]
struct CudaDecodeBatchLease {
    rows: Vec<Arc<std::sync::Mutex<Sequence>>>,
    sequence_ids: Box<[usize]>,
    tail: CudaDecodeTail,
    started: Instant,
}

#[cfg(feature = "cuda")]
enum CudaPromptRejection {
    InvalidRequest(String),
    Internal(String),
    Unavailable(String),
}

#[cfg(feature = "cuda")]
impl CudaPromptRejection {
    fn reason(&self) -> &str {
        match self {
            Self::InvalidRequest(reason) | Self::Internal(reason) | Self::Unavailable(reason) => {
                reason
            }
        }
    }

    fn response(&self) -> Response {
        match self {
            Self::InvalidRequest(reason) => Response::ValidationError(reason.clone().into()),
            Self::Internal(reason) => Response::InternalError(reason.clone().into()),
            Self::Unavailable(reason) => {
                Response::InternalError(Box::new(crate::ServiceUnavailableError(reason.clone())))
            }
        }
    }
}

#[cfg(feature = "cuda")]
impl CudaDecodeBatchLease {
    fn new(
        rows: Vec<Arc<std::sync::Mutex<Sequence>>>,
        tail: CudaDecodeTail,
    ) -> candle_core::Result<Self> {
        if tail.batch_size()? != rows.len() {
            candle_core::bail!(
                "CUDA decode tail has {} rows for a leased batch of {}",
                tail.batch_size()?,
                rows.len()
            );
        }
        let sequence_ids = rows
            .iter()
            .map(|seq| *get_mut_arcmutex!(seq).id())
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Ok(Self {
            rows,
            sequence_ids,
            tail,
            started: Instant::now(),
        })
    }
}

struct HybridPagedPrefixValidator {
    pipeline: Arc<Mutex<dyn Pipeline>>,
    prefix_cacher: Arc<Mutex<PrefixCacheManagerV2>>,
    swapped_store: Arc<std::sync::Mutex<SwappedPagedStore>>,
    reserve_cuda_graph_pad_slot: bool,
}

struct HybridPrefixRestore {
    sequence_id: usize,
    slot_idx: usize,
    cached_tokens: usize,
    checkpoint: PagedPrefixCheckpoint,
    prefix_key: Vec<BlockHash>,
    current_owner: BlockHash,
    restore_auxiliary: bool,
    replay_tokens_avoided: usize,
    record_auxiliary_miss: bool,
}

struct L2HybridPrefixSearch<'a> {
    l2_runtime: &'a PagedL2Runtime,
    block_hashes: &'a [BlockHash],
    max_blocks: usize,
    block_size: usize,
    mm_features: &'a [MultiModalFeature],
}

impl L2HybridPrefixSearch<'_> {
    fn longest(&self, replay: SpeculativePrefixReplay, require_auxiliary: bool) -> usize {
        let mut limit = self.max_blocks;
        while limit > 0 {
            let Some(candidate_blocks) = self.l2_runtime.peek_longest_prefix(
                self.block_hashes,
                limit,
                true,
                require_auxiliary,
            ) else {
                return 0;
            };
            let candidate_tokens = candidate_blocks * self.block_size;
            match effective_recurrent_prefix_boundary(
                candidate_tokens,
                0,
                self.block_size,
                replay,
                self.mm_features,
            ) {
                Some(boundary) if boundary == candidate_tokens => return candidate_blocks,
                Some(boundary) => {
                    limit = (boundary / self.block_size).min(candidate_blocks.saturating_sub(1));
                }
                None => return 0,
            }
        }
        0
    }
}

impl HybridPagedPrefixValidator {
    fn stage_recurrent_reset(
        &self,
        sequence_id: usize,
        slot_idx: usize,
        record_auxiliary_miss: bool,
        validation_reason: &'static str,
    ) -> PagedPrefixCacheValidation {
        let pipeline = Arc::clone(&self.pipeline);
        PagedPrefixCacheValidation::staged(0, move |seq| {
            debug_assert_eq!(*seq.id(), sequence_id);
            let mut pipeline = get_mut_arcmutex!(pipeline);
            if pipeline.cache().is_hybrid() {
                pipeline.cache().hybrid().reset_seq(sequence_id, slot_idx)?;
            }
            pipeline.release_speculative_sequences(&[sequence_id])?;
            if record_auxiliary_miss {
                metrics::counter!("mistralrs_speculative_prefix_cache_misses_total").increment(1);
            }
            record_paged_recurrent_prefix_validation("miss", validation_reason);
            Ok(())
        })
    }

    fn stage_recurrent_restore(&self, restore: HybridPrefixRestore) -> PagedPrefixCacheValidation {
        let pipeline = Arc::clone(&self.pipeline);
        let prefix_cacher = Arc::clone(&self.prefix_cacher);
        PagedPrefixCacheValidation::staged(restore.cached_tokens, move |seq| {
            debug_assert_eq!(*seq.id(), restore.sequence_id);
            let mut pipeline = get_mut_arcmutex!(pipeline);
            pipeline.release_speculative_sequences(&[restore.sequence_id])?;
            if restore.restore_auxiliary {
                let auxiliary = restore
                    .checkpoint
                    .auxiliary
                    .as_deref()
                    .expect("auxiliary prefix restore requires captured state");
                pipeline.restore_paged_auxiliary_prefix_state(
                    restore.sequence_id,
                    restore.cached_tokens,
                    auxiliary,
                )?;
            }
            if pipeline.cache().is_hybrid() {
                pipeline.cache().hybrid().restore_recurrent_state(
                    restore.sequence_id,
                    restore.slot_idx,
                    &restore.checkpoint.recurrent_snapshots,
                )?;
            }
            drop(pipeline);
            get_mut_arcmutex!(prefix_cacher)
                .promote_paged_recurrent_prefix(&restore.prefix_key, restore.current_owner);
            let validation_reason = if restore.restore_auxiliary {
                "recurrent_and_auxiliary"
            } else if restore.record_auxiliary_miss {
                "recurrent_without_auxiliary"
            } else {
                "recurrent"
            };
            record_paged_recurrent_prefix_validation("hit", validation_reason);
            if restore.restore_auxiliary {
                metrics::counter!("mistralrs_speculative_prefix_cache_hits_total").increment(1);
                metrics::counter!("mistralrs_speculative_prefix_replay_tokens_avoided_total")
                    .increment(u64::try_from(restore.replay_tokens_avoided).unwrap_or(u64::MAX));
            } else if restore.record_auxiliary_miss {
                metrics::counter!("mistralrs_speculative_prefix_cache_misses_total").increment(1);
            }
            Ok(())
        })
    }
}

impl PagedPrefixCacheValidator for HybridPagedPrefixValidator {
    fn validate_prefix_cache_hit(
        &mut self,
        seq: &crate::sequence::Sequence,
        block_hashes: &[BlockHash],
        cached_tokens: usize,
        block_size: usize,
    ) -> candle_core::Result<PagedPrefixCacheValidation> {
        if !get_mut_arcmutex!(self.pipeline).cache().is_hybrid() {
            return Ok(PagedPrefixCacheValidation::ready(cached_tokens));
        }
        let Some(slot_idx) = seq.recurrent_state_idx() else {
            return Ok(PagedPrefixCacheValidation::staged(0, |_| {
                record_paged_recurrent_prefix_validation("miss", "missing_slot");
                Ok(())
            }));
        };
        let sequence_id = *seq.id();

        let prefix_policy = {
            let pipeline = get_mut_arcmutex!(self.pipeline);
            pipeline.speculative_prefix_checkpoint_policy()
        };
        let uses_auxiliary_state = prefix_policy.uses_auxiliary_state(modality_signature(seq));
        if uses_auxiliary_state {
            if let Some(boundary) = effective_recurrent_prefix_boundary(
                cached_tokens,
                0,
                block_size,
                prefix_policy.replay_for(modality_signature(seq)),
                seq.mm_features(),
            ) {
                let n_blocks = boundary / block_size;
                let current_owner = block_hashes.last().copied();
                let checkpoint = current_owner.and_then(|_| {
                    get_mut_arcmutex!(self.prefix_cacher)
                        .peek_paged_recurrent_prefix(&block_hashes[..n_blocks])
                });
                if let Some(checkpoint) = checkpoint {
                    if checkpoint.auxiliary.is_some() {
                        let replay_tokens = get_mut_arcmutex!(self.pipeline)
                            .speculative_prefix_replay()
                            .replay_tokens(boundary);
                        return Ok(self.stage_recurrent_restore(HybridPrefixRestore {
                            sequence_id,
                            slot_idx,
                            cached_tokens: boundary,
                            checkpoint,
                            prefix_key: block_hashes[..n_blocks].to_vec(),
                            current_owner: current_owner
                                .expect("recurrent prefix owner requires a full block"),
                            restore_auxiliary: true,
                            replay_tokens_avoided: replay_tokens,
                            record_auxiliary_miss: false,
                        }));
                    }
                }
            }
        }
        let record_auxiliary_miss = uses_auxiliary_state;

        let replay = if record_auxiliary_miss {
            prefix_policy.fallback_replay()
        } else {
            prefix_policy.replay_for(modality_signature(seq))
        };
        let Some(cached_tokens) = effective_recurrent_prefix_boundary(
            cached_tokens,
            0,
            block_size,
            replay,
            seq.mm_features(),
        ) else {
            return Ok(self.stage_recurrent_reset(
                sequence_id,
                slot_idx,
                record_auxiliary_miss,
                "no_replay_boundary",
            ));
        };

        if !cached_tokens.is_multiple_of(block_size) {
            return Ok(self.stage_recurrent_reset(
                sequence_id,
                slot_idx,
                record_auxiliary_miss,
                "unaligned_boundary",
            ));
        }

        let max_blocks = cached_tokens / block_size;
        let Some((n_blocks, checkpoint)) = get_mut_arcmutex!(self.prefix_cacher)
            .peek_longest_paged_recurrent_prefix(block_hashes, max_blocks)
        else {
            return Ok(self.stage_recurrent_reset(
                sequence_id,
                slot_idx,
                record_auxiliary_miss,
                "checkpoint_unavailable",
            ));
        };

        let pipeline = get_mut_arcmutex!(self.pipeline);
        if !pipeline.cache().is_hybrid() {
            return Ok(PagedPrefixCacheValidation::staged(
                cached_tokens,
                move |_| {
                    record_paged_recurrent_prefix_validation("hit", "attention_only");
                    if record_auxiliary_miss {
                        metrics::counter!("mistralrs_speculative_prefix_cache_misses_total")
                            .increment(1);
                    }
                    Ok(())
                },
            ));
        }
        drop(pipeline);
        Ok(self.stage_recurrent_restore(HybridPrefixRestore {
            sequence_id,
            slot_idx,
            cached_tokens: n_blocks * block_size,
            checkpoint,
            prefix_key: block_hashes[..n_blocks].to_vec(),
            current_owner: *block_hashes
                .last()
                .expect("recurrent prefix owner requires a full block"),
            restore_auxiliary: false,
            replay_tokens_avoided: 0,
            record_auxiliary_miss,
        }))
    }

    fn release_recurrent_state(
        &mut self,
        sequence_id: usize,
        slot_idx: usize,
    ) -> candle_core::Result<bool> {
        let mut pipeline = get_mut_arcmutex!(self.pipeline);
        pipeline.release_speculative_sequences(&[sequence_id])?;
        let recurrent_result = if pipeline.cache().is_hybrid() {
            pipeline.cache().hybrid().release_seq(sequence_id, slot_idx)
        } else {
            Ok(false)
        };
        recurrent_result
    }

    fn needs_recurrent_slot(&self) -> bool {
        get_mut_arcmutex!(self.pipeline).cache().is_hybrid()
    }

    fn has_free_recurrent_slot(&self) -> bool {
        let pipeline = get_mut_arcmutex!(self.pipeline);
        if !pipeline.cache().is_hybrid() {
            return true;
        }
        let hybrid = pipeline.cache().hybrid();
        let reserved_pad =
            usize::from(self.reserve_cuda_graph_pad_slot && !hybrid.has_graph_pad_slot());
        hybrid.num_free_slots() > reserved_pad
    }

    fn ensure_recurrent_slot(&mut self, sequence_id: usize) -> candle_core::Result<Option<usize>> {
        let pipeline = get_mut_arcmutex!(self.pipeline);
        if !pipeline.cache().is_hybrid() {
            return Ok(None);
        }
        let mut hybrid = pipeline.cache().hybrid();
        let reserved_pad =
            usize::from(self.reserve_cuda_graph_pad_slot && !hybrid.has_graph_pad_slot());
        if hybrid.num_free_slots() <= reserved_pad {
            return Ok(None);
        }
        hybrid.reserve_seq_uninitialized(sequence_id).map(Some)
    }

    fn swap_out_sequence(
        &mut self,
        seq: &mut crate::sequence::Sequence,
        block_ids: &[usize],
        was_completion: bool,
    ) -> candle_core::Result<bool> {
        let sequence_id = *seq.id();
        let mut pipeline = get_mut_arcmutex!(self.pipeline);
        let is_hybrid = pipeline.cache().is_hybrid();
        if is_hybrid && seq.num_computed_tokens() > 0 && seq.recurrent_state_idx().is_some() {
            pipeline.flush_recurrent_speculative_transitions(&[sequence_id])?;
        }
        pipeline.release_speculative_sequences(&[sequence_id])?;
        let aux_store = pipeline.paged_kv_auxiliary_block_store();
        let metadata = pipeline.get_metadata();
        let cache_engine = metadata.cache_engine.as_ref();
        let block_size = metadata
            .cache_config
            .as_ref()
            .map(|config| config.block_size)
            .unwrap_or(0);
        let mut store = self
            .swapped_store
            .lock()
            .expect("paged swap store mutex poisoned");
        if is_hybrid {
            let mut hybrid = pipeline.cache().hybrid();
            store.swap_out(
                seq,
                block_ids,
                block_size,
                was_completion,
                cache_engine,
                Some(&mut *hybrid),
                aux_store.as_deref(),
            )
        } else {
            store.swap_out(
                seq,
                block_ids,
                block_size,
                was_completion,
                cache_engine,
                None,
                aux_store.as_deref(),
            )
        }
    }

    fn swapped_sequence_tokens(&self, sequence_id: usize) -> Option<(usize, bool)> {
        self.swapped_store
            .lock()
            .expect("paged swap store mutex poisoned")
            .peek_meta(sequence_id)
    }

    fn swap_in_sequence(
        &mut self,
        seq: &mut crate::sequence::Sequence,
        block_ids: &[usize],
    ) -> candle_core::Result<bool> {
        let sequence_id = *seq.id();
        let mut pipeline = get_mut_arcmutex!(self.pipeline);
        pipeline.release_speculative_sequences(&[sequence_id])?;
        let is_hybrid = pipeline.cache().is_hybrid();
        let aux_store = pipeline.paged_kv_auxiliary_block_store();
        let metadata = pipeline.get_metadata();
        let cache_engine = metadata.cache_engine.as_ref();
        let mut store = self
            .swapped_store
            .lock()
            .expect("paged swap store mutex poisoned");
        if is_hybrid {
            let mut hybrid = pipeline.cache().hybrid();
            store.swap_in(
                seq,
                block_ids,
                cache_engine,
                Some(&mut *hybrid),
                aux_store.as_deref(),
            )
        } else {
            store.swap_in(seq, block_ids, cache_engine, None, aux_store.as_deref())
        }
    }

    fn drop_swapped_sequence(&mut self, sequence_id: usize) {
        self.swapped_store
            .lock()
            .expect("paged swap store mutex poisoned")
            .remove(sequence_id);
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        for handle in &*get_mut_arcmutex!(self.handles) {
            handle.abort();
        }
    }
}

impl Engine {
    #[cfg(feature = "cuda")]
    fn trace_v100_schedule(kind: &'static str, rows: &[Arc<std::sync::Mutex<Sequence>>]) {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        static STEP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if !*ENABLED.get_or_init(|| std::env::var_os("MISTRALRS_V100_STEP_TRACE").is_some()) {
            return;
        }
        let seq = STEP.fetch_add(1, Ordering::Relaxed);
        let rows = rows
            .iter()
            .map(|row| {
                let row = get_mut_arcmutex!(row);
                format!(
                    "{}:{}:{}:{}:{}",
                    row.id(),
                    row.timestamp(),
                    row.recurrent_state_idx().unwrap_or(usize::MAX),
                    row.num_computed_tokens(),
                    row.num_uncomputed_tokens()
                )
            })
            .collect::<Vec<_>>();
        tracing::info!(
            "[v100] schedule step={seq} daemon={} kind={kind} rows={}",
            distributed::is_daemon(),
            rows.join(",")
        );
    }

    /// With a pipeline stage declared, links this rank to its neighbours: mailboxes sized for the largest forward the
    /// scheduler can form, and the token ring.
    fn attach_pipeline_stage(
        pipeline: &Arc<Mutex<dyn Pipeline>>,
        max_rows: Option<usize>,
    ) -> anyhow::Result<()> {
        let Some(stage) = crate::pipeline_parallel::pipeline_stage() else {
            return Ok(());
        };
        let mut pipeline = get_mut_arcmutex!(pipeline);
        let max_rows = max_rows
            .or_else(|| pipeline.stage_handoff_rows())
            .ok_or_else(|| {
                anyhow::anyhow!("pipeline parallelism needs the PagedAttention scheduler")
            })?;
        if let Some(runtime) = pipeline.connect_stage_runtime(
            stage,
            max_rows,
            distributed::tensor_parallel_rank(),
            distributed::tensor_parallel_size(),
        ) {
            pipeline.attach_stage_runtime(runtime?)?;
            return Ok(());
        }
        let spec = pipeline
            .stage_handoff_spec()
            .ok_or_else(|| anyhow::anyhow!("this model cannot run in pipeline stages"))?;
        let runtime =
            crate::pipeline_parallel::connect_runtime(crate::pipeline_parallel::ConnectArgs {
                stage,
                num_layers: pipeline.get_metadata().num_hidden_layers,
                spec,
                max_rows,
                rank: distributed::tensor_parallel_rank(),
                tp_size: distributed::tensor_parallel_size(),
                device: pipeline.device(),
                model: pipeline.name(),
            })?;
        pipeline.attach_stage_runtime(runtime)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        tx: Sender<Request>,
        rx: Receiver<Request>,
        pipeline: Arc<Mutex<dyn Pipeline>>,
        config: SchedulerConfig,
        mut no_kv_cache: bool,
        mut no_prefix_cache: bool,
        prefix_cache_n: usize,
        disable_eos_stop: bool,
        throughput_logging_enabled: bool,
        search_embedding_model: Option<SearchEmbeddingModel>,
        search_callback: Option<Arc<search::SearchCallback>>,
        tool_callbacks: tools::ToolCallbacksWithTools,
        logger: Arc<IntervalLogger>,
        session_store: Arc<std::sync::Mutex<agentic_session::AgenticSessionStore>>,
        file_store: crate::files::FileStore,
        replica_steps: UnboundedReceiver<crate::distributed::ReplicaMessage>,
        progress: Arc<EngineProgress>,
    ) -> anyhow::Result<Self> {
        no_kv_cache |= get_mut_arcmutex!(pipeline).get_metadata().no_kv_cache;

        no_prefix_cache = no_prefix_cache
            || no_kv_cache
            || get_mut_arcmutex!(pipeline).get_metadata().no_prefix_cache
            || prefix_cache_n == 0;

        let search_pipeline = match search_embedding_model {
            Some(search_embedding_model) => Some(SearchPipeline::new(
                search_embedding_model,
                &get_mut_arcmutex!(pipeline).device(),
            )?),
            None => None,
        };

        let config = if no_kv_cache {
            match config {
                SchedulerConfig::PagedAttentionMeta { max_num_seqs, .. } => {
                    SchedulerConfig::DefaultScheduler {
                        method: DefaultSchedulerMethod::Fixed(max_num_seqs.try_into().unwrap()),
                    }
                }
                config => config,
            }
        } else {
            config
        };
        let max_active_sequences = match &config {
            SchedulerConfig::DefaultScheduler {
                method: DefaultSchedulerMethod::Fixed(max_num_seqs),
            } => max_num_seqs.get(),
            SchedulerConfig::PagedAttentionMeta { max_num_seqs, .. } => *max_num_seqs,
        };
        logger.set_sequence_capacity(max_active_sequences);
        let stage_batch_rows = match &config {
            SchedulerConfig::PagedAttentionMeta {
                max_num_batched_tokens,
                max_prefill_chunk_tokens,
                ..
            } => Some(
                (*max_num_batched_tokens).max(max_active_sequences * *max_prefill_chunk_tokens),
            ),
            SchedulerConfig::DefaultScheduler { .. } => None,
        };
        Self::attach_pipeline_stage(&pipeline, stage_batch_rows)?;

        let (
            requires_uniform_prompt_batch,
            requires_uniform_completion_batch,
            requires_uniform_media_batch,
            supports_packed_prefill,
            supports_ragged_default_decode,
            supports_default_prefill_quantum,
            prefill_has_per_sequence_state,
            scheduler_visible_prompt_chunks,
            prompt_chunks_require_block_alignment,
            prefix_policy,
        ) = {
            let pipeline = get_mut_arcmutex!(pipeline);
            let pipeline_metadata = pipeline.get_metadata();
            (
                pipeline.requires_uniform_prompt_batch(),
                pipeline.requires_uniform_completion_batch(),
                pipeline.requires_uniform_media_batch(),
                pipeline.supports_packed_prefill(),
                pipeline.supports_ragged_default_decode(),
                pipeline.supports_default_prefill_quantum(),
                pipeline.cache().is_hybrid(),
                pipeline.device().is_cuda() && !pipeline_metadata.is_xlora,
                pipeline.cache().is_hybrid(),
                pipeline.speculative_prefix_checkpoint_policy(),
            )
        };
        let recurrent_capacity = match &config {
            SchedulerConfig::PagedAttentionMeta { max_num_seqs, .. } => Some(
                max_num_seqs
                    .checked_add(RECURRENT_GRAPH_PAD_SLOTS)
                    .ok_or_else(|| anyhow::anyhow!("maximum sequence count overflow"))?,
            ),
            SchedulerConfig::DefaultScheduler { .. } => None,
        };
        if let Some(recurrent_capacity) = recurrent_capacity {
            let pipeline = get_mut_arcmutex!(pipeline);
            if pipeline.cache().is_hybrid() {
                let mut hybrid = pipeline.cache().hybrid();
                hybrid.reserve_recurrent_capacity(recurrent_capacity)?;
                hybrid.set_fixed_recurrent_capacity(true);
            }
        }
        let active_ram_enabled = get_mut_arcmutex!(pipeline).supports_active_ram_schedule();
        let replica_role = distributed::ReplicaRole::current();
        let (scheduler, paged_scheduler): (
            Arc<Mutex<dyn Scheduler>>,
            Option<Arc<Mutex<PagedAttentionScheduler>>>,
        ) = if active_ram_enabled {
            anyhow::ensure!(
                matches!(config, SchedulerConfig::DefaultScheduler { .. })
                    && !no_kv_cache
                    && max_active_sequences == active_ram::LOGICAL_SLOTS
                    && (replica_role.leads() || replica_role.follows),
                "active RAM KV requires the default scheduler with --max-seqs 2 and a TP replica group"
            );
            let scheduler = SchedulerConfig::DefaultScheduler {
                method: DefaultSchedulerMethod::Fixed(std::num::NonZeroUsize::MIN),
            }
            .into_scheduler();
            anyhow::ensure!(get_mut_arcmutex!(scheduler).enable_active_ram());
            (scheduler, None)
        } else {
            match config {
                SchedulerConfig::PagedAttentionMeta {
                    max_num_seqs,
                    max_num_batched_tokens,
                    max_prefill_chunk_tokens,
                    max_decode_steps_before_prefill,
                    config,
                } => {
                    let paged = Arc::new(Mutex::new(PagedAttentionScheduler::new(
                        PagedAttentionSchedulerConfig {
                            max_num_seqs,
                            max_num_batched_tokens,
                            max_prefill_chunk_tokens,
                            max_decode_steps_before_prefill,
                        },
                        config,
                    )));
                    let dyn_sched: Arc<Mutex<dyn Scheduler>> = paged.clone();
                    (dyn_sched, Some(paged))
                }
                other => (other.into_scheduler(), None),
            }
        };
        get_mut_arcmutex!(scheduler)
            .set_requires_uniform_prompt_batch(requires_uniform_prompt_batch);
        get_mut_arcmutex!(scheduler)
            .set_requires_uniform_completion_batch(requires_uniform_completion_batch);
        get_mut_arcmutex!(scheduler).set_requires_uniform_media_batch(requires_uniform_media_batch);
        get_mut_arcmutex!(scheduler).set_supports_packed_prefill(supports_packed_prefill);
        get_mut_arcmutex!(scheduler)
            .set_supports_ragged_default_decode(supports_ragged_default_decode);
        get_mut_arcmutex!(scheduler)
            .set_supports_default_prefill_quantum(supports_default_prefill_quantum);
        get_mut_arcmutex!(scheduler)
            .set_prefill_has_per_sequence_state(prefill_has_per_sequence_state);
        get_mut_arcmutex!(scheduler).set_scheduler_visible_prompt_chunks(
            scheduler_visible_prompt_chunks,
            prompt_chunks_require_block_alignment,
            prefix_policy,
        );

        // Configure prefix caching on the scheduler based on the global no_prefix_cache flag
        // This ensures PagedAttention prefix caching respects the same setting
        get_mut_arcmutex!(scheduler).set_prefix_caching_enabled(!no_prefix_cache);

        let has_paged_attention = get_mut_arcmutex!(scheduler).kv_cache_manager().is_some();
        let paged_block_retention = if has_paged_attention
            && prompt_chunks_require_block_alignment
            && !no_prefix_cache
            && prefix_cache_n > 0
        {
            get_mut_arcmutex!(scheduler)
                .kv_cache_manager()
                .map(|kv_cache_manager| {
                    get_mut_arcmutex!(kv_cache_manager).prefix_block_retention()
                })
        } else {
            None
        };
        let paged_block_retention_monitor = paged_block_retention
            .as_ref()
            .map(|retention| retention.revocation_monitor());
        // Graphs and resident decode take token ids in and logits out; a pipeline stage does neither.
        #[cfg(feature = "cuda")]
        let cuda_decode_enabled = has_paged_attention
            && get_mut_arcmutex!(pipeline).device().is_cuda()
            && crate::pipeline_parallel::pipeline_stage().is_none();
        let graph_precapture_ctx = if no_kv_cache
            || crate::pipeline_parallel::pipeline_stage().is_some()
        {
            None
        } else {
            let ctx = {
                let scheduler = get_mut_arcmutex!(scheduler);
                scheduler
                    .kv_cache_manager()
                    .zip(scheduler.block_size())
                    .map(|(kv_cache_manager, block_size)| {
                        let pipeline = get_mut_arcmutex!(pipeline);
                        let pipeline_metadata = pipeline.get_metadata();
                        let max_paged_context_len = {
                            let kv_mgr = get_mut_arcmutex!(kv_cache_manager);
                            kv_mgr.num_gpu_blocks().saturating_sub(1).max(1) * block_size
                        };
                        DecodeGraphPrecaptureCtx {
                            block_size,
                            max_batch_size: max_active_sequences,
                            max_paged_context_len,
                            attention_backend: pipeline_metadata
                                .model_metadata
                                .as_ref()
                                .map(|metadata| metadata.attention_backend_kind())
                                .unwrap_or(crate::paged_attention::AttentionBackendKind::Standard),
                            sliding_window: pipeline_metadata.sliding_window,
                            num_kv_heads: pipeline_metadata
                                .model_metadata
                                .as_ref()
                                .map(|metadata| metadata.num_kv_heads())
                                .unwrap_or(1)
                                .max(1),
                        }
                    })
            };
            if let Some(ctx) = &ctx {
                let pipeline = get_mut_arcmutex!(pipeline);
                pipeline.precapture_cuda_decode_graphs(ctx);
                #[cfg(feature = "cuda")]
                if let Err(err) =
                    crate::pipeline::cuda_graph::log_cuda_graph_memory(&pipeline.device())
                {
                    tracing::debug!("CUDA graph memory report failed: {err}");
                }
            }
            ctx
        };

        let mut prefix_cacher =
            PrefixCacheManagerV2::new(prefix_cache_n, no_prefix_cache, has_paged_attention);
        if let Some(retention) = paged_block_retention {
            prefix_cacher.attach_paged_block_retention(retention);
        }
        let paged_l2_runtime = if has_paged_attention && !no_prefix_cache {
            let l2_cache = L2PrefixCache::from_env();
            if l2_cache.is_enabled() {
                let io = {
                    let pipeline = get_mut_arcmutex!(pipeline);
                    PagedL2Io {
                        kv_source: PagedL2KvSource::Metadata(pipeline.get_metadata()),
                        aux_store: pipeline.paged_kv_auxiliary_block_store(),
                        primary_device: pipeline.device(),
                        is_hybrid: pipeline.cache().is_hybrid(),
                    }
                };
                let runtime = PagedL2Runtime::new(l2_cache, io);
                if let Some(runtime) = &runtime {
                    if let Some(kv_cache_manager) = get_mut_arcmutex!(scheduler).kv_cache_manager()
                    {
                        get_mut_arcmutex!(kv_cache_manager).attach_l2_runtime(Arc::clone(runtime));
                    }
                    prefix_cacher.attach_paged_l2_runtime(Arc::clone(runtime));
                }
                runtime
            } else {
                None
            }
        } else {
            None
        };

        Ok(Self {
            tx,
            rx: Arc::new(Mutex::new(rx)),
            pipeline,
            search_pipeline: Arc::new(Mutex::new(search_pipeline)),
            search_callback,
            tool_callbacks,
            scheduler: scheduler.clone(),
            paged_scheduler,
            max_active_sequences,
            has_paged_attention,
            active_ram_enabled,
            id: Arc::new(Mutex::new(0)),
            no_kv_cache,
            prefix_cacher: Arc::new(Mutex::new(prefix_cacher)),
            swapped_paged_store: Arc::new(std::sync::Mutex::new(SwappedPagedStore::from_env())),
            paged_block_retention_monitor,
            paged_l2_runtime,
            is_debug: DEBUG.load(Ordering::Relaxed),
            disable_eos_stop,
            throughput_logging_enabled,
            logger,
            handles: Arc::new(Mutex::new(Vec::new())),
            pending_notify: Arc::new(Notify::new()),
            session_store,
            file_store,
            graph_precapture_ctx,
            replica_writers: std::sync::Mutex::new(None),
            replica_role,
            replica_steps: Mutex::new(Some(replica_steps)),
            replica_prompts: std::sync::Mutex::new(HashMap::new()),
            replica_seed_rng: std::sync::Mutex::new(Isaac64Rng::seed_from_u64(SEED)),
            progress,
            #[cfg(feature = "cuda")]
            cuda_decode_enabled,
        })
    }

    /// Returns the maximum supported sequence length for the underlying model, if applicable.
    #[allow(dead_code)]
    pub fn max_sequence_length(&self) -> Option<usize> {
        let pipeline = get_mut_arcmutex!(self.pipeline);
        let category = pipeline.category();

        if matches!(category, ModelCategory::Diffusion | ModelCategory::Speech) {
            None
        } else {
            Some(pipeline.get_metadata().max_seq_len)
        }
    }

    fn free_finished_scheduler_sequences(&self, scheduler: &mut dyn Scheduler) -> usize {
        if self.client_channel_is_authoritative() {
            scheduler.cancel_closed_response_groups();
        }
        let finished_sequence_ids = scheduler.get_finished_sequence_ids();
        let finished_count = finished_sequence_ids.len();
        if !finished_sequence_ids.is_empty() {
            self.swapped_paged_store
                .lock()
                .expect("paged swap store mutex poisoned")
                .remove_many(&finished_sequence_ids);
        }
        let recurrent_slots = scheduler.get_finished_recurrent_slots();
        if !finished_sequence_ids.is_empty() || !recurrent_slots.is_empty() {
            let mut pipeline = get_mut_arcmutex!(self.pipeline);
            let mut recurrent_release_errors = Vec::new();
            if !pipeline.get_metadata().no_kv_cache && pipeline.cache().is_hybrid() {
                let mut hybrid_cache = pipeline.cache().hybrid();
                for (sequence_id, slot_idx) in recurrent_slots {
                    if let Err(err) = hybrid_cache.release_seq(sequence_id, slot_idx) {
                        recurrent_release_errors
                            .push(format!("sequence {sequence_id}, slot {slot_idx}: {err}"));
                    }
                }
            }
            if let Err(err) = pipeline.release_speculative_sequences(&finished_sequence_ids) {
                tracing::error!("Failed to release speculative sequence state: {err}");
            }
            if !self.has_paged_attention && !finished_sequence_ids.is_empty() {
                for device in pipeline.execution_devices() {
                    crate::utils::cuda_oom_ctx::trim_cuda_mempool(
                        &device,
                        DEFAULT_SCHEDULER_RELEASE_KEEP_BYTES,
                    );
                }
            }
            if !recurrent_release_errors.is_empty() {
                tracing::error!(
                    "Failed to release recurrent state for finished sequences: {}",
                    recurrent_release_errors.join("; ")
                );
            }
        }
        scheduler.free_finished_sequence_groups();
        self.logger.set_num_running(scheduler.running_len());
        self.logger.set_num_waiting(scheduler.waiting_len());
        finished_count
    }

    fn prune_revoked_paged_recurrent_prefixes(&self) {
        if self
            .paged_block_retention_monitor
            .as_ref()
            .is_some_and(PrefixBlockRetentionRevocationMonitor::take_pending)
        {
            get_mut_arcmutex!(self.prefix_cacher).prune_revoked_paged_recurrent_entries();
        }
    }

    fn current_l1_hybrid_prefix_blocks(
        &self,
        candidate: &WaitingL2Candidate,
        kv_l1_blocks: usize,
        block_size: usize,
        prefix_policy: SpeculativePrefixCheckpointPolicy,
    ) -> usize {
        if kv_l1_blocks == 0 || candidate.block_hashes.is_empty() {
            return 0;
        }
        let kv_cached_tokens = kv_l1_blocks * block_size;
        let uses_aux = prefix_policy.uses_auxiliary_state(candidate.modality);
        if uses_aux {
            if let Some(boundary) = effective_recurrent_prefix_boundary(
                kv_cached_tokens,
                0,
                block_size,
                prefix_policy.replay_for(candidate.modality),
                &candidate.mm_features,
            ) {
                let n_blocks = boundary / block_size;
                if n_blocks > 0
                    && get_mut_arcmutex!(self.prefix_cacher)
                        .peek_paged_recurrent_prefix(&candidate.block_hashes[..n_blocks])
                        .is_some_and(|cp| cp.auxiliary.is_some())
                {
                    return n_blocks;
                }
            }
        }
        let replay = if uses_aux {
            prefix_policy.fallback_replay()
        } else {
            prefix_policy.replay_for(candidate.modality)
        };
        let Some(boundary) = effective_recurrent_prefix_boundary(
            kv_cached_tokens,
            0,
            block_size,
            replay,
            &candidate.mm_features,
        ) else {
            return 0;
        };
        if !boundary.is_multiple_of(block_size) {
            return 0;
        }
        get_mut_arcmutex!(self.prefix_cacher)
            .peek_longest_paged_recurrent_prefix(&candidate.block_hashes, boundary / block_size)
            .map_or(0, |(n_blocks, _)| n_blocks)
    }

    fn ensure_unretained_blocks_via_l2_demotion(
        &self,
        kv_cache_manager: &Arc<Mutex<KVCacheManager>>,
        needed_unretained: usize,
        protected_hashes: &HashSet<BlockHash>,
    ) -> bool {
        loop {
            if get_mut_arcmutex!(kv_cache_manager).num_unretained_free_blocks() >= needed_unretained
            {
                return true;
            }
            if !get_mut_arcmutex!(self.prefix_cacher)
                .evict_oldest_paged_recurrent_for_l2(protected_hashes)
            {
                return get_mut_arcmutex!(kv_cache_manager).num_unretained_free_blocks()
                    >= needed_unretained;
            }
        }
    }

    fn prepare_paged_l2_before_schedule(
        &self,
        paged_scheduler: &Arc<Mutex<PagedAttentionScheduler>>,
        l2_runtime: &Arc<PagedL2Runtime>,
        reserve_cuda_graph_pad_slot: bool,
    ) {
        let (kv_cache_manager, block_size, prefix_policy, candidates) = {
            let mut sched = get_mut_arcmutex!(paged_scheduler);
            (
                Arc::clone(&sched.kv_cache_manager),
                sched.block_size_tokens(),
                sched.prefix_policy(),
                sched.peek_waiting_l2_candidates(),
            )
        };
        if block_size == 0 {
            return;
        }

        let mut protected_hashes: HashSet<BlockHash> = HashSet::new();
        if !candidates.is_empty() {
            let mut free_recurrent_slots = if l2_runtime.is_hybrid() {
                let pipeline = get_mut_arcmutex!(self.pipeline);
                let hybrid = pipeline.cache().hybrid();
                let reserved_pad =
                    usize::from(reserve_cuda_graph_pad_slot && !hybrid.has_graph_pad_slot());
                hybrid.num_free_slots().saturating_sub(reserved_pad)
            } else {
                usize::MAX
            };
            let max_owner_promotions = if l2_runtime.is_hybrid() {
                get_mut_arcmutex!(self.prefix_cacher).paged_recurrent_owner_capacity()
            } else {
                usize::MAX
            };
            let mut promoted_owners = 0usize;
            let mut reserved_total_for_batch = 0usize;
            let mut reserved_unretained_for_batch = 0usize;

            for candidate in candidates {
                if l2_runtime.is_hybrid()
                    && (max_owner_promotions == 0 || promoted_owners >= max_owner_promotions)
                {
                    break;
                }
                if self
                    .swapped_paged_store
                    .lock()
                    .expect("paged swap store mutex poisoned")
                    .peek_meta(candidate.seq_id)
                    .is_some()
                {
                    continue;
                }
                if l2_runtime.is_hybrid()
                    && !candidate.has_recurrent_slot
                    && free_recurrent_slots == 0
                {
                    continue;
                }

                let raw_max_tokens =
                    (candidate.num_tokens.saturating_sub(1) / block_size) * block_size;
                let clamped_tokens = clamp_prefix_cache_hit_len(
                    clamp_prefix_cache_len_for_mm_features(
                        raw_max_tokens,
                        block_size,
                        &candidate.mm_features,
                    ),
                    block_size,
                    &candidate.mm_features,
                );
                let max_usable_blocks = clamped_tokens / block_size;
                if max_usable_blocks == 0 {
                    continue;
                }

                let kv_l1 = get_mut_arcmutex!(kv_cache_manager)
                    .count_cached_prefix_blocks(&candidate.block_hashes, max_usable_blocks);
                let (k_l1, k_l2) = if l2_runtime.is_hybrid() {
                    let k_l1 = self.current_l1_hybrid_prefix_blocks(
                        &candidate,
                        kv_l1,
                        block_size,
                        prefix_policy,
                    );
                    let search = L2HybridPrefixSearch {
                        l2_runtime,
                        block_hashes: &candidate.block_hashes,
                        max_blocks: max_usable_blocks,
                        block_size,
                        mm_features: &candidate.mm_features,
                    };
                    let k_l2 = if prefix_policy.uses_auxiliary_state(candidate.modality) {
                        let aux_hit =
                            search.longest(prefix_policy.replay_for(candidate.modality), true);
                        let usable_aux = if kv_l1 <= aux_hit { aux_hit } else { 0 };
                        let fallback_hit = search.longest(prefix_policy.fallback_replay(), false);
                        usable_aux.max(fallback_hit)
                    } else {
                        search.longest(prefix_policy.replay_for(candidate.modality), false)
                    };
                    (k_l1, k_l2)
                } else {
                    let k_l2 = l2_runtime
                        .peek_longest_prefix(
                            &candidate.block_hashes,
                            max_usable_blocks,
                            false,
                            false,
                        )
                        .unwrap_or(0);
                    (kv_l1, k_l2)
                };

                if k_l2 <= k_l1 {
                    if k_l1 > 0 {
                        protected_hashes.extend(candidate.block_hashes[..k_l1].iter().copied());
                    }
                    if l2_runtime.is_hybrid() && !candidate.has_recurrent_slot {
                        free_recurrent_slots = free_recurrent_slots.saturating_sub(1);
                    }
                    continue;
                }

                let prefix_hashes = &candidate.block_hashes[..k_l2];
                let num_required_blocks = candidate.num_tokens.div_ceil(block_size);
                let inspection = {
                    let mut kv_mgr = get_mut_arcmutex!(kv_cache_manager);
                    let Some(inspection) =
                        kv_mgr.inspect_prefix_for_l2_promotion(prefix_hashes, num_required_blocks)
                    else {
                        continue;
                    };
                    let needed_total = num_required_blocks
                        .saturating_sub(inspection.active_shared_blocks)
                        .saturating_add(reserved_total_for_batch);
                    if needed_total > kv_mgr.num_unreserved_blocks() {
                        continue;
                    }
                    inspection
                };

                let first_step_end = if candidate.lazy_prompt_allocation {
                    let start_tokens = k_l2 * block_size;
                    if start_tokens >= candidate.num_tokens {
                        candidate.num_tokens
                    } else {
                        CheckpointMargin::for_max_seqs(self.max_active_sequences)
                            .chunk_plan(
                                candidate.num_tokens,
                                start_tokens,
                                candidate.max_first_chunk_tokens,
                                l2_runtime.is_hybrid().then_some(block_size),
                                prefix_policy.replay_for(candidate.modality),
                                &candidate.mm_features,
                            )
                            .first()
                            .map_or(candidate.num_tokens, |chunk| chunk.end)
                    }
                } else {
                    candidate.num_tokens
                };
                let first_step_new_blocks =
                    first_step_end.div_ceil(block_size).saturating_sub(k_l2);
                let needed_unretained = reserved_unretained_for_batch
                    .saturating_add(inspection.protected_unretained_free_blocks)
                    .saturating_add(inspection.missing_hashes.len())
                    .saturating_add(first_step_new_blocks);

                let _l2_pin = l2_runtime.pin_prefix(prefix_hashes);
                let mut candidate_protected = protected_hashes.clone();
                candidate_protected.extend(prefix_hashes.iter().copied());
                if !self.ensure_unretained_blocks_via_l2_demotion(
                    &kv_cache_manager,
                    needed_unretained,
                    &candidate_protected,
                ) {
                    continue;
                }

                let Some(alloc) =
                    get_mut_arcmutex!(kv_cache_manager).allocate_l2_promotion_blocks(prefix_hashes)
                else {
                    continue;
                };

                let promote_start = Instant::now();
                let promoted = match l2_runtime.import_promoted_prefix(
                    prefix_hashes,
                    &alloc.missing_hashes,
                    &alloc.new_block_ids,
                ) {
                    Ok(Some(promoted))
                        if !l2_runtime.is_hybrid() || promoted.checkpoint.is_some() =>
                    {
                        promoted
                    }
                    Ok(_) => {
                        get_mut_arcmutex!(kv_cache_manager).rollback_l2_promotion_blocks(alloc);
                        continue;
                    }
                    Err(err) => {
                        tracing::warn!(
                            seq_id = candidate.seq_id,
                            "Failed promoting prefix from L2 cache: {err}"
                        );
                        get_mut_arcmutex!(kv_cache_manager).rollback_l2_promotion_blocks(alloc);
                        if crate::distributed::use_nccl() {
                            crate::pipeline_parallel::stop_group(&format!(
                                "distributed L2 prefix promotion failed: {err}"
                            ));
                        }
                        continue;
                    }
                };
                let promoted_blocks = promoted.promoted_blocks;
                let reused_l1_blocks = k_l2.saturating_sub(promoted_blocks);

                get_mut_arcmutex!(kv_cache_manager).commit_l2_promotion_blocks(alloc);
                if let Some(cp) = promoted.checkpoint {
                    let owner = *prefix_hashes
                        .last()
                        .expect("promoted prefix must have at least one block");
                    get_mut_arcmutex!(self.prefix_cacher).add_paged_recurrent_prefix(
                        owner,
                        prefix_hashes.to_vec(),
                        cp.recurrent_snapshots,
                        cp.auxiliary,
                    );
                    promoted_owners += 1;
                }

                protected_hashes = candidate_protected;
                reserved_total_for_batch = reserved_total_for_batch.saturating_add(
                    num_required_blocks.saturating_sub(inspection.active_shared_blocks),
                );
                reserved_unretained_for_batch = if l2_runtime.is_hybrid() {
                    reserved_unretained_for_batch.saturating_add(first_step_new_blocks)
                } else {
                    reserved_unretained_for_batch
                        .saturating_add(inspection.protected_unretained_free_blocks)
                        .saturating_add(promoted_blocks)
                        .saturating_add(first_step_new_blocks)
                };
                if l2_runtime.is_hybrid() && !candidate.has_recurrent_slot {
                    free_recurrent_slots = free_recurrent_slots.saturating_sub(1);
                }
                tracing::info!(
                    seq_id = candidate.seq_id,
                    promoted_blocks,
                    reused_l1_blocks,
                    prefix_tokens = k_l2 * block_size,
                    elapsed_ms = format!("{:.2}", promote_start.elapsed().as_secs_f64() * 1000.0),
                    "Promoted prefix from Host-RAM L2 cache to GPU L1"
                );
            }
        }

        if l2_runtime.is_hybrid() {
            let step_needed =
                get_mut_arcmutex!(paged_scheduler).estimated_unretained_blocks_needed();
            if step_needed > 0 {
                let _ = self.ensure_unretained_blocks_via_l2_demotion(
                    &kv_cache_manager,
                    step_needed,
                    &protected_hashes,
                );
            }
        }
    }

    fn resolve_adapter_generation(
        &self,
        request: &mut Request,
    ) -> Result<(), crate::MistralRsError> {
        let Request::Normal(request) = request else {
            return Ok(());
        };
        let Some(selection) = request.adapter.as_mut() else {
            return Ok(());
        };
        if selection.is_pinned() {
            return Ok(());
        }

        let runtime = get_mut_arcmutex!(self.pipeline)
            .adapter_runtime()
            .ok_or_else(|| {
                crate::MistralRsError::from(crate::LoraAdapterError::RuntimeUnavailable {
                    model_id: request
                        .model_id
                        .clone()
                        .unwrap_or_else(|| "default".to_string()),
                })
            })?;
        selection.pin(&runtime).map_err(crate::MistralRsError::from)
    }

    async fn prepare_request_for_dispatch(&self, mut request: Request) -> Option<Request> {
        // In a TP group the drop happens at dispatch, before the request is replicated.
        if self.client_channel_is_authoritative() && Self::request_is_abandoned(&request) {
            return None;
        }
        if let Request::Normal(request) = &mut request {
            if self.active_ram_enabled
                && request.sampling_params.n_choices > self.max_active_sequences
            {
                let _ = request
                    .response
                    .send(crate::Response::ValidationError(
                        format!(
                            "active RAM KV supports at most {} choices",
                            self.max_active_sequences
                        )
                        .into(),
                    ))
                    .await;
                return None;
            }
            request.mark_enqueued();
        }
        if let Err(error) = self.resolve_adapter_generation(&mut request) {
            if let Request::Normal(request) = request {
                request
                    .response
                    .send(crate::Response::InternalError(error.into()))
                    .await
                    .unwrap_or_else(|_| tracing::warn!("Receiver disconnected"));
            }
            return None;
        }
        Some(request)
    }

    fn request_is_abandoned(request: &Request) -> bool {
        matches!(request, Request::Normal(request) if request.response_is_closed())
    }

    /// In a NCCL TP group only the master can see a closed client channel: it drops abandoned requests at
    /// dispatch and cancels abandoned sequences itself, then ships the cancelled ids with its step. Daemons
    /// apply those instead, since their response channels are stubs that say nothing about the client.
    fn client_channel_is_authoritative(&self) -> bool {
        !(self.replica_role.follows || self.replica_writers.lock().unwrap().is_some())
    }

    fn admission_class(request: &Request) -> admission::AdmissionClass {
        match request {
            Request::Normal(request) => admission::AdmissionClass::Workload {
                sequences: request.sampling_params.n_choices.max(1),
            },
            Request::Tokenize(_) | Request::Detokenize(_) | Request::TerminateAllSeqsNextStep => {
                admission::AdmissionClass::BypassControl
            }
            Request::Terminate => admission::AdmissionClass::Shutdown,
            Request::ReIsq(_) | Request::Calibration(_) => {
                admission::AdmissionClass::OrderedControl
            }
        }
    }

    async fn collect_pending_requests(
        &self,
        pending: &mut admission::AdmissionQueue<Request>,
    ) -> bool {
        let (requests, disconnected) = {
            let mut rx = self.rx.lock().await;
            let to_receive = rx.len().min(pending.remaining_capacity());
            let mut requests = Vec::with_capacity(to_receive);
            let mut disconnected = false;
            for _ in 0..to_receive {
                match rx.try_recv() {
                    Ok(request) => requests.push(request),
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        disconnected = true;
                        break;
                    }
                }
            }
            disconnected |= rx.is_closed() && rx.is_empty();
            (requests, disconnected)
        };

        for request in requests {
            let Some(request) = self.prepare_request_for_dispatch(request).await else {
                continue;
            };
            let class = Self::admission_class(&request);
            pending
                .push(request, class)
                .expect("pending request capacity changed while collecting ingress");
        }
        disconnected
    }

    async fn dispatch_prepared_request(self: &Arc<Self>, mut request: Request) -> bool {
        // The master decides before replicating: a request dropped here never reaches the daemons, so they
        // cannot admit a sequence the master never created.
        if !self.replica_role.follows && Self::request_is_abandoned(&request) {
            return true;
        }
        if let Request::Normal(request) = &mut request {
            if let Some(duration) = request.take_queue_duration() {
                metrics::histogram!(crate::REQUEST_QUEUE_DURATION_METRIC)
                    .record(duration.as_secs_f64());
            }
            // Each rank samples on its own, so an unseeded replicated request carries the master's seed.
            if request.seed.is_none() && self.replicates_to_daemons() {
                request.seed = Some(self.replica_seed_rng.lock().unwrap().next_u64());
            }
        }
        if !matches!(request, Request::Tokenize(_) | Request::Detokenize(_))
            && (!self.active_ram_enabled || !matches!(request, Request::TerminateAllSeqsNextStep))
        {
            self.replicate_request_to_daemons(&request);
        }
        if matches!(request, Request::Terminate) {
            return false;
        }
        self.clone().handle_request(request).await;
        true
    }

    #[cfg(feature = "cuda")]
    async fn complete_cuda_step(
        &self,
        worker: &CudaDecodeCompletionWorker,
        submission: CudaStepSubmission,
    ) -> candle_core::Result<CudaStepCompletion> {
        let (current, pending) = submission.into_parts();
        let completion = worker.submit(current).await?;
        pending.finish(completion.await?)
    }

    #[cfg(feature = "cuda")]
    fn account_cuda_decode_rows(&self, rows: &[Arc<std::sync::Mutex<Sequence>>]) {
        for row in rows {
            get_mut_arcmutex!(row).advance_num_computed_tokens(1);
        }
    }

    #[cfg(feature = "cuda")]
    fn drain_cuda_decode_batch(&self, lease: CudaDecodeBatchLease) -> candle_core::Result<()> {
        let CudaDecodeBatchLease { rows, tail, .. } = lease;
        tail.drain()?;
        self.account_cuda_decode_rows(&rows);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    async fn reject_prompt_for_cuda_memory(
        &self,
        rows: &[Arc<std::sync::Mutex<Sequence>>],
        rejection: CudaPromptRejection,
    ) {
        tracing::warn!("{}", rejection.reason());
        metrics::counter!("mistralrs_cuda_prompt_memory_rejections_total")
            .increment(u64::try_from(rows.len()).unwrap_or(u64::MAX));
        for row in rows {
            let (sequence_id, responder) = {
                let row = get_mut_arcmutex!(row);
                row.set_state(SequenceState::Error);
                (*row.id(), row.responder())
            };
            if responder.send(rejection.response()).await.is_err() {
                tracing::warn!("Failed to deliver CUDA memory error for sequence {sequence_id}");
            }
        }
    }

    #[cfg(feature = "cuda")]
    async fn maintain_cuda_prompt_memory(
        &self,
        cuda_memory_pool: &mut cuda_memory::CudaMemoryPoolMaintenance,
        workspace_bytes: usize,
        graph_reclaim: distributed::GraphReclaimPolicy,
        replica_steps: &mut Option<UnboundedReceiver<distributed::ReplicaMessage>>,
    ) -> cuda_memory::PromptMemoryStatus {
        self.progress.enter(EnginePhase::MemoryPreflight);
        let mut memory_status = cuda_memory_pool.before_prompt_step(workspace_bytes);
        let tp_worker = distributed::is_daemon();
        // The leader's decision binds every stage, so a stage master adopts it and passes it on to its workers.
        let mut upstream = None;
        if self.replica_role.follows {
            if tp_worker && graph_reclaim == distributed::GraphReclaimPolicy::FollowMaster {
                self.follow_master_graph_reclaim(replica_steps).await;
            }
            upstream = Self::next_prompt_memory(replica_steps).await;
            if tp_worker {
                if let Some(decided) = upstream {
                    return decided;
                }
            }
        }
        let reclaimed = if memory_status.graph_pressure {
            self.reclaim_graphs_while(|| {
                memory_status = cuda_memory_pool.after_graph_reclaim(workspace_bytes);
                memory_status.graph_pressure
            })
        } else {
            0
        };
        if self.replica_role.leads() {
            if self.replica_role.workers > 0
                && graph_reclaim == distributed::GraphReclaimPolicy::MasterDecides
            {
                self.replicate_graph_reclaim(reclaimed);
            }
            self.replicate_prompt_memory(upstream.unwrap_or(memory_status));
        }
        upstream.unwrap_or(memory_status)
    }

    #[cfg(feature = "cuda")]
    fn reclaim_graphs_while(&self, mut still_pressured: impl FnMut() -> bool) -> usize {
        let pipeline = get_mut_arcmutex!(self.pipeline);
        let mut total = 0;
        loop {
            let reclaimed = pipeline.reclaim_cuda_graph_memory(
                cuda_memory::GRAPH_RECLAIM_BATCH_SIZE,
                distributed::GraphReclaimOrigin::LocalPressure,
            );
            total += reclaimed;
            if reclaimed == 0 || !still_pressured() {
                return total;
            }
        }
    }

    /// Every TP rank reaches this point after the same forward, so each swaps exactly one frame here.
    #[cfg(feature = "cuda")]
    async fn settle_step_graph_reclaim(
        &self,
        graph_reclaim: distributed::GraphReclaimPolicy,
        reclaim_locally: bool,
        cuda_memory_pool: &mut cuda_memory::CudaMemoryPoolMaintenance,
        replica_steps: &mut Option<UnboundedReceiver<distributed::ReplicaMessage>>,
    ) {
        if graph_reclaim == distributed::GraphReclaimPolicy::FollowMaster {
            self.follow_master_graph_reclaim(replica_steps).await;
            return;
        }
        let reclaimed = if reclaim_locally {
            self.reclaim_graphs_while(|| cuda_memory_pool.after_graph_reclaim(0).graph_pressure)
        } else {
            0
        };
        if graph_reclaim == distributed::GraphReclaimPolicy::MasterDecides {
            self.replicate_graph_reclaim(reclaimed);
        }
    }

    #[cfg(feature = "cuda")]
    fn replicate_graph_reclaim(&self, entries: usize) {
        let mut writers = self.replica_writers.lock().unwrap();
        match writers.as_mut() {
            Some(writers) => {
                if let Err(e) = writers.replicate_graph_reclaim(entries) {
                    distributed::replica_fatal(&format!(
                        "failed to replicate graph reclaim decision: {e}"
                    ));
                }
            }
            // Reclaim points sit inside steps, and no step runs before the first replicated request.
            None => {}
        }
    }

    #[cfg(feature = "cuda")]
    async fn follow_master_graph_reclaim(
        &self,
        steps: &mut Option<UnboundedReceiver<distributed::ReplicaMessage>>,
    ) {
        let Some(entries) = Self::next_graph_reclaim(steps).await else {
            return;
        };
        if entries == 0 {
            return;
        }
        let reclaimed = get_mut_arcmutex!(self.pipeline)
            .reclaim_cuda_graph_memory(entries, distributed::GraphReclaimOrigin::MasterFrame);
        if reclaimed != entries {
            tracing::warn!(
                "[v100] daemon reclaimed {reclaimed} CUDA graphs where the master reclaimed {entries}"
            );
        }
    }

    #[cfg(feature = "cuda")]
    async fn next_graph_reclaim(
        steps: &mut Option<UnboundedReceiver<distributed::ReplicaMessage>>,
    ) -> Option<usize> {
        let steps = steps.as_mut()?;
        match steps.recv().await? {
            distributed::ReplicaMessage::GraphReclaim { entries } => Some(entries),
            distributed::ReplicaMessage::Step(_) => distributed::replica_fatal(
                "step frame arrived where a graph reclaim decision was due",
            ),
            distributed::ReplicaMessage::PromptMemory(_) => distributed::replica_fatal(
                "prompt memory decision arrived where a graph reclaim decision was due",
            ),
        }
    }

    #[cfg(feature = "cuda")]
    fn replicate_prompt_memory(&self, status: cuda_memory::PromptMemoryStatus) {
        let mut writers = self.replica_writers.lock().unwrap();
        match writers.as_mut() {
            Some(writers) => {
                if let Err(e) = writers.replicate_prompt_memory(status.into()) {
                    distributed::replica_fatal(&format!(
                        "failed to replicate prompt memory decision: {e}"
                    ));
                }
            }
            // No daemon runs an iteration before the first replicated request, so there is nobody to tell.
            None => {}
        }
    }

    #[cfg(feature = "cuda")]
    async fn next_prompt_memory(
        steps: &mut Option<UnboundedReceiver<distributed::ReplicaMessage>>,
    ) -> Option<cuda_memory::PromptMemoryStatus> {
        let steps = steps.as_mut()?;
        match steps.recv().await? {
            distributed::ReplicaMessage::PromptMemory(frame) => Some(frame.into()),
            distributed::ReplicaMessage::Step(_) => {
                distributed::replica_fatal("step frame arrived inside a prompt admission")
            }
            distributed::ReplicaMessage::GraphReclaim { .. } => distributed::replica_fatal(
                "graph reclaim decision arrived inside a prompt admission",
            ),
        }
    }

    #[cfg(feature = "cuda")]
    async fn continue_cuda_decode_batch(
        &self,
        lease: CudaDecodeBatchLease,
        worker: &CudaDecodeCompletionWorker,
        allow_lookahead: bool,
        rng: &Arc<std::sync::Mutex<Isaac64Rng>>,
    ) -> candle_core::Result<Option<CudaDecodeBatchLease>> {
        let CudaDecodeBatchLease {
            rows,
            sequence_ids,
            tail,
            started,
        } = lease;
        let commit_rows = rows
            .iter()
            .map(|seq| !get_mut_arcmutex!(seq).is_finished_paged_attn())
            .collect::<Vec<_>>();
        if !commit_rows.iter().any(|commit| *commit) {
            tail.drain()?;
            self.account_cuda_decode_rows(&rows);
            return Ok(None);
        }

        for (row, commit) in rows.iter().zip(&commit_rows) {
            if *commit {
                get_mut_arcmutex!(row).start_completion_timing();
            }
        }

        let submission = {
            let mut guards = rows
                .iter()
                .map(|seq| seq.lock().unwrap())
                .collect::<Vec<_>>();
            let guards_mut = guards.iter_mut().map(|seq| &mut **seq).collect::<Vec<_>>();
            let lookahead = if allow_lookahead {
                StepLookahead::OneToken
            } else {
                StepLookahead::Disabled
            };
            let mut pipeline = get_mut_arcmutex!(self.pipeline);
            match submit_decode_tail(
                &mut *pipeline,
                &guards_mut,
                tail,
                Duration::ZERO,
                lookahead,
                rng,
            )? {
                CudaTailSubmission::Submitted(submission) => submission,
                CudaTailSubmission::Unsupported(mut unsupported) => {
                    unsupported.synchronize()?;
                    candle_core::bail!(
                        "leased CUDA decode batch no longer supports resident completion"
                    );
                }
            }
        };

        let has_next_tail = submission.has_tail();
        if has_next_tail {
            let mut scheduler = get_mut_arcmutex!(self.scheduler);
            scheduler.record_decode_continuation();
        }
        let mut completion = self.complete_cuda_step(worker, submission).await?;

        let step_duration = started.elapsed();
        let completion = {
            let mut guards = rows
                .iter()
                .map(|seq| seq.lock().unwrap())
                .collect::<Vec<_>>();
            let mut guards_mut = guards.iter_mut().map(|seq| &mut **seq).collect::<Vec<_>>();
            let decode_tokens =
                logger::DecodeTokenSnapshot::capture(guards_mut.iter().map(|seq| &**seq));
            for seq in &mut guards_mut {
                seq.advance_num_computed_tokens(1);
            }

            let pipeline = get_mut_arcmutex!(self.pipeline);
            if crate::pipeline::sampling::cuda_token_batch_will_finish(
                &*pipeline,
                &guards_mut,
                completion.token_ids(),
                &commit_rows,
                self.disable_eos_stop,
            )? {
                completion.synchronize_tail()?;
            }
            let completion = completion
                .finish(
                    &*pipeline,
                    &mut guards_mut,
                    &commit_rows,
                    &mut *get_mut_arcmutex!(self.prefix_cacher),
                    self.disable_eos_stop,
                )
                .await?;
            decode_tokens.record(&self.logger, guards_mut.iter().map(|seq| &**seq));
            for (seq, commit) in guards_mut.iter_mut().zip(&commit_rows) {
                if *commit {
                    seq.finish_completion_timing(step_duration);
                }
            }
            completion
        };

        let Some(mut next_tail) = completion.into_cuda_tail() else {
            return Ok(None);
        };
        let any_live = rows
            .iter()
            .any(|seq| !get_mut_arcmutex!(seq).is_finished_paged_attn());
        if !any_live {
            next_tail.synchronize()?;
            self.account_cuda_decode_rows(&rows);
            return Ok(None);
        }

        debug_assert!(has_next_tail);
        debug_assert_eq!(
            sequence_ids.as_ref(),
            rows.iter()
                .map(|seq| *get_mut_arcmutex!(seq).id())
                .collect::<Vec<_>>()
                .as_slice()
        );
        CudaDecodeBatchLease::new(rows, next_tail).map(Some)
    }

    pub async fn run(self: Arc<Self>) {
        if self.throughput_logging_enabled {
            self.logger.enable_logging();
        }

        let rng = Arc::new(std::sync::Mutex::new(Isaac64Rng::seed_from_u64(SEED)));
        let replica_steps = self.replica_steps.lock().await.take();
        let mut replica_steps =
            replica_steps.filter(|_| self.replica_role.follows && !cfg!(feature = "ring"));
        let mut last_completion_ids: Vec<usize> = vec![];
        let max_pending_requests = {
            let rx = self.rx.lock().await;
            rx.max_capacity()
        };
        let policy =
            admission::AdmissionPolicy::new(self.max_active_sequences, max_pending_requests);
        let mut pending = admission::AdmissionQueue::new(policy);
        #[cfg(feature = "cuda")]
        let cuda_completion_worker = if self.cuda_decode_enabled {
            match CudaDecodeCompletionWorker::new() {
                Ok(worker) => Some(worker),
                Err(err) => {
                    tracing::warn!("Failed to start the CUDA decode completion worker: {err}");
                    None
                }
            }
        } else {
            None
        };
        #[cfg(feature = "cuda")]
        let mut cuda_decode_lease: Option<CudaDecodeBatchLease> = None;
        #[cfg(feature = "cuda")]
        let mut cuda_memory_pool = {
            let pipeline = get_mut_arcmutex!(self.pipeline);
            let devices = pipeline.execution_devices();
            let mut unique_devices = Vec::new();
            for device in devices {
                if device.is_cuda()
                    && unique_devices
                        .iter()
                        .all(|existing: &candle_core::Device| !existing.same_device(&device))
                {
                    unique_devices.push(device);
                }
            }
            cuda_memory::CudaMemoryPoolMaintenance::new(unique_devices)
        };
        #[cfg(feature = "cuda")]
        let mut cuda_prompt_preemption_workspace = None;
        #[cfg(feature = "cuda")]
        let graph_reclaim = distributed::GraphReclaimPolicy::current();
        let mut active_ram = self
            .active_ram_enabled
            .then(active_ram::ActiveRamSchedule::default);
        let (cluster_vram_supported, cluster_vram_max_seq_len) = {
            let pipeline = get_mut_arcmutex!(self.pipeline);
            (
                pipeline.supports_cluster_vram_maintenance(),
                pipeline.get_metadata().max_seq_len,
            )
        };
        let mut cluster_vram = (cluster_vram_supported && !self.replica_role.follows)
            .then(cluster_vram::ClusterVramController::from_env);
        'lp: loop {
            let should_terminate = || {
                matches!(
                    ENGINE_INSTRUCTIONS
                        .lock()
                        .expect("`ENGINE_INSTRUCTIONS` was poisoned")
                        .get(get_mut_arcmutex!(self.id).deref()),
                    Some(Some(EngineInstruction::Terminate))
                )
            };

            if should_terminate() {
                #[cfg(feature = "cuda")]
                if let Some(lease) = cuda_decode_lease.take() {
                    if let Err(err) = self.drain_cuda_decode_batch(lease) {
                        tracing::warn!("Failed to drain the CUDA decode tail: {err}");
                    }
                }
                self.replicate_request_to_daemons(&Request::Terminate);
                break 'lp;
            }

            // A daemon runs one iteration per master iteration and admits exactly what the master dispatched in it,
            // so both schedule the same batch.
            self.progress.idle();
            let replicated = Self::next_replica_step(&mut replica_steps).await;
            self.progress.enter(EnginePhase::Admission);
            let channel_disconnected =
                replicated.is_none() && self.collect_pending_requests(&mut pending).await;
            #[cfg(feature = "cuda")]
            let replica_lookahead = replicated.as_ref().map(|step| step.lookahead);
            let replica_cancelled = replicated.as_ref().map(|step| step.cancelled.clone());
            let mut active_ram_transition = replicated.as_ref().and_then(|step| step.active_ram);
            let mut cluster_memory_op = replicated.as_ref().and_then(|step| step.memory_op);
            // A daemon's response channels are stubs, so only the master can see an abandoned request.
            if !self.replica_role.follows {
                pending.retain(|request| !Self::request_is_abandoned(request));
            }
            #[cfg(feature = "cuda")]
            let decode_batch_leased = cuda_decode_lease.is_some();
            #[cfg(not(feature = "cuda"))]
            let decode_batch_leased = false;
            // The master cancels what its clients abandoned and ships the ids; a daemon applies exactly those.
            let mut cancelled_to_replicate = {
                let mut scheduler = get_mut_arcmutex!(self.scheduler);
                let cancelled = match &replica_cancelled {
                    Some(ids) => {
                        let missing = scheduler.cancel_sequence_ids(ids);
                        if !missing.is_empty() {
                            distributed::replica_fatal(&format!(
                                "master cancelled sequences {missing:?} that this rank does not hold"
                            ));
                        }
                        // a stage master passes the decision on to its own workers and the next stage
                        if self.replica_role.leads() {
                            ids.clone()
                        } else {
                            Vec::new()
                        }
                    }
                    None => scheduler.cancel_closed_response_groups(),
                };
                if !decode_batch_leased {
                    let freed = self.free_finished_scheduler_sequences(&mut *scheduler);
                    if let Some(ctrl) = cluster_vram.as_mut() {
                        ctrl.note_sequences_finished(freed);
                    }
                }
                cancelled
            };
            if let Some(request) = pending.take_shutdown() {
                #[cfg(feature = "cuda")]
                if let Some(lease) = cuda_decode_lease.take() {
                    if let Err(err) = self.drain_cuda_decode_batch(lease) {
                        tracing::warn!("Failed to drain the CUDA decode tail: {err}");
                    }
                }
                self.replicate_request_to_daemons(&request);
                break 'lp;
            }

            if let Some(step) = replicated {
                self.hold_replica_prompts(step.prompts);
                for request in step.requests {
                    let Some(request) = self.prepare_request_for_dispatch(request).await else {
                        distributed::replica_fatal(
                            "daemon rejected a replicated request that the master admitted",
                        );
                    };
                    if !self.dispatch_prepared_request(request).await {
                        break 'lp;
                    }
                }
                // A prompt whose request was not admitted in its own step belongs to no later one.
                self.hold_replica_prompts(Vec::new());
            }

            let mut dispatches = 0;
            while dispatches < pending.max_dispatches_per_step() {
                let Some(request) = pending.take_bypass_control() else {
                    break;
                };
                if !self.dispatch_prepared_request(request).await {
                    break 'lp;
                }
                dispatches += 1;
            }

            let active_ram_terminate =
                self.active_ram_enabled && TERMINATE_ALL_NEXT_STEP.swap(false, Ordering::SeqCst);
            if active_ram_terminate && !self.replica_role.follows {
                let mut scheduler = get_mut_arcmutex!(self.scheduler);
                cancelled_to_replicate.extend(scheduler.cancel_all_active_ram_sequences());
                self.free_finished_scheduler_sequences(&mut *scheduler);
            }
            let mut batch = Vec::new();
            if !active_ram_terminate {
                let mut projected_active = {
                    let scheduler = get_mut_arcmutex!(self.scheduler);
                    scheduler.logical_sequence_len()
                };
                while dispatches + batch.len() < pending.max_dispatches_per_step() {
                    let mut admitted_est = None;
                    if let Some(ctrl) = cluster_vram.as_mut() {
                        if let Some(front) = pending.peek_ordered() {
                            if let Some((prompt_est, max_gen, n_choices)) =
                                cluster_vram::normal_request_vram_shape(
                                    front,
                                    cluster_vram_max_seq_len,
                                )
                            {
                                let estimate = get_mut_arcmutex!(self.pipeline)
                                    .estimate_request_vram(prompt_est, max_gen, n_choices);
                                if let Some(estimate) = estimate {
                                    match ctrl.evaluate_admission(
                                        estimate,
                                        projected_active,
                                        Instant::now(),
                                    ) {
                                        cluster_vram::AdmissionDecision::Admit => {
                                            admitted_est = Some(estimate);
                                        }
                                        cluster_vram::AdmissionDecision::HoldForDrain => break,
                                        cluster_vram::AdmissionDecision::RejectTooLarge {
                                            required_bytes,
                                            available_bytes,
                                        } => {
                                            if let Some(Request::Normal(rejected)) =
                                                pending.pop_ordered()
                                            {
                                                let reason = format!(
                                                    "CUDA memory insufficient for request (required {} MiB, available {} MiB after pool wash)",
                                                    required_bytes / (1024 * 1024),
                                                    available_bytes / (1024 * 1024)
                                                );
                                                tracing::warn!(
                                                    request_id = rejected.id,
                                                    required_mib = required_bytes / (1024 * 1024),
                                                    available_mib = available_bytes / (1024 * 1024),
                                                    "{reason}"
                                                );
                                                metrics::counter!(
                                                    "mistralrs_vram_admission_rejections_total"
                                                )
                                                .increment(1);
                                                let _ = rejected
                                                    .response
                                                    .send(crate::response::Response::InternalError(
                                                        Box::new(crate::ServiceUnavailableError(
                                                            reason,
                                                        )),
                                                    ))
                                                    .await;
                                            }
                                            continue;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    let request = if decode_batch_leased {
                        pending.pop_admissible_workload(projected_active)
                    } else {
                        pending.pop_admissible(projected_active)
                    };
                    let Some(request) = request else {
                        break;
                    };
                    let is_workload = match Self::admission_class(&request) {
                        admission::AdmissionClass::Workload { sequences } => {
                            projected_active += sequences.max(1);
                            if let (Some(ctrl), Some(estimate)) =
                                (cluster_vram.as_mut(), admitted_est)
                            {
                                ctrl.note_workload_admitted(estimate);
                            }
                            true
                        }
                        _ => false,
                    };
                    batch.push(request);
                    if !is_workload {
                        break;
                    }
                }
            }
            if batch.len() > 1 {
                self.pretokenize_replica_batch(&batch);
            }
            for request in batch {
                if !self.dispatch_prepared_request(request).await {
                    self.hold_replica_prompts(Vec::new());
                    break 'lp;
                }
            }
            self.hold_replica_prompts(Vec::new());
            // The master decides here, before releasing the step, whether the continuation that follows it may
            // run one token ahead; a daemon applies that decision instead of its own scheduler's.
            #[cfg(feature = "cuda")]
            let lease_lookahead = match cuda_decode_lease.as_ref() {
                Some(lease) => {
                    !pending.blocks_decode_continuation()
                        && get_mut_arcmutex!(self.scheduler)
                            .can_continue_decode_batch(&lease.sequence_ids)
                }
                None => false,
            };
            #[cfg(not(feature = "cuda"))]
            let lease_lookahead = false;
            if let Some(active_ram) = active_ram.as_mut().filter(|_| !self.replica_role.follows) {
                if !active_ram_terminate && !decode_batch_leased {
                    let scheduler = get_mut_arcmutex!(self.scheduler);
                    active_ram_transition = active_ram.next(
                        scheduler.active_ram_parked_id(),
                        scheduler.active_ram_resume_candidate(),
                        scheduler.active_ram_park_candidate(),
                    );
                }
            }
            if let Some(ctrl) = cluster_vram.as_mut() {
                let writers_ready =
                    !self.replica_role.leads() || self.replica_writers.lock().unwrap().is_some();
                if writers_ready
                    && !active_ram_terminate
                    && !decode_batch_leased
                    && active_ram_transition.is_none()
                {
                    let active_now = get_mut_arcmutex!(self.scheduler).logical_sequence_len();
                    cluster_memory_op =
                        ctrl.next_memory_op(active_now, !pending.is_empty(), Instant::now());
                }
            }
            self.replica_iteration_release(
                &cancelled_to_replicate,
                lease_lookahead,
                active_ram_transition,
                cluster_memory_op,
            );
            if let Some(memory_op) = cluster_memory_op {
                if decode_batch_leased {
                    distributed::replica_fatal(
                        "cluster memory op arrived during a leased CUDA decode step",
                    );
                }
                match memory_op {
                    distributed::ClusterMemoryOp::Probe => {
                        let health = get_mut_arcmutex!(self.pipeline).probe_cluster_vram_health();
                        match health {
                            Ok(health) => {
                                if let Some(ctrl) = cluster_vram.as_mut() {
                                    ctrl.record_probe(health, Instant::now());
                                }
                            }
                            Err(err) => {
                                if let Some(rendered) =
                                    distributed::group_stopping_device_error(&err)
                                {
                                    distributed::fail_stop_after_responses(
                                        "cluster VRAM probe",
                                        &rendered,
                                    )
                                    .await;
                                }
                                tracing::warn!("cluster VRAM probe failed: {err:#}");
                            }
                        }
                    }
                    distributed::ClusterMemoryOp::Wash => {
                        let active_now = get_mut_arcmutex!(self.scheduler).logical_sequence_len();
                        if active_now != 0 {
                            distributed::replica_fatal(&format!(
                                "cluster VRAM wash arrived with {active_now} active sequences"
                            ));
                        }
                        let started = Instant::now();
                        let avail_before_mib = cluster_vram
                            .as_ref()
                            .and_then(|c| c.last_health())
                            .map_or(0, |h| h.min_available_bytes / (1024 * 1024));
                        let frag_before_mib = cluster_vram
                            .as_ref()
                            .and_then(|c| c.last_health())
                            .map_or(0, |h| h.max_pool_cached_bytes / (1024 * 1024));
                        let reason = cluster_vram
                            .as_ref()
                            .and_then(|c| c.drain_reason())
                            .map_or("replicated", |r| r.label());
                        let tokens_before =
                            cluster_vram.as_ref().map_or(0, |c| c.tokens_since_wash());
                        let _ =
                            get_mut_arcmutex!(self.prefix_cacher).evict_gpu_recurrent_checkpoints();
                        match get_mut_arcmutex!(self.pipeline).wash_idle_cluster_memory() {
                            Ok(report) => {
                                if !self.replica_role.follows {
                                    let avail_after_mib = report
                                        .health_after
                                        .map_or(0, |h| h.min_available_bytes / (1024 * 1024));
                                    let frag_after_mib = report
                                        .health_after
                                        .map_or(0, |h| h.max_pool_cached_bytes / (1024 * 1024));
                                    tracing::info!(
                                        reason,
                                        tokens_since_wash = tokens_before,
                                        avail_before_mib,
                                        avail_after_mib,
                                        frag_before_mib,
                                        frag_after_mib,
                                        cleared_free_states = report.cleared_free_states,
                                        reaped_orphan_states = report.reaped_orphan_states,
                                        demoted_l1_blocks = report.demoted_l1_blocks,
                                        pool_trimmed = report.pool_trimmed,
                                        elapsed_ms = started.elapsed().as_secs_f64() * 1000.0,
                                        "cluster pool wash completed"
                                    );
                                }
                                if let Some(ctrl) = cluster_vram.as_mut() {
                                    ctrl.finish_wash(report.health_after, Instant::now());
                                }
                            }
                            Err(err) => {
                                if let Some(rendered) =
                                    distributed::group_stopping_device_error(&err)
                                {
                                    distributed::fail_stop_after_responses(
                                        "cluster pool wash",
                                        &rendered,
                                    )
                                    .await;
                                }
                                tracing::warn!("cluster pool wash failed: {err:#}");
                                if let Some(ctrl) = cluster_vram.as_mut() {
                                    ctrl.finish_wash(None, Instant::now());
                                }
                            }
                        }
                    }
                }
            }
            if let Some(transition) = active_ram_transition {
                let Some(active_ram) = active_ram.as_mut().filter(|_| !decode_batch_leased) else {
                    distributed::replica_fatal(
                        "active RAM KV command arrived outside an enabled eager step",
                    );
                };
                use distributed::ActiveRamTransition::{Park, Resume};
                let accepted = {
                    let mut scheduler = get_mut_arcmutex!(self.scheduler);
                    let mut pipeline = get_mut_arcmutex!(self.pipeline);
                    let mut vote = |sequence: Option<&crate::sequence::Sequence>| {
                        pipeline.apply_active_ram_transition(transition, sequence)
                    };
                    match transition {
                        Park(command) => scheduler.park_active_ram(command.seq_id, &mut vote),
                        Resume(command) => scheduler.resume_active_ram(command.seq_id, &mut vote),
                    }
                    .unwrap_or_else(|error| {
                        distributed::replica_fatal(&format!("active RAM KV step failed: {error:#}"))
                    })
                };
                active_ram.finish(transition, accepted);
                tracing::info!(target: "dsv41_active_ram", ?transition, accepted);
                if !accepted && matches!(transition, Resume(_)) {
                    if !self.replica_role.follows {
                        tokio::time::sleep(active_ram::RESTORE_RETRY).await;
                    }
                    continue 'lp;
                }
            }
            let pending_metric = u32::try_from(pending.len()).unwrap_or(u32::MAX);
            metrics::gauge!("mistralrs_requests_pending_admission").set(f64::from(pending_metric));

            let scheduler_idle = get_mut_arcmutex!(self.scheduler).logical_sequence_len() == 0;

            if scheduler_idle {
                if !pending.is_empty() {
                    continue;
                }
                // Master and daemons do not reach the idle branch in lockstep, so TP ranks never evict here.
                #[cfg(feature = "cuda")]
                if !cluster_vram_supported
                    && cuda_memory_pool.when_idle()
                    && !graph_reclaim.exchanges_frames()
                {
                    debug_assert!(cuda_decode_lease.is_none());
                    self.reclaim_graphs_while(|| {
                        cuda_memory_pool.after_graph_reclaim(0).graph_pressure
                    });
                }
                if channel_disconnected {
                    break 'lp;
                }
                if should_terminate() {
                    self.replicate_request_to_daemons(&Request::Terminate);
                    break 'lp;
                }
                // A daemon's work only arrives with its master's next step.
                if replica_steps.is_some() {
                    continue;
                }
                enum WaitEvent {
                    Request(Option<Request>),
                    Wake,
                }
                let wait_for_request = async {
                    let mut rx = self.rx.lock().await;
                    rx.recv().await
                };
                tokio::pin!(wait_for_request);
                let wait_for_wake = self.pending_notify.notified();
                tokio::pin!(wait_for_wake);

                self.progress.idle();
                let event = select! {
                    res = &mut wait_for_request => WaitEvent::Request(res),
                    _ = &mut wait_for_wake => WaitEvent::Wake,
                };
                self.progress.enter(EnginePhase::Admission);

                match event {
                    WaitEvent::Request(Some(request)) => {
                        let Some(request) = self.prepare_request_for_dispatch(request).await else {
                            continue;
                        };
                        let class = Self::admission_class(&request);
                        let coalesce_wave = !self.replica_role.follows
                            && self.max_active_sequences > 1
                            && matches!(class, admission::AdmissionClass::Workload { .. });
                        pending
                            .push(request, class)
                            .expect("idle admission queue must have capacity");
                        if coalesce_wave {
                            // Give a concurrently submitted request wave time to reach the ingress channel.
                            tokio::time::sleep(IDLE_WAVE_COALESCE).await;
                        } else {
                            // Give a concurrently submitted request wave one turn to reach the ingress channel.
                            tokio::task::yield_now().await;
                        }
                        continue;
                    }
                    WaitEvent::Request(None) => break 'lp,
                    WaitEvent::Wake => {
                        continue;
                    }
                }
            }

            if !self.active_ram_enabled && TERMINATE_ALL_NEXT_STEP.load(Ordering::SeqCst) {
                self.replicate_request_to_daemons(&Request::TerminateAllSeqsNextStep);
                #[cfg(feature = "cuda")]
                if let Some(lease) = cuda_decode_lease.take() {
                    let leased_rows = lease.rows.clone();
                    let result = self.drain_cuda_decode_batch(lease);
                    let mut guards = leased_rows
                        .iter()
                        .map(|seq| seq.lock().unwrap())
                        .collect::<Vec<_>>();
                    let mut guards_mut =
                        guards.iter_mut().map(|seq| &mut **seq).collect::<Vec<_>>();
                    handle_pipeline_forward_error!(
                        "CUDA decode cancellation drain",
                        result,
                        &mut guards_mut,
                        self.pipeline,
                        'lp,
                        self.prefix_cacher
                    );
                }
            }

            #[cfg(feature = "cuda")]
            if let Some(lease) = cuda_decode_lease.take() {
                self.progress.enter(EnginePhase::Decode);
                let leased_rows = lease.rows.clone();
                let allow_lookahead = replica_lookahead.unwrap_or(lease_lookahead);
                let result = self
                    .continue_cuda_decode_batch(
                        lease,
                        cuda_completion_worker
                            .as_ref()
                            .expect("CUDA decode lease requires a completion worker"),
                        allow_lookahead,
                        &rng,
                    )
                    .await;
                let mut guards = leased_rows
                    .iter()
                    .map(|seq| seq.lock().unwrap())
                    .collect::<Vec<_>>();
                let mut guards_mut = guards.iter_mut().map(|seq| &mut **seq).collect::<Vec<_>>();
                cuda_decode_lease = handle_pipeline_forward_error!(
                    "resident CUDA decode step",
                    result,
                    &mut guards_mut,
                    self.pipeline,
                    'lp,
                    self.prefix_cacher
                );
                drop(guards_mut);
                drop(guards);
                if cuda_decode_lease.is_none() {
                    let mut scheduler = get_mut_arcmutex!(self.scheduler);
                    self.free_finished_scheduler_sequences(&mut *scheduler);
                }
                continue 'lp;
            }

            let run_start = Instant::now();
            let (use_paged_prefix_validator, reserve_cuda_graph_pad_slot) = {
                let pipeline = get_mut_arcmutex!(self.pipeline);
                (
                    !self.no_kv_cache && (self.has_paged_attention || pipeline.cache().is_hybrid()),
                    self.graph_precapture_ctx.is_some() && pipeline.device().is_cuda(),
                )
            };
            let mut hybrid_prefix_validator =
                use_paged_prefix_validator.then(|| HybridPagedPrefixValidator {
                    pipeline: self.pipeline.clone(),
                    prefix_cacher: self.prefix_cacher.clone(),
                    swapped_store: Arc::clone(&self.swapped_paged_store),
                    reserve_cuda_graph_pad_slot,
                });
            let prefix_validator = hybrid_prefix_validator
                .as_mut()
                .map(|v| v as &mut dyn PagedPrefixCacheValidator);
            #[cfg(feature = "cuda")]
            let waiting_prompt_preemption_enabled = {
                if let Some(workspace_bytes) = cuda_prompt_preemption_workspace {
                    debug_assert!(cuda_decode_lease.is_none());
                    let memory_status = self
                        .maintain_cuda_prompt_memory(
                            &mut cuda_memory_pool,
                            workspace_bytes,
                            graph_reclaim,
                            &mut replica_steps,
                        )
                        .await;
                    if !memory_status.transient_pressure
                        || memory_status.insufficient_total_capacity
                    {
                        cuda_prompt_preemption_workspace = None;
                    }
                }
                true
            };
            let mut scheduler = get_mut_arcmutex!(self.scheduler);
            self.free_finished_scheduler_sequences(&mut *scheduler);
            if let (Some(paged_scheduler), Some(l2_runtime)) =
                (&self.paged_scheduler, &self.paged_l2_runtime)
            {
                drop(scheduler);
                self.prepare_paged_l2_before_schedule(
                    paged_scheduler,
                    l2_runtime,
                    reserve_cuda_graph_pad_slot,
                );
                scheduler = get_mut_arcmutex!(self.scheduler);
            }
            #[cfg(feature = "cuda")]
            scheduler.set_waiting_prompt_preemption_enabled(waiting_prompt_preemption_enabled);
            let scheduled = scheduler.schedule(&self.logger, prefix_validator);
            self.prune_revoked_paged_recurrent_prefixes();

            match scheduled {
                SchedulerOutput::DefaultScheduler {
                    output: mut scheduled,
                } => {
                    let decode_burst = if !scheduled.completion.is_empty()
                        && !scheduled.prompt.is_empty()
                    {
                        let pipeline = get_mut_arcmutex!(self.pipeline);
                        let mut completion = scheduled.completion.into_vec();
                        completion.retain(|seq| pipeline.can_step_completion_sequence(*seq.id()));
                        scheduled.completion = completion.into_boxed_slice();
                        if !scheduled.completion.is_empty()
                            && pipeline.supports_default_prefill_quantum()
                            && !scheduled.prompt[0].return_raw_logits
                            && !scheduled.completion[0].return_raw_logits
                        {
                            configured_mixed_decode_burst()
                        } else {
                            MIN_MIXED_DECODE_BURST
                        }
                    } else {
                        MIN_MIXED_DECODE_BURST
                    };
                    if !scheduled.completion.is_empty() {
                        let mut active_completion = scheduled.completion.into_vec();
                        for burst_idx in 0..decode_burst {
                            if burst_idx > 0 {
                                let pipeline = get_mut_arcmutex!(self.pipeline);
                                active_completion.retain(|seq| {
                                    seq.is_completion()
                                        && pipeline.can_step_completion_sequence(*seq.id())
                                });
                                if active_completion.is_empty() {
                                    break;
                                }
                            }
                            let decode_tokens = logger::DecodeTokenSnapshot::capture(
                                active_completion.iter().map(|seq| &**seq),
                            );
                            let current_completion_ids: Vec<usize> =
                                active_completion.iter().map(|seq| *seq.id()).collect();
                            for seq in active_completion.iter_mut() {
                                seq.start_completion_timing();
                            }
                            self.progress.enter(EnginePhase::Decode);
                            let res = {
                                let mut pipeline = get_mut_arcmutex!(self.pipeline);
                                let pre_op = if !self.no_kv_cache
                                    && last_completion_ids != current_completion_ids
                                {
                                    CacheInstruction::In
                                } else {
                                    CacheInstruction::Nothing
                                };
                                let post_op = if !self.no_kv_cache {
                                    CacheInstruction::Out
                                } else {
                                    CacheInstruction::Reset {
                                        load_preallocated_cache: false,
                                        reset_non_granular: false,
                                    }
                                };

                                let return_raw_logits = active_completion[0].return_raw_logits;
                                assert!(
                                    active_completion
                                        .iter()
                                        .all(|seq| seq.return_raw_logits == return_raw_logits),
                                    "All sequences must either return raw logits, or not."
                                );

                                pipeline
                                    .step(
                                        &mut active_completion,
                                        false,
                                        return_raw_logits,
                                        &mut *get_mut_arcmutex!(self.prefix_cacher),
                                        self.disable_eos_stop,
                                        rng.clone(),
                                        CacheBackendMetadata::DefaultInstructions {
                                            pre_op,
                                            post_op,
                                        },
                                        self.logger.as_ref(),
                                    )
                                    .await
                            };

                            let completion_exec_time = handle_pipeline_forward_error!(
                                "completion step",
                                res,
                                &mut active_completion,
                                self.pipeline,
                                'lp,
                                self.prefix_cacher
                            );
                            for seq in active_completion.iter_mut() {
                                seq.finish_completion_timing(completion_exec_time);
                            }

                            decode_tokens
                                .record(&self.logger, active_completion.iter().map(|seq| &**seq));
                            if let Some(ctrl) = cluster_vram.as_mut() {
                                ctrl.note_tokens(active_completion.len());
                            }

                            last_completion_ids = current_completion_ids;
                        }
                        scheduled.completion = active_completion.into_boxed_slice();
                    }

                    if !scheduled.prompt.is_empty() {
                        #[cfg(feature = "cuda")]
                        let _ = self
                            .maintain_cuda_prompt_memory(
                                &mut cuda_memory_pool,
                                DEFAULT_SCHEDULER_PROMPT_WORKSPACE_BYTES,
                                graph_reclaim,
                                &mut replica_steps,
                            )
                            .await;
                        self.progress.enter(EnginePhase::Prompt);
                        let (interleaved, pp_burst_target) = {
                            let pipeline = get_mut_arcmutex!(self.pipeline);
                            let interleaved = pipeline.supports_default_prefill_quantum()
                                && !scheduled.prompt[0].return_raw_logits;
                            let target = if interleaved
                                && pipeline.stage_runtime().is_some()
                                && !scheduled.completion.is_empty()
                            {
                                Some(configured_pp_prefill_burst_tokens())
                            } else {
                                None
                            };
                            (interleaved, target)
                        };
                        let mut pp_burst = pp_burst_target.map(|target| {
                            let index = scheduled
                                .prompt
                                .iter()
                                .enumerate()
                                .min_by_key(|(_, seq)| {
                                    (
                                        seq.num_computed_tokens() == 0,
                                        seq.num_computed_tokens(),
                                        *seq.id(),
                                    )
                                })
                                .unwrap()
                                .0;
                            PpPrefillBurstState::new(
                                target,
                                scheduled.prompt[index].num_computed_tokens() == 0,
                            )
                        });
                        loop {
                            let (prompt, prompt_result) = {
                                let mut pipeline = get_mut_arcmutex!(self.pipeline);
                                let prompt = if interleaved {
                                    let index = scheduled
                                        .prompt
                                        .iter()
                                        .enumerate()
                                        .min_by_key(|(_, seq)| {
                                            (
                                                seq.num_computed_tokens() == 0,
                                                seq.num_computed_tokens(),
                                                *seq.id(),
                                            )
                                        })
                                        .unwrap()
                                        .0;
                                    let next_hint_index = scheduled
                                        .prompt
                                        .iter()
                                        .enumerate()
                                        .filter(|(i, _)| *i != index)
                                        .min_by_key(|(_, seq)| {
                                            (
                                                seq.num_computed_tokens() == 0,
                                                seq.num_computed_tokens(),
                                                *seq.id(),
                                            )
                                        })
                                        .map(|(i, _)| i);
                                    pipeline.set_next_prefill_hint(
                                        next_hint_index.map(|i| &*scheduled.prompt[i]),
                                    );
                                    &mut scheduled.prompt[index..=index]
                                } else {
                                    pipeline.set_next_prefill_hint(None);
                                    scheduled.prompt.as_mut()
                                };
                                for seq in prompt.iter_mut() {
                                    seq.start_prompt_timing();
                                }
                                crate::speculative::autotuner::note_interruption();

                                let result = if interleaved {
                                    let quantum_timer = Instant::now();
                                    pipeline
                                        .step_default_prefill_quantum(
                                            &mut *prompt[0],
                                            &mut *get_mut_arcmutex!(self.prefix_cacher),
                                            self.disable_eos_stop,
                                            rng.clone(),
                                        )
                                        .await
                                        .map(|step| (quantum_timer.elapsed(), Some(step)))
                                } else {
                                    let post_op = if !self.no_kv_cache {
                                        CacheInstruction::Out
                                    } else {
                                        CacheInstruction::Reset {
                                            load_preallocated_cache: false,
                                            reset_non_granular: false,
                                        }
                                    };
                                    let return_raw_logits = prompt[0].return_raw_logits;
                                    assert!(
                                        prompt
                                            .iter()
                                            .all(|seq| seq.return_raw_logits == return_raw_logits),
                                        "All sequences must either return raw logits, or not."
                                    );
                                    let pre_op = if prompt[0].token_offset() != 0 {
                                        CacheInstruction::In
                                    } else {
                                        CacheInstruction::Reset {
                                            load_preallocated_cache: true,
                                            reset_non_granular: false,
                                        }
                                    };
                                    pipeline
                                        .step(
                                            prompt,
                                            true,
                                            return_raw_logits,
                                            &mut *get_mut_arcmutex!(self.prefix_cacher),
                                            self.disable_eos_stop,
                                            rng.clone(),
                                            CacheBackendMetadata::DefaultInstructions {
                                                pre_op,
                                                post_op,
                                            },
                                            self.logger.as_ref(),
                                        )
                                        .await
                                        .map(|duration| (duration, None))
                                };
                                (prompt, result)
                            };

                            let (prompt_exec_time, quantum) = handle_pipeline_forward_error!(
                                "prompt step",
                                prompt_result,
                                prompt,
                                self.pipeline,
                                'lp,
                                self.prefix_cacher
                            );

                            let (computed_tokens, cached_tokens) = quantum.as_ref().map_or_else(
                                || {
                                    let mut computed = 0usize;
                                    let mut cached = 0usize;
                                    for seq in prompt.iter() {
                                        let total = seq.get_toks().len();
                                        // Pipelines with an internal prefix cache keep token_offset == 0.
                                        if seq.token_offset() == 0 && seq.prefix_cache_len() > 0 {
                                            let hit = seq.prefix_cache_len().min(total);
                                            cached = cached.saturating_add(hit);
                                            computed =
                                                computed.saturating_add(total.saturating_sub(hit));
                                        } else {
                                            computed = computed.saturating_add(total);
                                        }
                                    }
                                    (computed, cached)
                                },
                                |step| {
                                    (
                                        step.processed.saturating_sub(step.cached_tokens),
                                        step.cached_tokens,
                                    )
                                },
                            );
                            if computed_tokens > 0 {
                                self.logger.add_prefill_tokens_processed(computed_tokens);
                            }
                            if let Some(ctrl) = cluster_vram.as_mut() {
                                ctrl.note_tokens(computed_tokens.saturating_add(cached_tokens));
                            }
                            if cached_tokens > 0 {
                                metrics::counter!(PREFIX_CACHE_TOKENS_HIT_METRIC)
                                    .increment(cached_tokens as u64);
                            }

                            for seq in prompt.iter_mut() {
                                if seq.prefix_cache_len() > 0 && seq.record_prefix_cache_hit() {
                                    self.logger.add_prefix_cache_hit();
                                }
                                if let Some(step) = &quantum {
                                    seq.advance_num_computed_tokens(step.processed);
                                }
                                if quantum.as_ref().is_none_or(|step| step.finished)
                                    && !seq.is_finished_paged_attn()
                                {
                                    match seq.sequence_stepping_type() {
                                        SeqStepType::OneShot => seq.set_state(SequenceState::Done(
                                            StopReason::GeneratedImage,
                                        )),
                                        SeqStepType::PromptAndDecode => {
                                            seq.set_state(SequenceState::RunningCompletion)
                                        }
                                    }
                                }
                                seq.finish_prompt_timing(prompt_exec_time);
                            }
                            let keep_bursting = match (pp_burst.as_mut(), quantum.as_ref()) {
                                (Some(burst), Some(step)) => burst.should_continue(
                                    step.processed,
                                    step.cached_tokens,
                                    step.finished,
                                ),
                                _ => false,
                            };
                            if !keep_bursting {
                                break;
                            }
                        }
                        last_completion_ids = vec![];
                    }

                    if self.is_debug {
                        let ms_from_last_run = run_start.elapsed().as_secs_f64();
                        let total_len = scheduled.prompt.len() + scheduled.completion.len();
                        if total_len > 0 {
                            let prompt_lengths = scheduled
                                .prompt
                                .iter()
                                .map(|seq| seq.len().to_string())
                                .collect::<Vec<_>>()
                                .join(", ");

                            let completion_lengths = scheduled
                                .completion
                                .iter()
                                .map(|seq| seq.len().to_string())
                                .collect::<Vec<_>>()
                                .join(", ");

                            tracing::info!(
                                "Prompt[{}] Completion[{}] - {}ms",
                                prompt_lengths,
                                completion_lengths,
                                ms_from_last_run * 1000.,
                            );
                        }
                    }

                    #[cfg(feature = "cuda")]
                    if !scheduled.prompt.is_empty() || !scheduled.completion.is_empty() {
                        let reclaim_graphs = if !scheduled.prompt.is_empty() {
                            cuda_memory_pool.after_prompt_step()
                        } else {
                            cuda_memory_pool.after_decode_step()
                        };
                        self.settle_step_graph_reclaim(
                            graph_reclaim,
                            reclaim_graphs,
                            &mut cuda_memory_pool,
                            &mut replica_steps,
                        )
                        .await;
                    }
                }
                SchedulerOutput::PagedAttention {
                    mut output,
                    preempted_sequence_ids,
                } => {
                    let block_size = scheduler.block_size().unwrap();
                    let kv_cache_manager = scheduler.kv_cache_manager().unwrap();
                    let is_prompt = output
                        .scheduled
                        .first()
                        .is_some_and(|seq| get_mut_arcmutex!(seq).is_prompt());
                    #[cfg(feature = "cuda")]
                    Self::trace_v100_schedule(
                        if is_prompt { "prompt" } else { "decode" },
                        &output.scheduled,
                    );
                    #[cfg(feature = "cuda")]
                    let step_lookahead = if !is_prompt
                        && cuda_completion_worker.is_some()
                        && !pending.blocks_decode_continuation()
                        && scheduler.can_continue_decode_batch(
                            &output
                                .scheduled
                                .iter()
                                .map(|seq| *get_mut_arcmutex!(seq).id())
                                .collect::<Vec<_>>(),
                        ) {
                        StepLookahead::OneToken
                    } else {
                        StepLookahead::Disabled
                    };
                    #[cfg(not(feature = "cuda"))]
                    let step_lookahead = StepLookahead::Disabled;
                    drop(scheduler);
                    if !preempted_sequence_ids.is_empty() {
                        if let Err(err) = get_mut_arcmutex!(self.pipeline)
                            .release_speculative_sequences(&preempted_sequence_ids)
                        {
                            tracing::error!("Failed to release preempted speculative state: {err}");
                        }
                    }
                    if is_prompt && !output.scheduled.is_empty() {
                        let first = get_mut_arcmutex!(output.scheduled[0]);
                        let seq_id = *first.id();
                        let prompt_len = first.get_toks().len();
                        let chunk_end = output
                            .scheduled_prompt_chunks
                            .as_ref()
                            .and_then(|chunks| chunks.iter().map(|chunk| chunk.end).max())
                            .unwrap_or(prompt_len);
                        prefill_trace::begin_prompt_step(seq_id, prompt_len, chunk_end);
                    }
                    #[cfg(feature = "cuda")]
                    let mut prefix_gather_workspace_limit = None;
                    #[cfg(not(feature = "cuda"))]
                    let prefix_gather_workspace_limit = None;
                    #[cfg(feature = "cuda")]
                    if is_prompt && !output.scheduled.is_empty() {
                        let (
                            model_metadata,
                            activation_dtype,
                            cache_dtype,
                            device_is_cuda,
                            v100_prefill_available,
                            has_sliding_window,
                            fa3_num_sm_by_layer,
                        ) = {
                            let pipeline = get_mut_arcmutex!(self.pipeline);
                            let metadata = pipeline.get_metadata();
                            let cache_dtype = metadata
                                .cache_config
                                .as_ref()
                                .map(|config| config.cache_type.to_dtype(metadata.activation_dtype))
                                .unwrap_or(metadata.activation_dtype);
                            (
                                metadata.model_metadata.clone(),
                                metadata.activation_dtype,
                                cache_dtype,
                                pipeline
                                    .execution_devices()
                                    .iter()
                                    .all(candle_core::Device::is_cuda),
                                crate::paged_attention::plan::v100_prefill_available_on_devices(
                                    &pipeline.execution_devices(),
                                ),
                                metadata.sliding_window.is_some(),
                                metadata
                                    .cache_engine
                                    .as_ref()
                                    .map(|engine| engine.fa3_prefill_num_sm_by_layer().to_vec())
                                    .unwrap_or_default(),
                            )
                        };
                        let mut rejection = None;
                        loop {
                            let query_lens = output
                                .scheduled
                                .iter()
                                .enumerate()
                                .map(|(seq_idx, seq)| {
                                    let seq = get_mut_arcmutex!(seq);
                                    output
                                        .scheduled_prompt_chunks
                                        .as_ref()
                                        .and_then(|chunks| chunks.get(seq_idx))
                                        .map(|chunk| chunk.end.saturating_sub(chunk.start))
                                        .unwrap_or_else(|| {
                                            seq.num_uncomputed_tokens()
                                                .min(output.prompt_chunk_size.unwrap_or(usize::MAX))
                                        })
                                })
                                .collect::<Vec<_>>();
                            let full_context_lens = output
                                .scheduled
                                .iter()
                                .zip(&query_lens)
                                .map(|(seq, query_len)| {
                                    get_mut_arcmutex!(seq)
                                        .num_computed_tokens()
                                        .saturating_add(*query_len)
                                })
                                .collect::<Vec<_>>();
                            let max_pages_per_sequence = {
                                let sequence_ids = output
                                    .scheduled
                                    .iter()
                                    .map(|seq| *get_mut_arcmutex!(seq).id())
                                    .collect::<Vec<_>>();
                                let manager = get_mut_arcmutex!(kv_cache_manager);
                                sequence_ids
                                    .iter()
                                    .map(|seq_id| manager.num_blocks_for_request(*seq_id))
                                    .max()
                                    .unwrap_or_default()
                            };
                            let has_noncausal_mm_context = output
                                .scheduled_prompt_chunks
                                .as_ref()
                                .and_then(|chunks| chunks.first())
                                .is_some_and(|chunk| {
                                    chunk.attention_policy == MultimodalAttentionPolicy::NonCausal
                                })
                                || output.scheduled.iter().any(|seq| {
                                    get_mut_arcmutex!(seq).mm_features().iter().any(|feature| {
                                        feature.attention_policy
                                            == MultimodalAttentionPolicy::NonCausal
                                    })
                                });
                            let has_donor_cache_layers = model_metadata.as_deref().is_some_and(
                                crate::paged_attention::plan::model_has_donor_paged_cache_layers,
                            );
                            let is_later_prompt_chunk = output
                                .scheduled_prompt_chunks
                                .as_ref()
                                .is_some_and(|chunks| {
                                    !chunks.is_empty() && chunks.iter().all(|chunk| chunk.start > 0)
                                });
                            let requires_prefix_attention = has_noncausal_mm_context
                                || has_donor_cache_layers
                                || query_lens
                                    .iter()
                                    .zip(&full_context_lens)
                                    .any(|(query, full)| full > query);
                            let workspace =
                                match crate::paged_attention::plan::prompt_prefill_workspace(
                                    model_metadata.as_deref(),
                                    crate::paged_attention::plan::PromptPrefillWorkspaceInput {
                                        activation_dtype,
                                        cache_dtype,
                                        device_is_cuda,
                                        v100_prefill_available,
                                        is_later_prompt_chunk,
                                        block_size,
                                        query_lens: &query_lens,
                                        full_context_lens: &full_context_lens,
                                        max_pages_per_sequence,
                                        requires_prefix_attention,
                                        is_causal: !has_noncausal_mm_context,
                                        causality_known: true,
                                        has_custom_mask: has_noncausal_mm_context,
                                        has_noncausal_mm_context,
                                        has_sliding_window,
                                        fa3_num_sm_by_layer: &fa3_num_sm_by_layer,
                                    },
                                ) {
                                    Ok(workspace) => workspace,
                                    Err(err) => {
                                        rejection = Some(CudaPromptRejection::Internal(format!(
                                            "CUDA prompt memory preflight could not establish a safe attention plan: {err}"
                                        )));
                                        break;
                                    }
                                };
                            // Include residual streams, MoE scratch, and lm_head working set on V100.
                            let v100_extra_bytes = if v100_prefill_available {
                                query_lens
                                    .iter()
                                    .copied()
                                    .sum::<usize>()
                                    .saturating_mul(V100_PREFILL_EXTRA_BYTES_PER_TOKEN)
                            } else {
                                0
                            };
                            let workspace_bytes = workspace.bytes.saturating_add(v100_extra_bytes);
                            debug_assert!(cuda_decode_lease.is_none());
                            let memory_status = self
                                .maintain_cuda_prompt_memory(
                                    &mut cuda_memory_pool,
                                    workspace_bytes,
                                    graph_reclaim,
                                    &mut replica_steps,
                                )
                                .await;
                            let previous = output.scheduled.len();
                            match cuda_memory::prompt_batch_memory_action(
                                previous,
                                memory_status.transient_pressure,
                            ) {
                                cuda_memory::PromptBatchMemoryAction::Proceed => {
                                    prefix_gather_workspace_limit =
                                        Some(workspace.gather_workspace_bytes);
                                    break;
                                }
                                cuda_memory::PromptBatchMemoryAction::Retain(retained) => {
                                    let first_omitted_id = output
                                        .retain_prompt_prefix(retained)
                                        .expect("reduced prompt batch must omit a tail");
                                    get_mut_arcmutex!(self.scheduler)
                                        .defer_prompt_tail(first_omitted_id);
                                    cuda_memory::record_prompt_batch_reduction(previous, retained);
                                }
                                cuda_memory::PromptBatchMemoryAction::Reject => {
                                    // Lockstep chunk downshift + scratchpad/prefix reclaim before rejecting.
                                    let min_chunk =
                                        MIN_DOWNSHIFT_PREFILL_CHUNK.max(block_size.max(1));
                                    let downshifted = !memory_status.insufficient_total_capacity
                                        && !memory_status.maintenance_failed
                                        && !has_noncausal_mm_context
                                        && {
                                            let cur_len = query_lens.first().copied().unwrap_or(0);
                                            if cur_len > min_chunk {
                                                let aligned = ((cur_len / 2) / block_size.max(1))
                                                    .saturating_mul(block_size.max(1));
                                                let new_len = aligned.max(min_chunk);
                                                if new_len < cur_len {
                                                    let _ = get_mut_arcmutex!(self.prefix_cacher)
                                                        .evict_gpu_recurrent_checkpoints();
                                                    {
                                                        let pipeline =
                                                            get_mut_arcmutex!(self.pipeline);
                                                        for dev in pipeline.execution_devices() {
                                                            crate::v100::purge_all_v100_scratchpads(
                                                                &dev,
                                                            );
                                                            let _ = crate::utils::cuda_oom_ctx::trim_cuda_mempool(&dev, 0);
                                                        }
                                                    }
                                                    if let Some(chunks) =
                                                        output.scheduled_prompt_chunks.as_mut()
                                                    {
                                                        if let Some(chunk) = chunks.first_mut() {
                                                            chunk.end =
                                                                chunk.start.saturating_add(new_len);
                                                        }
                                                    }
                                                    output.prompt_chunk_size = Some(new_len);
                                                    tracing::warn!(
                                                        from_tokens = cur_len,
                                                        to_tokens = new_len,
                                                        workspace_mib = workspace_bytes >> 20,
                                                        "Downshifted CUDA prefill chunk under VRAM pressure"
                                                    );
                                                    true
                                                } else {
                                                    false
                                                }
                                            } else {
                                                false
                                            }
                                        };
                                    if downshifted {
                                        continue;
                                    }
                                    if !memory_status.insufficient_total_capacity {
                                        cuda_prompt_preemption_workspace = Some(
                                            cuda_prompt_preemption_workspace
                                                .map_or(workspace_bytes, |current: usize| {
                                                    current.max(workspace_bytes)
                                                }),
                                        );
                                    }
                                    rejection = Some(
                                        if memory_status.insufficient_total_capacity {
                                            CudaPromptRejection::InvalidRequest(format!(
                                                "CUDA prompt requires {workspace_bytes} bytes of transient workspace and cannot fit after device-memory reclamation"
                                            ))
                                        } else if memory_status.maintenance_failed {
                                            CudaPromptRejection::Internal(
                                                "CUDA prompt memory preflight could not verify allocator capacity"
                                                    .to_string(),
                                            )
                                        } else {
                                            CudaPromptRejection::Unavailable(format!(
                                                "CUDA memory pressure prevented prompt admission requiring {workspace_bytes} bytes of transient workspace"
                                            ))
                                        },
                                    );
                                    break;
                                }
                            }
                        }
                        if let Some(rejection) = rejection {
                            self.reject_prompt_for_cuda_memory(&output.scheduled, rejection)
                                .await;
                            continue 'lp;
                        }
                    }
                    prefill_trace::lap("preflight");
                    if !output.scheduled.is_empty() {
                        for seq in output.scheduled.iter() {
                            let mut seq_guard = get_mut_arcmutex!(seq);
                            if is_prompt {
                                seq_guard.start_prompt_timing();
                            } else {
                                seq_guard.start_completion_timing();
                            }
                        }

                        let mut guards = output
                            .scheduled
                            .iter_mut()
                            .map(|seq| seq.lock().unwrap())
                            .collect::<Vec<_>>();

                        let mut guards_mut =
                            guards.iter_mut().map(|seq| &mut **seq).collect::<Vec<_>>();

                        let decode_tokens = logger::DecodeTokenSnapshot::capture(
                            guards_mut.iter().map(|seq| &**seq),
                        );
                        let staged_width =
                            crate::speculative::staging::staged_batch_width(&guards_mut);
                        let scheduler_visible_prompt_step =
                            output.scheduled_prompt_chunks.is_some();
                        let num_computed_before_step = guards_mut
                            .iter()
                            .map(|seq| seq.num_computed_tokens())
                            .collect::<Vec<_>>();
                        let scheduled_token_counts = guards_mut
                            .iter()
                            .enumerate()
                            .map(|(seq_idx, seq)| {
                                if is_prompt {
                                    if let Some(chunk) = output
                                        .scheduled_prompt_chunks
                                        .as_ref()
                                        .and_then(|chunks| chunks.get(seq_idx))
                                    {
                                        return chunk.end - chunk.start;
                                    }
                                }
                                let staged = staged_width
                                    .map(|_| seq.active_staged_speculative_len())
                                    .unwrap_or_default();
                                seq.num_uncomputed_tokens().saturating_add(staged)
                            })
                            .collect::<Vec<_>>();

                        prefill_trace::lap("install");
                        self.progress.enter(if is_prompt {
                            EnginePhase::Prompt
                        } else {
                            EnginePhase::Decode
                        });
                        let res = {
                            let mut pipeline = get_mut_arcmutex!(self.pipeline);

                            if guards_mut.is_empty() {
                                Ok(StepSubmission::ready(Duration::ZERO))
                            } else {
                                let pipeline_metadata = pipeline.get_metadata();
                                let model_metadata = pipeline_metadata.model_metadata.as_ref();
                                let max_paged_context_len = {
                                    let kv_mgr = get_mut_arcmutex!(kv_cache_manager);
                                    kv_mgr.num_gpu_blocks().saturating_sub(1).max(1) * block_size
                                };
                                let scheduled_prompt_chunks = output.scheduled_prompt_chunks.take();
                                let prompt_chunk_attention_policy = scheduled_prompt_chunks
                                    .as_ref()
                                    .and_then(|chunks| chunks.first())
                                    .map(|chunk| chunk.attention_policy)
                                    .unwrap_or(
                                        crate::paged_attention::block_hash::MultimodalAttentionPolicy::Causal,
                                    );
                                let is_final_prompt_chunk =
                                    scheduled_prompt_chunks.as_ref().is_none_or(|chunks| {
                                        chunks
                                            .iter()
                                            .zip(guards_mut.iter())
                                            .all(|(chunk, seq)| chunk.end == seq.get_toks().len())
                                    });
                                let is_later_prompt_chunk =
                                    scheduled_prompt_chunks.as_ref().is_some_and(|chunks| {
                                        !chunks.is_empty()
                                            && chunks.iter().all(|chunk| chunk.start > 0)
                                    });
                                let metadata = PagedAttentionMeta {
                                    block_size,
                                    max_paged_context_len,
                                    sliding_window: pipeline_metadata.sliding_window,
                                    attention_backend: model_metadata
                                        .map(|metadata| metadata.attention_backend_kind())
                                        .unwrap_or(
                                            crate::paged_attention::AttentionBackendKind::Standard,
                                        ),
                                    has_flashinfer_decode_layers: model_metadata
                                        .is_some_and(|metadata| {
                                            (0..metadata.num_layers()).any(|layer_idx| {
                                                metadata.attention_backend_kind_for_layer(layer_idx)
                                                    == crate::paged_attention::AttentionBackendKind::FlashInfer
                                            })
                                        }),
                                    prefill_attention_heads: model_metadata
                                        .map(|metadata| metadata.num_attn_heads())
                                        .unwrap_or(1)
                                        .max(1),
                                    prefill_key_value_heads: model_metadata
                                        .map(|metadata| metadata.num_kv_heads())
                                        .unwrap_or(1)
                                        .max(1),
                                    prefill_head_dim: model_metadata
                                        .map(|metadata| metadata.k_head_dim())
                                        .unwrap_or(1)
                                        .max(1),
                                    kv_cache_manager: kv_cache_manager.clone(),
                                    prompt_chunk_size: output.prompt_chunk_size,
                                    prompt_chunk_margin: CheckpointMargin::for_max_seqs(
                                        self.max_active_sequences,
                                    ),
                                    scheduled_prompt_chunks,
                                    prompt_chunk_attention_policy,
                                    has_noncausal_mm_context: false,
                                    prefix_gather_workspace_limit,
                                    is_later_prompt_chunk,
                                    mm_prefix_ranges_by_seq_id: HashMap::new(),
                                    full_mm_prefix_ranges_by_seq_id: HashMap::new(),
                                    enable_packed_prefill: pipeline.supports_packed_prefill(),
                                    is_final_prompt_chunk,
                                    needs_logits: is_final_prompt_chunk
                                        || guards_mut[0].return_raw_logits,
                                };

                                let return_raw_logits = guards_mut[0].return_raw_logits;
                                assert!(
                                    guards_mut
                                        .iter()
                                        .all(|seq| seq.return_raw_logits == return_raw_logits),
                                    "All sequences must either return raw logits, or not."
                                );

                                if is_prompt {
                                    crate::speculative::autotuner::note_interruption();
                                }
                                pipeline
                                    .submit_step(
                                        &mut guards_mut,
                                        is_prompt,
                                        return_raw_logits,
                                        &mut *get_mut_arcmutex!(self.prefix_cacher),
                                        self.disable_eos_stop,
                                        rng.clone(),
                                        CacheBackendMetadata::PagedAttention { metadata },
                                        self.logger.as_ref(),
                                        step_lookahead,
                                    )
                                    .await
                            }
                        };

                        let submission = handle_pipeline_forward_error!(
                            "step",
                            res,
                            &mut guards_mut,
                            self.pipeline,
                            'lp,
                            self.prefix_cacher
                        );
                        drop(guards_mut);
                        drop(guards);

                        #[cfg(feature = "cuda")]
                        if submission.cuda_has_tail() {
                            let mut scheduler = get_mut_arcmutex!(self.scheduler);
                            scheduler.record_decode_continuation();
                        }

                        let step_exec_time = match submission.into_inner() {
                            StepSubmissionKind::Ready(completion) => completion.duration(),
                            #[cfg(feature = "cuda")]
                            StepSubmissionKind::Cuda(submission) => {
                                let completion_result = self
                                    .complete_cuda_step(
                                        cuda_completion_worker.as_ref().expect(
                                            "CUDA decode submission requires a completion worker",
                                        ),
                                        submission,
                                    )
                                    .await;
                                let mut completion_guards = output
                                    .scheduled
                                    .iter()
                                    .map(|seq| seq.lock().unwrap())
                                    .collect::<Vec<_>>();
                                let mut completion_guards_mut = completion_guards
                                    .iter_mut()
                                    .map(|seq| &mut **seq)
                                    .collect::<Vec<_>>();
                                let mut completion = handle_pipeline_forward_error!(
                                    "CUDA decode completion",
                                    completion_result,
                                    &mut completion_guards_mut,
                                    self.pipeline,
                                    'lp,
                                    self.prefix_cacher
                                );

                                for ((seq, before), scheduled) in completion_guards_mut
                                    .iter_mut()
                                    .zip(num_computed_before_step.iter().copied())
                                    .zip(scheduled_token_counts.iter().copied())
                                {
                                    if seq.num_computed_tokens() == before {
                                        seq.advance_num_computed_tokens(scheduled);
                                    }
                                }
                                let commit_rows = completion_guards_mut
                                    .iter()
                                    .map(|seq| !seq.is_finished_paged_attn())
                                    .collect::<Vec<_>>();
                                let finish_result: candle_core::Result<_> = async {
                                    let pipeline = get_mut_arcmutex!(self.pipeline);
                                    if crate::pipeline::sampling::cuda_token_batch_will_finish(
                                        &*pipeline,
                                        &completion_guards_mut,
                                        completion.token_ids(),
                                        &commit_rows,
                                        self.disable_eos_stop,
                                    )? {
                                        completion.synchronize_tail()?;
                                    }
                                    completion
                                        .finish(
                                            &*pipeline,
                                            &mut completion_guards_mut,
                                            &commit_rows,
                                            &mut *get_mut_arcmutex!(self.prefix_cacher),
                                            self.disable_eos_stop,
                                        )
                                        .await
                                }
                                .await;
                                let completion = handle_pipeline_forward_error!(
                                    "CUDA decode finalize",
                                    finish_result,
                                    &mut completion_guards_mut,
                                    self.pipeline,
                                    'lp,
                                    self.prefix_cacher
                                );
                                let duration = run_start.elapsed();
                                let tail = completion.into_cuda_tail();
                                let any_live = completion_guards_mut
                                    .iter()
                                    .any(|seq| !seq.is_finished_paged_attn());
                                drop(completion_guards_mut);
                                drop(completion_guards);

                                if let Some(tail) = tail {
                                    if any_live {
                                        let lease_result = CudaDecodeBatchLease::new(
                                            output.scheduled.clone(),
                                            tail,
                                        );
                                        let mut error_guards = output
                                            .scheduled
                                            .iter()
                                            .map(|seq| seq.lock().unwrap())
                                            .collect::<Vec<_>>();
                                        let mut error_guards_mut = error_guards
                                            .iter_mut()
                                            .map(|seq| &mut **seq)
                                            .collect::<Vec<_>>();
                                        cuda_decode_lease = Some(handle_pipeline_forward_error!(
                                            "CUDA decode lease",
                                            lease_result,
                                            &mut error_guards_mut,
                                            self.pipeline,
                                            'lp,
                                            self.prefix_cacher
                                        ));
                                    } else {
                                        let drain_result = tail.drain();
                                        let mut error_guards = output
                                            .scheduled
                                            .iter()
                                            .map(|seq| seq.lock().unwrap())
                                            .collect::<Vec<_>>();
                                        let mut error_guards_mut = error_guards
                                            .iter_mut()
                                            .map(|seq| &mut **seq)
                                            .collect::<Vec<_>>();
                                        handle_pipeline_forward_error!(
                                            "CUDA decode tail drain",
                                            drain_result,
                                            &mut error_guards_mut,
                                            self.pipeline,
                                            'lp,
                                            self.prefix_cacher
                                        );
                                        drop(error_guards_mut);
                                        drop(error_guards);
                                        self.account_cuda_decode_rows(&output.scheduled);
                                    }
                                }
                                duration
                            }
                        };

                        let mut guards = output
                            .scheduled
                            .iter()
                            .map(|seq| seq.lock().unwrap())
                            .collect::<Vec<_>>();
                        let mut guards_mut =
                            guards.iter_mut().map(|seq| &mut **seq).collect::<Vec<_>>();
                        for ((seq, before), scheduled) in guards_mut
                            .iter_mut()
                            .zip(num_computed_before_step.iter().copied())
                            .zip(scheduled_token_counts.iter().copied())
                        {
                            if seq.num_computed_tokens() == before {
                                seq.advance_num_computed_tokens(scheduled);
                            }
                        }
                        if is_prompt && !scheduler_visible_prompt_step {
                            for seq in guards_mut.iter_mut() {
                                if !seq.is_finished_paged_attn()
                                    && matches!(
                                        seq.sequence_stepping_type(),
                                        SeqStepType::PromptAndDecode
                                    )
                                {
                                    seq.set_state(SequenceState::RunningCompletion);
                                }
                            }
                        }
                        for seq in guards_mut.iter_mut() {
                            if is_prompt {
                                seq.finish_prompt_timing(step_exec_time);
                            } else {
                                seq.finish_completion_timing(step_exec_time);
                            }
                        }
                        prefill_trace::lap("engine_post");
                        if is_prompt {
                            prefill_trace::end_prompt_step(step_exec_time);
                        }

                        if is_prompt {
                            self.logger
                                .add_prefill_tokens_processed(scheduled_token_counts.iter().sum());
                        } else {
                            decode_tokens.record(&self.logger, guards_mut.iter().map(|seq| &**seq));
                        }

                        // Capture recurrent states at full-block boundaries so hybrid models can
                        // reuse recurrent prefix state when paged prefix caching hits. Prompt steps
                        // only: a chat template re-renders a finished assistant turn differently
                        // than it was generated, so no later lookup can ever reach a key past the
                        // end of a prompt. Chunked prefill snapshots inline instead, in
                        // `snapshot_paged_recurrent_prefix`.
                        {
                            let mut pipeline = get_mut_arcmutex!(self.pipeline);
                            let mut prefix_cacher = get_mut_arcmutex!(self.prefix_cacher);
                            let prefix_policy = pipeline.speculative_prefix_checkpoint_policy();
                            if is_prompt
                                && !scheduler_visible_prompt_step
                                && pipeline.cache().is_hybrid()
                                && prefix_cacher.accepts_paged_recurrent_prefix()
                            {
                                for seq in guards_mut.iter() {
                                    if matches!(
                                        prefix_policy.replay_for(modality_signature(seq)),
                                        crate::speculative::SpeculativePrefixReplay::Full
                                    ) {
                                        continue;
                                    }
                                    let encoded_len = seq.num_computed_tokens();
                                    if encoded_len == 0 || encoded_len % block_size != 0 {
                                        continue;
                                    }

                                    let num_blocks = encoded_len / block_size;
                                    let adapter_key =
                                        adapter_generation_key(seq.adapter_generation());
                                    let block_hashes = compute_block_hashes_with_lookahead(
                                        seq.get_toks(),
                                        block_size,
                                        seq.mm_features(),
                                        adapter_key.as_slice(),
                                        prefix_policy.block_hash_lookahead(),
                                    );
                                    if block_hashes.len() < num_blocks {
                                        continue;
                                    }
                                    let owner = block_hashes[num_blocks - 1];
                                    if prefix_cacher.has_paged_recurrent_owner(owner) {
                                        continue;
                                    }
                                    if let Err(e) = pipeline.snapshot_paged_recurrent_prefix(
                                        seq,
                                        &mut prefix_cacher,
                                        block_size,
                                        encoded_len,
                                    ) {
                                        tracing::warn!(
                                            "Failed snapshotting recurrent prefix for sequence {}: {e}",
                                            seq.id()
                                        );
                                    }
                                }
                            }
                        }

                        if self.is_debug {
                            let ms_from_last_run = run_start.elapsed().as_secs_f64();
                            let total_len = guards.len();
                            if total_len > 0 {
                                let lengths = guards
                                    .iter()
                                    .map(|seq| seq.len().to_string())
                                    .collect::<Vec<_>>()
                                    .join(", ");

                                let (prompt_lengths, completion_lengths) = if is_prompt {
                                    (lengths, "".to_string())
                                } else {
                                    ("".to_string(), lengths)
                                };

                                tracing::info!(
                                    "Prompt[{}] Completion[{}] - {}ms",
                                    prompt_lengths,
                                    completion_lengths,
                                    ms_from_last_run * 1000.,
                                );
                            }
                        }
                        if let Some(ctrl) = cluster_vram.as_mut() {
                            let step_tokens: usize = guards
                                .iter()
                                .zip(num_computed_before_step.iter())
                                .map(|(seq, &before)| {
                                    seq.num_computed_tokens().saturating_sub(before).max(1)
                                })
                                .sum();
                            ctrl.note_tokens(step_tokens);
                        }
                    }
                    #[cfg(feature = "cuda")]
                    let reclaim_graphs = if is_prompt {
                        cuda_memory_pool.after_prompt_step()
                    } else {
                        cuda_decode_lease.is_none() && cuda_memory_pool.after_decode_step()
                    };
                    #[cfg(feature = "cuda")]
                    {
                        debug_assert!(!reclaim_graphs || cuda_decode_lease.is_none());
                        self.settle_step_graph_reclaim(
                            graph_reclaim,
                            reclaim_graphs,
                            &mut cuda_memory_pool,
                            &mut replica_steps,
                        )
                        .await;
                    }
                    scheduler = get_mut_arcmutex!(self.scheduler);
                }
            }

            #[cfg(feature = "cuda")]
            if cuda_decode_lease.is_none() {
                let freed = self.free_finished_scheduler_sequences(&mut *scheduler);
                if let Some(ctrl) = cluster_vram.as_mut() {
                    ctrl.note_sequences_finished(freed);
                }
            }
            #[cfg(not(feature = "cuda"))]
            {
                let freed = self.free_finished_scheduler_sequences(&mut *scheduler);
                if let Some(ctrl) = cluster_vram.as_mut() {
                    ctrl.note_sequences_finished(freed);
                }
            }
        }
        self.progress.idle();
    }

    fn build_sequence_recognizer(
        factory: &Option<Arc<ParserFactory>>,
        constraint: &Constraint,
    ) -> anyhow::Result<SequenceRecognizer> {
        if let Some(grm) = llg_grammar_from_constraint(constraint)? {
            let factory = factory
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("No token environment (llg_factory) found."))?;
            let llg = constraint_from_llg_grammar(factory, grm)?;
            Ok(SequenceRecognizer::Llguidance(Box::new(llg)))
        } else {
            Ok(SequenceRecognizer::None)
        }
    }

    /// The master's next iteration as this daemon must run it; `None` on the master.
    async fn next_replica_step(
        steps: &mut Option<UnboundedReceiver<distributed::ReplicaMessage>>,
    ) -> Option<distributed::StepMessage> {
        let steps = steps.as_mut()?;
        // Without its replicator the daemon can only follow the master into shutdown.
        match steps.recv().await {
            Some(distributed::ReplicaMessage::Step(step)) => Some(step),
            Some(distributed::ReplicaMessage::PromptMemory(_)) => {
                distributed::replica_fatal("prompt memory decision arrived between steps");
            }
            Some(distributed::ReplicaMessage::GraphReclaim { .. }) => {
                distributed::replica_fatal("graph reclaim decision arrived between steps");
            }
            None => Some(distributed::StepMessage::terminate()),
        }
    }

    fn replica_iteration_release(
        &self,
        cancelled: &[usize],
        lookahead: bool,
        active_ram: Option<distributed::ActiveRamTransition>,
        memory_op: Option<distributed::ClusterMemoryOp>,
    ) {
        if !self.replica_role.leads() {
            return;
        }
        let mut writers = self.replica_writers.lock().unwrap();
        if let Some(writers) = writers.as_mut() {
            let result = if active_ram.is_some() || memory_op.is_some() {
                writers.replicate_step_full(cancelled, lookahead, active_ram, memory_op)
            } else {
                writers.replicate_step(cancelled, lookahead)
            };
            if let Err(e) = result {
                distributed::replica_fatal(&format!("failed to replicate step frame: {e}"));
            }
        } else if active_ram.is_some() || memory_op.is_some() {
            distributed::replica_fatal("replicated step control has no replica writers");
        }
    }

    fn replicates_to_daemons(&self) -> bool {
        self.replica_role.leads() || (!self.replica_role.follows && cfg!(feature = "ring"))
    }

    /// A text prompt of a pipeline that asks for it is tokenized by the group's leader only.
    fn replicates_prompt(&self, messages: &crate::RequestMessage) -> bool {
        (self.replica_role.follows || self.replica_role.leads())
            && matches!(
                messages,
                crate::RequestMessage::Chat { .. } | crate::RequestMessage::Completion { .. }
            )
            && get_mut_arcmutex!(self.pipeline).replicates_prompts()
    }

    fn hold_replica_prompts(&self, prompts: Vec<distributed::PromptFrame>) {
        *self.replica_prompts.lock().unwrap() = prompts
            .into_iter()
            .map(|prompt| (prompt.id, prompt))
            .collect();
    }

    fn pretokenize_replica_batch(&self, requests: &[Request]) {
        use rayon::prelude::*;

        if self.replica_role.follows || !self.replica_role.leads() || requests.len() <= 1 {
            return;
        }
        let pipeline = get_mut_arcmutex!(self.pipeline);
        if !pipeline.replicates_prompts()
            || !matches!(
                pipeline.category(),
                ModelCategory::Text | ModelCategory::Multimodal { .. }
            )
        {
            return;
        }
        let has_chat_template = pipeline
            .get_chat_template()
            .as_ref()
            .is_some_and(|ch_t| ch_t.has_chat_template());
        let preferred_tool_call_format = pipeline
            .get_chat_template()
            .and_then(|chat_template| chat_template.tool_call_format());
        let is_multi_thread = tokio::runtime::Handle::try_current().is_ok_and(|h| {
            matches!(
                h.runtime_flavor(),
                tokio::runtime::RuntimeFlavor::MultiThread
            )
        });
        let run_blocking = |f: &dyn Fn()| {
            if is_multi_thread {
                tokio::task::block_in_place(f);
            } else {
                f();
            }
        };
        if preferred_tool_call_format == Some(crate::tools::ToolCallFormat::Harmony)
            && !crate::reasoning_parsers::harmony::is_harmony_encoding_ready()
        {
            run_blocking(&|| {
                crate::reasoning_parsers::harmony::prewarm_harmony_encoding();
            });
        }
        let tokenizer = pipeline.tokenizer();
        let has_tooling = |req: &crate::request::NormalRequest| {
            self.tool_callbacks.keys().any(|name| {
                agentic_loop::registered_tool_active_for_request(
                    name,
                    req.enable_code_execution,
                    req.enable_shell,
                )
            })
        };
        let eligible: Vec<&crate::request::NormalRequest> = requests
            .iter()
            .filter_map(|req| match req {
                Request::Normal(normal)
                    if !normal.response_is_closed()
                        && normal.sampling_params.max_len != Some(0) =>
                {
                    match &normal.messages {
                        crate::RequestMessage::Chat { .. }
                            if has_chat_template
                                && normal.max_tool_rounds.is_none()
                                && normal.tool_dispatch_url.is_none()
                                && normal.web_search_options.is_none()
                                && !has_tooling(normal)
                                && (!cfg!(feature = "code-execution")
                                    || normal.input_files.is_empty()) =>
                        {
                            Some(&**normal)
                        }
                        crate::RequestMessage::Completion { .. } if tokenizer.is_some() => {
                            Some(&**normal)
                        }
                        _ => None,
                    }
                }
                _ => None,
            })
            .collect();
        if eligible.len() <= 1 {
            return;
        }
        let pipeline_ref: &(dyn Pipeline + Sync) = &*pipeline;
        let tokenize = || {
            eligible
                .into_par_iter()
                .filter_map(|req| match &req.messages {
                    crate::RequestMessage::Chat {
                        messages,
                        enable_thinking,
                        reasoning_effort,
                    } => {
                        let tools = add_request::tools_for_chat_template(
                            req.tools.as_deref(),
                            req.tool_choice.as_ref(),
                            preferred_tool_call_format,
                        );
                        let processor = pipeline_ref.get_processor();
                        processor
                            .process(
                                pipeline_ref,
                                messages.clone(),
                                true,
                                true,
                                *enable_thinking,
                                *reasoning_effort,
                                tools,
                            )
                            .ok()
                            .map(|(tokens, text)| distributed::PromptFrame {
                                id: req.id,
                                tokens,
                                text,
                            })
                    }
                    crate::RequestMessage::Completion { text, .. } => tokenizer
                        .as_ref()
                        .and_then(|tok| tok.encode_fast(text.clone(), true).ok())
                        .map(|enc| distributed::PromptFrame {
                            id: req.id,
                            tokens: enc.get_ids().to_vec(),
                            text: text.clone(),
                        }),
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
        let frames = if is_multi_thread {
            tokio::task::block_in_place(tokenize)
        } else {
            tokenize()
        };
        drop(pipeline);
        if !frames.is_empty() {
            self.hold_replica_prompts(frames);
        }
    }

    fn take_replica_prompt(&self, id: usize) -> Option<distributed::PromptFrame> {
        self.replica_prompts.lock().unwrap().remove(&id)
    }

    fn replicate_prompt_to_daemons(&self, id: usize, tokens: &[u32], text: &str) {
        if !self.replica_role.leads() {
            return;
        }
        // The request frame of this prompt opened the writers.
        if let Some(writers) = self.replica_writers.lock().unwrap().as_mut() {
            let prompt = distributed::PromptFrame {
                id,
                tokens: tokens.to_vec(),
                text: text.to_string(),
            };
            if let Err(e) = writers.replicate_prompt(prompt) {
                distributed::replica_fatal(&format!("failed to replicate prompt to daemons: {e}"));
            }
        }
    }

    fn replicate_request_to_daemons(&self, request: &Request) {
        if self.replica_role.leads() {
            let mut writers = self.replica_writers.lock().unwrap();
            if writers.is_none() {
                *writers = Some(
                    distributed::ReplicaWriters::connect(
                        self.replica_role.workers,
                        self.replica_role.downstream,
                    )
                    .expect("failed to connect replica writers"),
                );
            }
            let writers = writers.as_mut().unwrap();
            if let Err(e) = writers.replicate_request(request) {
                if !matches!(request, Request::Terminate) {
                    distributed::replica_fatal(&format!(
                        "failed to replicate request to daemons: {e}"
                    ));
                }
                tracing::error!("Failed to replicate terminate request to daemons: {e}");
            }
            // The master stops without finishing the iteration, so the shutdown carries its own step.
            if matches!(request, Request::Terminate) {
                if let Err(e) = writers.replicate_shutdown_step() {
                    tracing::error!("Failed to replicate shutdown step frame: {e}");
                }
            }
        } else if !self.replica_role.follows && cfg!(feature = "ring") {
            let num_workers =
                mistralrs_quant::distributed::get_global_tp_size_from_devices().unwrap() - 1;
            let master_port = RingConfig::load().master_port;
            let listener =
                TcpListener::bind(format!("0.0.0.0:{master_port}")).expect("bind replicator");

            let req = format!("{}\n", serde_json::to_string(&request).unwrap());
            for _ in 0..num_workers {
                let (stream, _) = listener.accept().unwrap();
                let mut writer = BufWriter::new(stream);
                writer.write_all(req.as_bytes()).unwrap();
            }
        }
    }
}

#[cfg(test)]
mod mixed_burst_tests {
    use super::*;

    #[test]
    fn parse_mixed_decode_burst_defaults_and_clamps() {
        assert_eq!(parse_mixed_decode_burst(None), DEFAULT_MIXED_DECODE_BURST);
        assert_eq!(
            parse_mixed_decode_burst(Some("")),
            DEFAULT_MIXED_DECODE_BURST
        );
        assert_eq!(
            parse_mixed_decode_burst(Some("invalid")),
            DEFAULT_MIXED_DECODE_BURST
        );
        assert_eq!(parse_mixed_decode_burst(Some("0")), MIN_MIXED_DECODE_BURST);
        assert_eq!(parse_mixed_decode_burst(Some("1")), 1);
        assert_eq!(parse_mixed_decode_burst(Some(" 4 ")), 4);
        assert_eq!(
            parse_mixed_decode_burst(Some("999")),
            MAX_MIXED_DECODE_BURST
        );
    }

    #[test]
    fn parse_pp_prefill_burst_tokens_defaults_and_clamps() {
        assert_eq!(
            parse_pp_prefill_burst_tokens(None),
            DEFAULT_PP_PREFILL_BURST_TOKENS
        );
        assert_eq!(
            parse_pp_prefill_burst_tokens(Some("")),
            DEFAULT_PP_PREFILL_BURST_TOKENS
        );
        assert_eq!(
            parse_pp_prefill_burst_tokens(Some("bad")),
            DEFAULT_PP_PREFILL_BURST_TOKENS
        );
        assert_eq!(
            parse_pp_prefill_burst_tokens(Some("0")),
            MIN_PP_PREFILL_BURST_TOKENS
        );
        assert_eq!(parse_pp_prefill_burst_tokens(Some(" 4096 ")), 4096);
        assert_eq!(
            parse_pp_prefill_burst_tokens(Some("999999")),
            MAX_PP_PREFILL_BURST_TOKENS
        );
    }

    #[test]
    fn pp_prefill_burst_state_overlaps_fresh_warm_next_and_mid_prompt_chunks() {
        // Mid-prompt 4K chunks pipeline 2 chunks (8192 tokens) before yielding to decode.
        let mut mid = PpPrefillBurstState::new(8192, false);
        assert!(mid.should_continue(4096, 0, false));
        assert!(!mid.should_continue(4096, 0, false));

        // Fresh uncached prompt gives chunk 0 free warm_next handoff slot + 2 Stage 0 compute chunks.
        let mut fresh = PpPrefillBurstState::new(8192, true);
        assert!(fresh.should_continue(4096, 0, false));
        assert!(fresh.should_continue(4096, 0, false));
        assert!(!fresh.should_continue(4096, 0, false));

        // Early stop on finished or waiting chunk (processed == 0).
        let mut fin = PpPrefillBurstState::new(8192, true);
        assert!(!fin.should_continue(2048, 0, true));
        let mut waiting = PpPrefillBurstState::new(8192, false);
        assert!(!waiting.should_continue(0, 0, false));
    }
}
