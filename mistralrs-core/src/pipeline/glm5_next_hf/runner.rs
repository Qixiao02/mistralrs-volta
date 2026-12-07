//! Runs the sequences of an engine step through this process's stage of GLM-5.3, with the stage handoffs in between.
//!
//! Every sequence has its own state and takes its own passes: a prompt in chunks, a decode step as one pass. A stage
//! that receives a pass acknowledges it with a zero-row token record, one pass late, so that the last pass of a step that
//! samples is answered by the step's real sampling record instead. A prompt chunk that samples nothing leaves its
//! acknowledgement pending across the engine step, which keeps the chunks of a long prompt pipelined between the stages.
//!
//! While sequences decode, the next chunk of the prompt the engine will pick is planned behind every decode step
//! ([`Lookahead`]): the first stage runs it inside the step instead of idling until the step is sampled, the last stage when
//! it is entered next, and its acknowledgement follows the step's sampling record.

use std::{
    collections::{BTreeSet, HashMap, HashSet},
    num::NonZeroUsize,
    ops::Range,
    sync::Arc,
};

use anyhow::{bail, ensure, Context, Result};
#[cfg(any(not(feature = "v100"), test))]
use candle_core::D;
use candle_core::{DType, Device, Tensor};
use mistralrs_quant::distributed::AllGather;

use super::{
    inputs::{
        derive_spec_uniform, OwnedPromptVisuals, RowSampleKind, RowSampleSpec, StepRow,
        SPEC_ACCEPT_STREAM, SPEC_BONUS_STREAM, SPEC_DRAFT_STREAM,
    },
    lookahead::{Chunk, Lookahead},
    options::{Glm5NextDecode, Glm5NextHandoff, Glm5NextHead, Glm5NextMicrobatches},
    plan::{next_pipelined_chunk, slice_rows, AckWindow, Admission, DynamicStageLink, KvLedger},
    serve_tuning::Glm5NextServeTuning,
    state_pool::StatePool,
    states::{salted_prefix_tokens, ImageSpan, Slot, StateBook, VisualPromptEmbeds},
    think_guard::{AdaptiveSpecK, ThinkEvent, ThinkGuard, ThinkPolicy},
    tool_json_draft::{PreTokenizedTools, ToolDraftVocab, ToolJsonState},
    warm_policy::{self, MixedChunkCtx},
};
use super::{
    plan::{GrowRequest, Growth},
    reserve::{LengthCaps, ReservePolicy, GROW_AHEAD},
    state_pool::{IdlePolicy, StateOps},
};
use crate::{
    models::glm5_next::{
        chunk_policy::PassCost,
        drafter::{DRAFTS, WINDOW},
        pass_route::PassKind,
        pld::{pack_wire_drafts, unpack_wire_drafts},
        prefix_cache::{
            should_checkpoint_prefill_span, Glm5PrefixCache, Glm5PrefixCacheConfig, MlaShardGather,
            PrefixMatch, DEFAULT_MIN_PREFIX_TOKENS,
        },
        spec::{accept_prefix, TapHeadOut, TapPath, VerifyHead, MAX_BLOCK},
        spec_multi::{MultiSlotSlice, SpecTreePlan},
        stage::{
            Glm5NextHeadMode, Glm5NextStageIn, Glm5NextStageOut, Glm5NextStageSpec, STREAM_DTYPE,
        },
        Glm5NextCache, Glm5NextKvFormat, Glm5NextModel, HibernatedSlot,
    },
    pipeline_parallel::{stop_group, RowOutcome, StageForward, StageRuntime, StageVoteRing},
    sampler::Logprobs,
    utils::cuda_oom_ctx::{
        cuda_context_is_healthy, enrich_cuda_oom, is_cuda_oom, is_recoverable_oom_rendered,
        is_sticky_device_rendered, trim_cuda_mempool, LOCKSTEP_ABORTED_TAG, RECOVERABLE_OOM_TAG,
    },
};

pub(super) const MICROBATCH_MIN_ROWS: usize = 2;
const MIN_MICROBATCH_DEPTH: usize = 2;
const PREFLIGHT_SAFETY_MARGIN_BYTES: usize = 512 << 20;
const PREFLIGHT_SHRINK_TIERS: [usize; 5] = [4096, 2048, 1024, 512, 256];
const ADMISSION_MIN_PREFILL_CHUNK: usize = 256;
const ADMISSION_SLOT_FIXED_OVERHEAD_BYTES: usize = 64 << 20;
const LARGE_PROMPT_CLEAR_IDLE_TOKENS: usize = 4096;
const UNTAPPED_WINDOW_ALIGN_ROWS: usize = crate::models::glm5_next::prefix_cache::BLOCK_TOKENS;
const PREFILL_END_TRIM_FREE_BYTES: usize = 512 * 1024 * 1024;
const PREFILL_END_KEEP_POOL_BYTES: usize = 1024 * 1024 * 1024;
const IDLE_GRAPH_TRIM_FREE_BYTES: usize = 4 * 1024 * 1024 * 1024;
const LOGIT_DIAG_TOP_K: usize = 5;
const VOTE_OK: u64 = 1;
const VOTE_FAIL: u64 = 0;

const TRANSPORT_FAULT_MARKERS: &[&str] = &[
    "vote_min timed out",
    "vote_min peer rank",
    "tokenrecord",
    "no token record",
    "writer is gone",
    "writergone",
    "overwritten by record",
    "handoff",
    "mailbox",
    "stage link",
    "closed its link",
    "peer closed",
];

fn is_transport_fault_rendered(rendered: &str) -> bool {
    let lower = rendered.to_ascii_lowercase();
    TRANSPORT_FAULT_MARKERS
        .iter()
        .any(|marker| lower.contains(marker))
}

fn tag_lockstep_aborted(err: anyhow::Error) -> anyhow::Error {
    let rendered = format!("{err:#}");
    if rendered.contains(LOCKSTEP_ABORTED_TAG) || is_sticky_device_rendered(&rendered) {
        err
    } else {
        anyhow::anyhow!("{LOCKSTEP_ABORTED_TAG} {rendered}")
    }
}

#[cfg(feature = "cuda")]
fn available_cuda_bytes(device: &Device) -> Option<usize> {
    use candle_core::cuda_backend::cudarc::driver::sys;

    let Device::Cuda(cuda) = device else {
        return None;
    };
    let stream = cuda.cuda_stream();
    stream.context().bind_to_thread().ok()?;
    let mut free_bytes: usize = 0;
    let mut total_bytes: usize = 0;
    if unsafe { sys::cuMemGetInfo_v2(&mut free_bytes, &mut total_bytes) }
        != sys::CUresult::CUDA_SUCCESS
    {
        return None;
    }
    // Return driver free bytes only; cuMemPool cached slack is often fragmented and un-reusable.
    Some(free_bytes)
}

#[cfg(feature = "cuda")]
fn available_cuda_pass_bytes(device: &Device) -> Option<usize> {
    use crate::utils::cuda_oom_ctx::cuda_mempool_free_bytes;
    available_cuda_bytes(device).map(|free| free.saturating_add(cuda_mempool_free_bytes(device)))
}

#[cfg(not(feature = "cuda"))]
fn available_cuda_pass_bytes(_device: &Device) -> Option<usize> {
    None
}

#[cfg(not(feature = "cuda"))]
fn available_cuda_bytes(_device: &Device) -> Option<usize> {
    None
}

fn is_anyhow_cuda_oom(err: &anyhow::Error) -> bool {
    if let Some(ce) = err.downcast_ref::<candle_core::Error>() {
        if is_cuda_oom(ce) {
            return true;
        }
    }
    let rendered = format!("{err:#}");
    !is_sticky_device_rendered(&rendered) && is_recoverable_oom_rendered(&rendered)
}

fn anyhow_to_candle_error(err: anyhow::Error) -> candle_core::Error {
    match err.downcast::<candle_core::Error>() {
        Ok(ce) => ce,
        Err(other) => candle_core::Error::Msg(format!("{other:#}")),
    }
}

pub struct PrefixInit {
    pub rank: usize,
    pub tp_size: usize,
    pub gather: Option<Arc<dyn MlaShardGather>>,
}

pub struct CheckpointView<'a> {
    pub tokens: &'a [u32],
    pub exact_logits: Option<&'a Tensor>,
    pub has_exact_logits: bool,
}

#[cfg_attr(not(feature = "v100"), allow(dead_code))]
pub struct TapInput<'a> {
    pub front: &'a [Tensor],
    pub own: &'a [Tensor],
    pub offset: usize,
    pub len: usize,
    pub first_pos: usize,
}

pub use spec_runner::{MultiProposeItem, MultiSampledProposeItem, MultiVerifyPass};

#[cfg_attr(not(feature = "v100"), allow(dead_code))]
pub struct ProposeRequest<'a> {
    pub tap: Option<TapInput<'a>>,
    pub committed: &'a [u32],
    pub stop_tokens: &'a [u32],
    pub anchor: u32,
    pub last_pos: usize,
    pub max_drafts: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SparseDraftProposal {
    pub token_ids: Vec<u32>,
    pub probs: Vec<f32>,
    pub drafts: usize,
    pub width: usize,
}

pub trait SpecDrafts {
    fn drafts(&self) -> &[u32];
    fn set_drafts(&mut self, drafts: Vec<u32>);

    fn sparse_proposal(&self) -> Option<&SparseDraftProposal> {
        None
    }

    fn set_sampled_drafts(&mut self, drafts: Vec<u32>, _sparse: Option<SparseDraftProposal>) {
        self.set_drafts(drafts);
    }

    fn tree(&self) -> Option<&SpecTreePlan> {
        None
    }

    fn set_tree(&mut self, tree: Option<SpecTreePlan>) {
        self.set_drafts(tree.map_or_else(Vec::new, |plan| plan.primary));
    }
}

impl SpecDrafts for () {
    fn drafts(&self) -> &[u32] {
        &[]
    }

    fn set_drafts(&mut self, _drafts: Vec<u32>) {}
}

#[derive(Clone, Copy, Default)]
pub struct PromptVisuals<'a> {
    pub images: Option<&'a [image::DynamicImage]>,
    pub spans: &'a [ImageSpan],
}

impl PromptVisuals<'_> {
    fn is_empty(&self) -> bool {
        self.images.is_none() && self.spans.is_empty()
    }
}

struct PassArgs<'a> {
    tokens: &'a [u32],
    chunk_start: usize,
    visuals: Option<&'a VisualPromptEmbeds>,
    prompt: bool,
    last: bool,
    greedy: bool,
}

/// What the first stage does with the streams of a pass.
#[derive(Clone, Copy, PartialEq, Eq)]
enum PassSend {
    /// Hands them to the next stage as the pass ends.
    Now,
    /// Keeps them, and takes the pass's place in the handoff order only when they go out.
    Held,
}

struct TappedPrefillArgs<'a> {
    tokens: &'a [u32],
    cur: usize,
    end: usize,
    window_start: usize,
    last: bool,
}

struct PrefetchedRow {
    seq_id: usize,
    input_token: u32,
    released: bool,
    sample: RowSampleSpec,
}

pub trait PrefixSwap<C> {
    type Hibernated;

    fn can_hibernate(&self) -> bool {
        false
    }

    fn hibernate(&mut self, _state: &C) -> Result<Self::Hibernated> {
        bail!("prefix cache does not support slot hibernation")
    }

    fn resume(
        &mut self,
        _hibernated: Self::Hibernated,
        _capacity: usize,
        _state: &mut C,
    ) -> Result<()> {
        bail!("prefix cache does not support slot hibernation")
    }

    fn drop_hibernated(&mut self, _hibernated: Self::Hibernated) {}

    fn hibernated_seqlen(_hibernated: &Self::Hibernated) -> usize {
        0
    }

    fn hibernated_host_bytes(_hibernated: &Self::Hibernated) -> usize {
        0
    }

    fn swap_host_bytes(&self) -> usize {
        0
    }
}

impl<C> PrefixSwap<C> for () {
    type Hibernated = ();
}

impl PrefixSwap<Glm5NextCache> for Glm5PrefixCache {
    type Hibernated = HibernatedSlot;

    fn can_hibernate(&self) -> bool {
        self.is_enabled()
    }

    fn hibernate(&mut self, state: &Glm5NextCache) -> Result<HibernatedSlot> {
        Ok(self.hibernate_active_cache(state)?)
    }

    fn resume(
        &mut self,
        hibernated: HibernatedSlot,
        capacity: usize,
        state: &mut Glm5NextCache,
    ) -> Result<()> {
        Ok(self.resume_hibernated_cache(hibernated, capacity, state)?)
    }

    fn drop_hibernated(&mut self, hibernated: HibernatedSlot) {
        self.drop_hibernated_slot(hibernated);
    }

    fn hibernated_seqlen(hibernated: &HibernatedSlot) -> usize {
        hibernated.seqlen()
    }

    fn hibernated_host_bytes(hibernated: &HibernatedSlot) -> usize {
        hibernated.host_bytes()
    }

    fn swap_host_bytes(&self) -> usize {
        Glm5PrefixCache::swap_host_bytes(self)
    }
}

/// What the runner needs of a stage model; the real ones are [`Glm5NextModel`] and `Glm5NextStageModel`.
pub trait PassModel: 'static {
    type Cache: 'static;
    type PrefixCache: PrefixSwap<Self::Cache>;
    type SpecState: SpecDrafts + 'static;

    fn spec(&self) -> &Glm5NextStageSpec;
    fn device(&self) -> &Device;
    /// Where the ids of a pass of `rows` rows are built: the host when the stage embeds a prompt's rows from there.
    fn ids_device(&self, _prompt: bool, _rows: usize) -> Device {
        self.device().clone()
    }
    fn vocab_size(&self) -> usize;
    /// Residual streams per token and the hidden size of each.
    fn stream_shape(&self) -> (usize, usize);
    fn new_cache(&self, capacity: usize, kv: Glm5NextKvFormat) -> Result<Self::Cache>;
    fn new_spec_state(&self) -> Result<Self::SpecState>;
    fn new_prefix_cache(&self, cfg: &RunnerConfig, init: PrefixInit) -> Self::PrefixCache;
    fn lookup_prefix(
        &self,
        _prefix_cache: &mut Self::PrefixCache,
        _tokens: &[u32],
        _capacity: usize,
        _cache: &mut Self::Cache,
    ) -> Result<PrefixMatch> {
        Ok(PrefixMatch::Miss)
    }
    fn save_checkpoint(
        &self,
        _prefix_cache: &mut Self::PrefixCache,
        _cache: &Self::Cache,
        _view: CheckpointView<'_>,
    ) -> Result<()> {
        Ok(())
    }
    fn supports_mid_chunk_kda_checkpoint(&self) -> bool {
        false
    }
    fn prepare_mid_chunk_kda_checkpoint(
        &self,
        _prefix_cache: &Self::PrefixCache,
        _cache: &mut Self::Cache,
        _offset: usize,
    ) {
    }
    fn save_mid_boundary_checkpoint(
        &self,
        _prefix_cache: &mut Self::PrefixCache,
        _cache: &mut Self::Cache,
        _tokens: &[u32],
    ) -> Result<()> {
        Ok(())
    }
    fn has_prefix_match(&self, _prefix_cache: &Self::PrefixCache, _tokens: &[u32]) -> bool {
        false
    }
    fn sync_active_slots(
        &self,
        _prefix_cache: &mut Self::PrefixCache,
        _held_tokens: usize,
        _slot_count: usize,
    ) -> Result<()> {
        Ok(())
    }
    fn available_device_bytes(&self) -> Option<usize> {
        available_cuda_bytes(self.device())
    }
    fn available_pass_bytes(&self) -> Option<usize> {
        self.available_device_bytes()
    }
    fn ensure_slot_capacity(&self, _cache: &mut Self::Cache, _capacity: usize) -> Result<()> {
        Ok(())
    }
    fn ensure_prefix_lookup_capacity(
        &self,
        _prefix_cache: &Self::PrefixCache,
        tokens: &[u32],
        capacity: usize,
        cache: &mut Self::Cache,
    ) -> Result<usize> {
        self.ensure_slot_capacity(cache, capacity)?;
        Ok(tokens.len())
    }
    fn ensure_spec_capacity(&self, _spec: &mut Self::SpecState) -> Result<()> {
        Ok(())
    }
    fn evict_all_prefix_gpu(&self, _prefix_cache: &mut Self::PrefixCache) -> usize {
        0
    }
    fn pass_cost_bytes(&self, _rows: usize) -> usize {
        0
    }
    fn seqlen(cache: &Self::Cache) -> usize;
    /// Most rows one prefill pass over a single sequence may take.
    fn chunk_rows(cache: &Self::Cache) -> usize;
    fn encode_images(&self, _images: &[image::DynamicImage]) -> Result<Tensor> {
        bail!("model does not support vision encoding")
    }
    fn embed_chunk_with_visuals(
        &self,
        _ids: &Tensor,
        _chunk_start: usize,
        _spans: &[(Range<usize>, Tensor)],
    ) -> Result<Tensor> {
        bail!("model does not support visual embeddings")
    }
    fn forward(
        &self,
        cache: &mut Self::Cache,
        input: Glm5NextStageIn<'_>,
        head: Glm5NextHeadMode,
        graph: bool,
    ) -> Result<Glm5NextStageOut>;
    fn advance_prefill(&self, cache: &mut Self::Cache, input: Glm5NextStageIn<'_>) -> Result<()> {
        let _ = self.forward(cache, input, Glm5NextHeadMode::Logits, false)?;
        Ok(())
    }
    /// What the model can do to a state besides building and dropping it. Without it every finished state is dropped
    /// and a sequence ends where its reservation does.
    fn state_ops(&self) -> Option<&dyn StateOps<Self::Cache>> {
        None
    }

    fn on_spec_recycled(&self, spec: &mut Self::SpecState) {
        spec.set_drafts(Vec::new());
    }

    fn on_spec_grown(&self, _spec: &mut Self::SpecState) {}

    fn clear_cache_graphs(&self, _cache: &mut Self::Cache) {}

    fn clear_multi_verify_graphs(&self) {}

    fn reset_graph_capture_cooldown(&self) {}

    fn can_hibernate(&self, prefix_cache: &Self::PrefixCache) -> bool {
        prefix_cache.can_hibernate()
    }

    fn hibernate_slot(
        &self,
        prefix_cache: &mut Self::PrefixCache,
        state: &Self::Cache,
    ) -> Result<<Self::PrefixCache as PrefixSwap<Self::Cache>>::Hibernated> {
        prefix_cache.hibernate(state)
    }

    fn resume_hibernated_slot(
        &self,
        prefix_cache: &mut Self::PrefixCache,
        hibernated: <Self::PrefixCache as PrefixSwap<Self::Cache>>::Hibernated,
        capacity: usize,
        state: &mut Self::Cache,
    ) -> Result<()> {
        prefix_cache.resume(hibernated, capacity, state)
    }

    fn drop_hibernated_slot(
        &self,
        prefix_cache: &mut Self::PrefixCache,
        hibernated: <Self::PrefixCache as PrefixSwap<Self::Cache>>::Hibernated,
    ) {
        prefix_cache.drop_hibernated(hibernated);
    }

    fn forward_ragged(
        &self,
        caches: &mut [&mut Self::Cache],
        input: Glm5NextStageIn<'_>,
        head: Glm5NextHeadMode,
        graph: bool,
    ) -> Result<Glm5NextStageOut> {
        let batch = caches.len();
        ensure!(batch > 0, "a ragged forward needs at least one sequence");
        if let [cache] = caches {
            return self.forward(cache, input, head, graph);
        }
        let mut streams_out = Vec::new();
        let mut logits_out = Vec::new();
        for (idx, cache) in caches.iter_mut().enumerate() {
            let out = match input {
                Glm5NextStageIn::Ids(ids) => {
                    let slice = ids.narrow(0, idx, 1)?.contiguous()?;
                    self.forward(
                        cache,
                        Glm5NextStageIn::Ids(&slice),
                        Glm5NextHeadMode::Logits,
                        graph,
                    )?
                }
                Glm5NextStageIn::Streams(streams) => {
                    let slice = streams.narrow(0, idx, 1)?.contiguous()?;
                    self.forward(
                        cache,
                        Glm5NextStageIn::Streams(&slice),
                        Glm5NextHeadMode::Logits,
                        graph,
                    )?
                }
                Glm5NextStageIn::Embeds(embeds) => {
                    let slice = embeds.narrow(0, idx, 1)?.contiguous()?;
                    self.forward(
                        cache,
                        Glm5NextStageIn::Embeds(&slice),
                        Glm5NextHeadMode::Logits,
                        graph,
                    )?
                }
            };
            match out {
                Glm5NextStageOut::Streams(s) => streams_out.push(s),
                Glm5NextStageOut::Logits(l) => logits_out.push(l),
                Glm5NextStageOut::Tokens(_) => {
                    bail!("unexpected token output in fallback ragged forward")
                }
            }
        }
        if !streams_out.is_empty() {
            Ok(Glm5NextStageOut::Streams(Tensor::cat(&streams_out, 0)?))
        } else {
            Ok(Glm5NextStageOut::Logits(Tensor::cat(&logits_out, 0)?))
        }
    }

    fn has_drafter(&self) -> bool {
        false
    }

    fn uses_tapped_handoff(&self) -> bool {
        false
    }

    fn pack_handoff(
        &self,
        _streams: &Tensor,
        _taps: Option<&[Tensor]>,
        _rows: usize,
    ) -> Result<Tensor> {
        bail!("model does not support tapped handoffs")
    }

    fn pack_sliced_handoff(
        &self,
        streams: &Tensor,
        taps: Option<&[Tensor]>,
        rows: usize,
        rank: usize,
        per_rank: usize,
    ) -> Result<Tensor> {
        ensure!(
            rows > 0,
            "sliced handoff payload requires positive row count"
        );
        let packed = self.pack_handoff(streams, taps, rows)?;
        let row_elems = packed.elem_count() / rows;
        let flat = packed.reshape((rows, row_elems))?;
        let start = (rank * per_rank).min(rows);
        let take = per_rank.min(rows - start);
        if take == per_rank {
            Ok(flat.narrow(0, start, per_rank)?.contiguous()?)
        } else if take == 0 {
            Ok(Tensor::zeros(
                (per_rank, row_elems),
                flat.dtype(),
                flat.device(),
            )?)
        } else {
            let head = flat.narrow(0, start, take)?;
            let pad = Tensor::zeros((per_rank - take, row_elems), flat.dtype(), flat.device())?;
            Ok(Tensor::cat(&[&head, &pad], 0)?)
        }
    }

    fn unpack_handoff(&self, _packed: &Tensor, _rows: usize) -> Result<(Tensor, Vec<Tensor>)> {
        bail!("model does not support tapped handoffs")
    }

    fn forward_tapped(
        &self,
        _cache: &mut Self::Cache,
        _input: Glm5NextStageIn<'_>,
        _path: TapPath,
    ) -> Result<(Glm5NextStageOut, Vec<Tensor>)> {
        bail!("model does not support tapped forwards")
    }

    fn forward_tapped_opts(
        &self,
        cache: &mut Self::Cache,
        input: Glm5NextStageIn<'_>,
        path: TapPath,
        _head_out: TapHeadOut,
    ) -> Result<(Glm5NextStageOut, Vec<Tensor>)> {
        self.forward_tapped(cache, input, path)
    }

    fn forward_tapped_prefill_tail(
        &self,
        cache: &mut Self::Cache,
        input: Glm5NextStageIn<'_>,
        head_out: TapHeadOut,
        _tap_tail: Option<usize>,
    ) -> Result<(Glm5NextStageOut, Vec<Tensor>)> {
        self.forward_tapped_opts(cache, input, TapPath::Prefill, head_out)
    }

    fn forward_verify(
        &self,
        _cache: &mut Self::Cache,
        _spec: &mut Self::SpecState,
        _input: Glm5NextStageIn<'_>,
        _graph: bool,
    ) -> Result<(Glm5NextStageOut, Vec<Tensor>)> {
        bail!("model does not support verify forwards")
    }

    fn forward_verify_head(
        &self,
        cache: &mut Self::Cache,
        spec: &mut Self::SpecState,
        input: Glm5NextStageIn<'_>,
        _head: VerifyHead,
        graph: bool,
    ) -> Result<(Glm5NextStageOut, Vec<Tensor>)> {
        self.forward_verify(cache, spec, input, graph)
    }

    fn commit_verified(&self, _cache: &mut Self::Cache, _accepted_rows: usize) -> Result<()> {
        bail!("model does not support verify commits")
    }

    fn commit_multi_verified(
        &self,
        caches: &mut [&mut Self::Cache],
        accepted_rows: &[usize],
    ) -> Result<()> {
        ensure!(
            caches.len() == accepted_rows.len(),
            "commit_multi_verified got {} caches and {} counts",
            caches.len(),
            accepted_rows.len()
        );
        for (cache, &acc) in caches.iter_mut().zip(accepted_rows.iter()) {
            self.commit_verified(*cache, acc)?;
        }
        Ok(())
    }

    fn verify_greedy_ids(&self, logits: &Tensor) -> Result<Vec<u32>> {
        let rows = logits.dim(1)?;
        let flat = logits.reshape((rows, ()))?;
        #[cfg(feature = "v100")]
        {
            return Ok(mistralrs_quant::v100_argmax_last_dim(&flat)?.to_vec1::<u32>()?);
        }
        #[cfg(not(feature = "v100"))]
        Ok(flat
            .to_dtype(DType::F32)?
            .argmax(D::Minus1)?
            .to_vec1::<u32>()?)
    }

    fn append_drafter_context(
        &self,
        _spec: &mut Self::SpecState,
        _tap: TapInput<'_>,
    ) -> Result<()> {
        bail!("model does not have a drafter")
    }

    fn propose_drafts(
        &self,
        _spec: &mut Self::SpecState,
        _tap: Option<TapInput<'_>>,
        _anchor: u32,
        _last_pos: usize,
        _max_drafts: usize,
    ) -> Result<Vec<u32>> {
        bail!("model does not have a drafter")
    }

    fn supports_multi_spec(&self) -> bool {
        false
    }

    fn supports_tree_spec(&self) -> bool {
        false
    }

    fn supports_tree_spec_slot(&self, _cache: &Self::Cache) -> bool {
        self.supports_tree_spec()
    }

    fn supports_discardable_verify(&self, _cache: &Self::Cache) -> bool {
        false
    }

    fn discard_uncommitted_verify(&self, _cache: &mut Self::Cache) {}

    fn forward_multi_verify(
        &self,
        _slices: &[MultiSlotSlice],
        _caches: &mut [&mut Self::Cache],
        _specs: &mut [&mut Self::SpecState],
        _input: Glm5NextStageIn<'_>,
    ) -> Result<(Glm5NextStageOut, Vec<Tensor>)> {
        bail!("model does not support multi-slot verify forwards")
    }

    fn forward_multi_verify_head(
        &self,
        pass: spec_runner::MultiVerifyPass<'_, '_, '_, Self::Cache, Self::SpecState>,
    ) -> Result<(Glm5NextStageOut, Vec<Tensor>)> {
        self.forward_multi_verify(pass.slices, pass.caches, pass.specs, pass.input)
    }

    fn propose_multi_drafts(
        &self,
        _specs: &mut [&mut Self::SpecState],
        _front_taps: &[Tensor],
        _own_taps: &[Tensor],
        _items: &[MultiProposeItem],
    ) -> Result<Vec<Vec<u32>>> {
        bail!("model does not support multi-slot drafter proposals")
    }

    fn propose_multi_sampled_drafts(
        &self,
        specs: &mut [&mut Self::SpecState],
        front_taps: &[Tensor],
        own_taps: &[Tensor],
        items: &[MultiSampledProposeItem],
    ) -> Result<Vec<(Vec<u32>, Option<SparseDraftProposal>)>> {
        let plain: Vec<MultiProposeItem> = items.iter().map(|it| it.item).collect();
        Ok(self
            .propose_multi_drafts(specs, front_taps, own_taps, &plain)?
            .into_iter()
            .map(|d| (d, None))
            .collect())
    }

    fn forward_tree_verify(
        &self,
        _cache: &mut Self::Cache,
        _spec: &mut Self::SpecState,
        _plan: &SpecTreePlan,
        _input: Glm5NextStageIn<'_>,
    ) -> Result<(Glm5NextStageOut, Vec<Tensor>)> {
        bail!("model does not support tree verify forwards")
    }

    fn commit_tree_verified(&self, _cache: &mut Self::Cache, _path: &[usize]) -> Result<()> {
        bail!("model does not support tree verify commits")
    }

    fn propose_tree_drafts(
        &self,
        _spec: &mut Self::SpecState,
        _tap: Option<TapInput<'_>>,
        _path: Option<&[usize]>,
        _anchor: u32,
        _last_pos: usize,
        _max_drafts: usize,
    ) -> Result<SpecTreePlan> {
        bail!("model does not support tree drafter proposals")
    }

    fn record_spec_accepted(&self, _spec: &mut Self::SpecState, _accepted: usize) {}

    fn propose_spec_ahead_drafts(
        &self,
        _spec: &Self::SpecState,
        _committed: &[u32],
        _anchor: u32,
        _max_drafts: usize,
        _stop_tokens: &[u32],
    ) -> Option<Vec<u32>> {
        None
    }

    fn propose_hybrid_drafts(
        &self,
        spec: &mut Self::SpecState,
        req: ProposeRequest<'_>,
    ) -> Result<Vec<u32>> {
        self.propose_drafts(spec, req.tap, req.anchor, req.last_pos, req.max_drafts)
    }

    fn propose_sampled_hybrid_drafts(
        &self,
        spec: &mut Self::SpecState,
        req: ProposeRequest<'_>,
        _sample: RowSampleSpec,
        _draft_uniforms: &[f32],
    ) -> Result<(Vec<u32>, Option<SparseDraftProposal>)> {
        Ok((self.propose_hybrid_drafts(spec, req)?, None))
    }
}

impl PassModel for Glm5NextModel {
    type Cache = Glm5NextCache;
    type PrefixCache = Glm5PrefixCache;
    type SpecState = ();

    fn spec(&self) -> &Glm5NextStageSpec {
        self.stage_spec()
    }

    fn device(&self) -> &Device {
        Glm5NextModel::device(self)
    }

    fn ids_device(&self, prompt: bool, rows: usize) -> Device {
        self.token_device(PassKind::of_prompt(prompt), rows)
    }

    fn vocab_size(&self) -> usize {
        self.config().vocab_size
    }

    fn stream_shape(&self) -> (usize, usize) {
        let cfg = self.config();
        (cfg.mhc_expansion_rate, cfg.hidden_size)
    }

    fn new_cache(&self, capacity: usize, kv: Glm5NextKvFormat) -> Result<Glm5NextCache> {
        Ok(self.new_stage_cache(capacity, kv)?)
    }

    fn new_spec_state(&self) -> Result<()> {
        Ok(())
    }

    fn new_prefix_cache(&self, cfg: &RunnerConfig, init: PrefixInit) -> Glm5PrefixCache {
        let gpu_pool_mib = Some(cfg.gpu_cache_mib.unwrap_or(0));
        Glm5PrefixCache::new(
            self.config(),
            &self.stage_spec().layers,
            Glm5NextModel::device(self).clone(),
            Glm5PrefixCacheConfig {
                gpu_pool_mib,
                host_ram_mib: cfg.ram_cache_mib,
                min_prefix_tokens: DEFAULT_MIN_PREFIX_TOKENS,
                kv_format: cfg.kv,
                rank: init.rank,
                tp_size: init.tp_size,
                gather: init.gather,
                ..Glm5PrefixCacheConfig::default()
            },
        )
    }

    fn ensure_slot_capacity(&self, cache: &mut Glm5NextCache, capacity: usize) -> Result<()> {
        #[cfg(feature = "v100")]
        {
            return Ok(self.ensure_latent_capacity(cache, capacity)?);
        }
        #[cfg(not(feature = "v100"))]
        {
            if capacity > cache.mla_capacity() {
                cache.recycle()?;
                cache.grow(capacity)?;
            }
            Ok(())
        }
    }

    fn ensure_prefix_lookup_capacity(
        &self,
        prefix_cache: &Glm5PrefixCache,
        tokens: &[u32],
        capacity: usize,
        cache: &mut Glm5NextCache,
    ) -> Result<usize> {
        let hit =
            prefix_cache.ensure_lookup_capacity(tokens, cache, Glm5NextModel::device(self))?;
        self.ensure_slot_capacity(cache, capacity.max(hit))?;
        Ok(hit)
    }

    fn evict_all_prefix_gpu(&self, prefix_cache: &mut Glm5PrefixCache) -> usize {
        prefix_cache.evict_all_gpu_resident()
    }

    fn pass_cost_bytes(&self, rows: usize) -> usize {
        usize::try_from(PassCost::for_tp(self.config(), self.tp_plan()).bytes(rows))
            .unwrap_or(usize::MAX)
    }

    fn lookup_prefix(
        &self,
        prefix_cache: &mut Glm5PrefixCache,
        tokens: &[u32],
        capacity: usize,
        cache: &mut Glm5NextCache,
    ) -> Result<PrefixMatch> {
        Ok(prefix_cache.lookup(tokens, capacity, cache)?)
    }

    fn save_checkpoint(
        &self,
        prefix_cache: &mut Glm5PrefixCache,
        cache: &Glm5NextCache,
        view: CheckpointView<'_>,
    ) -> Result<()> {
        Ok(prefix_cache.save_checkpoint(
            view.tokens,
            cache,
            view.exact_logits,
            view.has_exact_logits,
        )?)
    }

    fn supports_mid_chunk_kda_checkpoint(&self) -> bool {
        true
    }

    fn prepare_mid_chunk_kda_checkpoint(
        &self,
        prefix_cache: &Glm5PrefixCache,
        cache: &mut Glm5NextCache,
        offset: usize,
    ) {
        cache.prepare_mid_chunk_kda_checkpoint(offset, prefix_cache.kda_ckpt_codec());
    }

    fn save_mid_boundary_checkpoint(
        &self,
        prefix_cache: &mut Glm5PrefixCache,
        cache: &mut Glm5NextCache,
        tokens: &[u32],
    ) -> Result<()> {
        Ok(prefix_cache.save_mid_boundary_checkpoint(tokens, cache)?)
    }

    fn has_prefix_match(&self, prefix_cache: &Glm5PrefixCache, tokens: &[u32]) -> bool {
        prefix_cache.has_prefix_match(tokens)
    }

    fn sync_active_slots(
        &self,
        prefix_cache: &mut Glm5PrefixCache,
        held_tokens: usize,
        slot_count: usize,
    ) -> Result<()> {
        Ok(prefix_cache.set_active_tokens(held_tokens, slot_count)?)
    }

    fn seqlen(cache: &Glm5NextCache) -> usize {
        cache.seqlen
    }

    fn available_pass_bytes(&self) -> Option<usize> {
        available_cuda_pass_bytes(self.device())
    }

    fn chunk_rows(cache: &Glm5NextCache) -> usize {
        cache.chunk_rows(1)
    }

    fn encode_images(&self, images: &[image::DynamicImage]) -> Result<Tensor> {
        Glm5NextModel::encode_images(self, images)
    }

    fn embed_chunk_with_visuals(
        &self,
        ids: &Tensor,
        chunk_start: usize,
        spans: &[(Range<usize>, Tensor)],
    ) -> Result<Tensor> {
        Ok(Glm5NextModel::embed_chunk_with_visuals(
            self,
            ids,
            chunk_start,
            spans,
        )?)
    }

    fn forward(
        &self,
        cache: &mut Glm5NextCache,
        input: Glm5NextStageIn<'_>,
        head: Glm5NextHeadMode,
        graph: bool,
    ) -> Result<Glm5NextStageOut> {
        #[cfg(feature = "v100")]
        if graph {
            return Ok(self.forward_stage_graph_head(input, cache, head)?);
        }
        let _ = graph;
        Ok(self.forward_stage_head(input, cache, head)?)
    }

    fn advance_prefill(&self, cache: &mut Glm5NextCache, input: Glm5NextStageIn<'_>) -> Result<()> {
        #[cfg(feature = "v100")]
        {
            return Ok(self.advance_stage_prefill(input, cache)?);
        }
        #[cfg(not(feature = "v100"))]
        {
            let _ = self.forward_stage_head(input, cache, Glm5NextHeadMode::Logits)?;
            Ok(())
        }
    }

    fn state_ops(&self) -> Option<&dyn StateOps<Glm5NextCache>> {
        Some(self)
    }

    fn clear_cache_graphs(&self, cache: &mut Glm5NextCache) {
        cache.clear_graphs();
    }

    fn clear_multi_verify_graphs(&self) {
        Glm5NextModel::clear_multi_verify_graphs(self);
        #[cfg(feature = "v100")]
        Glm5NextModel::clear_ragged_decode_graphs(self);
    }

    fn reset_graph_capture_cooldown(&self) {
        Glm5NextModel::reset_graph_capture_cooldown(self);
    }

    fn supports_discardable_verify(&self, cache: &Glm5NextCache) -> bool {
        self.cache_supports_discardable_verify(cache)
    }

    fn discard_uncommitted_verify(&self, cache: &mut Glm5NextCache) {
        cache.discard_uncommitted_verify();
    }

    fn forward_ragged(
        &self,
        caches: &mut [&mut Glm5NextCache],
        input: Glm5NextStageIn<'_>,
        head: Glm5NextHeadMode,
        graph: bool,
    ) -> Result<Glm5NextStageOut> {
        if graph {
            Ok(self.forward_stage_ragged_graph_head(input, caches, head)?)
        } else {
            Ok(self.forward_stage_ragged_head(input, caches, head)?)
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct RunnerConfig {
    pub kv: Glm5NextKvFormat,
    pub handoff: Glm5NextHandoff,
    pub pass_rows: usize,
    pub shared_rows: usize,
    pub depth: NonZeroUsize,
    pub head: Glm5NextHead,
    pub decode: Glm5NextDecode,
    pub microbatches: Glm5NextMicrobatches,
    /// KV positions all live sequences may reserve together.
    pub kv_tokens: usize,
    pub gpu_cache_mib: Option<usize>,
    pub ram_cache_mib: usize,
    pub serve: Glm5NextServeTuning,
    pub spec_k: usize,
}

/// What the step leaves for the sampler.
pub enum StepOutput {
    /// This stage has no head; the sampler takes the rows the last stage published.
    Placeholder,
    /// The greedy token of every row.
    Tokens(Vec<u32>),
    /// Tokens already exchanged across all pipeline stages during the runner step.
    ExchangedTokens(Vec<u32>),
    ExchangedMultiTokens(Vec<Vec<u32>>),
    /// `[rows, vocab]` f32.
    Logits(Tensor),
}

enum RowOutput {
    Token(u32),
    Logits(Tensor),
}

/// The next chunk of a prompt a sequence still has to prefill.
pub struct ChunkRequest<'a> {
    pub seq_id: usize,
    /// Position of the chunk's first token; 0 starts the sequence.
    pub start: usize,
    pub tokens: &'a [u32],
    /// Positions the sequence's state must hold.
    pub capacity: usize,
    pub max_new_remaining: usize,
    pub stop_tokens: &'a [u32],
    pub speculate: bool,
}

pub enum ChunkOutcome {
    /// The KV pool is held by other sequences; nothing ran.
    Waiting,
    /// A chunk ran and more of the prompt is left.
    Pending { processed: usize },
    /// The last chunk ran; `output` is what the sampler needs.
    Done {
        processed: usize,
        output: StepOutput,
    },
}

struct SwappedSlot<H> {
    hibernated: H,
    capacity: usize,
    tokens: Vec<u32>,
    cached_token: Option<u32>,
    prompt_sample: Option<RowSampleSpec>,
    speculate_prefill: bool,
    image_spans: Vec<ImageSpan>,
    visuals: Option<VisualPromptEmbeds>,
    think: ThinkGuard,
    adaptive_spec: AdaptiveSpecK,
    think_gear: spec_runner::ThinkGearState,
    tool_json: ToolJsonState,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NextPrefillHint {
    pub seq_id: usize,
    pub tokens: Vec<u32>,
    pub capacity: usize,
}

struct WarmNextPrompt<C> {
    seq_id: usize,
    tokens_prefix: Vec<u32>,
    capacity: usize,
    step: usize,
    state: C,
    streams: Tensor,
}

pub struct Glm5NextRunner<M: PassModel> {
    model: M,
    cfg: RunnerConfig,
    think_policy: ThinkPolicy,
    pub(super) think_gears: HashMap<usize, spec_runner::ThinkGearState>,
    tool_draft_vocab: Option<Arc<ToolDraftVocab>>,
    declared_tools: HashMap<usize, Arc<PreTokenizedTools>>,
    prompt_samples: HashMap<usize, RowSampleSpec>,
    rank: usize,
    tp_size: usize,
    gather: Option<Arc<AllGather>>,
    stage: Option<Arc<StageRuntime>>,
    dynamic_link: Option<Arc<dyn DynamicStageLink>>,
    vote_ring: Option<StageVoteRing>,
    stage_vote_ring: Option<StageVoteRing>,
    last_chunk_cached_tokens: usize,
    #[cfg(feature = "v100")]
    handoff_bridge: Option<Arc<crate::models::glm5_next::pp_scaled::StageHandoffBridge>>,
    window: AckWindow,
    ack_pending: bool,
    prefetched: Option<Vec<PrefetchedRow>>,
    prefetched_multi: Option<spec_runner::PrefetchedMultiSpec>,
    pub(super) prefetched_single: Option<spec_runner::PrefetchedSingleSpec>,
    states: StateBook<M::Cache, M::SpecState>,
    resident: BTreeSet<usize>,
    swapped: HashMap<usize, SwappedSlot<<M::PrefixCache as PrefixSwap<M::Cache>>::Hibernated>>,
    base_capacities: HashMap<usize, usize>,
    pool: StatePool<(M::Cache, M::SpecState)>,
    policy: ReservePolicy,
    caps: Arc<LengthCaps>,
    lookahead: Lookahead<Tensor>,
    next_prefill_hint: Option<NextPrefillHint>,
    warm_next: Option<WarmNextPrompt<M::Cache>>,
    ledger: KvLedger,
    prefix_cache: M::PrefixCache,
    // Sequences whose prompt has begun and not yet ended; the others that hold a state are decoding.
    prefilling: HashSet<usize>,
    slot_alloc_gen: u64,
    embed: bool,
    head: bool,
    streams: usize,
    hidden: usize,
    #[cfg(feature = "cuda")]
    topk_workspace: Option<crate::ops::CudaTopKSamplingWorkspace>,
    #[cfg(feature = "cuda")]
    sparse_rejection_workspace:
        std::sync::Mutex<Option<crate::cuda::speculative_rejection::CudaSparseRejectionWorkspace>>,
}

fn argmax_token(logits: &Tensor) -> Result<u32> {
    let flat = logits.reshape((1, ()))?;
    #[cfg(feature = "v100")]
    let ids = mistralrs_quant::v100_argmax_last_dim(&flat)?.to_vec1::<u32>()?;
    #[cfg(not(feature = "v100"))]
    let ids = flat
        .to_dtype(DType::F32)?
        .argmax(D::Minus1)?
        .to_vec1::<u32>()?;
    ids.first().copied().context("the head produced no row")
}

fn one_hot_logits(token: u32, vocab_size: usize, device: &Device) -> Result<Tensor> {
    let idx = usize::try_from(token).context("token id overflows usize")?;
    ensure!(
        idx < vocab_size,
        "cached token {token} is outside vocabulary {vocab_size}"
    );
    let mut row = vec![f32::NEG_INFINITY; vocab_size];
    row[idx] = 0.0;
    Ok(Tensor::from_vec(row, (1, vocab_size), device)?)
}

fn sampled_outcome(token: u32) -> RowOutcome {
    RowOutcome::Sampled(Logprobs {
        token,
        logprob: 0.0,
        bytes: None,
        top_logprobs: None,
    })
}

fn outcome_tokens(outcomes: &[RowOutcome]) -> Result<Vec<u32>> {
    outcomes
        .iter()
        .map(|outcome| match outcome {
            RowOutcome::Sampled(lp) => Ok(lp.token),
            RowOutcome::Failed(reason) => bail!("stage sampling failed: {reason}"),
        })
        .collect()
}

fn exchange_tokens(
    runtime: &StageRuntime,
    rows: usize,
    publish: Option<&[u32]>,
) -> Result<Vec<u32>> {
    let outcomes = match publish {
        Some(tokens) => {
            ensure!(
                tokens.len() == rows,
                "attempted to publish {} tokens for {rows} rows",
                tokens.len()
            );
            runtime.exchange_outcomes(rows, || {
                tokens.iter().map(|&tok| sampled_outcome(tok)).collect()
            })?
        }
        None => runtime.exchange_outcomes(rows, Vec::new)?,
    };
    outcome_tokens(&outcomes)
}

fn extract_greedy_tokens(out: Glm5NextStageOut, batch: usize) -> Result<Vec<u32>> {
    match out {
        Glm5NextStageOut::Tokens(tokens) => {
            let ids = tokens.read()?;
            ensure!(
                ids.len() == batch,
                "the head produced {} greedy tokens for {batch} rows",
                ids.len()
            );
            Ok(ids)
        }
        Glm5NextStageOut::Logits(logits) => {
            let flat = logits.reshape((batch, ()))?;
            #[cfg(feature = "v100")]
            {
                return Ok(mistralrs_quant::v100_argmax_last_dim(&flat)?.to_vec1::<u32>()?);
            }
            #[cfg(not(feature = "v100"))]
            Ok(flat
                .to_dtype(DType::F32)?
                .argmax(D::Minus1)?
                .to_vec1::<u32>()?)
        }
        Glm5NextStageOut::Streams(_) => bail!("expected head output on last stage, got streams"),
    }
}

fn effective_row_sample(row: &StepRow, greedy: bool) -> Option<RowSampleSpec> {
    if greedy {
        Some(RowSampleSpec::greedy())
    } else {
        row.microbatch_sample
    }
}

fn microbatch_sample_specs(rows: &[StepRow], greedy: bool) -> Option<Vec<RowSampleSpec>> {
    let mut specs = Vec::with_capacity(rows.len());
    let mut categorical = None;
    for row in rows {
        let spec = effective_row_sample(row, greedy)?;
        let is_cat = spec.is_categorical();
        if categorical.is_some_and(|prev| prev != is_cat) {
            return None;
        }
        categorical = Some(is_cat);
        specs.push(spec);
    }
    Some(specs)
}

fn sample_row_cpu(vals: &[f32], spec: RowSampleSpec) -> Result<u32> {
    ensure!(!vals.is_empty(), "cannot sample from empty vocabulary");
    match spec.kind {
        RowSampleKind::Greedy => {
            let (best_idx, _) =
                vals.iter()
                    .copied()
                    .enumerate()
                    .fold((0usize, f32::NEG_INFINITY), |best, cur| {
                        if cur.1 > best.1 {
                            cur
                        } else {
                            best
                        }
                    });
            Ok(best_idx as u32)
        }
        RowSampleKind::Categorical { inv_temp_bits } => {
            let inv_temp = f32::from_bits(inv_temp_bits);
            ensure!(
                inv_temp > 0.0 && inv_temp.is_finite(),
                "invalid inverse temperature"
            );
            let max_v = vals
                .iter()
                .copied()
                .filter(|v| v.is_finite())
                .fold(f32::NEG_INFINITY, f32::max);
            ensure!(max_v.is_finite(), "no finite logits");
            let scaled_max = max_v * inv_temp;
            let probs: Vec<f32> = vals
                .iter()
                .map(|&v| {
                    if v.is_nan() {
                        0.0
                    } else {
                        (v * inv_temp - scaled_max).exp()
                    }
                })
                .collect();
            let sum: f32 = probs.iter().sum();
            ensure!(
                sum > 0.0 && sum.is_finite(),
                "invalid categorical normalizer"
            );
            let target = spec.uniform() * sum;
            let mut cum = 0.0f32;
            let mut last_pos = 0usize;
            for (idx, &p) in probs.iter().enumerate() {
                if p <= 0.0 {
                    continue;
                }
                last_pos = idx;
                cum += p;
                if cum > target {
                    return Ok(idx as u32);
                }
            }
            Ok(last_pos as u32)
        }
        RowSampleKind::TopK {
            inv_temp_bits,
            top_k,
            top_p_bits,
            min_p_bits,
        } => {
            let inv_temp = f32::from_bits(inv_temp_bits);
            let top_p = f32::from_bits(top_p_bits);
            let min_p = f32::from_bits(min_p_bits);
            ensure!(
                inv_temp > 0.0 && inv_temp.is_finite(),
                "invalid inverse temperature"
            );
            let mut ranked: Vec<(usize, f32)> = vals
                .iter()
                .copied()
                .enumerate()
                .map(|(idx, v)| (idx, if v.is_nan() { f32::NEG_INFINITY } else { v }))
                .collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
            let row_k = (top_k as usize).clamp(1, ranked.len());
            ranked.truncate(row_k);
            let scaled_max = ranked[0].1 * inv_temp;
            ensure!(scaled_max.is_finite(), "invalid top-k maximum logit");
            let denom: f32 = ranked
                .iter()
                .map(|(_, v)| (*v * inv_temp - scaled_max).exp())
                .sum();
            ensure!(denom > 0.0 && denom.is_finite(), "invalid top-k normalizer");
            let probs: Vec<f32> = ranked
                .iter()
                .map(|(_, v)| (*v * inv_temp - scaled_max).exp() / denom)
                .collect();
            let filter_top_p = top_p > 0.0 && top_p < 1.0;
            let mut retained = probs.len();
            if filter_top_p {
                let cutoff = top_p * probs.iter().sum::<f32>();
                let mut nucleus = 0.0f32;
                for (rank, &p) in probs.iter().enumerate() {
                    if nucleus >= cutoff && rank > 0 {
                        retained = rank;
                        break;
                    }
                    nucleus += p;
                }
            }
            let filter_min_p = min_p > 0.0 && min_p < 1.0;
            let min_prob = if filter_min_p { probs[0] * min_p } else { -1.0 };
            let mut total = 0.0f32;
            for &p in &probs[..retained] {
                if !filter_min_p || p > min_prob {
                    total += p;
                }
            }
            ensure!(
                total > 0.0 && total.is_finite(),
                "invalid filtered probability mass"
            );
            let target = spec.uniform() * total;
            let mut cum = 0.0f32;
            let mut last_pos = ranked[0].0;
            for (rank, &p) in probs[..retained].iter().enumerate() {
                if p <= 0.0 || (filter_min_p && p <= min_prob) {
                    continue;
                }
                last_pos = ranked[rank].0;
                cum += p;
                if cum > target {
                    return Ok(ranked[rank].0 as u32);
                }
            }
            Ok(last_pos as u32)
        }
    }
}

#[derive(Debug)]
struct LogitRowDiagnostics {
    vocab: usize,
    finite: usize,
    nan: usize,
    pos_inf: usize,
    neg_inf: usize,
    max_finite: f32,
    min_finite: f32,
    top5: Vec<(usize, f32)>,
}

fn inspect_logit_row(vals: &[f32]) -> (LogitRowDiagnostics, Option<usize>, Option<usize>) {
    let mut finite = 0usize;
    let mut nan = 0usize;
    let mut pos_inf = 0usize;
    let mut neg_inf = 0usize;
    let mut first_pos_inf: Option<usize> = None;
    let mut best_finite: Option<(usize, f32)> = None;
    let mut min_finite = f32::INFINITY;
    let mut top5: Vec<(usize, f32)> = Vec::with_capacity(LOGIT_DIAG_TOP_K);

    for (idx, &v) in vals.iter().enumerate() {
        if v.is_nan() {
            nan += 1;
            continue;
        }
        if v.is_infinite() {
            if v.is_sign_positive() {
                pos_inf += 1;
                if first_pos_inf.is_none() {
                    first_pos_inf = Some(idx);
                }
            } else {
                neg_inf += 1;
            }
            continue;
        }
        finite += 1;
        if v < min_finite {
            min_finite = v;
        }
        if best_finite.is_none_or(|(_, best_v)| v > best_v) {
            best_finite = Some((idx, v));
        }
        if top5.len() < LOGIT_DIAG_TOP_K || v > top5.last().map_or(f32::NEG_INFINITY, |&(_, tv)| tv)
        {
            let pos = top5.partition_point(|&(_, tv)| tv >= v);
            top5.insert(pos, (idx, v));
            if top5.len() > LOGIT_DIAG_TOP_K {
                top5.pop();
            }
        }
    }

    let max_finite = best_finite.map_or(f32::NEG_INFINITY, |(_, v)| v);
    if finite == 0 {
        min_finite = f32::INFINITY;
    }
    (
        LogitRowDiagnostics {
            vocab: vals.len(),
            finite,
            nan,
            pos_inf,
            neg_inf,
            max_finite,
            min_finite,
            top5,
        },
        first_pos_inf,
        best_finite.map(|(idx, _)| idx),
    )
}

fn log_invalid_sample_recovery(
    backend: &str,
    row_idx: usize,
    dtype: DType,
    spec: RowSampleSpec,
    diag: &LogitRowDiagnostics,
    recovered_token: u32,
) {
    tracing::error!(
        target: "glm5_sampling",
        backend,
        row = row_idx,
        ?dtype,
        vocab = diag.vocab,
        ?spec,
        finite = diag.finite,
        nan = diag.nan,
        pos_inf = diag.pos_inf,
        neg_inf = diag.neg_inf,
        max_finite = diag.max_finite,
        min_finite = diag.min_finite,
        top5 = ?diag.top5,
        recovered_token,
        "invalid sampling output recovered deterministically on CPU"
    );
}

// Deterministic across Stage 1 TP ranks so exchange_tokens never aborts on one poisoned request.
fn sample_row_cpu_sanitized(
    vals: &[f32],
    spec: RowSampleSpec,
    fallback_token: u32,
) -> (u32, LogitRowDiagnostics) {
    let (diag, first_pos_inf, best_finite_idx) = inspect_logit_row(vals);
    if let Some(idx) = first_pos_inf {
        return (idx as u32, diag);
    }
    if let Some(argmax_idx) = best_finite_idx {
        let sanitized: Vec<f32> = vals
            .iter()
            .map(|&v| if v.is_finite() { v } else { f32::NEG_INFINITY })
            .collect();
        let tok = sample_row_cpu(&sanitized, spec).unwrap_or(argmax_idx as u32);
        return (tok, diag);
    }
    let fallback = if vals.is_empty() {
        0
    } else {
        fallback_token.min((vals.len() - 1) as u32)
    };
    (fallback, diag)
}

#[cfg(feature = "cuda")]
fn recover_invalid_sampled_rows(
    flat: &Tensor,
    specs: &[RowSampleSpec],
    fallback_tokens: &[u32],
    tokens: &mut [u32],
    backend: &str,
) -> Result<()> {
    if !tokens.contains(&crate::ops::CUDA_TOP1_INVALID_TOKEN) {
        return Ok(());
    }
    let rows = flat.to_dtype(DType::F32)?.to_vec2::<f32>()?;
    for (row_idx, (vals, (&spec, tok))) in rows
        .iter()
        .zip(specs.iter().zip(tokens.iter_mut()))
        .enumerate()
    {
        if *tok != crate::ops::CUDA_TOP1_INVALID_TOKEN {
            continue;
        }
        let fallback = fallback_tokens.get(row_idx).copied().unwrap_or(0);
        let (recovered, diag) = sample_row_cpu_sanitized(vals, spec, fallback);
        log_invalid_sample_recovery(backend, row_idx, flat.dtype(), spec, &diag, recovered);
        *tok = recovered;
    }
    Ok(())
}

pub(super) fn pad_wire_drafts(drafts: &[u32]) -> Vec<u32> {
    pack_wire_drafts(drafts, DRAFTS)
}

struct VerifyDecisionArgs<'a> {
    drafts: &'a [u32],
    raw_m: usize,
    bonus_token: u32,
    greedy: bool,
    max_new_remaining: usize,
    stop_tokens: &'a [u32],
}

fn decide_verify_slot<S, P>(
    drafts: &[u32],
    raw_argmax: &[u32],
    max_new_remaining: usize,
    stop_tokens: &[u32],
    slot: &mut Slot<S, P>,
    gear: &mut spec_runner::ThinkGearState,
) -> Result<(usize, Vec<u32>, bool)> {
    ensure!(
        raw_argmax.len() == drafts.len() + 1,
        "verify produced {} greedy ids for {} drafts",
        raw_argmax.len(),
        drafts.len()
    );
    let raw_m = accept_prefix(drafts, raw_argmax);
    decide_stochastic_verify_slot(
        VerifyDecisionArgs {
            drafts,
            raw_m,
            bonus_token: raw_argmax[raw_m],
            greedy: true,
            max_new_remaining,
            stop_tokens,
        },
        slot,
        gear,
    )
}

fn decide_stochastic_verify_slot<S, P>(
    args: VerifyDecisionArgs<'_>,
    slot: &mut Slot<S, P>,
    gear: &mut spec_runner::ThinkGearState,
) -> Result<(usize, Vec<u32>, bool)> {
    let VerifyDecisionArgs {
        drafts,
        raw_m,
        bonus_token,
        greedy,
        max_new_remaining,
        stop_tokens,
    } = args;
    ensure!(
        raw_m <= drafts.len(),
        "verify accepted {raw_m} drafts out of {}",
        drafts.len()
    );
    let round_in_think = slot.think.in_think();
    let mut emitted = Vec::with_capacity(raw_m + 1);
    let mut m = raw_m;
    let mut stopped = false;
    for idx in 0..=raw_m {
        let cand = if idx < raw_m {
            drafts[idx]
        } else {
            bonus_token
        };
        let (tok, ev) = slot.think.observe_emitted(cand, greedy);
        match ev {
            ThinkEvent::EnteredThink => {
                slot.adaptive_spec.on_enter_think();
                gear.on_enter_think();
            }
            ThinkEvent::ExitedThink | ThinkEvent::TrippedClose => {
                slot.adaptive_spec.on_exit_think();
                gear.on_exit_think();
            }
            ThinkEvent::None => {}
        }
        slot.tool_json.observe_emitted(tok);
        emitted.push(tok);
        let hit_stop = stop_tokens.contains(&tok) || idx + 1 >= max_new_remaining;
        if hit_stop || ev == ThinkEvent::TrippedClose {
            m = idx;
            stopped = hit_stop;
            break;
        }
    }
    slot.adaptive_spec
        .record_round_phase(round_in_think, m, drafts.len());
    gear.record_round(round_in_think && slot.think.in_think(), m, drafts.len());
    Ok((m, emitted, stopped))
}

const MAX_STOCHASTIC_UNIFORM_INNER: f32 = 0.999_999_94;
pub(super) const MAX_STOCHASTIC_UNIFORM: f32 = MAX_STOCHASTIC_UNIFORM_INNER;

fn target_row_distribution(vals: &[f32], spec: RowSampleSpec) -> Result<Vec<(u32, f64)>> {
    ensure!(!vals.is_empty(), "cannot sample from empty vocabulary");
    match spec.kind {
        RowSampleKind::Greedy => {
            let tok = sample_row_cpu(vals, spec)?;
            Ok(vec![(tok, 1.0)])
        }
        RowSampleKind::Categorical { inv_temp_bits } => {
            let inv_t = f64::from(f32::from_bits(inv_temp_bits));
            ensure!(
                inv_t > 0.0 && inv_t.is_finite(),
                "invalid inverse temperature"
            );
            let max_v = vals
                .iter()
                .copied()
                .filter(|v| v.is_finite())
                .fold(f32::NEG_INFINITY, f32::max);
            ensure!(max_v.is_finite(), "no finite logits");
            let max_s = f64::from(max_v) * inv_t;
            let mut weights = Vec::with_capacity(vals.len());
            let mut sum = 0.0f64;
            for (idx, &v) in vals.iter().enumerate() {
                if v.is_finite() {
                    let w = (f64::from(v) * inv_t - max_s).exp();
                    if w > 0.0 && w.is_finite() {
                        weights.push((idx as u32, w));
                        sum += w;
                    }
                }
            }
            ensure!(
                sum > 0.0 && sum.is_finite(),
                "invalid categorical normalizer"
            );
            for (_, w) in &mut weights {
                *w /= sum;
            }
            Ok(weights)
        }
        RowSampleKind::TopK {
            inv_temp_bits,
            top_k,
            top_p_bits,
            min_p_bits,
        } => {
            let inv_t = f64::from(f32::from_bits(inv_temp_bits));
            let top_p = f64::from(f32::from_bits(top_p_bits));
            let min_p = f64::from(f32::from_bits(min_p_bits));
            ensure!(
                inv_t > 0.0 && inv_t.is_finite(),
                "invalid inverse temperature"
            );
            let mut ranked: Vec<(usize, f32)> = vals
                .iter()
                .copied()
                .enumerate()
                .map(|(idx, v)| (idx, if v.is_nan() { f32::NEG_INFINITY } else { v }))
                .collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let row_k = (top_k as usize).clamp(1, ranked.len());
            ranked.truncate(row_k);
            ensure!(ranked[0].1.is_finite(), "invalid top-k maximum logit");
            let max_s = f64::from(ranked[0].1) * inv_t;
            let mut weights: Vec<(u32, f64)> = ranked
                .iter()
                .filter(|(_, v)| v.is_finite())
                .map(|&(idx, v)| (idx as u32, (f64::from(v) * inv_t - max_s).exp()))
                .collect();
            let topk_sum: f64 = weights.iter().map(|&(_, w)| w).sum();
            ensure!(
                topk_sum > 0.0 && topk_sum.is_finite(),
                "invalid top-k normalizer"
            );
            if top_p > 0.0 && top_p < 1.0 {
                let cutoff = top_p * topk_sum;
                let mut cum = 0.0f64;
                for (rank, (_, w)) in weights.iter_mut().enumerate() {
                    if rank > 0 && cum >= cutoff {
                        *w = 0.0;
                    } else {
                        cum += *w;
                    }
                }
            }
            if min_p > 0.0 && min_p < 1.0 && !weights.is_empty() {
                let floor = weights[0].1 * min_p;
                for (_, w) in weights.iter_mut().skip(1) {
                    if *w <= floor {
                        *w = 0.0;
                    }
                }
            }
            weights.retain(|&(_, w)| w > 0.0 && w.is_finite());
            let total: f64 = weights.iter().map(|&(_, w)| w).sum();
            ensure!(
                total > 0.0 && total.is_finite(),
                "invalid filtered probability mass"
            );
            for (_, w) in &mut weights {
                *w /= total;
            }
            Ok(weights)
        }
    }
}

struct CpuRejectionArgs<'a> {
    logits_rows: &'a [Vec<f32>],
    drafts: &'a [u32],
    sparse: Option<&'a SparseDraftProposal>,
    sample: RowSampleSpec,
    accept_uniforms: &'a [f32],
    bonus_uniform: f32,
}

fn verify_stochastic_cpu(args: CpuRejectionArgs<'_>) -> Result<(usize, u32)> {
    let k_eff = args.drafts.len();
    ensure!(
        args.logits_rows.len() == k_eff + 1 && args.accept_uniforms.len() >= k_eff,
        "CPU stochastic verify shape mismatch: {} rows, {} drafts, {} uniforms",
        args.logits_rows.len(),
        k_eff,
        args.accept_uniforms.len()
    );
    for t in 0..k_eff {
        let p_dist = target_row_distribution(&args.logits_rows[t], args.sample)?;
        let draft = args.drafts[t];
        let p_draft = p_dist
            .iter()
            .find_map(|&(tok, p)| (tok == draft).then_some(p))
            .unwrap_or(0.0);
        let q_row = args.sparse.filter(|sp| sp.drafts > t && sp.width > 0);
        let (q_sum, q_draft) = if let Some(sp) = q_row {
            let base = t
                .checked_mul(sp.width)
                .context("sparse proposal offset overflow")?;
            let end = base
                .checked_add(sp.width)
                .context("sparse proposal slice overflow")?;
            let ids = sp
                .token_ids
                .get(base..end)
                .context("sparse proposal token_ids truncated")?;
            let probs = sp
                .probs
                .get(base..end)
                .context("sparse proposal probs truncated")?;
            let sum: f64 = probs.iter().map(|&v| f64::from(v.max(0.0))).sum();
            let d_sum: f64 = ids
                .iter()
                .zip(probs)
                .filter(|&(&id, _)| id == draft)
                .map(|(_, &v)| f64::from(v.max(0.0)))
                .sum();
            (sum, if sum > 0.0 { d_sum / sum } else { 0.0 })
        } else {
            (1.0, 1.0)
        };
        let accept_prob = if q_draft > 0.0 {
            (p_draft / q_draft).min(1.0)
        } else {
            0.0
        };
        let u_acc = f64::from(args.accept_uniforms[t].clamp(0.0, MAX_STOCHASTIC_UNIFORM));
        if u_acc < accept_prob {
            continue;
        }
        let mut residual: Vec<(u32, f64)> = p_dist
            .iter()
            .filter_map(|&(tok, p_tok)| {
                let q_tok = if let Some(sp) = q_row {
                    if q_sum > 0.0 {
                        let base = t * sp.width;
                        let ids = sp.token_ids.get(base..base + sp.width)?;
                        let probs = sp.probs.get(base..base + sp.width)?;
                        let raw: f64 = ids
                            .iter()
                            .zip(probs)
                            .filter(|&(&id, _)| id == tok)
                            .map(|(_, &v)| f64::from(v.max(0.0)))
                            .sum();
                        raw / q_sum
                    } else {
                        0.0
                    }
                } else if tok == draft {
                    1.0
                } else {
                    0.0
                };
                let w = (p_tok - q_tok).max(0.0);
                (w > 0.0 && w.is_finite()).then_some((tok, w))
            })
            .collect();
        if residual.is_empty() {
            residual = p_dist;
        }
        residual.sort_by_key(|&(tok, _)| tok);
        let res_sum: f64 = residual.iter().map(|&(_, w)| w).sum();
        let target = f64::from(args.bonus_uniform.clamp(0.0, MAX_STOCHASTIC_UNIFORM)) * res_sum;
        let mut cum = 0.0f64;
        let mut picked = residual[0].0;
        for &(tok, w) in &residual {
            picked = tok;
            cum += w;
            if cum > target {
                break;
            }
        }
        return Ok((t, picked));
    }
    let bonus_spec = RowSampleSpec {
        kind: args.sample.kind,
        uniform_bits: args
            .bonus_uniform
            .clamp(0.0, MAX_STOCHASTIC_UNIFORM)
            .to_bits(),
        flush_uniform_bits: 0,
    };
    let cont = sample_row_cpu(&args.logits_rows[k_eff], bonus_spec)?;
    Ok((k_eff, cont))
}

fn apply_boosted_drafts<P: SpecDrafts>(
    slot: &Slot<impl Sized, P>,
    proposed: &mut Vec<u32>,
    sparse: &mut Option<SparseDraftProposal>,
    max_k: usize,
    stop_tokens: &[u32],
) {
    if !slot.tool_json.is_active() || max_k == 0 {
        return;
    }
    let before = proposed.clone();
    slot.tool_json.boost_drafts(proposed, max_k, stop_tokens);
    if let Some(sp) = sparse.as_mut() {
        let keep = sp.drafts.min(proposed.len());
        sp.token_ids.truncate(keep * sp.width);
        sp.probs.truncate(keep * sp.width);
        sp.drafts = keep;
        for idx in 0..keep {
            if before.get(idx).copied() != Some(proposed[idx]) && sp.width > 0 {
                let base = idx * sp.width;
                for col in 0..sp.width {
                    sp.token_ids[base + col] = if col == 0 { proposed[idx] } else { 0 };
                    sp.probs[base + col] = if col == 0 { 1.0 } else { 0.0 };
                }
            }
        }
    }
}

impl<M: PassModel> Glm5NextRunner<M> {
    pub fn new(
        model: M,
        cfg: RunnerConfig,
        rank: usize,
        tp_size: usize,
        gather: Option<AllGather>,
    ) -> Self {
        let (embed, head) = (model.spec().embed, model.spec().head);
        let (streams, hidden) = model.stream_shape();
        let gather = gather.map(Arc::new);
        let shard_gather = gather
            .as_ref()
            .map(|g| Arc::clone(g) as Arc<dyn MlaShardGather>);
        let prefix_cache = model.new_prefix_cache(
            &cfg,
            PrefixInit {
                rank,
                tp_size,
                gather: shard_gather,
            },
        );
        let idle = if cfg.serve.state_reuse.is_on() && model.state_ops().is_some() {
            IdlePolicy::for_pool(cfg.kv_tokens)
        } else {
            IdlePolicy::OFF
        };
        Self {
            model,
            cfg,
            think_policy: ThinkPolicy::default(),
            think_gears: HashMap::new(),
            tool_draft_vocab: None,
            declared_tools: HashMap::new(),
            prompt_samples: HashMap::new(),
            rank,
            tp_size,
            gather,
            stage: None,
            dynamic_link: None,
            vote_ring: None,
            stage_vote_ring: None,
            last_chunk_cached_tokens: 0,
            #[cfg(feature = "v100")]
            handoff_bridge: None,
            window: AckWindow::new(cfg.depth),
            ack_pending: false,
            prefetched: None,
            prefetched_multi: None,
            prefetched_single: None,
            states: StateBook::default(),
            resident: BTreeSet::new(),
            swapped: HashMap::new(),
            base_capacities: HashMap::new(),
            pool: StatePool::default(),
            policy: ReservePolicy::new(&cfg.serve),
            caps: Arc::new(LengthCaps::default()),
            lookahead: Lookahead::new(cfg.serve.lookahead.is_on(), cfg.depth),
            next_prefill_hint: None,
            warm_next: None,
            ledger: KvLedger::new(cfg.kv_tokens).with_idle(idle),
            prefix_cache,
            prefilling: HashSet::new(),
            slot_alloc_gen: 0,
            embed,
            head,
            streams,
            hidden,
            #[cfg(feature = "cuda")]
            topk_workspace: None,
            #[cfg(feature = "cuda")]
            sparse_rejection_workspace: std::sync::Mutex::new(None),
        }
    }

    pub fn model(&self) -> &M {
        &self.model
    }

    pub fn with_think_policy(mut self, policy: ThinkPolicy) -> Self {
        self.think_policy = policy;
        self
    }

    pub fn set_prompt_sample(&mut self, seq_id: usize, spec: RowSampleSpec) {
        self.prompt_samples.insert(seq_id, spec);
    }

    pub fn set_next_prefill_hint(&mut self, hint: Option<NextPrefillHint>) {
        self.next_prefill_hint = hint;
    }

    pub fn matches_next_prefill_hint(&self, seq_id: usize, len: usize, capacity: usize) -> bool {
        self.next_prefill_hint
            .as_ref()
            .is_some_and(|h| h.seq_id == seq_id && h.tokens.len() == len && h.capacity == capacity)
    }

    fn drop_warm_next(&mut self) {
        self.warm_next = None;
    }

    pub fn clear_prompt_sample(&mut self, seq_id: usize) {
        self.prompt_samples.remove(&seq_id);
    }

    pub fn has_prompt_sample(&self, seq_id: usize) -> bool {
        self.prompt_samples.contains_key(&seq_id)
            || self
                .states
                .get(seq_id)
                .is_some_and(|slot| slot.prompt_sample.is_some())
            || self
                .swapped
                .get(&seq_id)
                .is_some_and(|swapped| swapped.prompt_sample.is_some())
    }

    #[cfg_attr(not(feature = "v100"), allow(dead_code))]
    pub fn set_dynamic_link(&mut self, link: Option<Arc<dyn DynamicStageLink>>) {
        self.dynamic_link = link;
    }

    pub fn set_vote_ring(&mut self, ring: StageVoteRing) {
        self.vote_ring = Some(ring);
    }

    #[allow(dead_code)]
    pub fn has_stage_vote_ring(&self) -> bool {
        self.stage_vote_ring.is_some()
    }

    pub fn set_stage_vote_ring(&mut self, ring: StageVoteRing) {
        self.stage_vote_ring = Some(ring);
    }

    #[allow(dead_code)]
    pub fn with_stage_vote_ring(mut self, ring: StageVoteRing) -> Self {
        self.stage_vote_ring = Some(ring);
        self
    }

    #[allow(dead_code)]
    pub fn with_vote_ring(mut self, ring: StageVoteRing) -> Self {
        self.vote_ring = Some(ring);
        self
    }

    pub fn last_chunk_cached_tokens(&self) -> usize {
        self.last_chunk_cached_tokens
    }

    fn clear_all_graphs_and_scratchpads(&mut self) {
        let model = &self.model;
        self.states.for_each_live_mut(|slot| {
            model.clear_cache_graphs(&mut slot.state);
            model.on_spec_grown(&mut slot.spec);
        });
        self.model.clear_multi_verify_graphs();
        crate::v100::purge_all_v100_scratchpads(self.model.device());
    }

    pub fn clear_idle_states(&mut self) -> usize {
        self.flush_prefetched_single();
        self.ledger.clear_idle();
        let evicted = self.ledger.take_evicted();
        let count = evicted.len();
        self.pool.discard(evicted);
        let extra = self.pool.clear_idle();
        self.clear_all_graphs_and_scratchpads();
        let _ = trim_cuda_mempool(self.model.device(), 0);
        let _ = self.model.sync_active_slots(
            &mut self.prefix_cache,
            self.ledger.used(),
            self.states.live() + self.pool.len(),
        );
        count + extra
    }

    #[cfg(feature = "v100")]
    pub fn with_handoff_bridge(
        mut self,
        bridge: Option<Arc<crate::models::glm5_next::pp_scaled::StageHandoffBridge>>,
    ) -> Self {
        self.handoff_bridge = bridge;
        self
    }

    pub fn with_tool_draft_vocab(mut self, vocab: Arc<ToolDraftVocab>) -> Self {
        self.tool_draft_vocab = Some(vocab);
        self
    }

    pub fn register_sequence_tools(&mut self, seq_id: usize, tools: &[crate::Tool]) {
        if tools.is_empty() {
            return;
        }
        let Some(vocab) = self.tool_draft_vocab.as_deref() else {
            return;
        };
        self.declared_tools
            .entry(seq_id)
            .or_insert_with(|| Arc::new(PreTokenizedTools::new(tools, vocab)));
    }

    fn init_slot_think(
        &mut self,
        slot: &mut Slot<M::Cache, M::SpecState>,
        seq_id: usize,
        prompt_tokens: &[u32],
    ) {
        slot.think.init_prompt(self.think_policy, prompt_tokens);
        slot.adaptive_spec = AdaptiveSpecK::new(
            self.cfg.spec_k.min(DRAFTS),
            self.think_policy.adaptive_spec_k,
        );
        self.think_gears
            .insert(seq_id, spec_runner::ThinkGearState::new());
        slot.tool_json.init_prompt(
            self.tool_draft_vocab.clone(),
            self.declared_tools.get(&seq_id).cloned(),
            prompt_tokens,
        );
    }

    fn active_draft_budget(&self, slot: &Slot<M::Cache, M::SpecState>) -> usize {
        slot.adaptive_spec
            .active_k(slot.think.in_think())
            .min(self.cfg.spec_k)
            .clamp(1, DRAFTS)
    }

    fn sync_think_gear_event(gear: Option<&mut spec_runner::ThinkGearState>, ev: ThinkEvent) {
        let Some(gear) = gear else {
            return;
        };
        match ev {
            ThinkEvent::EnteredThink => gear.on_enter_think(),
            ThinkEvent::ExitedThink | ThinkEvent::TrippedClose => gear.on_exit_think(),
            ThinkEvent::None => {}
        }
    }

    pub(super) fn catch_up_slot_committed(
        think_gears: &mut HashMap<usize, spec_runner::ThinkGearState>,
        seq_id: usize,
        slot: &mut Slot<M::Cache, M::SpecState>,
    ) {
        let mut gear = think_gears.get_mut(&seq_id);
        slot.catch_up_committed_with(|ev| {
            Self::sync_think_gear_event(gear.as_deref_mut(), ev);
        });
    }

    pub(super) fn catch_up_slot_with_current(
        think_gears: &mut HashMap<usize, spec_runner::ThinkGearState>,
        seq_id: usize,
        slot: &mut Slot<M::Cache, M::SpecState>,
        current_token: u32,
    ) {
        let mut gear = think_gears.get_mut(&seq_id);
        slot.catch_up_with_current_with(current_token, |ev| {
            Self::sync_think_gear_event(gear.as_deref_mut(), ev);
        });
    }

    pub(super) fn observe_slot_token_gear(
        slot: &mut Slot<M::Cache, M::SpecState>,
        gear: &mut spec_runner::ThinkGearState,
        token: u32,
        greedy: bool,
    ) -> u32 {
        let (out, ev) = slot.think.observe_emitted(token, greedy);
        match ev {
            ThinkEvent::EnteredThink => {
                slot.adaptive_spec.on_enter_think();
                gear.on_enter_think();
            }
            ThinkEvent::ExitedThink | ThinkEvent::TrippedClose => {
                slot.adaptive_spec.on_exit_think();
                gear.on_exit_think();
            }
            ThinkEvent::None => {}
        }
        slot.tool_json.observe_emitted(out);
        out
    }

    pub(super) fn observe_seq_token(
        &mut self,
        seq_id: usize,
        slot: &mut Slot<M::Cache, M::SpecState>,
        token: u32,
        greedy: bool,
    ) -> u32 {
        let gear = self.think_gears.entry(seq_id).or_default();
        Self::observe_slot_token_gear(slot, gear, token, greedy)
    }

    fn observe_seq_row_output(
        &mut self,
        seq_id: usize,
        slot: &mut Slot<M::Cache, M::SpecState>,
        output: Option<RowOutput>,
        greedy: bool,
    ) -> Option<RowOutput> {
        match output {
            Some(RowOutput::Token(tok)) => Some(RowOutput::Token(
                self.observe_seq_token(seq_id, slot, tok, greedy),
            )),
            other => other,
        }
    }

    #[cfg(test)]
    pub fn prefix_cache(&self) -> &M::PrefixCache {
        &self.prefix_cache
    }

    pub fn stage(&self) -> Option<&StageRuntime> {
        self.stage.as_deref()
    }

    pub fn attach_stage(&mut self, runtime: StageRuntime) -> Result<()> {
        let spec = self.model.spec();
        let stage = runtime.stage();
        ensure!(
            runtime.layers() == spec.layers
                && spec.embed == stage.is_first()
                && spec.head == stage.is_last(),
            "the pipeline gives this stage layers {:?} but the model loaded {:?}",
            runtime.layers(),
            spec.layers
        );
        self.stage = Some(Arc::new(runtime));
        Ok(())
    }

    fn is_unflushed_prefetched(&self, seq_id: usize) -> bool {
        self.prefetched.as_ref().is_some_and(|entries| {
            entries
                .iter()
                .any(|entry| entry.seq_id == seq_id && !entry.released)
        }) || self.is_unflushed_prefetched_multi(seq_id)
            || self
                .prefetched_single
                .as_ref()
                .is_some_and(|pf| pf.seq_id == seq_id)
    }

    fn is_prefetched_row(&self, row: &StepRow) -> bool {
        row.tokens.len() == 1
            && self.prefetched.as_ref().is_some_and(|entries| {
                entries.iter().any(|entry| {
                    entry.seq_id == row.seq_id
                        && !entry.released
                        && entry.input_token == row.tokens[0]
                })
            })
    }

    /// A finished sequence's state goes to the idle pool when the ledger keeps it, with its decode graphs.
    pub fn release(&mut self, seq_ids: &[usize]) {
        self.drop_lookahead(seq_ids);
        self.drop_evicted();
        if self
            .warm_next
            .as_ref()
            .is_some_and(|warm| seq_ids.contains(&warm.seq_id))
        {
            self.drop_warm_next();
        }
        if self
            .next_prefill_hint
            .as_ref()
            .is_some_and(|hint| seq_ids.contains(&hint.seq_id))
        {
            self.next_prefill_hint = None;
        }
        let mut prefetched_ids = HashSet::new();
        if let Some(entries) = &mut self.prefetched {
            for entry in entries {
                if seq_ids.contains(&entry.seq_id) {
                    entry.released = true;
                    prefetched_ids.insert(entry.seq_id);
                }
            }
        }
        self.invalidate_prefetched_multi(seq_ids, &mut prefetched_ids);
        self.discard_prefetched_single_for(seq_ids);
        for &seq_id in seq_ids {
            self.resident.remove(&seq_id);
            self.base_capacities.remove(&seq_id);
            self.declared_tools.remove(&seq_id);
            self.prompt_samples.remove(&seq_id);
            self.think_gears.remove(&seq_id);
            self.drop_swapped_if_present(seq_id);
        }
        let (model, prefix_cache) = (&self.model, &mut self.prefix_cache);
        let (ledger, pool) = (&mut self.ledger, &mut self.pool);
        for &seq_id in seq_ids {
            let skip_save = prefetched_ids.contains(&seq_id);
            self.states.release_with(&[seq_id], |mut slot| {
                // Unflushed prefetched slots are one position ahead on stage 0; dirty slots hold partial layer updates.
                if !skip_save
                    && !slot.dirty
                    && !slot.tokens.is_empty()
                    && M::seqlen(&slot.state) == slot.tokens.len()
                {
                    let _ = model.save_checkpoint(
                        prefix_cache,
                        &slot.state,
                        CheckpointView {
                            tokens: &slot.tokens,
                            exact_logits: None,
                            has_exact_logits: false,
                        },
                    );
                }
                if !slot.dirty && !slot.non_recyclable {
                    if let Some(idle) = ledger.park(seq_id) {
                        model.clear_cache_graphs(&mut slot.state);
                        model.on_spec_recycled(&mut slot.spec);
                        pool.put(idle, (slot.state, slot.spec));
                    }
                }
            });
        }
        self.ledger.release(seq_ids);
        self.drop_evicted();
        self.caps.forget(seq_ids);
        for id in seq_ids {
            self.prefilling.remove(id);
        }
        let _ = self.model.sync_active_slots(
            &mut self.prefix_cache,
            self.ledger.used(),
            self.states.live() + self.pool.len(),
        );
        if self.states.live() == 0 && self.swapped.is_empty() && self.prefilling.is_empty() {
            let tight_device = self
                .model
                .available_device_bytes()
                .is_some_and(|avail| avail < IDLE_GRAPH_TRIM_FREE_BYTES);
            let tight_pass = self
                .model
                .available_pass_bytes()
                .is_some_and(|avail| avail < PREFILL_END_TRIM_FREE_BYTES);
            if tight_device || tight_pass {
                // Drop idle shared graphs first so live_cuda_graph_count reaches 0 and mempool trim runs.
                self.clear_all_graphs_and_scratchpads();
                trim_cuda_mempool(self.model.device(), 0);
            }
            self.model.reset_graph_capture_cooldown();
        }
    }

    pub fn can_step_completion_sequence(&self, seq_id: usize) -> bool {
        let Some(swapped) = self.swapped.get(&seq_id) else {
            return true;
        };
        let prefilling_pinned: usize = self
            .prefilling
            .iter()
            .filter(|&&id| id != seq_id)
            .filter_map(|&id| self.ledger.reservation(id).map(|(cap, _)| cap))
            .sum();
        swapped.capacity.saturating_add(prefilling_pinned) <= self.ledger.budget()
    }

    pub fn probe_cluster_vram_health(&self) -> Result<Option<crate::pipeline::ClusterVramHealth>> {
        #[cfg(not(feature = "cuda"))]
        {
            Ok(None)
        }
        #[cfg(feature = "cuda")]
        {
            let device = self.model.device();
            if !device.is_cuda() {
                return Ok(None);
            }
            let (local_avail, local_cached, local_reserved) =
                match crate::MemoryUsage.query_cuda_allocator(device)? {
                    Some(snapshot) => {
                        let (async_cached, async_reserved) =
                            snapshot.async_pool.map_or((0, 0), |pool| {
                                (pool.current.cached(), pool.current.reserved)
                            });
                        let (graph_cached, graph_reserved) =
                            snapshot.graph_pool.map_or((0, 0), |pool| {
                                (pool.reserved.saturating_sub(pool.used), pool.reserved)
                            });
                        (
                            snapshot.available,
                            async_cached.saturating_add(graph_cached),
                            async_reserved.saturating_add(graph_reserved),
                        )
                    }
                    None => (crate::MemoryUsage.query(device)?.available(), 0, 0),
                };
            let min_available_bytes = self.vote_min_usize(local_avail)?;
            let max_pool_cached_bytes = self.vote_max_usize(local_cached)?;
            let max_pool_reserved_bytes = self.vote_max_usize(local_reserved)?;
            let max_live_states = self.vote_max_usize(self.states.live())?;
            Ok(Some(crate::pipeline::ClusterVramHealth {
                min_available_bytes,
                max_pool_cached_bytes,
                max_pool_reserved_bytes,
                max_live_states,
            }))
        }
    }

    pub fn wash_idle_memory(&mut self) -> Result<crate::pipeline::ClusterWashReport> {
        self.flush_prefetched()?;
        self.drop_warm_next();
        self.next_prefill_hint = None;
        let mut orphans: Vec<usize> = self
            .resident
            .iter()
            .copied()
            .chain(self.swapped.keys().copied())
            .collect();
        orphans.sort_unstable();
        orphans.dedup();
        if !orphans.is_empty() {
            tracing::error!(
                target: "dsv41_memory",
                rank = self.rank,
                ?orphans,
                "GLM-5.3 idle wash reaped orphan live states"
            );
            self.release(&orphans);
        }
        let demoted_l1_blocks = self.model.evict_all_prefix_gpu(&mut self.prefix_cache);
        let cleared_free_states = self.clear_idle_states();
        self.model.reset_graph_capture_cooldown();
        let pool_trimmed = trim_cuda_mempool(self.model.device(), 0);
        #[cfg(feature = "cuda")]
        if !pool_trimmed {
            let live = crate::pipeline::cuda_graph::live_cuda_graph_count(self.model.device());
            if live > 0 {
                tracing::warn!(
                    target: "dsv41_memory",
                    rank = self.rank,
                    live_cuda_graphs = live,
                    "GLM-5.3 idle wash skipped pool trim while CUDA graphs remained live"
                );
            }
        }
        let health_after = self.probe_cluster_vram_health()?;
        Ok(crate::pipeline::ClusterWashReport {
            cleared_free_states,
            reaped_orphan_states: orphans.len(),
            demoted_l1_blocks,
            pool_trimmed,
            health_after,
        })
    }

    pub fn reclaim_shared_graphs(&self) -> usize {
        #[cfg(feature = "cuda")]
        {
            let device = self.model.device();
            if !device.is_cuda() {
                return 0;
            }
            let before = crate::pipeline::cuda_graph::live_cuda_graph_count(device);
            self.model.clear_multi_verify_graphs();
            crate::v100::purge_all_v100_scratchpads(device);
            let _ = trim_cuda_mempool(device, 0);
            let after = crate::pipeline::cuda_graph::live_cuda_graph_count(device);
            before.saturating_sub(after)
        }
        #[cfg(not(feature = "cuda"))]
        {
            0
        }
    }

    pub fn estimate_request_vram(
        &self,
        prompt_tokens_est: usize,
        max_gen_tokens: usize,
        n_choices: usize,
        max_seq_len: usize,
        bytes_per_position: usize,
    ) -> crate::pipeline::VramAdmissionEstimate {
        let capacity = self
            .policy
            .initial(prompt_tokens_est, max_gen_tokens, max_seq_len);
        let persistent_kv_bytes = capacity
            .saturating_mul(bytes_per_position)
            .saturating_add(ADMISSION_SLOT_FIXED_OVERHEAD_BYTES)
            .saturating_mul(n_choices.max(1));
        let transient_prefill_bytes = self.model.pass_cost_bytes(ADMISSION_MIN_PREFILL_CHUNK);
        crate::pipeline::VramAdmissionEstimate {
            persistent_kv_bytes,
            transient_prefill_bytes,
        }
    }

    #[cfg(test)]
    pub fn live_states(&self) -> usize {
        self.states.live()
    }

    #[cfg(test)]
    pub fn swapped_states(&self) -> usize {
        self.swapped.len()
    }

    #[cfg(test)]
    pub fn has_live_sequence(&self, seq_id: usize) -> bool {
        self.states.contains(seq_id) || self.swapped.contains_key(&seq_id)
    }

    #[cfg(test)]
    pub fn idle_states(&self) -> usize {
        self.pool.len()
    }

    /// Positions that hold device memory: live reservations and idle states.
    #[cfg(test)]
    pub fn used_positions(&self) -> usize {
        self.ledger.used()
    }

    #[cfg(test)]
    pub fn capacity_of(&self, seq_id: usize) -> Option<usize> {
        self.states
            .get(seq_id)
            .map(|slot| slot.capacity)
            .or_else(|| self.swapped.get(&seq_id).map(|slot| slot.capacity))
    }

    /// How the states of this runner's sequences are sized; whoever builds its rows and chunks reserves by it.
    pub fn reserve_policy(&self) -> ReservePolicy {
        self.policy
    }

    /// The sequences this runner ends by length, for the input processor to tell the engine's sequences.
    pub fn length_caps(&self) -> Arc<LengthCaps> {
        Arc::clone(&self.caps)
    }

    // Frees the idle states the ledger evicted; nothing is allocated before this ran.
    fn drop_evicted(&mut self) {
        self.pool.discard(self.ledger.take_evicted());
    }

    fn can_swap(&self) -> bool {
        self.cfg.ram_cache_mib > 0 && self.model.can_hibernate(&self.prefix_cache)
    }

    fn drop_swapped_if_present(&mut self, seq_id: usize) {
        if let Some(swapped) = self.swapped.remove(&seq_id) {
            self.model
                .drop_hibernated_slot(&mut self.prefix_cache, swapped.hibernated);
        }
    }

    fn live_reserved_positions(&self, extra_ids: &[usize]) -> usize {
        let mut seen = HashSet::new();
        let mut total = 0usize;
        for id in self
            .resident
            .iter()
            .copied()
            .chain(self.prefilling.iter().copied())
            .chain(extra_ids.iter().copied())
        {
            if seen.insert(id) {
                total += self.ledger.reservation(id).map_or(0, |(cap, _)| cap);
            }
        }
        total
    }

    // Descending seq_id order preempts newest sequences first across every rank and stage without control IPC.
    fn eligible_victims(&self, protected_ids: &[usize]) -> Vec<usize> {
        let candidate_id = self.lookahead.candidate().map(|c| c.seq_id);
        let unheld_id = self.lookahead.unheld().map(|c| c.seq_id);
        self.resident
            .iter()
            .rev()
            .copied()
            .filter(|&id| {
                !protected_ids.contains(&id)
                    && !self.prefilling.contains(&id)
                    && candidate_id != Some(id)
                    && unheld_id != Some(id)
                    && !self.is_unflushed_prefetched(id)
                    && self.states.get(id).is_some()
            })
            .collect()
    }

    fn can_admit_after_victims(
        &self,
        seq_id: usize,
        capacity: usize,
        protected_ids: &[usize],
        victims: &[usize],
    ) -> bool {
        let total = self.live_reserved_positions(protected_ids);
        let current = self.ledger.reservation(seq_id).map_or(0, |(cap, _)| cap);
        let freeable: usize = victims
            .iter()
            .filter_map(|&id| self.ledger.reservation(id).map(|(cap, _)| cap))
            .sum();
        total.saturating_sub(current).saturating_sub(freeable) + capacity <= self.ledger.budget()
    }

    fn can_grow_after_victims(
        &self,
        seq_id: usize,
        request: GrowRequest,
        protected_ids: &[usize],
        victims: &[usize],
    ) -> bool {
        let Some((held_cap, _)) = self.ledger.reservation(seq_id) else {
            return false;
        };
        let wanted = request.target.saturating_sub(held_cap);
        if wanted == 0 {
            return false;
        }
        let total = self.live_reserved_positions(protected_ids);
        let freeable: usize = victims
            .iter()
            .filter_map(|&id| self.ledger.reservation(id).map(|(cap, _)| cap))
            .sum();
        let total_after = total.saturating_sub(freeable);
        let moving = held_cap.div_ceil(request.share.get());
        let room = self
            .ledger
            .budget()
            .saturating_sub(total_after)
            .saturating_sub(moving);
        let gain = if wanted <= room {
            wanted
        } else {
            room / request.quantum * request.quantum
        };
        gain > 0
    }

    fn visuals_to_device(
        visuals: Option<VisualPromptEmbeds>,
        device: &Device,
    ) -> Result<Option<VisualPromptEmbeds>> {
        let Some(vis) = visuals else {
            return Ok(None);
        };
        let spans = vis
            .spans
            .into_iter()
            .map(|(range, tensor)| Ok((range, tensor.to_device(device)?)))
            .collect::<Result<Vec<_>>>()?;
        Ok(Some(VisualPromptEmbeds { spans }))
    }

    fn copy_visuals_to_device(
        visuals: Option<&VisualPromptEmbeds>,
        device: &Device,
    ) -> Result<Option<VisualPromptEmbeds>> {
        let Some(vis) = visuals else {
            return Ok(None);
        };
        let spans = vis
            .spans
            .iter()
            .map(|(range, tensor)| Ok((range.clone(), tensor.to_device(device)?)))
            .collect::<Result<Vec<_>>>()?;
        Ok(Some(VisualPromptEmbeds { spans }))
    }

    fn hibernate_victim(&mut self, victim_id: usize) -> Result<()> {
        self.drop_warm_next();
        let slot = self.states.checkout(victim_id)?;
        let staged = self
            .model
            .hibernate_slot(&mut self.prefix_cache, &slot.state)
            .and_then(|hib| {
                // Copy visuals to CPU without dropping GPU visuals so rollback cannot lose them on OOM.
                match Self::copy_visuals_to_device(slot.visuals.as_ref(), &Device::Cpu) {
                    Ok(vis) => Ok((hib, vis)),
                    Err(err) => {
                        self.model.drop_hibernated_slot(&mut self.prefix_cache, hib);
                        Err(err)
                    }
                }
            });
        let (hibernated_opt, local_err) = match staged {
            Ok(pair) => (Some(pair), None),
            Err(err) => (None, Some(err)),
        };
        if let Err(err) = self.vote_or_collect_diag(victim_id, "glm5_hibernate_victim", local_err) {
            if let Some((hib, _vis)) = hibernated_opt {
                self.model.drop_hibernated_slot(&mut self.prefix_cache, hib);
            }
            self.states.put_back(victim_id, slot);
            return Err(err);
        }
        let (hibernated, visuals) = hibernated_opt.expect("vote_or_collect_diag verified Ok");
        self.resident.remove(&victim_id);
        if self.rank == 0 {
            tracing::debug!(
                seq = victim_id,
                capacity = slot.capacity,
                seqlen = M::PrefixCache::hibernated_seqlen(&hibernated),
                slot_bytes = M::PrefixCache::hibernated_host_bytes(&hibernated),
                swap_bytes = self.prefix_cache.swap_host_bytes(),
                "GLM-5.3 state swapped out"
            );
        }
        let Slot {
            capacity,
            verified_chunk_rows: _,
            verified_alloc_gen: _,
            mut state,
            mut spec,
            tokens,
            cached_token,
            prompt_sample,
            speculate_prefill,
            image_spans,
            visuals: _,
            think,
            adaptive_spec,
            tool_json,
            dirty,
            non_recyclable,
        } = slot;
        if !dirty && !non_recyclable {
            if let Some(idle) = self.ledger.park(victim_id) {
                self.model.clear_cache_graphs(&mut state);
                self.model.on_spec_recycled(&mut spec);
                self.pool.put(idle, (state, spec));
            }
        }
        self.ledger.release(&[victim_id]);
        self.drop_evicted();
        let think_gear = self
            .think_gears
            .remove(&victim_id)
            .unwrap_or_else(spec_runner::ThinkGearState::new);
        self.swapped.insert(
            victim_id,
            SwappedSlot {
                hibernated,
                capacity,
                tokens,
                cached_token,
                prompt_sample,
                speculate_prefill,
                image_spans,
                visuals,
                think,
                adaptive_spec,
                think_gear,
                tool_json,
            },
        );
        if let Err(err) = self.model.sync_active_slots(
            &mut self.prefix_cache,
            self.ledger.used(),
            self.states.live() + self.pool.len(),
        ) {
            tracing::warn!(
                seq = victim_id,
                "hibernate sync_active_slots skipped: {err:#}"
            );
        }
        Ok(())
    }

    fn try_admit_with_swap(
        &mut self,
        seq_id: usize,
        capacity: usize,
        protected_ids: &[usize],
    ) -> Result<Admission> {
        if self.ledger.admit(seq_id, capacity) == Admission::Granted {
            self.drop_evicted();
            return Ok(Admission::Granted);
        }
        if !self.can_swap() {
            return Ok(Admission::Wait);
        }
        let victims = self.eligible_victims(protected_ids);
        if !self.can_admit_after_victims(seq_id, capacity, protected_ids, &victims) {
            return Ok(Admission::Wait);
        }
        for victim_id in victims {
            self.hibernate_victim(victim_id)?;
            if self.ledger.admit(seq_id, capacity) == Admission::Granted {
                self.drop_evicted();
                return Ok(Admission::Granted);
            }
        }
        Ok(Admission::Wait)
    }

    fn try_grow_with_swap(
        &mut self,
        seq_id: usize,
        request: GrowRequest,
        protected_ids: &[usize],
    ) -> Result<Growth> {
        let victims = self.eligible_victims(protected_ids);
        if !self.can_grow_after_victims(seq_id, request, protected_ids, &victims) {
            return Ok(Growth::Full);
        }
        for victim_id in victims {
            self.hibernate_victim(victim_id)?;
            let growth = self.ledger.grow(seq_id, request);
            if matches!(growth, Growth::Grown { .. }) {
                return Ok(growth);
            }
        }
        Ok(Growth::Full)
    }

    fn claim_or_build_state(
        &mut self,
        seq_id: usize,
        capacity: usize,
    ) -> Result<(M::Cache, M::SpecState)> {
        self.drop_evicted();
        let claimed = self
            .ledger
            .take_claim(seq_id)
            .and_then(|idle| self.pool.take(idle));
        if claimed.is_none()
            && !self.pool.is_empty()
            && capacity >= LARGE_PROMPT_CLEAR_IDLE_TOKENS
            && self.model.device().is_cuda()
        {
            self.clear_idle_states();
        }
        let replacing = usize::from(self.states.get(seq_id).is_some());
        self.model.sync_active_slots(
            &mut self.prefix_cache,
            self.ledger.used(),
            self.states.live() - replacing + 1 + self.pool.len(),
        )?;
        match (claimed, self.model.state_ops()) {
            (Some((mut state, mut spec)), Some(ops)) => {
                ops.recycle(&mut state)?;
                self.model.on_spec_recycled(&mut spec);
                if self.rank == 0 {
                    tracing::debug!(seq = seq_id, capacity, "GLM-5.3 state reused");
                }
                Ok((state, spec))
            }
            _ => Ok((
                self.model.new_cache(capacity, self.cfg.kv)?,
                self.model.new_spec_state()?,
            )),
        }
    }

    fn vote_all_ok(&self, local_ok: bool) -> Result<bool> {
        let val = if local_ok { VOTE_OK } else { VOTE_FAIL };
        match &self.vote_ring {
            Some(ring) => Ok(ring.vote_min(val)? == VOTE_OK),
            None => Ok(local_ok),
        }
    }

    fn stage_vote_all_ok(&self, local_ok: bool) -> Result<bool> {
        let ring = self.stage_vote_ring.as_ref().or_else(|| {
            self.stage
                .is_none()
                .then_some(self.vote_ring.as_ref())
                .flatten()
        });
        let val = if local_ok { VOTE_OK } else { VOTE_FAIL };
        match ring {
            Some(ring) => Ok(ring.vote_min(val)? == VOTE_OK),
            None => Ok(local_ok),
        }
    }

    fn vote_min_usize(&self, local: usize) -> Result<usize> {
        match &self.vote_ring {
            Some(ring) => Ok(usize::try_from(ring.vote_min(local as u64)?)?),
            None => Ok(local),
        }
    }

    #[cfg(feature = "cuda")]
    fn vote_max_usize(&self, local: usize) -> Result<usize> {
        let inv = u64::MAX.saturating_sub(local as u64);
        match &self.vote_ring {
            Some(ring) => Ok(usize::try_from(
                u64::MAX.saturating_sub(ring.vote_min(inv)?),
            )?),
            None => Ok(local),
        }
    }

    fn vote_or_collect_diag(
        &self,
        seq_id: usize,
        site: &str,
        local_err: Option<anyhow::Error>,
    ) -> Result<()> {
        let local_healthy = cuda_context_is_healthy()
            && local_err
                .as_ref()
                .is_none_or(|e| !is_sticky_device_rendered(&format!("{e:#}")));
        let all_healthy = self.vote_all_ok(local_healthy)?;
        let all_ok = self.vote_all_ok(local_err.is_none())?;
        if all_ok {
            return Ok(());
        }
        let local_rendered = local_err.map(|e| format!("{site} seq={seq_id}: {e:#}"));
        if let Some(msg) = &local_rendered {
            if let Some(ring) = &self.vote_ring {
                ring.publish_diag(msg);
            }
        }
        let _ = self.vote_all_ok(true)?;
        let diag = self
            .vote_ring
            .as_ref()
            .and_then(|r| r.first_diag())
            .or(local_rendered)
            .unwrap_or_else(|| format!("{site} seq={seq_id} failed on a peer rank"));
        if !all_healthy {
            bail!("{diag}");
        }
        Err(tag_lockstep_aborted(anyhow::anyhow!("{diag}")))
    }

    fn has_free_headroom(&self, need_bytes: usize) -> bool {
        self.model
            .available_device_bytes()
            .is_none_or(|avail| avail >= need_bytes)
    }

    fn has_pass_headroom(&self, need_bytes: usize) -> bool {
        self.model
            .available_pass_bytes()
            .is_none_or(|avail| avail >= need_bytes)
    }

    fn max_fitting_chunk_rows(&self, rem: usize, initial_step: usize) -> usize {
        let first_need = self
            .model
            .pass_cost_bytes(initial_step)
            .saturating_add(PREFLIGHT_SAFETY_MARGIN_BYTES);
        if self.has_pass_headroom(first_need) {
            return initial_step;
        }
        for tier in PREFLIGHT_SHRINK_TIERS {
            if tier >= initial_step {
                continue;
            }
            let cand = rem.min(tier);
            if cand == 0 {
                continue;
            }
            let need = self
                .model
                .pass_cost_bytes(cand)
                .saturating_add(PREFLIGHT_SAFETY_MARGIN_BYTES);
            if self.has_pass_headroom(need) {
                return cand;
            }
        }
        0
    }

    fn oldest_hibernatable_victim(&self, protected_ids: &[usize]) -> Option<usize> {
        if !self.can_swap() {
            return None;
        }
        let candidate_id = self.lookahead.candidate().map(|c| c.seq_id);
        let unheld_id = self.lookahead.unheld().map(|c| c.seq_id);
        self.resident.iter().copied().find(|&id| {
            !protected_ids.contains(&id)
                && !self.prefilling.contains(&id)
                && candidate_id != Some(id)
                && unheld_id != Some(id)
                && !self.is_unflushed_prefetched(id)
                && self.states.get(id).is_some()
        })
    }

    fn format_lockstep_abort_diag(
        &self,
        seq_id: usize,
        site: &str,
        req_bytes: usize,
        local_failed: bool,
        local_err: Option<anyhow::Error>,
    ) -> Result<anyhow::Error> {
        let local_healthy = cuda_context_is_healthy()
            && local_err
                .as_ref()
                .is_none_or(|e| !is_sticky_device_rendered(&format!("{e:#}")));
        let all_healthy = self.vote_all_ok(local_healthy)?;
        let local_non_oom = local_err.as_ref().is_some_and(|e| !is_anyhow_cuda_oom(e));
        let all_oom = self.vote_all_ok(!local_non_oom)?;
        let mut local_msg = None;
        if local_failed {
            let msg = match local_err {
                Some(err) if !all_oom => format!("{err:#}"),
                Some(err) => enrich_cuda_oom(
                    anyhow_to_candle_error(err),
                    site,
                    req_bytes,
                    self.model.device(),
                )
                .to_string(),
                None => enrich_cuda_oom(
                    candle_core::Error::Msg(format!(
                        "CUDA_ERROR_OUT_OF_MEMORY: insufficient free VRAM for sequence {seq_id}"
                    )),
                    site,
                    req_bytes,
                    self.model.device(),
                )
                .to_string(),
            };
            if let Some(ring) = &self.vote_ring {
                ring.publish_diag(&msg);
            }
            local_msg = Some(msg);
        }
        let _ = self.vote_all_ok(true)?;
        let mut diag = self
            .vote_ring
            .as_ref()
            .and_then(|r| r.first_diag())
            .or(local_msg)
            .unwrap_or_else(|| {
                format!(
                    "{RECOVERABLE_OOM_TAG} site={site} seq={seq_id}: insufficient device memory"
                )
            });
        if all_oom && !diag.contains(RECOVERABLE_OOM_TAG) {
            diag = format!("{RECOVERABLE_OOM_TAG} {diag}");
        }
        if all_healthy && !diag.contains(LOCKSTEP_ABORTED_TAG) && !is_sticky_device_rendered(&diag)
        {
            diag = format!("{LOCKSTEP_ABORTED_TAG} {diag}");
        }
        Ok(anyhow::anyhow!("{diag}"))
    }

    fn abort_sequence_lockstep(&mut self, seq_id: usize) -> Result<()> {
        if let Err(err) = self.flush_prefetched() {
            if self.should_stop_group(&err, true) {
                stop_group(&format!(
                    "flushing prefetched state failed during lockstep abort: {err:#}"
                ));
            }
            return Err(err);
        }
        if let Err(err) = self.finish_zero_pass_step() {
            if self.should_stop_group(&err, true) {
                stop_group(&format!(
                    "finishing zero-pass step failed during lockstep abort: {err:#}"
                ));
            }
            return Err(err);
        }
        self.lookahead.forget(&[seq_id]);
        self.drop_warm_next();
        if self
            .next_prefill_hint
            .as_ref()
            .is_some_and(|hint| hint.seq_id == seq_id)
        {
            self.next_prefill_hint = None;
        }
        self.resident.remove(&seq_id);
        self.prefilling.remove(&seq_id);
        self.base_capacities.remove(&seq_id);
        self.declared_tools.remove(&seq_id);
        self.prompt_samples.remove(&seq_id);
        self.think_gears.remove(&seq_id);
        self.drop_swapped_if_present(seq_id);
        self.states.release_with(&[seq_id], |slot| {
            drop(slot);
        });
        self.ledger.release(&[seq_id]);
        self.drop_evicted();
        self.caps.forget(&[seq_id]);
        let _ = self.model.sync_active_slots(
            &mut self.prefix_cache,
            self.ledger.used(),
            self.states.live() + self.pool.len(),
        );
        trim_cuda_mempool(self.model.device(), 0);
        Ok(())
    }

    fn should_stop_group(&self, error: &anyhow::Error, mid_pass: bool) -> bool {
        if self.stage.is_none() && self.tp_size <= 1 {
            return false;
        }
        let rendered = format!("{error:#}");
        if !cuda_context_is_healthy()
            || is_sticky_device_rendered(&rendered)
            || is_transport_fault_rendered(&rendered)
        {
            return true;
        }
        if rendered.contains(LOCKSTEP_ABORTED_TAG) {
            return false;
        }
        if is_recoverable_oom_rendered(&rendered) && rendered.contains(RECOVERABLE_OOM_TAG) {
            return false;
        }
        mid_pass
    }

    fn ensure_state_and_spec_capacity(
        &self,
        state: &mut M::Cache,
        spec: &mut M::SpecState,
        capacity: usize,
    ) -> Result<()> {
        self.model.ensure_slot_capacity(state, capacity)?;
        self.model.ensure_spec_capacity(spec)
    }

    fn ensure_lookup_and_spec_capacity(
        &self,
        salted: &[u32],
        slot: &mut Slot<M::Cache, M::SpecState>,
    ) -> Result<usize> {
        let hit = self.model.ensure_prefix_lookup_capacity(
            &self.prefix_cache,
            salted,
            slot.capacity,
            &mut slot.state,
        )?;
        self.model.ensure_spec_capacity(&mut slot.spec)?;
        Ok(hit)
    }

    fn preflight_lookup_slot(
        &mut self,
        seq_id: usize,
        salted: &[u32],
        slot: &mut Slot<M::Cache, M::SpecState>,
        protected_ids: &[usize],
    ) -> Result<bool> {
        let mut hit_res = self.ensure_lookup_and_spec_capacity(salted, slot);
        let mut local_ok = hit_res.is_ok() && self.has_free_headroom(PREFLIGHT_SAFETY_MARGIN_BYTES);
        if self.vote_all_ok(local_ok)? {
            let hit = hit_res.unwrap_or(0);
            let min_hit = self.vote_min_usize(hit)?;
            return Ok(min_hit > 0 && self.vote_all_ok(hit == min_hit)?);
        }

        self.drop_warm_next();
        self.model.evict_all_prefix_gpu(&mut self.prefix_cache);
        self.model.clear_cache_graphs(&mut slot.state);
        self.model.on_spec_grown(&mut slot.spec);
        self.clear_idle_states();
        let _ = trim_cuda_mempool(self.model.device(), 0);
        hit_res = self.ensure_lookup_and_spec_capacity(salted, slot);
        local_ok = hit_res.is_ok() && self.has_free_headroom(PREFLIGHT_SAFETY_MARGIN_BYTES);
        if self.vote_all_ok(local_ok)? {
            let hit = hit_res.unwrap_or(0);
            let min_hit = self.vote_min_usize(hit)?;
            return Ok(min_hit > 0 && self.vote_all_ok(hit == min_hit)?);
        }

        loop {
            let local_victim = self
                .oldest_hibernatable_victim(protected_ids)
                .map_or(0, |id| id.saturating_add(1));
            let min_v = self.vote_min_usize(local_victim)?;
            if min_v == 0 || !self.vote_all_ok(local_victim == min_v)? {
                break;
            }
            if let Err(err) = self.hibernate_victim(min_v - 1) {
                if format!("{err:#}").contains(LOCKSTEP_ABORTED_TAG) {
                    break;
                }
                return Err(err);
            }
            self.clear_idle_states();
            trim_cuda_mempool(self.model.device(), 0);
            hit_res = self.ensure_lookup_and_spec_capacity(salted, slot);
            local_ok = hit_res.is_ok() && self.has_free_headroom(PREFLIGHT_SAFETY_MARGIN_BYTES);
            if self.vote_all_ok(local_ok)? {
                let hit = hit_res.unwrap_or(0);
                let min_hit = self.vote_min_usize(hit)?;
                return Ok(min_hit > 0 && self.vote_all_ok(hit == min_hit)?);
            }
        }

        Err(self.format_lockstep_abort_diag(
            seq_id,
            "glm5_preflight_lookup",
            PREFLIGHT_SAFETY_MARGIN_BYTES,
            !local_ok,
            hit_res.err(),
        )?)
    }

    fn preflight_slot_restore(
        &mut self,
        seq_id: usize,
        state: &mut M::Cache,
        spec: &mut M::SpecState,
        capacity: usize,
        protected_ids: &[usize],
    ) -> Result<()> {
        let mut cap_err = self
            .ensure_state_and_spec_capacity(state, spec, capacity)
            .err();
        let mut local_ok =
            cap_err.is_none() && self.has_free_headroom(PREFLIGHT_SAFETY_MARGIN_BYTES);
        if self.vote_all_ok(local_ok)? {
            return Ok(());
        }

        self.drop_warm_next();
        self.model.evict_all_prefix_gpu(&mut self.prefix_cache);
        self.model.clear_cache_graphs(state);
        self.model.on_spec_grown(spec);
        self.clear_idle_states();
        let _ = trim_cuda_mempool(self.model.device(), 0);
        cap_err = self
            .ensure_state_and_spec_capacity(state, spec, capacity)
            .err();
        local_ok = cap_err.is_none() && self.has_free_headroom(PREFLIGHT_SAFETY_MARGIN_BYTES);
        if self.vote_all_ok(local_ok)? {
            return Ok(());
        }

        loop {
            let local_victim = self
                .oldest_hibernatable_victim(protected_ids)
                .map_or(0, |id| id.saturating_add(1));
            let min_v = self.vote_min_usize(local_victim)?;
            if min_v == 0 || !self.vote_all_ok(local_victim == min_v)? {
                break;
            }
            if let Err(err) = self.hibernate_victim(min_v - 1) {
                if format!("{err:#}").contains(LOCKSTEP_ABORTED_TAG) {
                    break;
                }
                return Err(err);
            }
            self.clear_idle_states();
            trim_cuda_mempool(self.model.device(), 0);
            cap_err = self
                .ensure_state_and_spec_capacity(state, spec, capacity)
                .err();
            local_ok = cap_err.is_none() && self.has_free_headroom(PREFLIGHT_SAFETY_MARGIN_BYTES);
            if self.vote_all_ok(local_ok)? {
                return Ok(());
            }
        }

        Err(self.format_lockstep_abort_diag(
            seq_id,
            "glm5_preflight_resume",
            PREFLIGHT_SAFETY_MARGIN_BYTES,
            !local_ok,
            cap_err,
        )?)
    }
}

struct PreflightChunkCtx<'a> {
    seq_id: usize,
    start: usize,
    rem: usize,
    initial_step: usize,
    decoding: usize,
    protected_ids: &'a [usize],
}

impl<M: PassModel> Glm5NextRunner<M> {
    fn preflight_prefill_chunk(
        &mut self,
        slot: &mut Slot<M::Cache, M::SpecState>,
        ctx: PreflightChunkCtx<'_>,
    ) -> Result<usize> {
        let PreflightChunkCtx {
            seq_id,
            start,
            rem,
            initial_step,
            decoding,
            protected_ids,
        } = ctx;
        // Subsequent chunks reuse chunk 0's KV and warm mempool slabs as long as slot allocations stayed unchanged.
        if start > 0
            && slot.verified_chunk_rows >= initial_step
            && slot.verified_alloc_gen == self.slot_alloc_gen
            && self.model.device().is_cuda()
        {
            return Ok(initial_step);
        }

        let mut cap_err = self
            .ensure_state_and_spec_capacity(&mut slot.state, &mut slot.spec, slot.capacity)
            .err();
        let peak_step = if decoding > 0 {
            initial_step
        } else {
            initial_step.max(rem.min(self.cfg.pass_rows))
        };
        let peak_need = self
            .model
            .pass_cost_bytes(peak_step)
            .saturating_add(PREFLIGHT_SAFETY_MARGIN_BYTES);
        let peak_ok = cap_err.is_none() && self.has_pass_headroom(peak_need);
        if self.vote_all_ok(peak_ok)? {
            slot.verified_chunk_rows = peak_step;
            slot.verified_alloc_gen = self.slot_alloc_gen;
            return Ok(initial_step);
        }
        if start > 0 && peak_step > initial_step {
            let initial_need = self
                .model
                .pass_cost_bytes(initial_step)
                .saturating_add(PREFLIGHT_SAFETY_MARGIN_BYTES);
            let fast_ok = cap_err.is_none() && self.has_pass_headroom(initial_need);
            if self.vote_all_ok(fast_ok)? {
                slot.verified_chunk_rows = initial_step;
                slot.verified_alloc_gen = self.slot_alloc_gen;
                return Ok(initial_step);
            }
        }

        let initial_need = self
            .model
            .pass_cost_bytes(initial_step)
            .saturating_add(PREFLIGHT_SAFETY_MARGIN_BYTES);

        self.drop_warm_next();
        self.model.evict_all_prefix_gpu(&mut self.prefix_cache);
        self.model.clear_cache_graphs(&mut slot.state);
        self.model.on_spec_grown(&mut slot.spec);
        self.clear_idle_states();
        let _ = trim_cuda_mempool(self.model.device(), 0);
        cap_err = self
            .ensure_state_and_spec_capacity(&mut slot.state, &mut slot.spec, slot.capacity)
            .err();
        let step1_ok = cap_err.is_none() && self.has_pass_headroom(initial_need);
        if self.vote_all_ok(step1_ok)? {
            slot.verified_chunk_rows = initial_step;
            slot.verified_alloc_gen = self.slot_alloc_gen;
            return Ok(initial_step);
        }

        let mut local_step = if cap_err.is_none() {
            self.max_fitting_chunk_rows(rem, initial_step)
        } else {
            0
        };
        let agreed_step = self.vote_min_usize(local_step)?;
        if agreed_step > 0 {
            if self.rank == 0 && self.embed && agreed_step < initial_step {
                tracing::warn!(
                    seq = seq_id,
                    from_rows = initial_step,
                    to_rows = agreed_step,
                    "GLM-5.3 lockstep preflight shrank prefill chunk rows"
                );
            }
            slot.verified_chunk_rows = agreed_step;
            slot.verified_alloc_gen = self.slot_alloc_gen;
            return Ok(agreed_step);
        }

        loop {
            let local_victim = self
                .oldest_hibernatable_victim(protected_ids)
                .map_or(0, |id| id.saturating_add(1));
            let min_v = self.vote_min_usize(local_victim)?;
            if min_v == 0 || !self.vote_all_ok(local_victim == min_v)? {
                break;
            }
            if let Err(err) = self.hibernate_victim(min_v - 1) {
                if format!("{err:#}").contains(LOCKSTEP_ABORTED_TAG) {
                    break;
                }
                return Err(err);
            }
            self.clear_idle_states();
            trim_cuda_mempool(self.model.device(), 0);
            cap_err = self
                .ensure_state_and_spec_capacity(&mut slot.state, &mut slot.spec, slot.capacity)
                .err();
            local_step = if cap_err.is_none() {
                self.max_fitting_chunk_rows(rem, initial_step)
            } else {
                0
            };
            let agreed = self.vote_min_usize(local_step)?;
            if agreed > 0 {
                return Ok(agreed);
            }
        }

        let min_step = rem
            .min(initial_step)
            .min(*PREFLIGHT_SHRINK_TIERS.last().unwrap_or(&256));
        let min_need = self
            .model
            .pass_cost_bytes(min_step)
            .saturating_add(PREFLIGHT_SAFETY_MARGIN_BYTES);
        Err(self.format_lockstep_abort_diag(
            seq_id,
            "glm5_preflight_chunk",
            min_need,
            cap_err.is_some() || local_step == 0,
            cap_err,
        )?)
    }

    // The state a prompt starts in: the idle one its admission claimed, emptied in place, or a new one.
    fn open_state(
        &mut self,
        seq_id: usize,
        capacity: usize,
    ) -> Result<Slot<M::Cache, M::SpecState>> {
        self.drop_swapped_if_present(seq_id);
        self.resident.remove(&seq_id);
        let pair = self.claim_or_build_state(seq_id, capacity)?;
        let slot = self.states.begin_with(seq_id, capacity, |_| Ok(pair))?;
        self.resident.insert(seq_id);
        self.slot_alloc_gen = self.slot_alloc_gen.wrapping_add(1);
        Ok(slot)
    }

    fn open_state_lockstep(
        &mut self,
        seq_id: usize,
        capacity: usize,
        allow_abort: bool,
    ) -> Result<Slot<M::Cache, M::SpecState>> {
        match self.open_state(seq_id, capacity) {
            Ok(slot) => {
                if let Err(err) = self.vote_or_collect_diag(seq_id, "glm5_open_state", None) {
                    drop(slot);
                    if allow_abort && format!("{err:#}").contains(LOCKSTEP_ABORTED_TAG) {
                        self.abort_sequence_lockstep(seq_id)?;
                    }
                    return Err(err);
                }
                Ok(slot)
            }
            Err(local_err) => {
                let err = self
                    .vote_or_collect_diag(seq_id, "glm5_open_state", Some(local_err))
                    .expect_err("non-empty local error produces Err");
                if allow_abort && format!("{err:#}").contains(LOCKSTEP_ABORTED_TAG) {
                    self.abort_sequence_lockstep(seq_id)?;
                }
                Err(err)
            }
        }
    }

    fn lookup_prefix_lockstep(
        &mut self,
        seq_id: usize,
        salted: &[u32],
        slot: &mut Slot<M::Cache, M::SpecState>,
        protected_ids: &[usize],
    ) -> Result<PrefixMatch> {
        let allow_lookup = match self.preflight_lookup_slot(seq_id, salted, slot, protected_ids) {
            Ok(allow) => allow,
            Err(err) => {
                slot.non_recyclable = true;
                return Err(err);
            }
        };
        let local_res = if allow_lookup {
            self.model.lookup_prefix(
                &mut self.prefix_cache,
                salted,
                slot.capacity,
                &mut slot.state,
            )
        } else {
            Ok(PrefixMatch::Miss)
        };
        let (matched, local_err) = match local_res {
            Ok(m) => (Some(m), None),
            Err(err) => {
                slot.non_recyclable = true;
                (None, Some(err))
            }
        };
        self.vote_or_collect_diag(seq_id, "glm5_lookup_prefix", local_err)?;
        let matched = matched.expect("vote_or_collect_diag fails if any rank had Err");
        let match_len = match &matched {
            PrefixMatch::Miss => 0,
            PrefixMatch::Partial { len } => *len,
            PrefixMatch::Exact { .. } => salted.len().saturating_add(1),
        };
        let min_len = self.vote_min_usize(match_len)?;
        if !self.vote_all_ok(match_len == min_len)? {
            slot.non_recyclable = true;
            self.vote_or_collect_diag(
                seq_id,
                "glm5_lookup_prefix_agree",
                Some(anyhow::anyhow!(
                    "prefix match length mismatch across ranks: local={match_len}, min={min_len}"
                )),
            )?;
        }
        Ok(matched)
    }

    fn prepare_prompt_visuals_lockstep(
        &self,
        seq_id: usize,
        slot: &mut Slot<M::Cache, M::SpecState>,
        start_after_prefix: usize,
        visuals: PromptVisuals<'_>,
    ) -> Result<()> {
        let local_err = self
            .prepare_prompt_visuals(slot, start_after_prefix, visuals)
            .err();
        self.vote_or_collect_diag(seq_id, "glm5_prepare_visuals", local_err)
    }

    fn swap_in_admitted_slot(
        &mut self,
        seq_id: usize,
        protected_ids: &[usize],
        allow_abort: bool,
    ) -> Result<()> {
        let swapped = self
            .swapped
            .remove(&seq_id)
            .with_context(|| format!("sequence {seq_id} has no swapped state"))?;
        let visuals = match Self::visuals_to_device(swapped.visuals, self.model.device()) {
            Ok(vis) => {
                if let Err(err) = self.vote_or_collect_diag(seq_id, "glm5_swap_in_visuals", None) {
                    drop(vis);
                    self.model
                        .drop_hibernated_slot(&mut self.prefix_cache, swapped.hibernated);
                    if allow_abort && format!("{err:#}").contains(LOCKSTEP_ABORTED_TAG) {
                        self.abort_sequence_lockstep(seq_id)?;
                    }
                    return Err(err);
                }
                vis
            }
            Err(local_err) => {
                self.model
                    .drop_hibernated_slot(&mut self.prefix_cache, swapped.hibernated);
                let err = self
                    .vote_or_collect_diag(seq_id, "glm5_swap_in_visuals", Some(local_err))
                    .expect_err("non-empty local error produces Err");
                if allow_abort && format!("{err:#}").contains(LOCKSTEP_ABORTED_TAG) {
                    self.abort_sequence_lockstep(seq_id)?;
                }
                return Err(err);
            }
        };
        let (mut state, mut spec) = match self.claim_or_build_state(seq_id, swapped.capacity) {
            Ok(pair) => {
                if let Err(err) = self.vote_or_collect_diag(seq_id, "glm5_swap_in_alloc", None) {
                    drop(pair);
                    drop(visuals);
                    self.model
                        .drop_hibernated_slot(&mut self.prefix_cache, swapped.hibernated);
                    if allow_abort && format!("{err:#}").contains(LOCKSTEP_ABORTED_TAG) {
                        self.abort_sequence_lockstep(seq_id)?;
                    }
                    return Err(err);
                }
                pair
            }
            Err(local_err) => {
                drop(visuals);
                self.model
                    .drop_hibernated_slot(&mut self.prefix_cache, swapped.hibernated);
                let err = self
                    .vote_or_collect_diag(seq_id, "glm5_swap_in_alloc", Some(local_err))
                    .expect_err("non-empty local error produces Err");
                if allow_abort && format!("{err:#}").contains(LOCKSTEP_ABORTED_TAG) {
                    self.abort_sequence_lockstep(seq_id)?;
                }
                return Err(err);
            }
        };
        if let Err(err) = self.preflight_slot_restore(
            seq_id,
            &mut state,
            &mut spec,
            swapped.capacity,
            protected_ids,
        ) {
            drop(state);
            drop(spec);
            drop(visuals);
            self.model
                .drop_hibernated_slot(&mut self.prefix_cache, swapped.hibernated);
            if allow_abort && format!("{err:#}").contains(LOCKSTEP_ABORTED_TAG) {
                self.abort_sequence_lockstep(seq_id)?;
            }
            return Err(err);
        }
        let resume_res = self.model.resume_hibernated_slot(
            &mut self.prefix_cache,
            swapped.hibernated,
            swapped.capacity,
            &mut state,
        );
        if let Err(err) = self.vote_or_collect_diag(seq_id, "glm5_swap_in_resume", resume_res.err())
        {
            drop(state);
            drop(spec);
            drop(visuals);
            if allow_abort && format!("{err:#}").contains(LOCKSTEP_ABORTED_TAG) {
                self.abort_sequence_lockstep(seq_id)?;
            }
            return Err(err);
        }
        self.model.on_spec_recycled(&mut spec);
        let mut slot = self
            .states
            .begin_with(seq_id, swapped.capacity, |_| Ok((state, spec)))?;
        slot.tokens = swapped.tokens;
        slot.cached_token = swapped.cached_token;
        slot.prompt_sample = swapped.prompt_sample;
        slot.speculate_prefill = swapped.speculate_prefill;
        slot.image_spans = swapped.image_spans;
        slot.visuals = visuals;
        slot.think = swapped.think;
        slot.adaptive_spec = swapped.adaptive_spec;
        self.think_gears.insert(seq_id, swapped.think_gear);
        slot.tool_json = swapped.tool_json;
        self.states.put_back(seq_id, slot);
        self.resident.insert(seq_id);
        self.slot_alloc_gen = self.slot_alloc_gen.wrapping_add(1);
        if self.rank == 0 {
            tracing::debug!(
                seq = seq_id,
                capacity = swapped.capacity,
                swap_bytes = self.prefix_cache.swap_host_bytes(),
                "GLM-5.3 state swapped in"
            );
        }
        Ok(())
    }

    fn ensure_decode_slot_resident(
        &mut self,
        seq_id: usize,
        protected_ids: &[usize],
        allow_abort: bool,
    ) -> Result<()> {
        let Some(capacity) = self.swapped.get(&seq_id).map(|slot| slot.capacity) else {
            return Ok(());
        };
        if self.try_admit_with_swap(seq_id, capacity, protected_ids)? == Admission::Wait {
            bail!(
                "the KV pool is held by other sequences: {capacity} positions to resume sequence {seq_id} do not fit"
            );
        }
        if let Err(err) = self.swap_in_admitted_slot(seq_id, protected_ids, allow_abort) {
            if allow_abort {
                self.ledger.release(&[seq_id]);
                self.drop_evicted();
            }
            return Err(err);
        }
        Ok(())
    }

    // Gives the decoding rows of a step the positions they are about to write: a nearly full state whose sequence may
    // fill more (a decode row's capacity is its ceiling) moves to more, or caps its sequence when the pool has none.
    fn make_room_protected(
        &mut self,
        rows: &[StepRow],
        protected_ids: &[usize],
        allow_spec: bool,
    ) -> Result<()> {
        let can_grow = self.cfg.serve.grow.is_on() && self.model.state_ops().is_some();
        for row in rows.iter().filter(|row| !row.prompt) {
            let Some(old_capacity) = self.states.get(row.seq_id).map(|slot| slot.capacity) else {
                continue;
            };
            let step_end =
                if allow_spec && self.model.has_drafter() && self.cfg.spec_k > 0 && row.speculate {
                    (row.start + self.spec_step_span(rows.len()))
                        .min(self.ledger.budget().max(old_capacity))
                } else {
                    row.start + row.tokens.len()
                };
            let spare = old_capacity.saturating_sub(step_end);
            if spare >= GROW_AHEAD
                || row.capacity <= old_capacity
                || self.caps.capacity(row.seq_id).is_some()
            {
                continue;
            }
            let base = self
                .base_capacities
                .get(&row.seq_id)
                .copied()
                .or_else(|| self.ledger.reservation(row.seq_id).map(|(_, b)| b));
            let request = match (can_grow, self.model.state_ops(), base) {
                (true, Some(ops), Some(base)) => Some(GrowRequest {
                    target: self.policy.grown(old_capacity, base, row.capacity),
                    quantum: self.policy.quantum(),
                    share: ops.grow_share(),
                }),
                _ => None,
            };
            let mut growth = match request {
                Some(req) => self.ledger.grow(row.seq_id, req),
                None => Growth::Full,
            };
            if growth == Growth::Full && self.can_swap() {
                if let Some(req) = request {
                    if let Err(err) = self.flush_prefetched() {
                        if self.should_stop_group(&err, true) {
                            stop_group(&format!("flushing prefetched state failed: {err:#}"));
                        }
                        return Err(err);
                    }
                    growth = self.try_grow_with_swap(row.seq_id, req, protected_ids)?;
                }
            }
            let Growth::Grown {
                capacity: new_capacity,
            } = growth
            else {
                if self.rank == 0 {
                    tracing::warn!(
                        "GLM-5.3 sequence {} ends by length: its state of {old_capacity} positions cannot grow",
                        row.seq_id
                    );
                }
                self.caps.cap(row.seq_id, old_capacity);
                continue;
            };
            if self.rank == 0 {
                tracing::debug!(
                    seq = row.seq_id,
                    capacity = new_capacity,
                    "GLM-5.3 state grows"
                );
            }
            self.pool.discard(self.ledger.take_evicted());
            if !self.pool.is_empty() && self.model.device().is_cuda() {
                self.clear_idle_states();
            }
            let synced = self.model.sync_active_slots(
                &mut self.prefix_cache,
                self.ledger.used(),
                self.states.live() + self.pool.len(),
            );
            let moved = synced.and_then(|()| {
                let ops = self
                    .model
                    .state_ops()
                    .context("growable runner missing state_ops")?;
                let mut slot = self.states.checkout(row.seq_id)?;
                let moved = ops.grow(&mut slot.state, new_capacity);
                self.states.put_back(row.seq_id, slot);
                moved
            });
            let all_grew = self.vote_all_ok(moved.is_ok())?;
            if all_grew {
                if let Some(slot) = self.states.get_mut(row.seq_id) {
                    slot.capacity = new_capacity;
                    self.model.on_spec_grown(&mut slot.spec);
                }
                self.ledger.settle(row.seq_id);
                self.slot_alloc_gen = self.slot_alloc_gen.wrapping_add(1);
                continue;
            }
            let local_healthy = cuda_context_is_healthy()
                && moved
                    .as_ref()
                    .err()
                    .is_none_or(|e| !is_sticky_device_rendered(&format!("{e:#}")));
            let all_healthy = self.vote_all_ok(local_healthy)?;
            let local_oom = moved.as_ref().err().is_none_or(is_anyhow_cuda_oom);
            let all_oom = self.vote_all_ok(local_oom)?;
            self.ledger.revert_grow(row.seq_id, old_capacity);
            if all_healthy && all_oom {
                if let Some(slot) = self.states.get_mut(row.seq_id) {
                    slot.non_recyclable = true;
                    self.model.on_spec_grown(&mut slot.spec);
                }
                self.caps.cap(row.seq_id, old_capacity);
                trim_cuda_mempool(self.model.device(), 0);
                let _ = self.model.sync_active_slots(
                    &mut self.prefix_cache,
                    self.ledger.used(),
                    self.states.live() + self.pool.len(),
                );
                if self.rank == 0 {
                    tracing::warn!(
                        "GLM-5.3 sequence {} ends by length: growing state from {old_capacity} to {new_capacity} hit OOM",
                        row.seq_id
                    );
                }
                continue;
            }
            let error = moved
                .err()
                .unwrap_or_else(|| anyhow::anyhow!("peer rank failed to grow state"));
            if !all_healthy || self.stage.is_some() || self.tp_size > 1 {
                stop_group(&format!("growing a state failed: {error:#}"));
            }
            return Err(error);
        }
        Ok(())
    }

    // Every stage finishes a chunk planned behind the last step before the states go, so all free the same ones.
    fn drop_lookahead(&mut self, seq_ids: &[usize]) {
        self.catch_up();
        self.lookahead.forget(seq_ids);
    }

    fn validate_rows_shape(&self, rows: &[StepRow]) -> Result<()> {
        ensure!(!rows.is_empty(), "a step without rows");
        let mut seen_ids = HashSet::with_capacity(rows.len());
        for row in rows {
            ensure!(
                seen_ids.insert(row.seq_id),
                "sequence {} appears more than once in the same step",
                row.seq_id
            );
            ensure!(
                !row.tokens.is_empty(),
                "sequence {} step row has no tokens",
                row.seq_id
            );
            if row.prompt {
                ensure!(
                    !self.is_unflushed_prefetched(row.seq_id),
                    "sequence {} cannot restart prefill while its lookahead step is in flight",
                    row.seq_id
                );
                ensure!(
                    row.capacity >= row.tokens.len(),
                    "sequence {} has {} prompt tokens for a state of {} positions",
                    row.seq_id,
                    row.tokens.len(),
                    row.capacity
                );
                ensure!(
                    row.capacity <= self.ledger.budget(),
                    "sequence {} needs {} KV positions, the pool holds {}",
                    row.seq_id,
                    row.capacity,
                    self.ledger.budget()
                );
            }
        }
        Ok(())
    }

    fn precheck(&self, rows: &[StepRow]) -> Result<()> {
        self.validate_rows_shape(rows)?;
        for row in rows.iter().filter(|row| !row.prompt) {
            let slot = self.states.get(row.seq_id).with_context(|| {
                format!(
                    "sequence {} has no model state: it was freed or never prefilled",
                    row.seq_id
                )
            })?;
            let at = M::seqlen(&slot.state);
            let advanced =
                slot.cached_token.is_some() || (self.embed && self.is_prefetched_row(row));
            let expected = row.start + usize::from(advanced);
            ensure!(
                at == expected,
                "sequence {} state is at position {at} but the step starts at {}",
                row.seq_id,
                row.start
            );
            ensure!(
                row.tokens.len() == 1 && row.start < slot.capacity,
                "sequence {} cannot take a decode step at position {} of {}",
                row.seq_id,
                row.start,
                slot.capacity
            );
        }
        Ok(())
    }

    fn pinned_outside_rows(&self, rows: &[StepRow]) -> usize {
        let in_rows = |id: usize| rows.iter().any(|row| row.seq_id == id);
        let mut seen = HashSet::new();
        let mut total = 0usize;
        let candidate_id = self.lookahead.candidate().map(|c| c.seq_id);
        let unheld_id = self.lookahead.unheld().map(|c| c.seq_id);
        for id in self
            .prefilling
            .iter()
            .copied()
            .chain(candidate_id)
            .chain(unheld_id)
        {
            if !in_rows(id) && seen.insert(id) {
                total = total.saturating_add(self.ledger.reservation(id).map_or(0, |(cap, _)| cap));
            }
        }
        total
    }

    fn rows_simultaneous_capacity(&self, rows: &[StepRow]) -> Option<usize> {
        let mut total = 0usize;
        for row in rows {
            let cap = if row.prompt {
                row.capacity
            } else {
                self.states
                    .get(row.seq_id)
                    .map(|slot| slot.capacity)
                    .or_else(|| self.swapped.get(&row.seq_id).map(|slot| slot.capacity))?
            };
            total = total.saturating_add(cap);
        }
        Some(total.saturating_add(self.pinned_outside_rows(rows)))
    }

    /// Runs one engine step: the rows in order, each through this stage. A failure after the first pass leaves the stages
    /// in different states, so with a pipeline link it stops the whole group.
    #[allow(dead_code)]
    pub fn run(&mut self, rows: &[StepRow], greedy: bool) -> Result<StepOutput> {
        self.run_with_visuals(rows, &HashMap::new(), greedy)
    }

    pub fn run_with_visuals(
        &mut self,
        rows: &[StepRow],
        visuals: &HashMap<usize, OwnedPromptVisuals>,
        greedy: bool,
    ) -> Result<StepOutput> {
        self.catch_up();
        self.validate_rows_shape(rows)?;
        let greedy_eff = greedy && self.cfg.head == Glm5NextHead::Auto;
        let has_swapped_decode = rows
            .iter()
            .any(|row| !row.prompt && self.swapped.contains_key(&row.seq_id));
        if self.can_swap() && rows.len() > 1 {
            let ledger_oversubscribed = self
                .rows_simultaneous_capacity(rows)
                .is_some_and(|need| need > self.ledger.budget());
            let tight_vram_swap = has_swapped_decode
                && !self.vote_all_ok(self.has_free_headroom(2 * PREFLIGHT_SAFETY_MARGIN_BYTES))?;
            if ledger_oversubscribed || tight_vram_swap {
                return self.run_oversubscribed_rows(rows, visuals, greedy_eff);
            }
        }
        let protected_ids: Vec<usize> = rows.iter().map(|row| row.seq_id).collect();
        if has_swapped_decode {
            if let Err(error) = self.flush_prefetched() {
                if self.should_stop_group(&error, true) {
                    stop_group(&format!("flushing prefetched state failed: {error:#}"));
                }
                return Err(error);
            }
            for row in rows.iter().filter(|row| !row.prompt) {
                if let Err(error) =
                    self.ensure_decode_slot_resident(row.seq_id, &protected_ids, true)
                {
                    if self.should_stop_group(&error, false) {
                        stop_group(&format!("resuming a swapped state failed: {error:#}"));
                    }
                    return Err(error);
                }
            }
        }
        let allow_spec = rows.len() == 1
            || self.can_multi_speculate_decode(rows, greedy_eff)
            || self.can_two_microbatch_multi_spec(rows, greedy_eff);
        if let Err(error) = self.make_room_protected(rows, &protected_ids, allow_spec) {
            if self.should_stop_group(&error, false) {
                stop_group(&format!("making room for decode step failed: {error:#}"));
            }
            return Err(error);
        }
        self.precheck(rows)?;
        if let Err(error) = self.admit_prompts_protected(rows, &protected_ids) {
            if self.should_stop_group(&error, false) {
                stop_group(&format!("admitting prompts failed: {error:#}"));
            }
            return Err(error);
        }
        match self.run_rows(rows, visuals, greedy_eff) {
            Err(error) => {
                if self.should_stop_group(&error, true) {
                    stop_group(&format!("forward failed: {error:#}"));
                }
                Err(error)
            }
            Ok(out) => Ok(out),
        }
    }

    // Reserves the KV positions of every prompt of a step that has no chunk to wait with: all of them or an error.
    fn admit_prompts_protected(&mut self, rows: &[StepRow], protected_ids: &[usize]) -> Result<()> {
        let prompt_rows: Vec<&StepRow> = rows.iter().filter(|row| row.prompt).collect();
        if prompt_rows.is_empty() {
            return Ok(());
        }
        let prompt_need: usize = prompt_rows.iter().map(|row| row.capacity).sum();
        let existing_prompt_held: usize = prompt_rows
            .iter()
            .filter_map(|row| self.ledger.reservation(row.seq_id).map(|(cap, _)| cap))
            .sum();
        let non_prompt_total = self
            .live_reserved_positions(protected_ids)
            .saturating_sub(existing_prompt_held);
        if non_prompt_total + prompt_need > self.ledger.budget() {
            if self.can_swap() {
                if let Err(err) = self.flush_prefetched() {
                    if self.should_stop_group(&err, true) {
                        stop_group(&format!("flushing prefetched state failed: {err:#}"));
                    }
                    return Err(err);
                }
                let victims = self.eligible_victims(protected_ids);
                let freeable: usize = victims
                    .iter()
                    .filter_map(|&id| self.ledger.reservation(id).map(|(cap, _)| cap))
                    .sum();
                if non_prompt_total.saturating_sub(freeable) + prompt_need > self.ledger.budget() {
                    let first = prompt_rows[0];
                    bail!(
                        "the KV pool is held by other sequences: {} positions for sequence {} do not fit",
                        first.capacity,
                        first.seq_id
                    );
                }
            } else {
                let first = prompt_rows[0];
                bail!(
                    "the KV pool is held by other sequences: {} positions for sequence {} do not fit",
                    first.capacity,
                    first.seq_id
                );
            }
        }
        let mut admitted = Vec::new();
        for row in prompt_rows {
            let outcome = self.try_admit_with_swap(row.seq_id, row.capacity, protected_ids)?;
            match outcome {
                Admission::Granted => {
                    self.base_capacities.insert(row.seq_id, row.capacity);
                    admitted.push(row.seq_id);
                }
                Admission::Wait => {
                    self.ledger.release(&admitted);
                    self.drop_evicted();
                    bail!(
                        "the KV pool is held by other sequences: {} positions for sequence {} do not fit",
                        row.capacity,
                        row.seq_id
                    );
                }
            }
        }
        self.drop_evicted();
        Ok(())
    }

    fn run_oversubscribed_rows(
        &mut self,
        rows: &[StepRow],
        visuals: &HashMap<usize, OwnedPromptVisuals>,
        greedy: bool,
    ) -> Result<StepOutput> {
        if let Err(err) = self.flush_prefetched() {
            if self.should_stop_group(&err, true) {
                stop_group(&format!("flushing prefetched state failed: {err:#}"));
            }
            return Err(err);
        }
        let embed = self.embed;
        let row_visuals = |seq_id: usize| match visuals.get(&seq_id) {
            Some(vis) => PromptVisuals {
                images: embed.then_some(vis.images.as_slice()),
                spans: &vis.spans,
            },
            None => PromptVisuals::default(),
        };
        let mut outputs = Vec::with_capacity(rows.len());
        let mut passes_in_step = 0usize;
        for row in rows {
            let protected = [row.seq_id];
            let mid_pass = passes_in_step > 0;
            if row.prompt {
                self.lookahead.forget(&protected);
                let admit = match self.try_admit_with_swap(row.seq_id, row.capacity, &protected) {
                    Ok(adm) => adm,
                    Err(err) => {
                        if self.should_stop_group(&err, mid_pass) {
                            stop_group(&format!("swapping out a state failed: {err:#}"));
                        }
                        return Err(err);
                    }
                };
                if admit == Admission::Wait {
                    let err = anyhow::anyhow!(
                        "the KV pool is held by other sequences: {} positions for sequence {} do not fit",
                        row.capacity,
                        row.seq_id
                    );
                    if mid_pass && (self.stage.is_some() || self.tp_size > 1) {
                        stop_group(&format!("KV pool full after partial step pass: {err:#}"));
                    }
                    return Err(tag_lockstep_aborted(err));
                }
                self.base_capacities.insert(row.seq_id, row.capacity);
                let mut slot = match self.open_state_lockstep(row.seq_id, row.capacity, !mid_pass) {
                    Ok(s) => s,
                    Err(err) => {
                        if mid_pass && (self.stage.is_some() || self.tp_size > 1) {
                            stop_group(&format!("opening sequence state failed mid-step: {err:#}"));
                        }
                        return Err(err);
                    }
                };
                slot.spec.set_drafts(Vec::new());
                let result =
                    self.run_row(row, row_visuals(row.seq_id), &mut slot, greedy, &protected);
                match result {
                    Ok((row_out, row_passes)) => {
                        self.states.put_back(row.seq_id, slot);
                        passes_in_step += row_passes;
                        if let Some(output) = row_out {
                            outputs.push(output);
                        }
                    }
                    Err(err) => {
                        let rendered = format!("{err:#}");
                        if !mid_pass
                            && !slot.dirty
                            && (rendered.contains(RECOVERABLE_OOM_TAG)
                                || rendered.contains(LOCKSTEP_ABORTED_TAG))
                        {
                            drop(slot);
                            self.abort_sequence_lockstep(row.seq_id)?;
                        } else {
                            if (mid_pass || slot.dirty)
                                && (self.stage.is_some() || self.tp_size > 1)
                            {
                                stop_group(&format!("forward failed mid-step: {err:#}"));
                            }
                            slot.non_recyclable = true;
                            self.states.put_back(row.seq_id, slot);
                        }
                        return Err(err);
                    }
                }
            } else {
                if let Err(err) =
                    self.ensure_decode_slot_resident(row.seq_id, &protected, !mid_pass)
                {
                    if self.should_stop_group(&err, mid_pass) {
                        stop_group(&format!("resuming a swapped state failed: {err:#}"));
                    }
                    return Err(err);
                }
                if let Err(err) =
                    self.make_room_protected(std::slice::from_ref(row), &protected, false)
                {
                    if self.should_stop_group(&err, mid_pass) {
                        stop_group(&format!("making room for decode step failed: {err:#}"));
                    }
                    return Err(err);
                }
                if let Err(err) = self.precheck(std::slice::from_ref(row)) {
                    if self.should_stop_group(&err, mid_pass) {
                        stop_group(&format!("decode precheck failed: {err:#}"));
                    }
                    return Err(err);
                }
                let mut slot = self.states.checkout(row.seq_id)?;
                slot.spec.set_drafts(Vec::new());
                let result = if let Some(tok) = slot.cached_token.take() {
                    Ok((self.cached_row_output(tok, greedy)?, 0))
                } else {
                    self.run_row(row, PromptVisuals::default(), &mut slot, greedy, &protected)
                };
                match result {
                    Ok((row_out, row_passes)) => {
                        self.states.put_back(row.seq_id, slot);
                        passes_in_step += row_passes;
                        if let Some(output) = row_out {
                            outputs.push(output);
                        }
                    }
                    Err(err) => {
                        if (mid_pass || slot.dirty) && (self.stage.is_some() || self.tp_size > 1) {
                            stop_group(&format!("decode row failed mid-step: {err:#}"));
                        }
                        slot.non_recyclable = true;
                        self.states.put_back(row.seq_id, slot);
                        return Err(err);
                    }
                }
            }
        }
        let finish_res = if passes_in_step > 0 {
            self.finish_step()
        } else {
            self.finish_zero_pass_step()
        };
        if let Err(err) = finish_res {
            if self.should_stop_group(&err, passes_in_step > 0) {
                stop_group(&format!("finishing oversubscribed step failed: {err:#}"));
            }
            return Err(err);
        }
        match self.assemble(outputs, rows.len()) {
            Ok(out) => Ok(out),
            Err(err) => {
                if self.should_stop_group(&err, passes_in_step > 0) {
                    stop_group(&format!(
                        "assembling oversubscribed outputs failed: {err:#}"
                    ));
                }
                Err(err)
            }
        }
    }

    fn exact_row_output(&self, logits: Option<Tensor>, greedy: bool) -> Result<Option<RowOutput>> {
        if !self.head {
            return Ok(None);
        }
        let logits = logits.context("exact prefix checkpoint on head stage has no logits")?;
        if greedy {
            Ok(Some(RowOutput::Token(argmax_token(&logits)?)))
        } else {
            Ok(Some(RowOutput::Logits(
                logits.reshape((1, ()))?.to_dtype(DType::F32)?,
            )))
        }
    }

    fn cached_row_output(&self, token: u32, greedy: bool) -> Result<Option<RowOutput>> {
        if !self.head {
            return Ok(None);
        }
        if greedy {
            Ok(Some(RowOutput::Token(token)))
        } else {
            Ok(Some(RowOutput::Logits(one_hot_logits(
                token,
                self.model.vocab_size(),
                self.model.device(),
            )?)))
        }
    }

    fn can_speculate_prefill(
        &self,
        allow_spec_sample: bool,
        speculate: bool,
        max_new_remaining: usize,
    ) -> bool {
        self.model.has_drafter()
            && self.cfg.head == Glm5NextHead::Auto
            && allow_spec_sample
            && speculate
            && max_new_remaining > 1
            && self.cfg.spec_k > 0
    }

    fn can_speculate_decode(&self, row: &StepRow, greedy: bool) -> bool {
        if !self.model.has_drafter()
            || self.cfg.head != Glm5NextHead::Auto
            || !(greedy || row.microbatch_sample.is_some())
            || !row.speculate
            || row.prompt
            || self.cfg.spec_k == 0
        {
            return false;
        }
        let Some(slot) = self.states.get(row.seq_id) else {
            return false;
        };
        slot.cached_token.is_none() && row.max_new_remaining > 1 && row.start + 1 < slot.capacity
    }

    fn can_two_microbatch(&self, rows: &[StepRow], greedy: bool) -> bool {
        if self.can_multi_speculate_decode(rows, greedy)
            || self.can_two_microbatch_multi_spec(rows, greedy)
        {
            return false;
        }
        if self.stage.is_none()
            || self.cfg.microbatches == Glm5NextMicrobatches::One
            || self.cfg.depth.get() < MIN_MICROBATCH_DEPTH
            || rows.len() < MICROBATCH_MIN_ROWS
            || !self.prefilling.is_empty()
            || self.lookahead.has_prompts()
        {
            return false;
        }
        microbatch_sample_specs(rows, greedy).is_some()
            && rows.iter().all(|row| {
                !row.prompt
                    && row.can_lookahead
                    && row.max_new_remaining >= 2
                    && self.states.get(row.seq_id).is_some_and(|slot| {
                        slot.cached_token.is_none() && row.start + 2 <= slot.capacity
                    })
            })
    }

    fn matches_warm_two_microbatch(&self, rows: &[StepRow], greedy: bool) -> bool {
        let Some(entries) = &self.prefetched else {
            return false;
        };
        if !self.can_two_microbatch(rows, greedy) {
            return false;
        }
        let split = rows.len() / 2;
        entries.len() == split
            && entries.iter().zip(&rows[..split]).all(|(entry, row)| {
                !entry.released
                    && entry.seq_id == row.seq_id
                    && row.tokens.first().copied() == Some(entry.input_token)
            })
    }

    fn sample_microbatch_out(
        &mut self,
        out: Glm5NextStageOut,
        specs: &[RowSampleSpec],
        fallback_tokens: &[u32],
    ) -> Result<Vec<u32>> {
        if specs.iter().all(|spec| spec.is_greedy()) {
            return extract_greedy_tokens(out, specs.len());
        }
        let Glm5NextStageOut::Logits(logits) = out else {
            bail!("expected logits for non-greedy microbatch sampling");
        };
        let flat = logits.contiguous()?.reshape((specs.len(), ()))?;
        #[cfg(feature = "cuda")]
        if flat.device().is_cuda() {
            if specs[0].is_categorical() {
                let inv_temps: Vec<f32> = specs
                    .iter()
                    .map(|spec| match spec.kind {
                        RowSampleKind::Categorical { inv_temp_bits } => {
                            f32::from_bits(inv_temp_bits)
                        }
                        _ => 1.0,
                    })
                    .collect();
                let uniforms: Vec<f32> = specs.iter().map(|spec| spec.uniform()).collect();
                let inv_temps = Tensor::from_vec(inv_temps, specs.len(), flat.device())?;
                let uniforms = Tensor::from_vec(uniforms, specs.len(), flat.device())?;
                let packed = crate::ops::cuda_categorical_logits_f32_packed_batched(
                    &flat.to_dtype(DType::F32)?,
                    &inv_temps,
                    &uniforms,
                )?
                .packed
                .to_vec2::<f32>()?;
                let mut tokens: Vec<u32> = packed
                    .into_iter()
                    .map(|row| {
                        let tok = row.first().copied().unwrap_or(f32::NAN);
                        if tok.is_finite()
                            && tok >= 0.0
                            && tok.fract() == 0.0
                            && tok <= u32::MAX as f32
                        {
                            tok as u32
                        } else {
                            crate::ops::CUDA_TOP1_INVALID_TOKEN
                        }
                    })
                    .collect();
                recover_invalid_sampled_rows(
                    &flat,
                    specs,
                    fallback_tokens,
                    &mut tokens,
                    "cuda_categorical",
                )?;
                return Ok(tokens);
            }
            let params: Vec<crate::ops::CudaTopKSamplingParams> = specs
                .iter()
                .map(|spec| match spec.kind {
                    RowSampleKind::Greedy => crate::ops::CudaTopKSamplingParams {
                        inverse_temperature: 1.0,
                        top_k: 1,
                        top_p: 1.0,
                        min_p: 0.0,
                        uniform: 0.0,
                    },
                    RowSampleKind::TopK {
                        inv_temp_bits,
                        top_k,
                        top_p_bits,
                        min_p_bits,
                    } => crate::ops::CudaTopKSamplingParams {
                        inverse_temperature: f32::from_bits(inv_temp_bits),
                        top_k: top_k as usize,
                        top_p: f32::from_bits(top_p_bits),
                        min_p: f32::from_bits(min_p_bits),
                        uniform: spec.uniform(),
                    },
                    RowSampleKind::Categorical { .. } => {
                        unreachable!("categorical batch took categorical branch")
                    }
                })
                .collect();
            let sub = crate::ops::cuda_topk_sampling_submit_batched(
                &flat,
                &params,
                &mut self.topk_workspace,
            )?;
            sub.wait()?;
            let mut tokens = {
                let workspace = self
                    .topk_workspace
                    .as_mut()
                    .context("CUDA top-k sampling workspace missing after submission")?;
                crate::ops::cuda_topk_sampling_submission_complete_raw(workspace, &sub)?
                    .token_ids()
                    .to_vec()
            };
            recover_invalid_sampled_rows(&flat, specs, fallback_tokens, &mut tokens, "cuda_topk")?;
            return Ok(tokens);
        }
        let dtype = flat.dtype();
        let rows = flat.to_dtype(DType::F32)?.to_vec2::<f32>()?;
        Ok(rows
            .iter()
            .enumerate()
            .zip(specs)
            .map(
                |((row_idx, vals), &spec)| match sample_row_cpu(vals, spec) {
                    Ok(tok) => tok,
                    Err(_) => {
                        let fallback = fallback_tokens.get(row_idx).copied().unwrap_or(0);
                        let (recovered, diag) = sample_row_cpu_sanitized(vals, spec, fallback);
                        log_invalid_sample_recovery("cpu", row_idx, dtype, spec, &diag, recovered);
                        recovered
                    }
                },
            )
            .collect())
    }

    fn flush_prefetched(&mut self) -> Result<()> {
        self.flush_prefetched_single();
        self.flush_prefetched_multi()?;
        let Some(entries) = self.prefetched.take() else {
            return Ok(());
        };
        let runtime = self
            .stage
            .clone()
            .context("prefetched lookahead requires a pipeline stage runtime")?;
        let live: Vec<(usize, usize, u32, RowSampleSpec)> = entries
            .iter()
            .enumerate()
            .filter(|(_, entry)| !entry.released)
            .map(|(idx, entry)| (idx, entry.seq_id, entry.input_token, entry.sample))
            .collect();
        if self.embed {
            self.window
                .acked()
                .context("prefetched lookahead handoff missing from window")?;
            if live.is_empty() {
                runtime.exchange_outcomes(0, Vec::new)?;
                return Ok(());
            }
            let tokens = exchange_tokens(&runtime, live.len(), None)?;
            for ((_, seq_id, _, spec), tok) in live.into_iter().zip(tokens) {
                let slot = self
                    .states
                    .get_mut(seq_id)
                    .context("surviving prefetched sequence missing from state book")?;
                Self::catch_up_slot_committed(&mut self.think_gears, seq_id, slot);
                let gear = self.think_gears.entry(seq_id).or_default();
                let _ = Self::observe_slot_token_gear(slot, gear, tok, spec.is_greedy());
                slot.cached_token = Some(tok);
            }
            return Ok(());
        }
        let forward = runtime.begin_forward();
        let incoming = self.receive_streams_shaped(&forward, entries.len(), 1)?;
        if live.is_empty() {
            forward.finish()?;
            runtime.exchange_outcomes(0, Vec::new)?;
            return Ok(());
        }
        let live_streams = if live.len() == entries.len() {
            incoming
        } else {
            let parts = live
                .iter()
                .map(|&(idx, _, _, _)| Ok(incoming.narrow(0, idx, 1)?.contiguous()?))
                .collect::<Result<Vec<_>>>()?;
            Tensor::cat(&parts, 0)?
        };
        let ids_and_toks: Vec<(usize, u32)> = live
            .iter()
            .map(|&(_, seq_id, input_tok, _)| (seq_id, input_tok))
            .collect();
        let live_specs: Vec<RowSampleSpec> = live.iter().map(|&(_, _, _, spec)| spec).collect();
        let head = if live_specs.iter().all(|spec| spec.is_greedy()) {
            Glm5NextHeadMode::GreedyHost
        } else {
            Glm5NextHeadMode::Logits
        };
        let out = self.run_checked_out_ragged(
            &ids_and_toks,
            Glm5NextStageIn::Streams(&live_streams),
            head,
        )?;
        forward.finish()?;
        let mut tokens = self.sample_microbatch_out(out, &live_specs, &[])?;
        for ((&(seq_id, _), tok), &spec) in ids_and_toks.iter().zip(&mut tokens).zip(&live_specs) {
            let slot = self
                .states
                .get_mut(seq_id)
                .context("surviving prefetched sequence missing from state book")?;
            let gear = self.think_gears.entry(seq_id).or_default();
            *tok = Self::observe_slot_token_gear(slot, gear, *tok, spec.is_greedy());
        }
        let exchanged = exchange_tokens(&runtime, live.len(), Some(&tokens))?;
        for ((seq_id, _), tok) in ids_and_toks.into_iter().zip(exchanged) {
            let slot = self
                .states
                .get_mut(seq_id)
                .context("surviving prefetched sequence missing from state book")?;
            slot.cached_token = Some(tok);
        }
        Ok(())
    }

    fn run_checked_out_ragged(
        &mut self,
        batch: &[(usize, u32)],
        input: Glm5NextStageIn<'_>,
        head: Glm5NextHeadMode,
    ) -> Result<Glm5NextStageOut> {
        let mut slots = Vec::with_capacity(batch.len());
        for &(seq_id, _) in batch {
            match self.states.checkout(seq_id) {
                Ok(slot) => slots.push((seq_id, slot)),
                Err(err) => {
                    for (id, slot) in slots {
                        self.states.put_back(id, slot);
                    }
                    return Err(err);
                }
            }
        }
        for (_, slot) in &mut slots {
            slot.dirty = true;
        }
        let graph = self.cfg.decode == Glm5NextDecode::Graph;
        let res = {
            let mut cache_refs: Vec<&mut M::Cache> =
                slots.iter_mut().map(|(_, slot)| &mut slot.state).collect();
            self.model
                .forward_ragged(&mut cache_refs, input, head, graph)
        };
        if res.is_ok() {
            for ((seq_id, slot), &(_, tok)) in slots.iter_mut().zip(batch) {
                slot.dirty = false;
                slot.tokens.push(tok);
                Self::catch_up_slot_committed(&mut self.think_gears, *seq_id, slot);
                slot.spec.set_drafts(Vec::new());
            }
        }
        for (id, slot) in slots {
            self.states.put_back(id, slot);
        }
        res
    }

    fn stage0_send_microbatch(
        &mut self,
        runtime: &StageRuntime,
        batch: &[(usize, u32)],
    ) -> Result<()> {
        let raw_ids: Vec<u32> = batch.iter().map(|&(_, tok)| tok).collect();
        let ids = Tensor::from_vec(raw_ids, (batch.len(), 1), self.model.device())?;
        let out = self.run_checked_out_ragged(
            batch,
            Glm5NextStageIn::Ids(&ids),
            Glm5NextHeadMode::Logits,
        )?;
        let Glm5NextStageOut::Streams(streams) = out else {
            bail!("first stage ragged microbatch did not produce streams");
        };
        while self.window.must_wait() {
            self.collect_ack(runtime)?;
        }
        let forward = runtime.begin_forward();
        self.hand_off_streams(&forward, &streams, batch.len())?;
        forward.finish()?;
        self.window.sent(0);
        Ok(())
    }

    fn stage1_recv_microbatch(
        &mut self,
        runtime: &StageRuntime,
        batch: &[(usize, u32)],
        specs: &[RowSampleSpec],
        fallback_tokens: &[u32],
    ) -> Result<Vec<u32>> {
        let forward = runtime.begin_forward();
        let incoming = self.receive_streams_shaped(&forward, batch.len(), 1)?;
        let head = if specs.iter().all(|spec| spec.is_greedy()) {
            Glm5NextHeadMode::GreedyHost
        } else {
            Glm5NextHeadMode::Logits
        };
        let out = self.run_checked_out_ragged(batch, Glm5NextStageIn::Streams(&incoming), head)?;
        forward.finish()?;
        self.sample_microbatch_out(out, specs, fallback_tokens)
    }

    fn run_two_microbatches(
        &mut self,
        rows: &[StepRow],
        warm: bool,
        greedy: bool,
    ) -> Result<StepOutput> {
        let runtime = self
            .stage
            .clone()
            .context("two-microbatch decode requires a pipeline stage runtime")?;
        if warm {
            self.prefetched.take();
        } else {
            self.finish_zero_pass_step()?;
        }
        let specs = microbatch_sample_specs(rows, greedy)
            .context("two-microbatch decode requires uniform sample specs")?;
        let split = rows.len() / 2;
        let (mb0_rows, mb1_rows) = rows.split_at(split);
        let (mb0_specs, mb1_specs) = specs.split_at(split);
        let mb0_in: Vec<(usize, u32)> = mb0_rows
            .iter()
            .map(|row| (row.seq_id, row.tokens[0]))
            .collect();
        let mb1_in: Vec<(usize, u32)> = mb1_rows
            .iter()
            .map(|row| (row.seq_id, row.tokens[0]))
            .collect();

        if self.embed {
            if !warm {
                self.stage0_send_microbatch(&runtime, &mb0_in)?;
            }
            self.stage0_send_microbatch(&runtime, &mb1_in)?;
            self.window
                .acked()
                .context("microbatch 0 handoff missing from window")?;
            let tokens0 = exchange_tokens(&runtime, mb0_rows.len(), None)?;
            for ((row, &tok), &spec) in mb0_rows.iter().zip(&tokens0).zip(mb0_specs) {
                let slot = self
                    .states
                    .get_mut(row.seq_id)
                    .context("microbatch 0 sequence missing from state book")?;
                let gear = self.think_gears.entry(row.seq_id).or_default();
                let _ = Self::observe_slot_token_gear(slot, gear, tok, spec.is_greedy());
            }
            let can_prefetch0 = !mb0_rows
                .iter()
                .zip(&tokens0)
                .any(|(row, tok)| row.stop_tokens.contains(tok));
            if can_prefetch0 {
                let next_mb0: Vec<(usize, u32)> = mb0_rows
                    .iter()
                    .zip(&tokens0)
                    .map(|(row, &tok)| (row.seq_id, tok))
                    .collect();
                self.stage0_send_microbatch(&runtime, &next_mb0)?;
                self.prefetched = Some(
                    next_mb0
                        .into_iter()
                        .zip(mb0_specs)
                        .map(|((seq_id, input_token), &spec)| PrefetchedRow {
                            seq_id,
                            input_token,
                            released: false,
                            sample: spec.with_flush_uniform(),
                        })
                        .collect(),
                );
            }
            self.window
                .acked()
                .context("microbatch 1 handoff missing from window")?;
            let tokens1 = exchange_tokens(&runtime, mb1_rows.len(), None)?;
            for ((row, &tok), &spec) in mb1_rows.iter().zip(&tokens1).zip(mb1_specs) {
                let slot = self
                    .states
                    .get_mut(row.seq_id)
                    .context("microbatch 1 sequence missing from state book")?;
                let gear = self.think_gears.entry(row.seq_id).or_default();
                let _ = Self::observe_slot_token_gear(slot, gear, tok, spec.is_greedy());
            }
            let mut all = tokens0;
            all.extend(tokens1);
            return Ok(StepOutput::ExchangedTokens(all));
        }

        let mb0_fallbacks: Vec<u32> = mb0_rows
            .iter()
            .map(|row| row.stop_tokens.first().copied().unwrap_or(0))
            .collect();
        let mb1_fallbacks: Vec<u32> = mb1_rows
            .iter()
            .map(|row| row.stop_tokens.first().copied().unwrap_or(0))
            .collect();
        let mut local0 =
            self.stage1_recv_microbatch(&runtime, &mb0_in, mb0_specs, &mb0_fallbacks)?;
        for ((row, tok), &spec) in mb0_rows.iter().zip(&mut local0).zip(mb0_specs) {
            let slot = self
                .states
                .get_mut(row.seq_id)
                .context("microbatch 0 sequence missing from state book")?;
            let gear = self.think_gears.entry(row.seq_id).or_default();
            *tok = Self::observe_slot_token_gear(slot, gear, *tok, spec.is_greedy());
        }
        let tokens0 = exchange_tokens(&runtime, mb0_rows.len(), Some(&local0))?;
        let can_prefetch0 = !mb0_rows
            .iter()
            .zip(&tokens0)
            .any(|(row, tok)| row.stop_tokens.contains(tok));
        if can_prefetch0 {
            self.prefetched = Some(
                mb0_rows
                    .iter()
                    .zip(&tokens0)
                    .zip(mb0_specs)
                    .map(|((row, &input_token), &spec)| PrefetchedRow {
                        seq_id: row.seq_id,
                        input_token,
                        released: false,
                        sample: spec.with_flush_uniform(),
                    })
                    .collect(),
            );
        }
        let mut local1 =
            self.stage1_recv_microbatch(&runtime, &mb1_in, mb1_specs, &mb1_fallbacks)?;
        for ((row, tok), &spec) in mb1_rows.iter().zip(&mut local1).zip(mb1_specs) {
            let slot = self
                .states
                .get_mut(row.seq_id)
                .context("microbatch 1 sequence missing from state book")?;
            let gear = self.think_gears.entry(row.seq_id).or_default();
            *tok = Self::observe_slot_token_gear(slot, gear, *tok, spec.is_greedy());
        }
        let tokens1 = exchange_tokens(&runtime, mb1_rows.len(), Some(&local1))?;
        let mut all = tokens0;
        all.extend(tokens1);
        Ok(StepOutput::ExchangedTokens(all))
    }

    fn run_decode_rows(&mut self, rows: &[StepRow], greedy: bool) -> Result<StepOutput> {
        let mut outputs: Vec<Option<RowOutput>> = (0..rows.len()).map(|_| None).collect();
        let mut uncached = Vec::new();
        for (idx, row) in rows.iter().enumerate() {
            let slot = self
                .states
                .get_mut(row.seq_id)
                .context("decode sequence missing from state book")?;
            if rows.len() > 1 || (!greedy && row.microbatch_sample.is_none()) {
                slot.spec.set_drafts(Vec::new());
            }
            if let Some(tok) = slot.cached_token.take() {
                outputs[idx] = self.cached_row_output(tok, greedy)?;
            } else {
                uncached.push((idx, row));
            }
        }
        if uncached.is_empty() {
            self.finish_zero_pass_step()?;
            let collected = outputs.into_iter().flatten().collect();
            return self.assemble(collected, rows.len());
        }
        self.plan_ahead(rows)?;
        if uncached.len() == 1 {
            let (idx, row) = uncached[0];
            let mut slot = self.states.checkout(row.seq_id)?;
            slot.dirty = true;
            let res = self.pass(
                &mut slot.state,
                PassArgs {
                    tokens: &row.tokens,
                    chunk_start: 0,
                    visuals: None,
                    prompt: false,
                    last: true,
                    greedy,
                },
            );
            if res.is_ok() {
                slot.dirty = false;
                slot.tokens.extend_from_slice(&row.tokens);
                Self::catch_up_slot_committed(&mut self.think_gears, row.seq_id, &mut slot);
            }
            let out = match res {
                Ok((out, _)) => Ok(self.observe_seq_row_output(row.seq_id, &mut slot, out, greedy)),
                Err(err) => Err(err),
            };
            self.states.put_back(row.seq_id, slot);
            outputs[idx] = out?;
            let behind = self.send_behind()?;
            self.finish_step_before(behind)?;
            let collected = outputs.into_iter().flatten().collect();
            return self.assemble(collected, rows.len());
        }

        let stage = self.stage.clone();
        let runtime = stage.as_deref();
        let forward = runtime.map(StageRuntime::begin_forward);
        let batch_len = uncached.len();
        if !self.embed {
            if let Some(runtime) = runtime {
                self.flush_ack(runtime)?;
            }
        }
        let incoming = match &forward {
            Some(forward) if !self.embed => {
                Some(self.receive_streams_shaped(forward, batch_len, 1)?)
            }
            _ => None,
        };
        let ids_and_toks: Vec<(usize, u32)> = uncached
            .iter()
            .map(|&(_, row)| (row.seq_id, row.tokens[0]))
            .collect();
        let ids_tensor;
        let stage_in = match &incoming {
            Some(streams) => Glm5NextStageIn::Streams(streams),
            None => {
                let raw_ids: Vec<u32> = ids_and_toks.iter().map(|&(_, tok)| tok).collect();
                ids_tensor = Tensor::from_vec(raw_ids, (batch_len, 1), self.model.device())?;
                Glm5NextStageIn::Ids(&ids_tensor)
            }
        };
        let head = if self.head && greedy {
            Glm5NextHeadMode::GreedyHost
        } else {
            Glm5NextHeadMode::Logits
        };
        let out = self.run_checked_out_ragged(&ids_and_toks, stage_in, head)?;
        let mut batched_logits = None;
        match out {
            Glm5NextStageOut::Streams(streams) => {
                let (Some(runtime), Some(forward)) = (runtime, &forward) else {
                    bail!("a stage without the head needs a pipeline link");
                };
                if self.window.must_wait() {
                    self.warm_ahead()?;
                }
                while self.window.must_wait() {
                    self.collect_ack(runtime)?;
                }
                self.hand_off_streams(forward, &streams, batch_len)?;
                self.window.sent(0);
            }
            Glm5NextStageOut::Tokens(tokens) => {
                let ids = tokens.read()?;
                ensure!(
                    ids.len() == batch_len,
                    "the head produced {} tokens for {batch_len} rows",
                    ids.len()
                );
                for ((idx, row), tok) in uncached.into_iter().zip(ids) {
                    let slot = self
                        .states
                        .get_mut(row.seq_id)
                        .context("decode sequence missing from state book")?;
                    let gear = self.think_gears.entry(row.seq_id).or_default();
                    let tok = Self::observe_slot_token_gear(slot, gear, tok, greedy);
                    outputs[idx] = Some(RowOutput::Token(tok));
                }
            }
            Glm5NextStageOut::Logits(logits) if !greedy && batch_len == rows.len() => {
                batched_logits = Some(logits.reshape((batch_len, ()))?);
            }
            Glm5NextStageOut::Logits(logits) => {
                for (batch_idx, (idx, row)) in uncached.into_iter().enumerate() {
                    let row_logits = logits
                        .narrow(0, batch_idx, 1)?
                        .reshape((1, ()))?
                        .to_dtype(DType::F32)?;
                    let row_out = if greedy {
                        let raw_tok = argmax_token(&row_logits)?;
                        let slot = self
                            .states
                            .get_mut(row.seq_id)
                            .context("decode sequence missing from state book")?;
                        let gear = self.think_gears.entry(row.seq_id).or_default();
                        RowOutput::Token(Self::observe_slot_token_gear(slot, gear, raw_tok, true))
                    } else {
                        RowOutput::Logits(row_logits)
                    };
                    outputs[idx] = Some(row_out);
                }
            }
        }
        if let Some(forward) = &forward {
            forward.finish()?;
            self.ack_pending = !self.embed;
        }
        let behind = self.send_behind()?;
        self.finish_step_before(behind)?;
        if let Some(logits) = batched_logits {
            return Ok(StepOutput::Logits(logits));
        }
        let collected = outputs.into_iter().flatten().collect();
        self.assemble(collected, rows.len())
    }
}

struct StochasticVerifyArgs<'a> {
    logits: &'a Tensor,
    drafts: &'a [u32],
    sparse: Option<&'a SparseDraftProposal>,
    sample: RowSampleSpec,
    accept_uniforms: &'a [f32],
    bonus_uniform: f32,
}

struct StochasticBatchVerifyArgs<'a> {
    logits: &'a Tensor,
    slot_drafts: &'a [&'a [u32]],
    slot_sparse: &'a [Option<SparseDraftProposal>],
    samples: &'a [RowSampleSpec],
    accept_uniforms: &'a [Vec<f32>],
    bonus_uniforms: &'a [f32],
}

struct SpecPrefillFinish<'a> {
    seq_id: usize,
    raw_logits: Option<Tensor>,
    prompt_len: usize,
    stop_tokens: &'a [u32],
    sample: RowSampleSpec,
}

impl<M: PassModel> Glm5NextRunner<M> {
    fn verify_stochastic_logits(&mut self, args: StochasticVerifyArgs<'_>) -> Result<(usize, u32)> {
        let StochasticVerifyArgs {
            logits,
            drafts,
            sparse,
            sample,
            accept_uniforms,
            bonus_uniform,
        } = args;
        let k_eff = drafts.len();
        ensure!(k_eff > 0, "stochastic verify requires at least one draft");
        let accept_slice = accept_uniforms.get(..k_eff).with_context(|| {
            format!(
                "accept_uniforms len {} < k_eff {k_eff}",
                accept_uniforms.len()
            )
        })?;
        #[cfg(feature = "cuda")]
        if logits.device().is_cuda() {
            use crate::cuda::speculative_rejection::{
                sparse_rejection_cuda_complete, sparse_rejection_cuda_submit,
                SparseRejectionDraftInput, SparseRejectionMode, SparseRejectionProposalInput,
                SparseRejectionWorkspaceInput, SPARSE_REJECTION_INVALID_VALUE,
                SPARSE_REJECTION_STATUS_NEEDS_CPU, SPARSE_REJECTION_STATUS_OK,
            };
            let (mode, target_logits, inv_temp, top_k, top_p, min_p) = match sample.kind {
                RowSampleKind::Greedy => {
                    let flat = logits.reshape((k_eff + 1, ()))?.contiguous()?;
                    #[cfg(feature = "v100")]
                    let argmax = mistralrs_quant::v100_argmax_last_dim(&flat)?.to_vec1::<u32>()?;
                    #[cfg(not(feature = "v100"))]
                    let argmax = flat.to_dtype(DType::F32)?.argmax(1)?.to_vec1::<u32>()?;
                    ensure!(
                        argmax.len() == k_eff + 1,
                        "greedy verify produced {} ids, expected {}",
                        argmax.len(),
                        k_eff + 1
                    );
                    let accepted = accept_prefix(drafts, &argmax);
                    return Ok((accepted, argmax[accepted]));
                }
                RowSampleKind::Categorical { inv_temp_bits } => (
                    SparseRejectionMode::Categorical,
                    logits
                        .reshape((1, k_eff + 1, ()))?
                        .to_dtype(DType::F32)?
                        .contiguous()?,
                    f32::from_bits(inv_temp_bits),
                    0u32,
                    1.0f32,
                    0.0f32,
                ),
                RowSampleKind::TopK {
                    inv_temp_bits,
                    top_k,
                    top_p_bits,
                    min_p_bits,
                } => (
                    SparseRejectionMode::BoundedTopK {
                        max_top_k: top_k as usize,
                    },
                    logits.reshape((1, k_eff + 1, ()))?.contiguous()?,
                    f32::from_bits(inv_temp_bits),
                    top_k,
                    f32::from_bits(top_p_bits),
                    f32::from_bits(min_p_bits),
                ),
            };
            let mut q_id_rows = Vec::new();
            let mut q_prob_rows = Vec::new();
            let proposal = if let Some(sp) = sparse.filter(|sp| sp.drafts >= k_eff && sp.width > 0)
            {
                let elems = k_eff
                    .checked_mul(sp.width)
                    .context("sparse proposal size overflow")?;
                let token_ids = sp
                    .token_ids
                    .get(..elems)
                    .context("sparse proposal token_ids truncated")?;
                let probs = sp
                    .probs
                    .get(..elems)
                    .context("sparse proposal probs truncated")?;
                q_id_rows.push(Tensor::from_slice(
                    token_ids,
                    (k_eff, sp.width),
                    target_logits.device(),
                )?);
                q_prob_rows.push(Tensor::from_slice(
                    probs,
                    (k_eff, sp.width),
                    target_logits.device(),
                )?);
                SparseRejectionProposalInput::SparseRows {
                    token_ids: &q_id_rows,
                    probs: &q_prob_rows,
                }
            } else {
                SparseRejectionProposalInput::Deterministic
            };
            let clamped_accept: Vec<f32> = accept_slice
                .iter()
                .map(|&u| u.clamp(0.0, MAX_STOCHASTIC_UNIFORM))
                .collect();
            let clamped_bonus = bonus_uniform.clamp(0.0, MAX_STOCHASTIC_UNIFORM);
            let ws = self
                .sparse_rejection_workspace
                .get_mut()
                .unwrap_or_else(|e| e.into_inner());
            let sub = sparse_rejection_cuda_submit(
                SparseRejectionWorkspaceInput {
                    target_logits: &target_logits,
                    proposal,
                    draft_tokens: SparseRejectionDraftInput::Host(drafts),
                    inverse_temperatures: &[inv_temp],
                    target_top_k: &[top_k],
                    top_p: &[top_p],
                    min_p: &[min_p],
                    accept_uniforms: &clamped_accept,
                    sample_uniforms: &[clamped_bonus],
                    mode,
                },
                ws,
            )?;
            let comp = sparse_rejection_cuda_complete(ws, &sub)?;
            let row = comp
                .rows
                .first()
                .context("sparse CUDA rejection verify returned empty rows")?;
            let vocab = target_logits.dim(2)?;
            match row.status {
                SPARSE_REJECTION_STATUS_OK => {
                    let accepted = usize::try_from(row.accepted_count)?;
                    ensure!(
                        row.accepted_count != SPARSE_REJECTION_INVALID_VALUE
                            && row.continuation != SPARSE_REJECTION_INVALID_VALUE
                            && accepted <= k_eff
                            && (row.continuation as usize) < vocab,
                        "sparse CUDA rejection verify returned invalid outcome: accepted={}, cont={}, drafts={k_eff}, vocab={vocab}",
                        row.accepted_count,
                        row.continuation
                    );
                    return Ok((accepted, row.continuation));
                }
                SPARSE_REJECTION_STATUS_NEEDS_CPU => {}
                other => {
                    bail!("sparse CUDA rejection verify failed with status {other}");
                }
            }
        }
        let logits_rows = logits
            .reshape((k_eff + 1, ()))?
            .to_dtype(DType::F32)?
            .to_vec2::<f32>()?;
        verify_stochastic_cpu(CpuRejectionArgs {
            logits_rows: &logits_rows,
            drafts,
            sparse,
            sample,
            accept_uniforms: accept_slice,
            bonus_uniform,
        })
    }

    fn verify_stochastic_batch(
        &mut self,
        args: StochasticBatchVerifyArgs<'_>,
    ) -> Result<Vec<(usize, u32)>> {
        let StochasticBatchVerifyArgs {
            logits,
            slot_drafts,
            slot_sparse,
            samples,
            accept_uniforms,
            bonus_uniforms,
        } = args;
        let batch = samples.len();
        ensure!(
            slot_drafts.len() == batch
                && slot_sparse.len() == batch
                && accept_uniforms.len() == batch
                && bonus_uniforms.len() == batch,
            "stochastic batch verify slice count mismatch"
        );
        if batch == 0 {
            return Ok(Vec::new());
        }
        #[cfg(feature = "cuda")]
        let uniform_k = {
            let k_eff = slot_drafts[0].len();
            k_eff > 0 && slot_drafts.iter().all(|d| d.len() == k_eff)
        };
        #[cfg(feature = "cuda")]
        if batch >= 2 && uniform_k && logits.device().is_cuda() {
            let k_eff = slot_drafts[0].len();
            ensure!(
                accept_uniforms.iter().all(|u| u.len() >= k_eff),
                "batched sparse verify accept_uniforms shorter than {k_eff}"
            );
            use crate::cuda::speculative_rejection::{
                sparse_rejection_cuda_complete, sparse_rejection_cuda_submit,
                SparseRejectionDraftInput, SparseRejectionMode, SparseRejectionProposalInput,
                SparseRejectionWorkspaceInput, SPARSE_REJECTION_INVALID_VALUE,
                SPARSE_REJECTION_STATUS_NEEDS_CPU, SPARSE_REJECTION_STATUS_OK,
            };
            let all_cat = samples.iter().all(|s| s.is_categorical());
            let all_topk = samples
                .iter()
                .all(|s| matches!(s.kind, RowSampleKind::TopK { .. }));
            let first_width = slot_sparse[0]
                .as_ref()
                .filter(|sp| sp.drafts >= k_eff && sp.width > 0)
                .map(|sp| sp.width);
            let all_sparse_same = first_width.is_some_and(|w| {
                slot_sparse.iter().all(|sp| {
                    sp.as_ref()
                        .is_some_and(|s| s.drafts >= k_eff && s.width == w)
                })
            });
            let all_det = slot_sparse
                .iter()
                .all(|sp| sp.as_ref().is_none_or(|s| s.drafts < k_eff || s.width == 0));

            if (all_cat || all_topk) && (all_sparse_same || all_det) {
                let mut inv_temps = Vec::with_capacity(batch);
                let mut top_ks = Vec::with_capacity(batch);
                let mut top_ps = Vec::with_capacity(batch);
                let mut min_ps = Vec::with_capacity(batch);
                let mut max_top_k = 0usize;
                for s in samples {
                    match s.kind {
                        RowSampleKind::Categorical { inv_temp_bits } => {
                            inv_temps.push(f32::from_bits(inv_temp_bits));
                            top_ks.push(0);
                            top_ps.push(1.0);
                            min_ps.push(0.0);
                        }
                        RowSampleKind::TopK {
                            inv_temp_bits,
                            top_k,
                            top_p_bits,
                            min_p_bits,
                        } => {
                            inv_temps.push(f32::from_bits(inv_temp_bits));
                            top_ks.push(top_k);
                            top_ps.push(f32::from_bits(top_p_bits));
                            min_ps.push(f32::from_bits(min_p_bits));
                            max_top_k = max_top_k.max(top_k as usize);
                        }
                        RowSampleKind::Greedy => unreachable!("checked non-greedy"),
                    }
                }
                let (mode, target_logits) = if all_cat {
                    (
                        SparseRejectionMode::Categorical,
                        logits
                            .reshape((batch, k_eff + 1, ()))?
                            .to_dtype(DType::F32)?
                            .contiguous()?,
                    )
                } else {
                    (
                        SparseRejectionMode::BoundedTopK { max_top_k },
                        logits.reshape((batch, k_eff + 1, ()))?.contiguous()?,
                    )
                };
                let q_ids_3d;
                let q_probs_3d;
                let proposal = if let Some(w) = first_width.filter(|_| all_sparse_same) {
                    let elems = k_eff
                        .checked_mul(w)
                        .context("batched sparse proposal size overflow")?;
                    let mut flat_ids = Vec::with_capacity(batch * elems);
                    let mut flat_probs = Vec::with_capacity(batch * elems);
                    for sp in slot_sparse {
                        let sp = sp.as_ref().context("checked sparse proposal missing")?;
                        flat_ids.extend_from_slice(
                            sp.token_ids
                                .get(..elems)
                                .context("batched sparse proposal token_ids truncated")?,
                        );
                        flat_probs.extend_from_slice(
                            sp.probs
                                .get(..elems)
                                .context("batched sparse proposal probs truncated")?,
                        );
                    }
                    let dev = target_logits.device();
                    q_ids_3d = Tensor::from_vec(flat_ids, (batch, k_eff, w), dev)?;
                    q_probs_3d = Tensor::from_vec(flat_probs, (batch, k_eff, w), dev)?;
                    SparseRejectionProposalInput::Sparse {
                        token_ids: &q_ids_3d,
                        probs: &q_probs_3d,
                    }
                } else {
                    SparseRejectionProposalInput::Deterministic
                };
                let mut flat_drafts = Vec::with_capacity(batch * k_eff);
                for d in slot_drafts {
                    flat_drafts
                        .extend_from_slice(d.get(..k_eff).context("batched drafts truncated")?);
                }
                let mut flat_accept = Vec::with_capacity(batch * k_eff);
                for u in accept_uniforms {
                    flat_accept.extend(
                        u.get(..k_eff)
                            .context("batched accept_uniforms truncated")?
                            .iter()
                            .map(|&v| v.clamp(0.0, MAX_STOCHASTIC_UNIFORM)),
                    );
                }
                let clamped_bonus: Vec<f32> = bonus_uniforms
                    .iter()
                    .map(|&v| v.clamp(0.0, MAX_STOCHASTIC_UNIFORM))
                    .collect();
                let ws = self
                    .sparse_rejection_workspace
                    .get_mut()
                    .unwrap_or_else(|e| e.into_inner());
                let sub = sparse_rejection_cuda_submit(
                    SparseRejectionWorkspaceInput {
                        target_logits: &target_logits,
                        proposal,
                        draft_tokens: SparseRejectionDraftInput::Host(&flat_drafts),
                        inverse_temperatures: &inv_temps,
                        target_top_k: &top_ks,
                        top_p: &top_ps,
                        min_p: &min_ps,
                        accept_uniforms: &flat_accept,
                        sample_uniforms: &clamped_bonus,
                        mode,
                    },
                    ws,
                )?;
                let comp = sparse_rejection_cuda_complete(ws, &sub)?;
                let vocab = target_logits.dim(2)?;
                if comp.rows.len() == batch {
                    let mut out = Vec::with_capacity(batch);
                    for (i, r) in comp.rows.iter().enumerate() {
                        match r.status {
                            SPARSE_REJECTION_STATUS_OK => {
                                let accepted = usize::try_from(r.accepted_count)?;
                                ensure!(
                                    r.accepted_count != SPARSE_REJECTION_INVALID_VALUE
                                        && r.continuation != SPARSE_REJECTION_INVALID_VALUE
                                        && accepted <= k_eff
                                        && (r.continuation as usize) < vocab,
                                    "batched sparse CUDA rejection returned invalid outcome"
                                );
                                out.push((accepted, r.continuation));
                            }
                            SPARSE_REJECTION_STATUS_NEEDS_CPU => {
                                let slot_rows = target_logits
                                    .narrow(0, i, 1)?
                                    .reshape((k_eff + 1, vocab))?
                                    .to_dtype(DType::F32)?
                                    .to_vec2::<f32>()?;
                                out.push(verify_stochastic_cpu(CpuRejectionArgs {
                                    logits_rows: &slot_rows,
                                    drafts: slot_drafts[i]
                                        .get(..k_eff)
                                        .context("slot_drafts truncated")?,
                                    sparse: slot_sparse[i].as_ref(),
                                    sample: samples[i],
                                    accept_uniforms: accept_uniforms[i]
                                        .get(..k_eff)
                                        .context("accept_uniforms truncated")?,
                                    bonus_uniform: bonus_uniforms[i],
                                })?);
                            }
                            other => {
                                bail!("batched sparse CUDA rejection failed with status {other}");
                            }
                        }
                    }
                    return Ok(out);
                }
            }
        }

        let mut out = Vec::with_capacity(batch);
        let mut row_off = 0usize;
        for i in 0..batch {
            let rows_i = 1 + slot_drafts[i].len();
            let slice = logits.narrow(1, row_off, rows_i)?;
            row_off += rows_i;
            out.push(self.verify_stochastic_logits(StochasticVerifyArgs {
                logits: &slice,
                drafts: slot_drafts[i],
                sparse: slot_sparse[i].as_ref(),
                sample: samples[i],
                accept_uniforms: &accept_uniforms[i],
                bonus_uniform: bonus_uniforms[i],
            })?);
        }
        Ok(out)
    }

    fn run_speculative_decode(
        &mut self,
        row: &StepRow,
        sample: RowSampleSpec,
    ) -> Result<StepOutput> {
        self.finish_zero_pass_step()?;
        self.plan_ahead(std::slice::from_ref(row))?;
        let mut slot = self.states.checkout(row.seq_id)?;
        let res = self.run_speculative_slot(row, &mut slot, sample);
        self.states.put_back(row.seq_id, slot);
        let out = res?;
        self.maybe_send_spec_ahead()?;
        Ok(out)
    }

    fn run_speculative_slot(
        &mut self,
        row: &StepRow,
        slot: &mut Slot<M::Cache, M::SpecState>,
        sample: RowSampleSpec,
    ) -> Result<StepOutput> {
        let p = row.start;
        let t_last = row.tokens[0];
        Self::catch_up_slot_with_current(&mut self.think_gears, row.seq_id, slot, t_last);
        let cap_margin = if self.caps.capacity(row.seq_id).is_some()
            && row.max_new_remaining > slot.capacity.saturating_sub(p)
        {
            GROW_AHEAD
        } else {
            1
        };
        let max_k = self
            .active_draft_budget(slot)
            .min(MAX_BLOCK)
            .min(slot.capacity.saturating_sub(p + cap_margin))
            .min(row.max_new_remaining.saturating_sub(1));
        if sample.is_greedy() && self.model.supports_tree_spec_slot(&slot.state) {
            return self.run_tree_speculative_slot(row, slot, max_k);
        }
        let k_eff = slot.spec.drafts().len().min(max_k);
        if k_eff == 0 {
            self.discard_prefetched_single_checked_out(row.seq_id, slot);
            return self.run_speculative_reseed(p, t_last, row, slot, sample);
        }

        let v_rows = 1 + k_eff;
        let mut verify_ids = Vec::with_capacity(v_rows);
        verify_ids.push(t_last);
        verify_ids.extend_from_slice(&slot.spec.drafts()[..k_eff]);
        let graph = self.cfg.decode == Glm5NextDecode::Graph;
        let stage = self.stage.clone();
        let runtime = stage.as_deref();
        let forward = runtime.map(StageRuntime::begin_forward);

        if self.embed && !self.head {
            let (Some(runtime), Some(forward)) = (runtime, &forward) else {
                bail!("a speculative stage without the head needs a pipeline link");
            };
            let (streams, taps) =
                match self.take_matching_linear_prefetch(row.seq_id, p, &verify_ids, slot) {
                    Some(pair) => pair,
                    None => {
                        let ids =
                            Tensor::from_slice(&verify_ids, (1, v_rows), self.model.device())?;
                        let (out, taps) = self.model.forward_verify_head(
                            &mut slot.state,
                            &mut slot.spec,
                            Glm5NextStageIn::Ids(&ids),
                            VerifyHead::Greedy,
                            graph,
                        )?;
                        let Glm5NextStageOut::Streams(streams) = out else {
                            bail!("first stage verify pass did not return streams");
                        };
                        (streams, taps)
                    }
                };
            self.hand_off_tapped(forward, &streams, Some(&taps), v_rows)?;
            // Phase 1 receives verification outcomes before Stage 1 runs DFlash2 so Stage 0 overlaps commit and Spec-Ahead.
            let verify_wire = exchange_tokens(runtime, v_rows, None)?;
            let raw_m = if sample.is_greedy() {
                accept_prefix(&verify_ids[1..], &verify_wire)
            } else {
                verify_wire[0] as usize
            };
            self.model.record_spec_accepted(&mut slot.spec, raw_m);
            let gear = self.think_gears.entry(row.seq_id).or_default();
            gear.record_pld_outcome(raw_m);
            let (m, emitted, stopped) = if sample.is_greedy() {
                decide_verify_slot(
                    &verify_ids[1..],
                    &verify_wire,
                    row.max_new_remaining,
                    &row.stop_tokens,
                    slot,
                    gear,
                )?
            } else {
                decide_stochastic_verify_slot(
                    VerifyDecisionArgs {
                        drafts: &verify_ids[1..],
                        raw_m,
                        bonus_token: verify_wire[1],
                        greedy: false,
                        max_new_remaining: row.max_new_remaining,
                        stop_tokens: &row.stop_tokens,
                    },
                    slot,
                    gear,
                )?
            };
            let accepted_rows = 1 + m;
            self.model.commit_verified(&mut slot.state, accepted_rows)?;
            slot.tokens.extend_from_slice(&verify_ids[..accepted_rows]);
            self.warm_ahead()?;
            let next_k = self.active_draft_budget(slot);
            let held = self.try_stage0_linear_spec_ahead(
                spec_runner::LinearSpecAheadCtx {
                    row,
                    next_start: p + accepted_rows,
                    emitted: &emitted,
                    next_k,
                    stopped,
                    graph,
                },
                slot,
            )?;
            let next_drafts = exchange_tokens(runtime, DRAFTS, None)?;
            forward.finish()?;
            if stopped {
                if let Err(err) = self.settle_stage0_linear_spec_ahead(
                    spec_runner::LinearSpecSettleCtx {
                        row,
                        next_start: p + accepted_rows,
                        emitted: &emitted,
                        final_drafts: &[],
                        stopped: true,
                        graph,
                    },
                    slot,
                    held,
                ) {
                    if !cuda_context_is_healthy() || is_sticky_device_rendered(&format!("{err:#}"))
                    {
                        return Err(err);
                    }
                    self.model.discard_uncommitted_verify(&mut slot.state);
                    self.discard_prefetched_single_checked_out(row.seq_id, slot);
                    tracing::warn!(
                        seq = row.seq_id,
                        "stage0 linear spec prefetch degraded: {err:#}"
                    );
                }
                self.think_gears.entry(row.seq_id).or_default().cancel_pld();
                slot.spec.set_drafts(Vec::new());
            } else {
                let final_drafts = unpack_wire_drafts(&next_drafts, next_k);
                if let Err(err) = self.settle_stage0_linear_spec_ahead(
                    spec_runner::LinearSpecSettleCtx {
                        row,
                        next_start: p + accepted_rows,
                        emitted: &emitted,
                        final_drafts: &final_drafts,
                        stopped: false,
                        graph,
                    },
                    slot,
                    held,
                ) {
                    if !cuda_context_is_healthy() || is_sticky_device_rendered(&format!("{err:#}"))
                    {
                        return Err(err);
                    }
                    self.model.discard_uncommitted_verify(&mut slot.state);
                    self.discard_prefetched_single_checked_out(row.seq_id, slot);
                    tracing::warn!(
                        seq = row.seq_id,
                        "stage0 linear spec prefetch degraded: {err:#}"
                    );
                }
                slot.spec.set_drafts(final_drafts);
            }
            return Ok(StepOutput::ExchangedTokens(emitted));
        }

        let (incoming, front_taps) = match &forward {
            Some(forward) if !self.embed => {
                let (streams, taps) = self.receive_tapped(forward, v_rows)?;
                (Some(streams), taps)
            }
            _ => (None, Vec::new()),
        };
        let ids_tensor;
        let stage_in = match &incoming {
            Some(streams) => Glm5NextStageIn::Streams(streams),
            None => {
                ids_tensor = Tensor::from_slice(&verify_ids, (1, v_rows), self.model.device())?;
                Glm5NextStageIn::Ids(&ids_tensor)
            }
        };
        let (verify_wire, m, emitted, stopped, own_taps) = if !sample.is_greedy() {
            if let Some(((raw_m, raw_bonus), own_taps)) = self.try_single_sparse_topk_verify(
                spec_runner::SingleSparseVerifyCtx {
                    seq_id: row.seq_id,
                    start: p,
                    verify_ids: &verify_ids,
                    sample,
                    graph,
                },
                slot,
                stage_in,
            )? {
                self.model.record_spec_accepted(&mut slot.spec, raw_m);
                let gear = self.think_gears.entry(row.seq_id).or_default();
                let (m, emitted, stopped) = decide_stochastic_verify_slot(
                    VerifyDecisionArgs {
                        drafts: &verify_ids[1..],
                        raw_m,
                        bonus_token: raw_bonus,
                        greedy: false,
                        max_new_remaining: row.max_new_remaining,
                        stop_tokens: &row.stop_tokens,
                    },
                    slot,
                    gear,
                )?;
                let mut wire = vec![0u32; v_rows];
                wire[0] = raw_m as u32;
                wire[1] = raw_bonus;
                (wire, m, emitted, stopped, own_taps)
            } else {
                let (out, own_taps) = self.model.forward_verify_head(
                    &mut slot.state,
                    &mut slot.spec,
                    stage_in,
                    VerifyHead::Logits,
                    graph,
                )?;
                let Glm5NextStageOut::Logits(logits) = out else {
                    bail!("stochastic head stage verify pass did not return logits");
                };
                let accept_uniforms: Vec<f32> = (0..k_eff)
                    .map(|idx| {
                        derive_spec_uniform(
                            row.seq_id,
                            p,
                            SPEC_ACCEPT_STREAM,
                            idx,
                            sample.uniform_bits,
                        )
                    })
                    .collect();
                let bonus_uniform =
                    derive_spec_uniform(row.seq_id, p, SPEC_BONUS_STREAM, 0, sample.uniform_bits);
                let sparse_snapshot = slot.spec.sparse_proposal().cloned();
                let (raw_m, raw_bonus) = self.verify_stochastic_logits(StochasticVerifyArgs {
                    logits: &logits,
                    drafts: &verify_ids[1..],
                    sparse: sparse_snapshot.as_ref(),
                    sample,
                    accept_uniforms: &accept_uniforms,
                    bonus_uniform,
                })?;
                self.model.record_spec_accepted(&mut slot.spec, raw_m);
                let gear = self.think_gears.entry(row.seq_id).or_default();
                let (m, emitted, stopped) = decide_stochastic_verify_slot(
                    VerifyDecisionArgs {
                        drafts: &verify_ids[1..],
                        raw_m,
                        bonus_token: raw_bonus,
                        greedy: false,
                        max_new_remaining: row.max_new_remaining,
                        stop_tokens: &row.stop_tokens,
                    },
                    slot,
                    gear,
                )?;
                let mut wire = vec![0u32; v_rows];
                wire[0] = raw_m as u32;
                wire[1] = raw_bonus;
                (wire, m, emitted, stopped, own_taps)
            }
        } else {
            let (out, own_taps) = self.model.forward_verify_head(
                &mut slot.state,
                &mut slot.spec,
                stage_in,
                VerifyHead::Greedy,
                graph,
            )?;
            let raw_argmax = match out {
                Glm5NextStageOut::Logits(logits) => self.model.verify_greedy_ids(&logits)?,
                Glm5NextStageOut::Tokens(tokens) => tokens.read()?,
                Glm5NextStageOut::Streams(_) => {
                    bail!("head stage verify pass returned streams instead of head output")
                }
            };
            let raw_m = accept_prefix(&verify_ids[1..], &raw_argmax);
            self.model.record_spec_accepted(&mut slot.spec, raw_m);
            let gear = self.think_gears.entry(row.seq_id).or_default();
            let (m, emitted, stopped) = decide_verify_slot(
                &verify_ids[1..],
                &raw_argmax,
                row.max_new_remaining,
                &row.stop_tokens,
                slot,
                gear,
            )?;
            (raw_argmax, m, emitted, stopped, own_taps)
        };
        if let Some(runtime) = runtime {
            let _ = exchange_tokens(runtime, v_rows, Some(&verify_wire))?;
        }
        let accepted_rows = 1 + m;
        self.model.commit_verified(&mut slot.state, accepted_rows)?;
        slot.tokens.extend_from_slice(&verify_ids[..accepted_rows]);
        let next_k = self.active_draft_budget(slot);
        let (wire_drafts, next_sparse) = if stopped {
            (pad_wire_drafts(&[]), None)
        } else {
            let bonus = *emitted
                .last()
                .context("speculative verify emitted no token")?;
            let req = ProposeRequest {
                tap: Some(TapInput {
                    front: &front_taps,
                    own: &own_taps,
                    offset: 0,
                    len: accepted_rows,
                    first_pos: p,
                }),
                committed: &slot.tokens,
                stop_tokens: &row.stop_tokens,
                anchor: bonus,
                last_pos: p + m,
                max_drafts: next_k,
            };
            if sample.is_greedy() {
                let mut proposed = self.model.propose_hybrid_drafts(&mut slot.spec, req)?;
                slot.tool_json
                    .boost_drafts(&mut proposed, next_k, &row.stop_tokens);
                (pad_wire_drafts(&proposed), None)
            } else {
                let draft_uniforms: Vec<f32> = (0..next_k)
                    .map(|idx| {
                        derive_spec_uniform(
                            row.seq_id,
                            p + m + 1,
                            SPEC_DRAFT_STREAM,
                            idx,
                            sample.uniform_bits,
                        )
                    })
                    .collect();
                let (mut proposed, mut sparse) = self.model.propose_sampled_hybrid_drafts(
                    &mut slot.spec,
                    req,
                    sample,
                    &draft_uniforms,
                )?;
                apply_boosted_drafts(slot, &mut proposed, &mut sparse, next_k, &row.stop_tokens);
                (pad_wire_drafts(&proposed), sparse)
            }
        };
        let final_drafts = if let Some(runtime) = runtime {
            let ex_drafts = exchange_tokens(runtime, DRAFTS, Some(&wire_drafts))?;
            if let Some(forward) = &forward {
                forward.finish()?;
            }
            unpack_wire_drafts(&ex_drafts, next_k)
        } else {
            unpack_wire_drafts(&wire_drafts, next_k)
        };
        if stopped {
            slot.spec.set_drafts(Vec::new());
        } else {
            slot.spec.set_sampled_drafts(final_drafts, next_sparse);
        }
        Ok(StepOutput::ExchangedTokens(emitted))
    }

    fn run_speculative_reseed(
        &mut self,
        p: usize,
        t_last: u32,
        row: &StepRow,
        slot: &mut Slot<M::Cache, M::SpecState>,
        sample: RowSampleSpec,
    ) -> Result<StepOutput> {
        Self::catch_up_slot_with_current(&mut self.think_gears, row.seq_id, slot, t_last);
        let record_rows = 1 + DRAFTS;
        let stage = self.stage.clone();
        let runtime = stage.as_deref();
        let forward = runtime.map(StageRuntime::begin_forward);

        if self.embed && !self.head {
            let (Some(runtime), Some(forward)) = (runtime, &forward) else {
                bail!("a speculative stage without the head needs a pipeline link");
            };
            let ids = Tensor::from_slice(&[t_last], (1, 1), self.model.device())?;
            let (out, taps) = self.model.forward_tapped(
                &mut slot.state,
                Glm5NextStageIn::Ids(&ids),
                TapPath::Decode,
            )?;
            let Glm5NextStageOut::Streams(streams) = out else {
                bail!("first stage tapped decode did not return streams");
            };
            slot.tokens.push(t_last);
            self.hand_off_tapped(forward, &streams, Some(&taps), 1)?;
            self.warm_ahead()?;
            let exchanged = exchange_tokens(runtime, record_rows, None)?;
            forward.finish()?;
            let first = self.observe_seq_token(row.seq_id, slot, exchanged[0], sample.is_greedy());
            if row.stop_tokens.contains(&first) || row.max_new_remaining <= 1 {
                self.think_gears.entry(row.seq_id).or_default().cancel_pld();
                slot.spec.set_drafts(Vec::new());
            } else {
                let next_k = self.active_draft_budget(slot);
                let _ = self.predict_stage0_pld_drafts(
                    row.seq_id,
                    &slot.tokens,
                    first,
                    next_k,
                    &row.stop_tokens,
                );
                slot.spec
                    .set_drafts(unpack_wire_drafts(&exchanged[1..], next_k));
            }
            return Ok(StepOutput::ExchangedTokens(vec![first]));
        }

        let (incoming, front_taps) = match &forward {
            Some(forward) if !self.embed => {
                let (streams, taps) = self.receive_tapped(forward, 1)?;
                (Some(streams), taps)
            }
            _ => (None, Vec::new()),
        };
        let ids_tensor;
        let stage_in = match &incoming {
            Some(streams) => Glm5NextStageIn::Streams(streams),
            None => {
                ids_tensor = Tensor::from_slice(&[t_last], (1, 1), self.model.device())?;
                Glm5NextStageIn::Ids(&ids_tensor)
            }
        };
        let head_out = if sample.is_greedy() {
            TapHeadOut::Greedy
        } else {
            TapHeadOut::Logits
        };
        let (out, own_taps) =
            self.model
                .forward_tapped_opts(&mut slot.state, stage_in, TapPath::Decode, head_out)?;
        slot.tokens.push(t_last);
        let raw_first = if sample.is_greedy() {
            match out {
                Glm5NextStageOut::Tokens(tokens) => *tokens
                    .read()?
                    .last()
                    .context("tapped decode produced no tokens")?,
                Glm5NextStageOut::Logits(logits) => *self
                    .model
                    .verify_greedy_ids(&logits)?
                    .last()
                    .context("tapped decode produced no logits")?,
                Glm5NextStageOut::Streams(_) => {
                    bail!("head stage tapped decode returned streams instead of head output")
                }
            }
        } else {
            let Glm5NextStageOut::Logits(logits) = out else {
                bail!("stochastic tapped decode did not return logits");
            };
            let last_row = logits.narrow(
                1,
                logits
                    .dim(1)?
                    .checked_sub(1)
                    .context("empty logits seq dimension")?,
                1,
            )?;
            let fallback = [row.stop_tokens.first().copied().unwrap_or(0)];
            *self
                .sample_microbatch_out(Glm5NextStageOut::Logits(last_row), &[sample], &fallback)?
                .first()
                .context("stochastic tapped decode sampled no token")?
        };
        let first = self.observe_seq_token(row.seq_id, slot, raw_first, sample.is_greedy());
        let stopped = row.stop_tokens.contains(&first) || row.max_new_remaining <= 1;
        let next_k = self.active_draft_budget(slot);
        let (wire_drafts, next_sparse) = if stopped {
            (pad_wire_drafts(&[]), None)
        } else {
            let req = ProposeRequest {
                tap: Some(TapInput {
                    front: &front_taps,
                    own: &own_taps,
                    offset: 0,
                    len: 1,
                    first_pos: p,
                }),
                committed: &slot.tokens,
                stop_tokens: &row.stop_tokens,
                anchor: first,
                last_pos: p,
                max_drafts: next_k,
            };
            if sample.is_greedy() {
                let mut proposed = self.model.propose_hybrid_drafts(&mut slot.spec, req)?;
                slot.tool_json
                    .boost_drafts(&mut proposed, next_k, &row.stop_tokens);
                (pad_wire_drafts(&proposed), None)
            } else {
                let draft_uniforms: Vec<f32> = (0..next_k)
                    .map(|idx| {
                        derive_spec_uniform(
                            row.seq_id,
                            p + 1,
                            SPEC_DRAFT_STREAM,
                            idx,
                            sample.uniform_bits,
                        )
                    })
                    .collect();
                let (mut proposed, mut sparse) = self.model.propose_sampled_hybrid_drafts(
                    &mut slot.spec,
                    req,
                    sample,
                    &draft_uniforms,
                )?;
                apply_boosted_drafts(slot, &mut proposed, &mut sparse, next_k, &row.stop_tokens);
                (pad_wire_drafts(&proposed), sparse)
            }
        };
        let final_drafts = if let Some(runtime) = runtime {
            let mut published = vec![raw_first];
            published.extend_from_slice(&wire_drafts);
            let exchanged = exchange_tokens(runtime, record_rows, Some(&published))?;
            if let Some(forward) = &forward {
                forward.finish()?;
            }
            unpack_wire_drafts(&exchanged[1..], next_k)
        } else {
            unpack_wire_drafts(&wire_drafts, next_k)
        };
        if stopped {
            slot.spec.set_drafts(Vec::new());
        } else {
            slot.spec.set_sampled_drafts(final_drafts, next_sparse);
        }
        Ok(StepOutput::ExchangedTokens(vec![first]))
    }

    fn finish_speculative_prefill(
        &mut self,
        slot: &mut Slot<M::Cache, M::SpecState>,
        args: SpecPrefillFinish<'_>,
    ) -> Result<StepOutput> {
        let SpecPrefillFinish {
            seq_id,
            raw_logits,
            prompt_len,
            stop_tokens,
            sample,
        } = args;
        if sample.is_greedy() && self.model.supports_tree_spec_slot(&slot.state) {
            return self.finish_tree_speculative_prefill(
                seq_id,
                slot,
                raw_logits,
                prompt_len,
                stop_tokens,
            );
        }
        let record_rows = 1 + DRAFTS;
        let stage = self.stage.clone();
        if self.embed && !self.head {
            let runtime = stage
                .as_deref()
                .context("speculative first stage requires a pipeline link")?;
            let exchanged = exchange_tokens(runtime, record_rows, None)?;
            let first = self.observe_seq_token(seq_id, slot, exchanged[0], sample.is_greedy());
            if stop_tokens.contains(&first) {
                self.think_gears.entry(seq_id).or_default().cancel_pld();
                slot.spec.set_drafts(Vec::new());
            } else {
                let next_k = self.active_draft_budget(slot);
                let _ = self.predict_stage0_pld_drafts(
                    seq_id,
                    &slot.tokens,
                    first,
                    next_k,
                    stop_tokens,
                );
                slot.spec
                    .set_drafts(unpack_wire_drafts(&exchanged[1..], next_k));
            }
            return Ok(StepOutput::ExchangedTokens(vec![first]));
        }

        let logits = raw_logits.context("speculative prefill on head stage produced no logits")?;
        let raw_first = if sample.is_greedy() {
            *self
                .model
                .verify_greedy_ids(&logits)?
                .last()
                .context("speculative prefill produced empty logits")?
        } else {
            let last_row = if logits.dims().len() == 3 {
                logits.narrow(
                    1,
                    logits
                        .dim(1)?
                        .checked_sub(1)
                        .context("empty logits seq dimension")?,
                    1,
                )?
            } else {
                logits.clone()
            };
            let fallback = [stop_tokens.first().copied().unwrap_or(0)];
            *self
                .sample_microbatch_out(Glm5NextStageOut::Logits(last_row), &[sample], &fallback)?
                .first()
                .context("stochastic speculative prefill sampled no token")?
        };
        let first = self.observe_seq_token(seq_id, slot, raw_first, sample.is_greedy());
        let stopped = stop_tokens.contains(&first);
        let next_k = self.active_draft_budget(slot);
        let (wire_drafts, next_sparse) = if stopped {
            (pad_wire_drafts(&[]), None)
        } else {
            let req = ProposeRequest {
                tap: None,
                committed: &slot.tokens,
                stop_tokens,
                anchor: first,
                last_pos: prompt_len - 1,
                max_drafts: next_k,
            };
            if sample.is_greedy() {
                let mut proposed = self.model.propose_hybrid_drafts(&mut slot.spec, req)?;
                slot.tool_json
                    .boost_drafts(&mut proposed, next_k, stop_tokens);
                (pad_wire_drafts(&proposed), None)
            } else {
                let draft_uniforms: Vec<f32> = (0..next_k)
                    .map(|idx| {
                        derive_spec_uniform(
                            seq_id,
                            prompt_len,
                            SPEC_DRAFT_STREAM,
                            idx,
                            sample.uniform_bits,
                        )
                    })
                    .collect();
                let (mut proposed, mut sparse) = self.model.propose_sampled_hybrid_drafts(
                    &mut slot.spec,
                    req,
                    sample,
                    &draft_uniforms,
                )?;
                apply_boosted_drafts(slot, &mut proposed, &mut sparse, next_k, stop_tokens);
                (pad_wire_drafts(&proposed), sparse)
            }
        };
        let final_drafts = if let Some(runtime) = stage.as_deref() {
            let mut published = vec![raw_first];
            published.extend_from_slice(&wire_drafts);
            let exchanged = exchange_tokens(runtime, record_rows, Some(&published))?;
            unpack_wire_drafts(&exchanged[1..], next_k)
        } else {
            unpack_wire_drafts(&wire_drafts, next_k)
        };
        if stopped {
            slot.spec.set_drafts(Vec::new());
        } else {
            slot.spec.set_sampled_drafts(final_drafts, next_sparse);
        }
        Ok(StepOutput::ExchangedTokens(vec![first]))
    }

    fn prepare_prompt_visuals(
        &self,
        slot: &mut Slot<M::Cache, M::SpecState>,
        start_after_prefix: usize,
        visuals: PromptVisuals<'_>,
    ) -> Result<()> {
        slot.visuals = None;
        if !self.embed || visuals.spans.is_empty() {
            return Ok(());
        }
        let Some(first_needed) = visuals
            .spans
            .iter()
            .position(|span| span.range.end > start_after_prefix)
        else {
            return Ok(());
        };
        let images = visuals
            .images
            .context("embedding stage needs prompt images to encode visual spans")?;
        ensure!(
            images.len() == visuals.spans.len(),
            "prompt has {} images for {} visual spans",
            images.len(),
            visuals.spans.len()
        );
        let needed_spans = &visuals.spans[first_needed..];
        let encoded = self.model.encode_images(&images[first_needed..])?;
        let mut offset = 0usize;
        let mut spans = Vec::with_capacity(needed_spans.len());
        for span in needed_spans {
            let len = span.range.len();
            let slice = encoded.narrow(0, offset, len)?;
            offset += len;
            spans.push((span.range.clone(), slice));
        }
        ensure!(
            offset == encoded.dim(0)?,
            "vision tower produced {} rows, expected {offset}",
            encoded.dim(0)?
        );
        slot.visuals = Some(VisualPromptEmbeds { spans });
        Ok(())
    }

    fn run_rows(
        &mut self,
        rows: &[StepRow],
        visuals: &HashMap<usize, OwnedPromptVisuals>,
        greedy: bool,
    ) -> Result<StepOutput> {
        let embed = self.embed;
        let row_visuals = |seq_id: usize| match visuals.get(&seq_id) {
            Some(vis) => PromptVisuals {
                images: embed.then_some(vis.images.as_slice()),
                spans: &vis.spans,
            },
            None => PromptVisuals::default(),
        };
        if self.matches_warm_two_microbatch_multi_spec(rows, greedy) {
            return self.run_two_microbatch_multi_spec(rows, true, greedy);
        }
        if self.matches_warm_two_microbatch(rows, greedy) {
            return self.run_two_microbatches(rows, true, greedy);
        }
        let saved_single = if rows.len() == 1
            && self.can_speculate_decode(&rows[0], greedy)
            && self
                .prefetched_single
                .as_ref()
                .is_some_and(|pf| pf.seq_id == rows[0].seq_id)
        {
            self.prefetched_single.take()
        } else {
            None
        };
        if let Err(err) = self.flush_prefetched() {
            if self.should_stop_group(&err, true) {
                stop_group(&format!("flushing prefetched state failed: {err:#}"));
            }
            return Err(err);
        }
        if self.can_two_microbatch_multi_spec(rows, greedy) {
            return self.run_two_microbatch_multi_spec(rows, false, greedy);
        }
        if self.can_two_microbatch(rows, greedy) {
            return self.run_two_microbatches(rows, false, greedy);
        }
        if self.can_multi_speculate_decode(rows, greedy) {
            return self.run_multi_speculative_decode(rows);
        }
        if rows.len() == 1 && self.can_speculate_decode(&rows[0], greedy) {
            self.prefetched_single = saved_single;
            let sample = if greedy {
                RowSampleSpec::greedy()
            } else {
                rows[0]
                    .microbatch_sample
                    .unwrap_or_else(RowSampleSpec::greedy)
            };
            return self.run_speculative_decode(&rows[0], sample);
        }
        if rows.iter().all(|row| !row.prompt) {
            return self.run_decode_rows(rows, greedy);
        }

        let protected_ids: Vec<usize> = rows.iter().map(|r| r.seq_id).collect();
        let row0_sample = if greedy {
            Some(RowSampleSpec::greedy())
        } else {
            rows.first().and_then(|r| r.microbatch_sample)
        };
        if rows.len() == 1
            && rows[0].prompt
            && self.can_speculate_prefill(
                row0_sample.is_some(),
                rows[0].speculate,
                rows[0].max_new_remaining,
            )
        {
            let row = &rows[0];
            let sample = row0_sample.unwrap_or_else(RowSampleSpec::greedy);
            self.lookahead.forget(&[row.seq_id]);
            let mut slot = self.open_state_lockstep(row.seq_id, row.capacity, true)?;
            let result = self.run_speculative_prompt_row(
                row,
                row_visuals(row.seq_id),
                &mut slot,
                sample,
                &protected_ids,
            );
            match &result {
                Err(err)
                    if !slot.dirty
                        && !slot.non_recyclable
                        && (format!("{err:#}").contains(RECOVERABLE_OOM_TAG)
                            || format!("{err:#}").contains(LOCKSTEP_ABORTED_TAG)) =>
                {
                    drop(slot);
                    self.abort_sequence_lockstep(row.seq_id)?;
                }
                Err(_) => {
                    slot.non_recyclable = true;
                    self.states.put_back(row.seq_id, slot);
                }
                Ok(_) => {
                    self.states.put_back(row.seq_id, slot);
                }
            }
            return result;
        }

        let mut outputs = Vec::with_capacity(rows.len());
        let mut passes_in_step = 0usize;
        for row in rows {
            if row.prompt {
                self.lookahead.forget(&[row.seq_id]);
            }
            let mid_pass = passes_in_step > 0;
            let mut slot = if row.prompt {
                match self.open_state_lockstep(row.seq_id, row.capacity, !mid_pass) {
                    Ok(s) => s,
                    Err(err) => {
                        if mid_pass && (self.stage.is_some() || self.tp_size > 1) {
                            stop_group(&format!("opening sequence state failed mid-step: {err:#}"));
                        }
                        return Err(err);
                    }
                }
            } else {
                self.states.checkout(row.seq_id)?
            };
            slot.spec.set_drafts(Vec::new());
            let result = if !row.prompt {
                if let Some(tok) = slot.cached_token.take() {
                    Ok((self.cached_row_output(tok, greedy)?, 0))
                } else {
                    self.run_row(
                        row,
                        PromptVisuals::default(),
                        &mut slot,
                        greedy,
                        &protected_ids,
                    )
                }
            } else {
                self.run_row(
                    row,
                    row_visuals(row.seq_id),
                    &mut slot,
                    greedy,
                    &protected_ids,
                )
            };
            match result {
                Ok((row_out, row_passes)) => {
                    self.states.put_back(row.seq_id, slot);
                    passes_in_step += row_passes;
                    if let Some(output) = row_out {
                        outputs.push(output);
                    }
                }
                Err(err) => {
                    let rendered = format!("{err:#}");
                    if !mid_pass
                        && !slot.dirty
                        && !slot.non_recyclable
                        && row.prompt
                        && (rendered.contains(RECOVERABLE_OOM_TAG)
                            || rendered.contains(LOCKSTEP_ABORTED_TAG))
                    {
                        drop(slot);
                        self.abort_sequence_lockstep(row.seq_id)?;
                    } else {
                        if (mid_pass || slot.dirty) && (self.stage.is_some() || self.tp_size > 1) {
                            stop_group(&format!("forward failed mid-step: {err:#}"));
                        }
                        slot.non_recyclable = true;
                        self.states.put_back(row.seq_id, slot);
                    }
                    return Err(err);
                }
            }
        }
        if passes_in_step > 0 {
            let behind = self.send_behind()?;
            self.finish_step_before(behind)?;
        } else {
            self.finish_zero_pass_step()?;
        }
        self.assemble(outputs, rows.len())
    }

    fn run_speculative_prompt_row(
        &mut self,
        row: &StepRow,
        visuals: PromptVisuals<'_>,
        slot: &mut Slot<M::Cache, M::SpecState>,
        sample: RowSampleSpec,
        protected_ids: &[usize],
    ) -> Result<StepOutput> {
        let greedy = sample.is_greedy();
        self.init_slot_think(slot, row.seq_id, &row.tokens);
        slot.image_spans = visuals.spans.to_vec();
        let salted = salted_prefix_tokens(&row.tokens, &slot.image_spans);
        let matched = self.lookup_prefix_lockstep(row.seq_id, &salted, slot, protected_ids)?;
        let mut start = match matched {
            PrefixMatch::Exact { logits } => {
                slot.tokens.extend_from_slice(&salted);
                slot.spec.set_drafts(Vec::new());
                let exact_out = self.exact_row_output(logits, greedy)?;
                let row_out = self.observe_seq_row_output(row.seq_id, slot, exact_out, greedy);
                self.finish_zero_pass_step()?;
                return self.assemble(row_out.into_iter().collect(), 1);
            }
            PrefixMatch::Partial { len } => {
                slot.tokens.extend_from_slice(&salted[..len]);
                len
            }
            PrefixMatch::Miss => 0,
        };
        if let Err(err) = self.prepare_prompt_visuals_lockstep(row.seq_id, slot, start, visuals) {
            slot.non_recyclable = true;
            return Err(err);
        }
        let limit = M::chunk_rows(&slot.state).min(self.cfg.pass_rows).max(1);
        let window_start = row.tokens.len().saturating_sub(WINDOW);
        let mut final_logits = None;
        let mut chunk_idx = 0usize;
        while start < row.tokens.len() {
            let rem = row.tokens.len() - start;
            let raw_step = if self.stage.is_some() {
                next_pipelined_chunk(start, rem, limit)
            } else {
                rem.min(limit)
            };
            let initial_step =
                self.clamp_untapped_before_window(start, raw_step, row.tokens.len(), true);
            let step = match self.preflight_prefill_chunk(
                slot,
                PreflightChunkCtx {
                    seq_id: row.seq_id,
                    start: chunk_idx,
                    rem,
                    initial_step,
                    decoding: protected_ids.len().saturating_sub(1),
                    protected_ids,
                },
            ) {
                Ok(step) => step,
                Err(err) => {
                    if chunk_idx > 0 && (self.stage.is_some() || self.tp_size > 1) {
                        stop_group(&format!(
                            "preflight failed mid speculative prompt step: {err:#}"
                        ));
                    }
                    slot.non_recyclable = true;
                    return Err(err);
                }
            };
            chunk_idx += 1;
            let end = start + step;
            let last = end == row.tokens.len();
            let mid_boundary = self.maybe_prepare_mid_boundary(
                &mut slot.state,
                start,
                end,
                row.tokens.len(),
                last,
            );
            slot.dirty = true;
            let raw_logits = if end > window_start {
                self.pass_tapped_prefill(
                    slot,
                    TappedPrefillArgs {
                        tokens: &row.tokens,
                        cur: start,
                        end,
                        window_start,
                        last,
                    },
                )?
            } else {
                self.pass(
                    &mut slot.state,
                    PassArgs {
                        tokens: &row.tokens[start..end],
                        chunk_start: start,
                        visuals: slot.visuals.as_ref(),
                        prompt: true,
                        last,
                        greedy,
                    },
                )?
                .1
            };
            slot.dirty = false;
            slot.push_prompt_tokens(start, &row.tokens[start..end]);
            if last {
                slot.visuals = None;
                self.maybe_save_mid_boundary(row.seq_id, slot, mid_boundary);
                if let Err(err) = self.model.save_checkpoint(
                    &mut self.prefix_cache,
                    &slot.state,
                    CheckpointView {
                        tokens: &slot.tokens,
                        exact_logits: raw_logits.as_ref(),
                        has_exact_logits: true,
                    },
                ) {
                    tracing::warn!(
                        seq = row.seq_id,
                        "speculative prompt final checkpoint skipped: {err:#}"
                    );
                }
                final_logits = raw_logits;
            } else if should_checkpoint_prefill_span(start, end)
                || (end
                    == (row.tokens.len() / UNTAPPED_WINDOW_ALIGN_ROWS) * UNTAPPED_WINDOW_ALIGN_ROWS
                    && end > 0)
            {
                if let Err(err) = self.model.save_checkpoint(
                    &mut self.prefix_cache,
                    &slot.state,
                    CheckpointView {
                        tokens: &slot.tokens,
                        exact_logits: None,
                        has_exact_logits: false,
                    },
                ) {
                    tracing::warn!(
                        seq = row.seq_id,
                        end,
                        "speculative prompt step checkpoint skipped: {err:#}"
                    );
                }
            }
            start = end;
        }
        self.finish_step()?;
        self.finish_speculative_prefill(
            slot,
            SpecPrefillFinish {
                seq_id: row.seq_id,
                raw_logits: final_logits,
                prompt_len: row.tokens.len(),
                stop_tokens: &row.stop_tokens,
                sample,
            },
        )
    }

    // What the sampler gets for `rows` rows once the step's passes ran.
    fn assemble(&self, outputs: Vec<RowOutput>, rows: usize) -> Result<StepOutput> {
        if !self.head {
            return Ok(StepOutput::Placeholder);
        }
        ensure!(
            outputs.len() == rows,
            "the head produced {} rows for {rows} sequences",
            outputs.len()
        );
        if outputs
            .iter()
            .all(|output| matches!(output, RowOutput::Token(_)))
        {
            return Ok(StepOutput::Tokens(
                outputs
                    .into_iter()
                    .map(|output| match output {
                        RowOutput::Token(token) => token,
                        RowOutput::Logits(_) => unreachable!("checked to be tokens"),
                    })
                    .collect(),
            ));
        }
        let logits = outputs
            .into_iter()
            .map(|output| match output {
                RowOutput::Logits(logits) => Ok(logits),
                RowOutput::Token(_) => bail!("a step mixed tokens and logits"),
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(StepOutput::Logits(Tensor::cat(&logits, 0)?))
    }

    fn run_row(
        &mut self,
        row: &StepRow,
        visuals: PromptVisuals<'_>,
        slot: &mut Slot<M::Cache, M::SpecState>,
        greedy: bool,
        protected_ids: &[usize],
    ) -> Result<(Option<RowOutput>, usize)> {
        if !row.prompt {
            slot.dirty = true;
            let (output, _) = self.pass(
                &mut slot.state,
                PassArgs {
                    tokens: &row.tokens,
                    chunk_start: 0,
                    visuals: None,
                    prompt: false,
                    last: true,
                    greedy,
                },
            )?;
            slot.dirty = false;
            slot.tokens.extend_from_slice(&row.tokens);
            Self::catch_up_slot_committed(&mut self.think_gears, row.seq_id, slot);
            return Ok((
                self.observe_seq_row_output(row.seq_id, slot, output, greedy),
                1,
            ));
        }
        ensure!(
            M::seqlen(&slot.state) == 0,
            "the state of sequence {} is not empty",
            row.seq_id
        );
        self.init_slot_think(slot, row.seq_id, &row.tokens);
        slot.image_spans = visuals.spans.to_vec();
        let salted = salted_prefix_tokens(&row.tokens, &slot.image_spans);
        let matched = self.lookup_prefix_lockstep(row.seq_id, &salted, slot, protected_ids)?;
        let mut start = match matched {
            PrefixMatch::Exact { logits } => {
                slot.tokens.extend_from_slice(&salted);
                let exact_out = self.exact_row_output(logits, greedy)?;
                let out = self.observe_seq_row_output(row.seq_id, slot, exact_out, greedy);
                return Ok((out, 0));
            }
            PrefixMatch::Partial { len } => {
                slot.tokens.extend_from_slice(&salted[..len]);
                len
            }
            PrefixMatch::Miss => 0,
        };
        if let Err(err) = self.prepare_prompt_visuals_lockstep(row.seq_id, slot, start, visuals) {
            slot.non_recyclable = true;
            return Err(err);
        }
        let limit = M::chunk_rows(&slot.state).min(self.cfg.pass_rows).max(1);
        let mut output = None;
        let mut passes = 0usize;
        let mut chunk_idx = 0usize;
        while start < row.tokens.len() {
            let rem = row.tokens.len() - start;
            let raw_step = if self.stage.is_some() {
                next_pipelined_chunk(start, rem, limit)
            } else {
                rem.min(limit)
            };
            let initial_step =
                self.clamp_untapped_before_window(start, raw_step, row.tokens.len(), false);
            let step = match self.preflight_prefill_chunk(
                slot,
                PreflightChunkCtx {
                    seq_id: row.seq_id,
                    start: chunk_idx,
                    rem,
                    initial_step,
                    decoding: protected_ids.len().saturating_sub(1),
                    protected_ids,
                },
            ) {
                Ok(step) => step,
                Err(err) => {
                    if passes > 0 && (self.stage.is_some() || self.tp_size > 1) {
                        stop_group(&format!("preflight failed mid prompt step: {err:#}"));
                    }
                    slot.non_recyclable = true;
                    return Err(err);
                }
            };
            chunk_idx += 1;
            let end = start + step;
            let last = end == row.tokens.len();
            let mid_boundary = self.maybe_prepare_mid_boundary(
                &mut slot.state,
                start,
                end,
                row.tokens.len(),
                last,
            );
            slot.dirty = true;
            let (pass_out, raw_logits) = self.pass(
                &mut slot.state,
                PassArgs {
                    tokens: &row.tokens[start..end],
                    chunk_start: start,
                    visuals: slot.visuals.as_ref(),
                    prompt: true,
                    last,
                    greedy,
                },
            )?;
            slot.dirty = false;
            passes += 1;
            slot.push_prompt_tokens(start, &row.tokens[start..end]);
            if last {
                slot.visuals = None;
                self.maybe_save_mid_boundary(row.seq_id, slot, mid_boundary);
                if let Err(err) = self.model.save_checkpoint(
                    &mut self.prefix_cache,
                    &slot.state,
                    CheckpointView {
                        tokens: &slot.tokens,
                        exact_logits: raw_logits.as_ref(),
                        has_exact_logits: true,
                    },
                ) {
                    tracing::warn!(seq = row.seq_id, "prompt final checkpoint skipped: {err:#}");
                }
                output = pass_out;
            } else if should_checkpoint_prefill_span(start, end)
                || (end
                    == (row.tokens.len() / UNTAPPED_WINDOW_ALIGN_ROWS) * UNTAPPED_WINDOW_ALIGN_ROWS
                    && end > 0)
            {
                if let Err(err) = self.model.save_checkpoint(
                    &mut self.prefix_cache,
                    &slot.state,
                    CheckpointView {
                        tokens: &slot.tokens,
                        exact_logits: None,
                        has_exact_logits: false,
                    },
                ) {
                    tracing::warn!(
                        seq = row.seq_id,
                        end,
                        "prompt step checkpoint skipped: {err:#}"
                    );
                }
            }
            start = end;
        }
        Ok((
            self.observe_seq_row_output(row.seq_id, slot, output, greedy),
            passes,
        ))
    }

    /// Runs the chunk of a prompt that starts at `request.start`: one pass, which is all an engine step spends on a
    /// prompt, so that the sequences that are decoding keep going between the chunks. The chunk that ends the prompt
    /// samples; the ones before it only hand their streams on.
    #[allow(dead_code)]
    pub fn run_chunk(&mut self, request: ChunkRequest<'_>, greedy: bool) -> Result<ChunkOutcome> {
        self.run_chunk_with_visuals(request, PromptVisuals::default(), greedy)
    }

    pub fn run_chunk_with_visuals(
        &mut self,
        request: ChunkRequest<'_>,
        visuals: PromptVisuals<'_>,
        greedy: bool,
    ) -> Result<ChunkOutcome> {
        self.last_chunk_cached_tokens = 0;
        self.catch_up();
        let ChunkRequest {
            seq_id,
            start,
            tokens,
            capacity,
            ..
        } = request;
        ensure!(
            start < tokens.len() && tokens.len() <= capacity,
            "sequence {seq_id} has a chunk at {start} of a {} token prompt in a state of {capacity} positions",
            tokens.len()
        );
        if self
            .warm_next
            .as_ref()
            .is_some_and(|warm| start != 0 || warm.seq_id != seq_id || !visuals.is_empty())
        {
            self.drop_warm_next();
        }
        if start == 0 {
            self.lookahead.forget(&[seq_id]);
            ensure!(
                capacity <= self.ledger.budget(),
                "sequence {seq_id} needs {capacity} KV positions, the pool holds {}",
                self.ledger.budget()
            );
            let mut admission = self.ledger.admit(seq_id, capacity);
            if admission == Admission::Wait && self.can_swap() {
                if let Err(err) = self.flush_prefetched() {
                    if self.should_stop_group(&err, true) {
                        stop_group(&format!("flushing prefetched state failed: {err:#}"));
                    }
                    return Err(err);
                }
                admission = match self.try_admit_with_swap(seq_id, capacity, &[seq_id]) {
                    Err(error) => {
                        if self.should_stop_group(&error, false) {
                            stop_group(&format!("swapping out a state failed: {error:#}"));
                        }
                        return Err(error);
                    }
                    Ok(adm) => adm,
                };
            }
            if admission == Admission::Wait {
                // The engine runs the prompt with the fewest computed tokens first, so a prompt that waits here is picked
                // again every step and a sequence that is still prefilling would never run to release its positions. Only
                // decoding sequences, which run every step, are worth waiting for.
                ensure!(
                    self.prefilling.is_empty(),
                    "the KV pool is held by prompts that are still being prefilled: {capacity} positions for sequence {seq_id} do not fit, retry the request"
                );
                return Ok(ChunkOutcome::Waiting);
            }
            self.drop_evicted();
            self.base_capacities.insert(seq_id, capacity);
            self.prefilling.insert(seq_id);
        } else if let Some(swapped) = self.swapped.get(&seq_id) {
            let at = M::PrefixCache::hibernated_seqlen(&swapped.hibernated);
            let swapped_capacity = swapped.capacity;
            let ahead = self.lookahead.claim(seq_id, start);
            ensure!(
                at == ahead.unwrap_or(start),
                "sequence {seq_id} state is at position {at} but the chunk starts at {start}"
            );
            if let Some(end) = ahead {
                return Ok(ChunkOutcome::Pending {
                    processed: end - start,
                });
            }
            if let Err(err) = self.flush_prefetched() {
                if self.should_stop_group(&err, true) {
                    stop_group(&format!("flushing prefetched state failed: {err:#}"));
                }
                return Err(err);
            }
            let admission = match self.try_admit_with_swap(seq_id, swapped_capacity, &[seq_id]) {
                Err(error) => {
                    if self.should_stop_group(&error, false) {
                        stop_group(&format!("swapping out a state failed: {error:#}"));
                    }
                    return Err(error);
                }
                Ok(adm) => adm,
            };
            if admission == Admission::Wait {
                return Ok(ChunkOutcome::Waiting);
            }
            if let Err(error) = self.swap_in_admitted_slot(seq_id, &[seq_id], true) {
                self.ledger.release(&[seq_id]);
                self.drop_evicted();
                if self.should_stop_group(&error, false) {
                    stop_group(&format!("resuming a swapped state failed: {error:#}"));
                }
                return Err(error);
            }
        } else {
            let slot = self.states.get(seq_id).with_context(|| {
                format!("sequence {seq_id} has no model state: it was freed or never prefilled")
            })?;
            let at = M::seqlen(&slot.state);
            // The state leads the engine by the chunk that ran ahead of this request, if one did.
            let ahead = self.lookahead.claim(seq_id, start);
            ensure!(
                at == ahead.unwrap_or(start),
                "sequence {seq_id} state is at position {at} but the chunk starts at {start}"
            );
            if let Some(end) = ahead {
                return Ok(ChunkOutcome::Pending {
                    processed: end - start,
                });
            }
        }
        let greedy = greedy && self.cfg.head == Glm5NextHead::Auto;
        match self.run_chunk_passes(request, visuals, greedy) {
            Err(error) => {
                if self.should_stop_group(&error, true) {
                    stop_group(&format!("forward failed: {error:#}"));
                }
                Err(error)
            }
            Ok(out) => Ok(out),
        }
    }

    fn run_chunk_passes(
        &mut self,
        request: ChunkRequest<'_>,
        visuals: PromptVisuals<'_>,
        greedy: bool,
    ) -> Result<ChunkOutcome> {
        if let Err(err) = self.flush_prefetched() {
            if self.should_stop_group(&err, true) {
                stop_group(&format!("flushing prefetched state failed: {err:#}"));
            }
            return Err(err);
        }
        let ChunkRequest {
            seq_id,
            start,
            tokens,
            capacity,
            max_new_remaining,
            stop_tokens,
            speculate,
        } = request;
        let protected = [seq_id];
        let mut slot = if start == 0 {
            self.open_state_lockstep(seq_id, capacity, true)?
        } else {
            self.states.checkout(seq_id)?
        };
        let mut prefix_hit_tokens = 0usize;
        let cur = if start == 0 {
            slot.prompt_sample = self.prompt_samples.remove(&seq_id);
            self.init_slot_think(&mut slot, seq_id, tokens);
            slot.image_spans = visuals.spans.to_vec();
            let salted = salted_prefix_tokens(tokens, &slot.image_spans);
            let matched = match self.lookup_prefix_lockstep(seq_id, &salted, &mut slot, &protected)
            {
                Ok(m) => m,
                Err(err) => {
                    let rendered = format!("{err:#}");
                    if rendered.contains(LOCKSTEP_ABORTED_TAG)
                        || rendered.contains(RECOVERABLE_OOM_TAG)
                    {
                        drop(slot);
                        self.abort_sequence_lockstep(seq_id)?;
                    } else {
                        slot.non_recyclable = true;
                        self.states.put_back(seq_id, slot);
                    }
                    return Err(err);
                }
            };
            let cur = match matched {
                PrefixMatch::Exact { logits } => {
                    slot.tokens.extend_from_slice(&salted);
                    slot.prompt_sample = None;
                    slot.spec.set_drafts(Vec::new());
                    let exact_out = self.exact_row_output(logits, greedy)?;
                    let row_out = self.observe_seq_row_output(seq_id, &mut slot, exact_out, greedy);
                    self.states.put_back(seq_id, slot);
                    self.prefilling.remove(&seq_id);
                    self.slot_alloc_gen = self.slot_alloc_gen.wrapping_add(1);
                    self.finish_zero_pass_step()?;
                    self.last_chunk_cached_tokens = tokens.len();
                    return Ok(ChunkOutcome::Done {
                        processed: tokens.len(),
                        output: self.assemble(row_out.into_iter().collect(), 1)?,
                    });
                }
                PrefixMatch::Partial { len } => {
                    slot.tokens.extend_from_slice(&salted[..len]);
                    prefix_hit_tokens = len;
                    len
                }
                PrefixMatch::Miss => 0,
            };
            if let Err(err) = self.prepare_prompt_visuals_lockstep(seq_id, &mut slot, cur, visuals)
            {
                let rendered = format!("{err:#}");
                if rendered.contains(LOCKSTEP_ABORTED_TAG) || rendered.contains(RECOVERABLE_OOM_TAG)
                {
                    drop(slot);
                    self.abort_sequence_lockstep(seq_id)?;
                } else {
                    slot.non_recyclable = true;
                    self.states.put_back(seq_id, slot);
                    self.prefilling.remove(&seq_id);
                }
                return Err(err);
            }
            cur
        } else {
            start
        };
        // The state of the prompt being run is not in the book; the other prompts that began are.
        let decoding = (self.states.live() + self.swapped.len())
            .saturating_sub(self.prefilling.len().saturating_sub(1));
        let prompt_sample = if greedy {
            Some(RowSampleSpec::greedy())
        } else {
            slot.prompt_sample
        };
        let speculate =
            self.can_speculate_prefill(prompt_sample.is_some(), speculate, max_new_remaining);
        slot.speculate_prefill = speculate;
        let initial_step = self.clamp_untapped_before_window(
            cur,
            self.chunk_step(&slot.state, cur, tokens.len(), decoding),
            tokens.len(),
            speculate,
        );
        let rem = tokens.len() - cur;
        let window_start = tokens.len().saturating_sub(WINDOW);
        let held_warm = self.warm_next.take().filter(|warm| {
            self.embed
                && !self.head
                && start == 0
                && cur == 0
                && visuals.is_empty()
                && warm.seq_id == seq_id
                && warm.capacity == capacity
                && warm.step == initial_step
                && initial_step < tokens.len()
                && !(speculate && initial_step > window_start)
                && warm.tokens_prefix == tokens[..warm.step]
        });
        let step = match self.preflight_prefill_chunk(
            &mut slot,
            PreflightChunkCtx {
                seq_id,
                start,
                rem,
                initial_step,
                decoding,
                protected_ids: &protected,
            },
        ) {
            Ok(s) => s,
            Err(err) => {
                drop(held_warm);
                let rendered = format!("{err:#}");
                if rendered.contains(LOCKSTEP_ABORTED_TAG) || rendered.contains(RECOVERABLE_OOM_TAG)
                {
                    drop(slot);
                    self.abort_sequence_lockstep(seq_id)?;
                } else {
                    slot.non_recyclable = true;
                    self.states.put_back(seq_id, slot);
                }
                return Err(err);
            }
        };
        let end = cur + step;
        let last = end == tokens.len();
        let mut ran_warm = false;
        let warm_res = if let Some(warm) = held_warm {
            if step == warm.step && !last && !(speculate && end > window_start) {
                ran_warm = true;
                slot.state = warm.state;
                slot.dirty = true;
                let streams = warm.streams;
                (|| -> Result<()> {
                    let runtime = self
                        .stage
                        .clone()
                        .context("a stage without the head needs a pipeline link")?;
                    while self.window.must_wait() {
                        self.collect_ack(&runtime)?;
                    }
                    let forward = runtime.begin_forward();
                    self.hand_off_streams(&forward, &streams, step)?;
                    forward.finish()?;
                    self.window.sent(0);
                    Ok(())
                })()
                .map(|()| (None, None))
            } else {
                drop(warm);
                Ok((None, None))
            }
        } else {
            Ok((None, None))
        };
        let mut mid_boundary = None;
        let pass_res = if ran_warm {
            warm_res
        } else {
            slot.dirty = true;
            mid_boundary =
                self.maybe_prepare_mid_boundary(&mut slot.state, cur, end, tokens.len(), last);
            if speculate && end > window_start {
                self.pass_tapped_prefill(
                    &mut slot,
                    TappedPrefillArgs {
                        tokens,
                        cur,
                        end,
                        window_start,
                        last,
                    },
                )
                .map(|raw_logits| (None, raw_logits))
            } else {
                self.pass(
                    &mut slot.state,
                    PassArgs {
                        tokens: &tokens[cur..end],
                        chunk_start: cur,
                        visuals: slot.visuals.as_ref(),
                        prompt: true,
                        last,
                        greedy,
                    },
                )
            }
        };
        let (output, raw_logits) = match pass_res {
            Ok(pair) => {
                slot.dirty = false;
                pair
            }
            Err(err) => {
                slot.non_recyclable = true;
                self.states.put_back(seq_id, slot);
                return Err(err);
            }
        };
        self.last_chunk_cached_tokens = prefix_hit_tokens;
        slot.push_prompt_tokens(cur, &tokens[cur..end]);
        if last {
            slot.visuals = None;
            self.maybe_save_mid_boundary(seq_id, &mut slot, mid_boundary);
            if let Err(err) = self.model.save_checkpoint(
                &mut self.prefix_cache,
                &slot.state,
                CheckpointView {
                    tokens: &slot.tokens,
                    exact_logits: raw_logits.as_ref(),
                    has_exact_logits: true,
                },
            ) {
                tracing::warn!(seq = seq_id, "prefix final checkpoint skipped: {err:#}");
            }
        } else {
            if !self.embed {
                if let Some(rt) = self.stage.clone() {
                    self.flush_ack(&rt)?;
                }
            }
            if should_checkpoint_prefill_span(cur, end)
                || (end == (tokens.len() / UNTAPPED_WINDOW_ALIGN_ROWS) * UNTAPPED_WINDOW_ALIGN_ROWS
                    && end > 0)
            {
                if let Err(err) = self.model.save_checkpoint(
                    &mut self.prefix_cache,
                    &slot.state,
                    CheckpointView {
                        tokens: &slot.tokens,
                        exact_logits: None,
                        has_exact_logits: false,
                    },
                ) {
                    tracing::warn!(seq = seq_id, end, "prefix step checkpoint skipped: {err:#}");
                }
            }
        }
        let processed = end - start;
        if !last {
            if self.stage.is_some() {
                self.lookahead.track(seq_id, tokens, end);
            }
            self.states.put_back(seq_id, slot);
            return Ok(ChunkOutcome::Pending { processed });
        }
        self.lookahead.forget(&[seq_id]);
        self.prefilling.remove(&seq_id);
        self.slot_alloc_gen = self.slot_alloc_gen.wrapping_add(1);
        slot.prompt_sample = None;
        self.finish_step()?;
        self.try_warm_next_prompt(max_new_remaining != 1);
        let res = if speculate {
            let sample = prompt_sample.unwrap_or_else(RowSampleSpec::greedy);
            let spec_res = self.finish_speculative_prefill(
                &mut slot,
                SpecPrefillFinish {
                    seq_id,
                    raw_logits,
                    prompt_len: tokens.len(),
                    stop_tokens,
                    sample,
                },
            );
            self.states.put_back(seq_id, slot);
            Ok(ChunkOutcome::Done {
                processed,
                output: spec_res?,
            })
        } else {
            slot.spec.set_drafts(Vec::new());
            let output = self.observe_seq_row_output(seq_id, &mut slot, output, greedy);
            self.states.put_back(seq_id, slot);
            Ok(ChunkOutcome::Done {
                processed,
                output: self.assemble(output.into_iter().collect(), 1)?,
            })
        };
        if self
            .model
            .available_pass_bytes()
            .is_some_and(|avail| avail < PREFILL_END_TRIM_FREE_BYTES)
        {
            trim_cuda_mempool(self.model.device(), 0);
        } else if self
            .model
            .available_device_bytes()
            .is_some_and(|avail| avail < PREFILL_END_TRIM_FREE_BYTES)
        {
            trim_cuda_mempool(self.model.device(), PREFILL_END_KEEP_POOL_BYTES);
        }
        res
    }

    fn maybe_prepare_mid_boundary(
        &self,
        state: &mut M::Cache,
        cur: usize,
        end: usize,
        len: usize,
        last: bool,
    ) -> Option<usize> {
        if !last || !self.model.supports_mid_chunk_kda_checkpoint() {
            return None;
        }
        let boundary = (len / UNTAPPED_WINDOW_ALIGN_ROWS) * UNTAPPED_WINDOW_ALIGN_ROWS;
        if boundary > cur && boundary < end {
            self.model
                .prepare_mid_chunk_kda_checkpoint(&self.prefix_cache, state, boundary - cur);
            Some(boundary)
        } else {
            None
        }
    }

    fn maybe_save_mid_boundary(
        &mut self,
        seq_id: usize,
        slot: &mut Slot<M::Cache, M::SpecState>,
        boundary: Option<usize>,
    ) {
        let Some(boundary) = boundary else {
            return;
        };
        if slot.tokens.len() < boundary {
            return;
        }
        if let Err(err) = self.model.save_mid_boundary_checkpoint(
            &mut self.prefix_cache,
            &mut slot.state,
            &slot.tokens[..boundary],
        ) {
            tracing::warn!(
                seq = seq_id,
                boundary,
                "prefix mid boundary checkpoint skipped: {err:#}"
            );
        }
    }

    fn try_warm_next_prompt(&mut self, will_decode_current: bool) {
        if !self.embed || self.head || self.stage.is_none() || self.warm_next.is_some() {
            return;
        }
        if self.tp_size > 1 && self.stage_vote_ring.is_none() {
            self.next_prefill_hint = None;
            return;
        }
        let local_ready = self.next_prefill_hint.take().and_then(|hint| {
            if self.states.get(hint.seq_id).is_some()
                || self.swapped.contains_key(&hint.seq_id)
                || self.prefilling.contains(&hint.seq_id)
                || hint.tokens.len() <= WINDOW
                || hint.capacity > self.ledger.budget()
                || !self.ledger.can_admit(hint.capacity)
                || self
                    .model
                    .has_prefix_match(&self.prefix_cache, &hint.tokens)
            {
                return None;
            }
            let decoding_next =
                (self.states.live() + usize::from(will_decode_current) + self.swapped.len())
                    .saturating_sub(self.prefilling.len());
            let state = match self.model.new_cache(hint.capacity, self.cfg.kv) {
                Ok(s) => s,
                Err(err) => {
                    tracing::debug!(seq = hint.seq_id, "warm_next state alloc skipped: {err:#}");
                    return None;
                }
            };
            let raw = self.chunk_step(&state, 0, hint.tokens.len(), decoding_next);
            let step = self.clamp_untapped_before_window(0, raw, hint.tokens.len(), true);
            let window_start = hint.tokens.len().saturating_sub(WINDOW);
            if step == 0 || step >= hint.tokens.len() || step > window_start {
                return None;
            }
            // Include reusable CUDA mempool slabs so warm_next fires after prior chunks warm the pool.
            let need = self
                .model
                .pass_cost_bytes(step)
                .saturating_add(PREFLIGHT_SAFETY_MARGIN_BYTES);
            if !self.has_pass_headroom(need) {
                return None;
            }
            Some((hint, step, state))
        });
        match self.stage_vote_all_ok(local_ready.is_some()) {
            Ok(true) => {}
            Ok(false) => return,
            Err(err) => {
                stop_group(&format!("warm_next readiness vote failed: {err:#}"));
            }
        }
        let (hint, step, mut state) = local_ready.expect("stage_vote_all_ok verified Some");
        let res = Tensor::from_slice(
            &hint.tokens[..step],
            (1, step),
            &self.model.ids_device(true, step),
        )
        .map_err(anyhow::Error::from)
        .and_then(|ids| {
            self.model.forward(
                &mut state,
                Glm5NextStageIn::Ids(&ids),
                Glm5NextHeadMode::Logits,
                false,
            )
        });
        let healthy = cuda_context_is_healthy()
            && res
                .as_ref()
                .err()
                .is_none_or(|e| !is_sticky_device_rendered(&format!("{e:#}")));
        match self.stage_vote_all_ok(healthy) {
            Ok(true) => {}
            Ok(false) => {
                stop_group("warm_next encountered unhealthy device");
            }
            Err(err) => {
                stop_group(&format!("warm_next health vote failed: {err:#}"));
            }
        }
        let streams_opt = match res {
            Ok(Glm5NextStageOut::Streams(streams)) => Some(streams),
            Ok(_) => None,
            Err(err) => {
                tracing::debug!(
                    seq = hint.seq_id,
                    step,
                    "warm_next forward skipped: {err:#}"
                );
                None
            }
        };
        match self.stage_vote_all_ok(streams_opt.is_some()) {
            Ok(true) => {
                self.warm_next = Some(WarmNextPrompt {
                    seq_id: hint.seq_id,
                    tokens_prefix: hint.tokens[..step].to_vec(),
                    capacity: hint.capacity,
                    step,
                    state,
                    streams: streams_opt.expect("stage_vote_all_ok verified Some"),
                });
            }
            Ok(false) => {}
            Err(err) => {
                stop_group(&format!("warm_next commit vote failed: {err:#}"));
            }
        }
    }

    fn pass_tapped_prefill(
        &mut self,
        slot: &mut Slot<M::Cache, M::SpecState>,
        args: TappedPrefillArgs<'_>,
    ) -> Result<Option<Tensor>> {
        let TappedPrefillArgs {
            tokens,
            cur,
            end,
            window_start,
            last,
        } = args;
        let rows = end - cur;
        let stage = self.stage.clone();
        let runtime = stage.as_deref();
        let forward = runtime.map(StageRuntime::begin_forward);
        if !self.embed {
            if let Some(runtime) = runtime {
                self.flush_ack(runtime)?;
            }
        }
        let (incoming, front_taps) = match &forward {
            Some(forward) if !self.embed => {
                let (streams, taps) = self.receive_tapped(forward, rows)?;
                (Some(streams), taps)
            }
            _ => (None, Vec::new()),
        };
        let ids;
        let embeds;
        let input = match &incoming {
            Some(streams) => Glm5NextStageIn::Streams(streams),
            None => {
                let ids_dev = self.model.ids_device(true, rows);
                ids = Tensor::from_slice(&tokens[cur..end], (1, rows), &ids_dev)?;
                if let Some(vis) = slot.visuals.as_ref().filter(|v| v.overlaps(cur..end)) {
                    embeds = self.model.embed_chunk_with_visuals(&ids, cur, &vis.spans)?;
                    Glm5NextStageIn::Embeds(&embeds)
                } else {
                    Glm5NextStageIn::Ids(&ids)
                }
            }
        };
        let head_out = if last {
            TapHeadOut::Logits
        } else {
            TapHeadOut::None
        };
        let ctx_start = cur.max(window_start);
        let tail_len = end - ctx_start;
        let tap_tail = (self.head && tail_len < rows).then_some(tail_len);
        let (out, own_taps) =
            self.model
                .forward_tapped_prefill_tail(&mut slot.state, input, head_out, tap_tail)?;
        let raw_logits = if !self.head {
            let Glm5NextStageOut::Streams(streams) = out else {
                bail!("first stage tapped prefill did not return streams");
            };
            let (Some(runtime), Some(forward)) = (runtime, &forward) else {
                bail!("a stage without the head needs a pipeline link");
            };
            while self.window.must_wait() {
                self.collect_ack(runtime)?;
            }
            self.hand_off_tapped(forward, &streams, Some(&own_taps), rows)?;
            self.window.sent(0);
            None
        } else {
            let raw_offset = ctx_start - cur;
            let own_trimmed = own_taps
                .first()
                .is_some_and(|t| t.dim(0).ok() == Some(tail_len) && tail_len < rows);
            let trimmed_front: Vec<Tensor> = if own_trimmed && raw_offset > 0 {
                front_taps
                    .iter()
                    .map(|t| t.narrow(0, raw_offset, tail_len))
                    .collect::<candle_core::Result<Vec<_>>>()?
            } else {
                Vec::new()
            };
            let (front_ref, offset) = if own_trimmed {
                (
                    if trimmed_front.is_empty() {
                        front_taps.as_slice()
                    } else {
                        trimmed_front.as_slice()
                    },
                    0,
                )
            } else {
                (front_taps.as_slice(), raw_offset)
            };
            self.model.append_drafter_context(
                &mut slot.spec,
                TapInput {
                    front: front_ref,
                    own: &own_taps,
                    offset,
                    len: tail_len,
                    first_pos: ctx_start,
                },
            )?;
            match out {
                Glm5NextStageOut::Logits(logits) => last.then_some(logits),
                Glm5NextStageOut::Streams(_) if !last => None,
                Glm5NextStageOut::Streams(_) => {
                    bail!("final tapped prefill chunk on head stage returned streams")
                }
                Glm5NextStageOut::Tokens(_) => {
                    bail!("unexpected token output during tapped prefill")
                }
            }
        };
        if let Some(forward) = &forward {
            forward.finish()?;
            self.ack_pending = !self.embed;
        }
        Ok(raw_logits)
    }

    /// One pass of `tokens` through this stage: receive or embed, the layers, then hand on or take the head's result.
    fn pass(
        &mut self,
        cache: &mut M::Cache,
        args: PassArgs<'_>,
    ) -> Result<(Option<RowOutput>, Option<Tensor>)> {
        self.pass_with(cache, args, PassSend::Now)
    }

    fn pass_with(
        &mut self,
        cache: &mut M::Cache,
        args: PassArgs<'_>,
        send: PassSend,
    ) -> Result<(Option<RowOutput>, Option<Tensor>)> {
        let PassArgs {
            tokens,
            chunk_start,
            visuals,
            prompt,
            last,
            greedy,
        } = args;
        let stage = self.stage.clone();
        let runtime = stage.as_deref();
        let forward = runtime
            .filter(|_| send == PassSend::Now)
            .map(StageRuntime::begin_forward);
        let rows = tokens.len();
        if !self.embed {
            if let Some(runtime) = runtime {
                self.flush_ack(runtime)?;
            }
        }
        let incoming = match &forward {
            Some(forward) if !self.embed => Some(self.receive_streams_shaped(forward, 1, rows)?),
            _ => None,
        };
        let ids;
        let embeds;
        let input = match &incoming {
            Some(streams) => Glm5NextStageIn::Streams(streams),
            None => {
                ids = Tensor::from_slice(tokens, (1, rows), &self.model.ids_device(prompt, rows))?;
                if let Some(vis) =
                    visuals.filter(|v| prompt && v.overlaps(chunk_start..chunk_start + rows))
                {
                    embeds = self
                        .model
                        .embed_chunk_with_visuals(&ids, chunk_start, &vis.spans)?;
                    Glm5NextStageIn::Embeds(&embeds)
                } else {
                    Glm5NextStageIn::Ids(&ids)
                }
            }
        };
        if self.head && prompt && !last {
            self.model.advance_prefill(cache, input)?;
            if let Some(forward) = &forward {
                forward.finish()?;
                self.ack_pending = !self.embed;
            }
            return Ok((None, None));
        }
        let head = if self.head && !prompt && greedy {
            Glm5NextHeadMode::GreedyHost
        } else {
            Glm5NextHeadMode::Logits
        };
        let graph = !prompt && self.cfg.decode == Glm5NextDecode::Graph;
        let out = self.model.forward(cache, input, head, graph)?;
        let (output, raw_logits) = match out {
            Glm5NextStageOut::Streams(streams) => {
                if send == PassSend::Held {
                    self.lookahead.hold(streams);
                    return Ok((None, None));
                }
                let (Some(runtime), Some(forward)) = (runtime, &forward) else {
                    bail!("a stage without the head needs a pipeline link");
                };
                // A full window clears only once the next stage is through an earlier chunk: time for the planned one.
                if self.window.must_wait() {
                    self.warm_ahead()?;
                }
                while self.window.must_wait() {
                    self.collect_ack(runtime)?;
                }
                self.hand_off_streams(forward, &streams, rows)?;
                self.window.sent(0);
                (None, None)
            }
            Glm5NextStageOut::Tokens(tokens) => {
                let ids = tokens.read()?;
                let token = ids.first().copied().context("the head produced no token")?;
                (last.then_some(RowOutput::Token(token)), None)
            }
            Glm5NextStageOut::Logits(logits) => {
                if !last {
                    (None, None)
                } else {
                    let row = if greedy {
                        RowOutput::Token(argmax_token(&logits)?)
                    } else {
                        RowOutput::Logits(logits.reshape((1, ()))?.to_dtype(DType::F32)?)
                    };
                    (Some(row), Some(logits))
                }
            }
        };
        if let Some(forward) = &forward {
            forward.finish()?;
            self.ack_pending = !self.embed;
        }
        Ok((output, raw_logits))
    }

    /// Publishes the acknowledgement of the previous pass, now that another one follows it.
    fn flush_ack(&mut self, runtime: &StageRuntime) -> Result<()> {
        if std::mem::take(&mut self.ack_pending) {
            runtime.exchange_outcomes(0, Vec::new)?;
        }
        Ok(())
    }

    /// Waits for the answer to the oldest unconfirmed handoff.
    fn collect_ack(&mut self, runtime: &StageRuntime) -> Result<()> {
        let rows = self.window.acked().context("no handoff is in flight")?;
        let early = runtime.exchange_outcomes(rows, Vec::new)?;
        ensure!(
            early.is_empty(),
            "a sampled record arrived before the step's last pass was sent"
        );
        Ok(())
    }

    /// The first stage confirms every pass but the last, whose answer is the sampler's record.
    fn finish_step(&mut self) -> Result<()> {
        self.finish_step_before(0)
    }

    // `behind` handoffs followed the sampled pass; their answers come after the sampler's record, so they stay.
    fn finish_step_before(&mut self, behind: usize) -> Result<()> {
        self.ack_pending = false;
        let Some(runtime) = self.stage.clone() else {
            return Ok(());
        };
        if self.embed {
            while self.window.len() > 1 + behind {
                self.collect_ack(&runtime)?;
            }
            self.window.acked();
        }
        Ok(())
    }

    // Drains all unconfirmed chunk acks when a step finishes via an exact prefix cache hit without running a pass.
    fn finish_zero_pass_step(&mut self) -> Result<()> {
        let Some(runtime) = self.stage.clone() else {
            self.ack_pending = false;
            return Ok(());
        };
        if !self.embed {
            self.flush_ack(&runtime)?;
        } else {
            while !self.window.is_empty() {
                self.collect_ack(&runtime)?;
            }
        }
        Ok(())
    }

    fn hand_off_payload(
        &self,
        forward: &StageForward<'_>,
        payload: &Tensor,
        rows: usize,
    ) -> Result<()> {
        let Some(per_rank) = slice_rows(self.cfg.handoff, rows, self.tp_size) else {
            return Ok(forward.hand_off(rows, &[payload])?);
        };
        let row_elems = payload.elem_count() / rows;
        let flat = payload.reshape((rows, row_elems))?;
        let start = (self.rank * per_rank).min(rows);
        let take = per_rank.min(rows - start);
        let mine = if take == per_rank {
            flat.narrow(0, start, per_rank)?.contiguous()?
        } else if take == 0 {
            Tensor::zeros((per_rank, row_elems), flat.dtype(), flat.device())?
        } else {
            let head = flat.narrow(0, start, take)?;
            let pad = Tensor::zeros((per_rank - take, row_elems), flat.dtype(), flat.device())?;
            Tensor::cat(&[&head, &pad], 0)?
        };
        Ok(forward.hand_off(per_rank, &[&mine])?)
    }

    fn receive_payload(&self, forward: &StageForward<'_>, rows: usize) -> Result<Tensor> {
        let incoming = match slice_rows(self.cfg.handoff, rows, self.tp_size) {
            None => forward.receive(rows)?.pop(),
            Some(per_rank) => {
                let gather = self
                    .gather
                    .as_deref()
                    .context("a sliced handoff needs the stage's all-gather")?;
                match forward.receive(per_rank)?.pop() {
                    Some(mine) => Some(gather.all_gather(&mine)?.narrow(0, 0, rows)?),
                    None => None,
                }
            }
        };
        incoming.context("the handoff carried no payload")
    }

    fn hand_off_tapped(
        &self,
        forward: &StageForward<'_>,
        streams: &Tensor,
        taps: Option<&[Tensor]>,
        rows: usize,
    ) -> Result<()> {
        #[cfg(feature = "v100")]
        if let Some(bridge) = &self.handoff_bridge {
            return bridge.hand_off(forward, streams, taps, rows);
        }
        if let Some(per_rank) = slice_rows(self.cfg.handoff, rows, self.tp_size) {
            let mine = self
                .model
                .pack_sliced_handoff(streams, taps, rows, self.rank, per_rank)?;
            return Ok(forward.hand_off(per_rank, &[&mine])?);
        }
        let packed = self.model.pack_handoff(streams, taps, rows)?;
        self.hand_off_payload(forward, &packed, rows)
    }

    fn receive_tapped(
        &self,
        forward: &StageForward<'_>,
        rows: usize,
    ) -> Result<(Tensor, Vec<Tensor>)> {
        #[cfg(feature = "v100")]
        if let Some(bridge) = &self.handoff_bridge {
            return bridge.receive(forward, rows, true);
        }
        let packed = self.receive_payload(forward, rows)?;
        self.model.unpack_handoff(&packed, rows)
    }

    fn hand_off_streams(
        &self,
        forward: &StageForward<'_>,
        streams: &Tensor,
        rows: usize,
    ) -> Result<()> {
        #[cfg(feature = "v100")]
        if let Some(bridge) = &self.handoff_bridge {
            return bridge.hand_off_untapped(forward, streams, rows, self.dynamic_link.as_deref());
        }
        if let Some(link) = &self.dynamic_link {
            let stream_elems = self.streams * self.hidden;
            let flat = if streams.dtype() == STREAM_DTYPE {
                streams.reshape((rows, stream_elems))?
            } else {
                streams
                    .to_dtype(STREAM_DTYPE)?
                    .reshape((rows, stream_elems))?
            };
            let Some(per_rank) = slice_rows(self.cfg.handoff, rows, self.tp_size) else {
                let contiguous = flat.contiguous()?;
                return Ok(link.send_hidden_elems(forward.ticket(), rows, &contiguous)?);
            };
            let start = (self.rank * per_rank).min(rows);
            let take = per_rank.min(rows - start);
            let mine = if take == per_rank {
                flat.narrow(0, start, per_rank)?.contiguous()?
            } else if take == 0 {
                Tensor::zeros((per_rank, stream_elems), STREAM_DTYPE, flat.device())?
            } else {
                let head = flat.narrow(0, start, take)?.contiguous()?;
                let pad =
                    Tensor::zeros((per_rank - take, stream_elems), STREAM_DTYPE, flat.device())?;
                Tensor::cat(&[&head, &pad], 0)?
            };
            return Ok(link.send_hidden_elems(forward.ticket(), per_rank, &mine)?);
        }
        if self.model.uses_tapped_handoff() {
            return self.hand_off_tapped(forward, streams, None, rows);
        }
        self.hand_off_payload(forward, streams, rows)
    }

    fn receive_streams_shaped(
        &self,
        forward: &StageForward<'_>,
        batch: usize,
        seq_len: usize,
    ) -> Result<Tensor> {
        let rows = batch * seq_len;
        #[cfg(feature = "v100")]
        if let Some(bridge) = &self.handoff_bridge {
            return Ok(bridge
                .receive_with_link(forward, rows, false, self.dynamic_link.as_deref())?
                .0
                .reshape((batch, seq_len, self.streams, self.hidden))?);
        }
        if let Some(link) = &self.dynamic_link {
            let stream_elems = self.streams * self.hidden;
            let streams = match slice_rows(self.cfg.handoff, rows, self.tp_size) {
                None => link.recv_hidden_elems(
                    forward.ticket(),
                    rows,
                    stream_elems,
                    self.model.device(),
                )?,
                Some(per_rank) => {
                    let gather = self
                        .gather
                        .as_deref()
                        .context("a sliced handoff needs the stage's all-gather")?;
                    let mine = link.recv_hidden_elems(
                        forward.ticket(),
                        per_rank,
                        stream_elems,
                        self.model.device(),
                    )?;
                    gather.all_gather(&mine)?.narrow(0, 0, rows)?
                }
            };
            return Ok(streams.reshape((batch, seq_len, self.streams, self.hidden))?);
        }
        let streams = if self.model.uses_tapped_handoff() {
            self.receive_tapped(forward, rows)?.0
        } else {
            self.receive_payload(forward, rows)?
        };
        Ok(streams.reshape((batch, seq_len, self.streams, self.hidden))?)
    }
}

impl<M: PassModel> Glm5NextRunner<M> {
    fn clamp_untapped_before_window(
        &self,
        cur: usize,
        step: usize,
        len: usize,
        speculate: bool,
    ) -> usize {
        // Only split untapped rows before the drafter window under PP2 IPC handoff; TP8 gathers taps on GPU.
        if self.stage.is_some() && speculate && self.model.has_drafter() && self.cfg.spec_k > 0 {
            let window_start = len.saturating_sub(WINDOW);
            let untapped_end = window_start & !(UNTAPPED_WINDOW_ALIGN_ROWS - 1);
            if cur < untapped_end
                && cur + step > window_start
                && untapped_end - cur >= super::plan::TAIL_MIN_ROWS
            {
                return untapped_end - cur;
            }
        }
        let last_block_end = (len / UNTAPPED_WINDOW_ALIGN_ROWS) * UNTAPPED_WINDOW_ALIGN_ROWS;
        if last_block_end > 0
            && last_block_end < len
            && cur < last_block_end
            && cur + step > last_block_end
            && !(self.model.supports_mid_chunk_kda_checkpoint() && cur + step == len)
        {
            return last_block_end - cur;
        }
        step
    }

    // Rows of the chunk at `cur` of a `len` token prompt while `decoding` other sequences decode between its chunks.
    fn chunk_step(&self, state: &M::Cache, cur: usize, len: usize, decoding: usize) -> usize {
        warm_policy::mixed_chunk_step(
            MixedChunkCtx {
                pass_rows: self.cfg.pass_rows,
                shared_rows: self.cfg.shared_rows,
                state_chunk_rows: M::chunk_rows(state),
                cur,
                len,
                decoding,
                pipelined: self.stage.is_some(),
            },
            next_pipelined_chunk,
        )
    }

    // Plans the chunk behind a step of decode rows, each a pass: the engine's next pick, cut as its request would be now.
    fn plan_ahead(&mut self, rows: &[StepRow]) -> Result<()> {
        if rows.iter().any(|row| row.prompt) {
            return Ok(());
        }
        let Some(candidate) = self.lookahead.candidate() else {
            return Ok(());
        };
        if self.swapped.contains_key(&candidate.seq_id) {
            return Ok(());
        }
        let slot = self.states.get(candidate.seq_id).with_context(|| {
            format!(
                "sequence {} is between two prompt chunks without a model state",
                candidate.seq_id
            )
        })?;
        let decoding =
            (self.states.live() + self.swapped.len()).saturating_sub(self.prefilling.len());
        let speculate = slot.speculate_prefill;
        let raw_step = self.chunk_step(&slot.state, candidate.start, candidate.len, decoding);
        let step =
            self.clamp_untapped_before_window(candidate.start, raw_step, candidate.len, speculate);
        if !warm_policy::can_plan_ahead_chunk(
            candidate.start,
            step,
            candidate.len,
            speculate && self.model.has_drafter() && self.cfg.spec_k > 0,
        ) {
            return Ok(());
        }
        let need = self
            .model
            .pass_cost_bytes(step)
            .saturating_add(PREFLIGHT_SAFETY_MARGIN_BYTES);
        if !self.vote_all_ok(self.has_pass_headroom(need))? {
            return Ok(());
        }
        self.lookahead.plan(candidate, step);
        Ok(())
    }

    // The first stage's layers for the planned chunk; the streams are held until `send_ahead`.
    fn warm_ahead(&mut self) -> Result<()> {
        if !self.embed {
            return Ok(());
        }
        let Some(chunk) = self.lookahead.unheld().cloned() else {
            return Ok(());
        };
        let mut slot = self.states.checkout(chunk.seq_id)?;
        let result = self.pass_with(
            &mut slot.state,
            PassArgs {
                tokens: chunk.rows(),
                chunk_start: chunk.range.start,
                visuals: slot.visuals.as_ref(),
                prompt: true,
                last: false,
                greedy: false,
            },
            PassSend::Held,
        );
        if result.is_ok() {
            slot.push_prompt_tokens(chunk.range.start, chunk.rows());
        }
        self.states.put_back(chunk.seq_id, slot);
        result.map(|_| ())
    }

    // Hands the held chunk on behind everything this stage sent before; whether one went out.
    fn send_ahead(&mut self) -> Result<bool> {
        let Some(runtime) = self.stage.clone() else {
            return Ok(false);
        };
        let Some((chunk, streams)) = self.lookahead.take_held() else {
            return Ok(false);
        };
        while self.window.must_wait() {
            self.collect_ack(&runtime)?;
        }
        let forward = runtime.begin_forward();
        self.hand_off_streams(&forward, &streams, chunk.range.len())?;
        forward.finish()?;
        self.window.sent(0);
        self.checkpoint_ahead(&chunk)?;
        Ok(true)
    }

    // After a step's decode passes: the planned chunk's layers unless a window wait ran them, then its handoff if a slot
    // is free beside the sampled pass; with one slot it waits for the next entry. Returns the handoffs behind that pass.
    fn send_behind(&mut self) -> Result<usize> {
        self.warm_ahead()?;
        if !self.lookahead.sends_behind() {
            return Ok(0);
        }
        Ok(usize::from(self.send_ahead()?))
    }

    // A later stage's pass over the planned chunk.
    fn run_ahead(&mut self) -> Result<()> {
        let Some(chunk) = self.lookahead.take_planned() else {
            return Ok(());
        };
        let mut slot = self.states.checkout(chunk.seq_id)?;
        let result = self.pass(
            &mut slot.state,
            PassArgs {
                tokens: chunk.rows(),
                chunk_start: chunk.range.start,
                visuals: None,
                prompt: true,
                last: false,
                greedy: false,
            },
        );
        if result.is_ok() {
            slot.push_prompt_tokens(chunk.range.start, chunk.rows());
        }
        self.states.put_back(chunk.seq_id, slot);
        result?;
        self.checkpoint_ahead(&chunk)
    }

    // The prefix checkpoint a prompt chunk leaves, taken where the chunk is complete in this stage's pass order.
    fn checkpoint_ahead(&mut self, chunk: &Chunk) -> Result<()> {
        if !should_checkpoint_prefill_span(chunk.range.start, chunk.range.end) {
            return Ok(());
        }
        let slot = self.states.get(chunk.seq_id).with_context(|| {
            format!(
                "sequence {} ran a chunk ahead without a model state",
                chunk.seq_id
            )
        })?;
        if let Err(err) = self.model.save_checkpoint(
            &mut self.prefix_cache,
            &slot.state,
            CheckpointView {
                tokens: &slot.tokens,
                exact_logits: None,
                has_exact_logits: false,
            },
        ) {
            tracing::warn!(
                seq = chunk.seq_id,
                end = chunk.range.end,
                "prefix lookahead checkpoint skipped: {err:#}"
            );
        }
        Ok(())
    }

    // Every entry first finishes this stage's part of the chunk planned behind the last decode step, so all stages
    // stand at the same point of one pass order whatever the engine calls next.
    fn catch_up(&mut self) {
        let caught = if self.embed {
            self.send_ahead().map(|_| ())
        } else {
            self.run_ahead()
        };
        if let Err(error) = caught {
            if self.stage.is_some() || self.tp_size > 1 || self.should_stop_group(&error, true) {
                stop_group(&format!("a prompt chunk run ahead failed: {error:#}"));
            }
        }
    }
}

#[path = "spec_runner.rs"]
mod spec_runner;

#[cfg(test)]
#[path = "lookahead_tests.rs"]
mod lookahead_tests;

#[cfg(test)]
mod tests {
    use std::{
        collections::HashMap,
        sync::atomic::{AtomicUsize, Ordering},
    };

    use super::*;
    use crate::pipeline_parallel::{
        HandoffField, HandoffSpec, LoopbackLink, PipelineSchedule, RowOutcome,
    };

    const VOCAB: usize = 16;
    const STREAMS: usize = 4;
    const HIDDEN: usize = 1;
    const LAYERS: usize = 4;
    const CHUNK: usize = 5;
    const FAKE_FIRST_TAPS: usize = 2;
    const FAKE_OWN_TAPS: usize = 3;
    const SPEC_HIDDEN: usize = 32;

    struct FakeCache {
        seqlen: usize,
        seen: Vec<u32>,
    }

    struct FakeModel {
        spec: Glm5NextStageSpec,
        device: Device,
        max_ragged_batch: Arc<AtomicUsize>,
        two_peak: bool,
    }

    impl FakeModel {
        fn new(embed: bool, head: bool) -> Self {
            Self {
                spec: Glm5NextStageSpec {
                    layers: if embed { 0..2 } else { 2..LAYERS },
                    embed,
                    head,
                },
                device: Device::Cpu,
                max_ragged_batch: Arc::new(AtomicUsize::new(0)),
                two_peak: false,
            }
        }

        fn new_two_peak(embed: bool, head: bool) -> Self {
            Self {
                two_peak: true,
                ..Self::new(embed, head)
            }
        }
    }

    impl PassModel for FakeModel {
        type Cache = FakeCache;
        type PrefixCache = ();
        type SpecState = ();

        fn spec(&self) -> &Glm5NextStageSpec {
            &self.spec
        }

        fn device(&self) -> &Device {
            &self.device
        }

        fn vocab_size(&self) -> usize {
            VOCAB
        }

        fn stream_shape(&self) -> (usize, usize) {
            (STREAMS, HIDDEN)
        }

        fn new_cache(&self, _capacity: usize, _kv: Glm5NextKvFormat) -> Result<FakeCache> {
            Ok(FakeCache {
                seqlen: 0,
                seen: Vec::new(),
            })
        }

        fn new_spec_state(&self) -> Result<()> {
            Ok(())
        }

        fn new_prefix_cache(&self, _cfg: &RunnerConfig, _init: PrefixInit) {}

        fn seqlen(cache: &FakeCache) -> usize {
            cache.seqlen
        }

        fn chunk_rows(_cache: &FakeCache) -> usize {
            CHUNK
        }

        // The embedding spreads each token over the streams; the head predicts the last token plus one.
        fn forward(
            &self,
            cache: &mut FakeCache,
            input: Glm5NextStageIn<'_>,
            _head: Glm5NextHeadMode,
            _graph: bool,
        ) -> Result<Glm5NextStageOut> {
            let streams = match input {
                Glm5NextStageIn::Ids(ids) => {
                    let values = ids
                        .flatten_all()?
                        .to_vec1::<u32>()?
                        .into_iter()
                        .flat_map(|token| [token as f32; STREAMS * HIDDEN])
                        .collect::<Vec<_>>();
                    let rows = values.len() / (STREAMS * HIDDEN);
                    Tensor::from_vec(values, (1, rows, STREAMS, HIDDEN), &self.device)?
                }
                Glm5NextStageIn::Streams(streams) => streams.clone(),
                Glm5NextStageIn::Embeds(embeds) => {
                    let rows = embeds.dim(1)?;
                    let values = embeds
                        .flatten_all()?
                        .to_vec1::<f32>()?
                        .chunks(HIDDEN)
                        .flat_map(|row| row.iter().copied().cycle().take(STREAMS * HIDDEN))
                        .collect::<Vec<_>>();
                    Tensor::from_vec(values, (1, rows, STREAMS, HIDDEN), &self.device)?
                }
            };
            let tokens = streams
                .flatten_all()?
                .to_vec1::<f32>()?
                .chunks(STREAMS * HIDDEN)
                .map(|row| row[0] as u32)
                .collect::<Vec<_>>();
            cache.seqlen += tokens.len();
            cache.seen.extend(&tokens);
            if !self.spec.head {
                return Ok(Glm5NextStageOut::Streams(streams));
            }
            let last = tokens.last().copied().unwrap_or(0) as usize;
            let logits = if self.two_peak {
                let peak_a = (last + 1) % VOCAB;
                let peak_b = (last + 5) % VOCAB;
                let mut v = vec![f32::NEG_INFINITY; VOCAB];
                v[peak_a] = 2.0;
                v[peak_b] = 1.5;
                v
            } else {
                let next = (last + 1) % VOCAB;
                let mut v = vec![0f32; VOCAB];
                v[next] = 1.0;
                v
            };
            Ok(Glm5NextStageOut::Logits(Tensor::from_vec(
                logits,
                (1, 1, VOCAB),
                &self.device,
            )?))
        }

        fn forward_ragged(
            &self,
            caches: &mut [&mut FakeCache],
            input: Glm5NextStageIn<'_>,
            head: Glm5NextHeadMode,
            graph: bool,
        ) -> Result<Glm5NextStageOut> {
            self.max_ragged_batch
                .fetch_max(caches.len(), Ordering::Relaxed);
            let batch = caches.len();
            if let [cache] = caches {
                return self.forward(cache, input, head, graph);
            }
            let mut streams_out = Vec::with_capacity(batch);
            let mut logits_out = Vec::with_capacity(batch);
            for (idx, cache) in caches.iter_mut().enumerate() {
                let out = match input {
                    Glm5NextStageIn::Ids(ids) => {
                        let slice = ids.narrow(0, idx, 1)?.contiguous()?;
                        self.forward(
                            cache,
                            Glm5NextStageIn::Ids(&slice),
                            Glm5NextHeadMode::Logits,
                            graph,
                        )?
                    }
                    Glm5NextStageIn::Streams(streams) => {
                        let slice = streams.narrow(0, idx, 1)?.contiguous()?;
                        self.forward(
                            cache,
                            Glm5NextStageIn::Streams(&slice),
                            Glm5NextHeadMode::Logits,
                            graph,
                        )?
                    }
                    Glm5NextStageIn::Embeds(embeds) => {
                        let slice = embeds.narrow(0, idx, 1)?.contiguous()?;
                        self.forward(
                            cache,
                            Glm5NextStageIn::Embeds(&slice),
                            Glm5NextHeadMode::Logits,
                            graph,
                        )?
                    }
                };
                match out {
                    Glm5NextStageOut::Streams(s) => streams_out.push(s),
                    Glm5NextStageOut::Logits(l) => logits_out.push(l),
                    Glm5NextStageOut::Tokens(_) => unreachable!(),
                }
            }
            if !streams_out.is_empty() {
                Ok(Glm5NextStageOut::Streams(Tensor::cat(&streams_out, 0)?))
            } else {
                Ok(Glm5NextStageOut::Logits(Tensor::cat(&logits_out, 0)?))
            }
        }
    }

    fn config(depth: usize) -> RunnerConfig {
        RunnerConfig {
            kv: Glm5NextKvFormat::default(),
            handoff: Glm5NextHandoff::Whole,
            pass_rows: 4096,
            shared_rows: 4096,
            depth: NonZeroUsize::new(depth).unwrap(),
            head: Glm5NextHead::Logits,
            decode: Glm5NextDecode::Eager,
            microbatches: Glm5NextMicrobatches::Auto,
            kv_tokens: usize::MAX,
            gpu_cache_mib: None,
            ram_cache_mib: 0,
            serve: Glm5NextServeTuning::BASELINE,
            spec_k: DRAFTS,
        }
    }

    fn row(seq_id: usize, prompt: bool, start: usize, tokens: &[u32]) -> StepRow {
        StepRow {
            seq_id,
            prompt,
            start,
            tokens: tokens.to_vec(),
            capacity: 1024,
            max_new_remaining: 1024,
            stop_tokens: Vec::new(),
            can_lookahead: true,
            speculate: true,
            microbatch_sample: None,
        }
    }

    fn sampled_row(
        seq_id: usize,
        start: usize,
        tokens: &[u32],
        uniform: f32,
        flush_uniform: f32,
        stop_tokens: &[u32],
    ) -> StepRow {
        StepRow {
            stop_tokens: stop_tokens.to_vec(),
            microbatch_sample: Some(RowSampleSpec {
                kind: RowSampleKind::TopK {
                    inv_temp_bits: 1.0f32.to_bits(),
                    top_k: 4,
                    top_p_bits: 0.95f32.to_bits(),
                    min_p_bits: 0.0f32.to_bits(),
                },
                uniform_bits: uniform.to_bits(),
                flush_uniform_bits: flush_uniform.to_bits(),
            }),
            ..row(seq_id, false, start, tokens)
        }
    }

    fn row_limits(
        seq_id: usize,
        prompt: bool,
        start: usize,
        tokens: &[u32],
        max_new_remaining: usize,
        stop_tokens: &[u32],
    ) -> StepRow {
        StepRow {
            max_new_remaining,
            stop_tokens: stop_tokens.to_vec(),
            ..row(seq_id, prompt, start, tokens)
        }
    }

    fn argmax_rows(logits: &Tensor) -> Vec<u32> {
        let rows = logits.dim(0).unwrap();
        logits
            .reshape((rows, ()))
            .unwrap()
            .argmax(D::Minus1)
            .unwrap()
            .to_vec1::<u32>()
            .unwrap()
    }

    fn sampled(token: u32) -> RowOutcome {
        RowOutcome::Sampled(crate::sampler::Logprobs {
            token,
            logprob: 0.0,
            bytes: None,
            top_logprobs: None,
        })
    }

    fn runner(
        index: usize,
        link: Arc<dyn crate::pipeline_parallel::StageLink>,
        config: RunnerConfig,
    ) -> Glm5NextRunner<FakeModel> {
        let model = FakeModel::new(index == 0, index == 1);
        let mut runner = Glm5NextRunner::new(model, config, 0, 1, None);
        let runtime = StageRuntime::new(
            format!("{index}/2:2@test").parse().unwrap(),
            LAYERS,
            HandoffSpec::hidden(DType::F32, STREAMS * HIDDEN).unwrap(),
            PipelineSchedule::Lockstep,
            link,
            Device::Cpu,
            0,
        )
        .unwrap();
        runner.attach_stage(runtime).unwrap();
        runner
    }

    #[derive(Clone)]
    enum Action {
        Step(Vec<StepRow>),
        GreedyStep(Vec<StepRow>),
        Chunk {
            seq_id: usize,
            start: usize,
            tokens: Vec<u32>,
            capacity: usize,
        },
        GreedyChunk {
            seq_id: usize,
            start: usize,
            tokens: Vec<u32>,
            capacity: usize,
            max_new_remaining: usize,
            stop_tokens: Vec<u32>,
        },
        Release(Vec<usize>),
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    enum Event {
        Tokens(Vec<u32>),
        Pending(usize),
        Waiting,
        Released,
    }

    fn chunk(seq_id: usize, start: usize, tokens: &[u32]) -> Action {
        Action::Chunk {
            seq_id,
            start,
            tokens: tokens.to_vec(),
            capacity: 1024,
        }
    }

    fn greedy_chunk(seq_id: usize, start: usize, tokens: &[u32]) -> Action {
        Action::GreedyChunk {
            seq_id,
            start,
            tokens: tokens.to_vec(),
            capacity: 1024,
            max_new_remaining: 1024,
            stop_tokens: Vec::new(),
        }
    }

    // The sampler of the last stage publishes what its head picked; the first stage mirrors it.
    fn settle<M: PassModel>(
        runner: &Glm5NextRunner<M>,
        out: StepOutput,
        rows: usize,
        tail: bool,
    ) -> Event {
        if let StepOutput::ExchangedTokens(tokens) = out {
            return Event::Tokens(tokens);
        }
        if let StepOutput::ExchangedMultiTokens(per_seq) = out {
            return Event::Tokens(per_seq.into_iter().flatten().collect());
        }
        let runtime = runner.stage().unwrap();
        let outcomes = if tail {
            let tokens = match out {
                StepOutput::Logits(logits) => argmax_rows(&logits),
                StepOutput::Tokens(tokens) => tokens,
                StepOutput::Placeholder
                | StepOutput::ExchangedTokens(_)
                | StepOutput::ExchangedMultiTokens(_) => {
                    panic!("the last stage has the head")
                }
            };
            runtime
                .exchange_outcomes(rows, || tokens.iter().map(|&t| sampled(t)).collect())
                .unwrap()
        } else {
            assert!(matches!(out, StepOutput::Placeholder));
            runtime
                .exchange_outcomes(rows, || panic!("a mirror never samples"))
                .unwrap()
        };
        Event::Tokens(
            outcomes
                .iter()
                .map(|outcome| match outcome {
                    RowOutcome::Sampled(logprobs) => logprobs.token,
                    RowOutcome::Failed(reason) => panic!("{reason}"),
                })
                .collect(),
        )
    }

    fn act<M: PassModel>(runner: &mut Glm5NextRunner<M>, action: &Action, tail: bool) -> Event {
        match action {
            Action::Release(ids) => {
                runner.release(ids);
                Event::Released
            }
            Action::Step(rows) => {
                let out = runner.run(rows, false).unwrap();
                settle(runner, out, rows.len(), tail)
            }
            Action::GreedyStep(rows) => {
                let out = runner.run(rows, true).unwrap();
                settle(runner, out, rows.len(), tail)
            }
            Action::Chunk {
                seq_id,
                start,
                tokens,
                capacity,
            } => {
                let request = ChunkRequest {
                    seq_id: *seq_id,
                    start: *start,
                    tokens,
                    capacity: *capacity,
                    max_new_remaining: 1024,
                    stop_tokens: &[],
                    speculate: true,
                };
                match runner.run_chunk(request, false).unwrap() {
                    ChunkOutcome::Waiting => Event::Waiting,
                    ChunkOutcome::Pending { processed } => Event::Pending(processed),
                    ChunkOutcome::Done { output, .. } => settle(runner, output, 1, tail),
                }
            }
            Action::GreedyChunk {
                seq_id,
                start,
                tokens,
                capacity,
                max_new_remaining,
                stop_tokens,
            } => {
                let request = ChunkRequest {
                    seq_id: *seq_id,
                    start: *start,
                    tokens,
                    capacity: *capacity,
                    max_new_remaining: *max_new_remaining,
                    stop_tokens,
                    speculate: true,
                };
                match runner.run_chunk(request, true).unwrap() {
                    ChunkOutcome::Waiting => Event::Waiting,
                    ChunkOutcome::Pending { processed } => Event::Pending(processed),
                    ChunkOutcome::Done { output, .. } => settle(runner, output, 1, tail),
                }
            }
        }
    }

    // Both stages run the same actions, the first as a mirror and the last as the sampler; both must see the same events.
    fn run_actions(config: RunnerConfig, actions: Vec<Action>) -> Vec<Event> {
        let (head_link, tail_link) = LoopbackLink::pair();
        let tail_actions = actions.clone();
        let tail = std::thread::spawn(move || {
            let mut runner = runner(1, tail_link, config);
            tail_actions
                .iter()
                .map(|action| act(&mut runner, action, true))
                .collect::<Vec<_>>()
        });
        let mut head = runner(0, head_link, config);
        let seen: Vec<Event> = actions
            .iter()
            .map(|action| act(&mut head, action, false))
            .collect();
        let from_tail = tail.join().unwrap();
        assert_eq!(seen, from_tail, "both stages saw the same events");
        seen
    }

    // Both stages run the same steps; returns the tokens the last stage sampled for each step.
    fn two_stages(depth: usize, steps: Vec<(Vec<StepRow>, bool)>) -> Vec<Vec<u32>> {
        let actions = steps
            .into_iter()
            .map(|(rows, _)| Action::Step(rows))
            .collect();
        run_actions(config(depth), actions)
            .into_iter()
            .map(|event| match event {
                Event::Tokens(tokens) => tokens,
                other => panic!("a step ended in {other:?}"),
            })
            .collect()
    }

    #[test]
    fn a_prompt_is_chunked_and_the_last_stage_answers_for_the_last_token() {
        for depth in [1, 2, 3] {
            let prompt: Vec<u32> = (1..=12).collect();
            let out = two_stages(depth, vec![(vec![row(1, true, 0, &prompt)], false)]);
            assert_eq!(out, vec![vec![13]], "depth {depth}");
        }
    }

    #[test]
    fn decode_steps_continue_the_prompt_and_several_sequences_share_a_step() {
        for depth in [1, 2, 3] {
            let steps = vec![
                (
                    vec![row(1, true, 0, &[3, 4, 5]), row(2, true, 0, &[9; 11])],
                    false,
                ),
                (
                    vec![row(1, false, 3, &[6]), row(2, false, 11, &[10])],
                    false,
                ),
                (
                    vec![row(1, false, 4, &[7]), row(2, false, 12, &[11])],
                    false,
                ),
                (vec![row(2, false, 13, &[12])], false),
                (vec![row(1, false, 5, &[8])], false),
            ];
            let out = two_stages(depth, steps);
            assert_eq!(
                out,
                vec![vec![6, 10], vec![7, 11], vec![8, 12], vec![13], vec![9]],
                "depth {depth}"
            );
        }
    }

    #[test]
    fn many_rows_in_one_step_keep_the_stages_in_step_with_a_small_window() {
        let rows: Vec<StepRow> = (0..7)
            .map(|id| row(id, true, 0, &[id as u32 + 1, id as u32 + 2]))
            .collect();
        let decode: Vec<StepRow> = (0..7)
            .map(|id| row(id, false, 2, &[id as u32 + 3]))
            .collect();
        let out = two_stages(2, vec![(rows, false), (decode, false)]);
        assert_eq!(out[0], vec![3, 4, 5, 6, 7, 8, 9]);
        assert_eq!(out[1], vec![4, 5, 6, 7, 8, 9, 10]);
    }

    #[test]
    fn decoding_without_a_prefilled_state_or_at_another_position_is_a_plain_error() {
        let mut whole = Glm5NextRunner::new(
            {
                let mut model = FakeModel::new(true, true);
                model.spec.layers = 0..LAYERS;
                model
            },
            config(2),
            0,
            1,
            None,
        );
        let error = whole.run(&[row(1, false, 3, &[6])], false).err().unwrap();
        assert!(error.to_string().contains("no model state"), "{error}");
        whole.run(&[row(1, true, 0, &[3, 4, 5])], false).unwrap();
        let error = whole.run(&[row(1, false, 5, &[6])], false).err().unwrap();
        assert!(error.to_string().contains("position 3"), "{error}");
        assert!(whole.run(&[], false).is_err());
        assert!(whole.run(&[row(1, true, 0, &[])], false).is_err());
        let StepOutput::Logits(logits) = whole.run(&[row(1, false, 3, &[6])], false).unwrap()
        else {
            panic!("the whole model has the head");
        };
        assert_eq!(argmax_rows(&logits), vec![7]);
        whole.release(&[1]);
        assert_eq!(whole.live_states(), 0);
        assert!(whole.run(&[row(1, false, 4, &[7])], false).is_err());
    }

    #[test]
    fn a_greedy_prompt_returns_its_token_and_a_greedy_decode_without_tokens_falls_back_to_logits() {
        let mut whole = Glm5NextRunner::new(
            {
                let mut model = FakeModel::new(true, true);
                model.spec.layers = 0..LAYERS;
                model
            },
            RunnerConfig {
                head: Glm5NextHead::Auto,
                ..config(2)
            },
            0,
            1,
            None,
        );
        let StepOutput::Tokens(tokens) = whole
            .run(&[row(1, true, 0, &[3, 4, 5, 6, 7, 8])], true)
            .unwrap()
        else {
            panic!("a greedy prompt returns its token");
        };
        assert_eq!(tokens, vec![9]);
        let StepOutput::Logits(logits) = whole.run(&[row(1, false, 6, &[9])], false).unwrap()
        else {
            panic!("a step that is not greedy returns logits");
        };
        assert_eq!(argmax_rows(&logits), vec![10]);
    }

    #[test]
    fn a_prompt_in_chunks_samples_on_the_last_chunk_only() {
        let prompt: Vec<u32> = (1..=12).collect();
        for depth in [1, 2, 3] {
            let events = run_actions(
                config(depth),
                vec![
                    chunk(1, 0, &prompt),
                    chunk(1, 5, &prompt),
                    chunk(1, 10, &prompt),
                    Action::Step(vec![row(1, false, 12, &[13])]),
                ],
            );
            assert_eq!(
                events,
                vec![
                    Event::Pending(5),
                    Event::Pending(5),
                    Event::Tokens(vec![13]),
                    Event::Tokens(vec![14])
                ],
                "depth {depth}"
            );
        }
    }

    #[test]
    fn decode_steps_between_the_chunks_of_another_prompt_keep_both_stages_in_step() {
        let long: Vec<u32> = (1..=12).collect();
        for depth in [1, 2, 3] {
            let events = run_actions(
                config(depth),
                vec![
                    Action::Step(vec![row(2, true, 0, &[3, 4, 5])]),
                    chunk(1, 0, &long),
                    Action::Step(vec![row(2, false, 3, &[6])]),
                    chunk(1, 5, &long),
                    Action::Step(vec![row(2, false, 4, &[7])]),
                    chunk(1, 10, &long),
                    Action::Step(vec![row(1, false, 12, &[13]), row(2, false, 5, &[8])]),
                ],
            );
            assert_eq!(
                events,
                vec![
                    Event::Tokens(vec![6]),
                    Event::Pending(5),
                    Event::Tokens(vec![7]),
                    Event::Pending(5),
                    Event::Tokens(vec![8]),
                    Event::Tokens(vec![13]),
                    Event::Tokens(vec![14, 9]),
                ],
                "depth {depth}"
            );
        }
    }

    #[test]
    fn many_chunks_in_a_row_fill_the_window_without_a_sampling_step_in_between() {
        let prompt: Vec<u32> = (1..=14).map(|t| t % 16).collect();
        let events = run_actions(
            RunnerConfig {
                pass_rows: 2,
                ..config(2)
            },
            (0..7)
                .map(|k| chunk(1, 2 * k, &prompt))
                .chain([Action::Step(vec![row(1, false, 14, &[15])])])
                .collect(),
        );
        assert_eq!(events[..6], vec![Event::Pending(2); 6]);
        assert_eq!(events[6], Event::Tokens(vec![15]));
        assert_eq!(events[7], Event::Tokens(vec![0]));
    }

    #[test]
    fn the_second_prompt_waits_for_the_pool_until_the_first_is_released() {
        let prompt: Vec<u32> = (1..=7).collect();
        let events = run_actions(
            RunnerConfig {
                kv_tokens: 1500,
                ..config(2)
            },
            vec![
                chunk(1, 0, &prompt),
                chunk(1, 5, &prompt),
                chunk(2, 0, &prompt),
                Action::Step(vec![row(1, false, 7, &[8])]),
                chunk(2, 0, &prompt),
                Action::Release(vec![1]),
                chunk(2, 0, &prompt),
                chunk(2, 5, &prompt),
            ],
        );
        assert_eq!(
            events,
            vec![
                Event::Pending(5),
                Event::Tokens(vec![8]),
                Event::Waiting,
                Event::Tokens(vec![9]),
                Event::Waiting,
                Event::Released,
                Event::Pending(5),
                Event::Tokens(vec![8]),
            ]
        );
    }

    #[test]
    fn a_prompt_that_would_wait_for_a_prompt_still_prefilling_is_a_plain_error() {
        let mut whole = Glm5NextRunner::new(
            {
                let mut model = FakeModel::new(true, true);
                model.spec.layers = 0..LAYERS;
                model
            },
            RunnerConfig {
                kv_tokens: 1500,
                ..config(2)
            },
            0,
            1,
            None,
        );
        let prompt: Vec<u32> = (1..=7).collect();
        let request = |seq_id, start| ChunkRequest {
            seq_id,
            start,
            tokens: &prompt,
            capacity: 1024,
            max_new_remaining: 1024,
            stop_tokens: &[],
            speculate: true,
        };
        assert!(matches!(
            whole.run_chunk(request(1, 0), false).unwrap(),
            ChunkOutcome::Pending { .. }
        ));
        let error = whole.run_chunk(request(2, 0), false).err().unwrap();
        assert!(
            error.to_string().contains("still being prefilled"),
            "{error}"
        );
        assert!(matches!(
            whole.run_chunk(request(1, 5), false).unwrap(),
            ChunkOutcome::Done { .. }
        ));
        assert!(matches!(
            whole.run_chunk(request(2, 0), false).unwrap(),
            ChunkOutcome::Waiting
        ));
    }

    #[test]
    fn a_prompt_that_can_never_fit_the_pool_is_a_plain_error() {
        let mut whole = Glm5NextRunner::new(
            {
                let mut model = FakeModel::new(true, true);
                model.spec.layers = 0..LAYERS;
                model
            },
            RunnerConfig {
                kv_tokens: 512,
                ..config(2)
            },
            0,
            1,
            None,
        );
        let tokens = [1u32, 2, 3];
        let request = || ChunkRequest {
            seq_id: 1,
            start: 0,
            tokens: &tokens,
            capacity: 1024,
            max_new_remaining: 1024,
            stop_tokens: &[],
            speculate: true,
        };
        let error = whole.run_chunk(request(), false).err().unwrap();
        assert!(error.to_string().contains("needs 1024"), "{error}");
        let error = whole.run(&[row(1, true, 0, &tokens)], false).err().unwrap();
        assert!(error.to_string().contains("pool holds 512"), "{error}");
        assert_eq!(whole.live_states(), 0);
    }

    #[test]
    fn a_step_that_does_not_fit_leaves_no_reservation_behind() {
        let mut whole = Glm5NextRunner::new(
            {
                let mut model = FakeModel::new(true, true);
                model.spec.layers = 0..LAYERS;
                model
            },
            RunnerConfig {
                kv_tokens: 1500,
                ..config(2)
            },
            0,
            1,
            None,
        );
        let prompt = |id| row(id, true, 0, &[1, 2, 3]);
        assert!(whole.run(&[prompt(1), prompt(2)], false).is_err());
        assert!(whole.run(&[prompt(3)], false).is_ok());
        assert!(whole.run(&[prompt(4)], false).is_err());
        whole.release(&[3]);
        assert!(whole.run(&[prompt(4)], false).is_ok());
    }

    #[test]
    fn a_prompt_takes_small_chunks_while_other_sequences_are_live() {
        let prompt: Vec<u32> = (1..=5).collect();
        let events = run_actions(
            RunnerConfig {
                shared_rows: 2,
                ..config(2)
            },
            vec![
                chunk(1, 0, &prompt),
                Action::Release(vec![1]),
                Action::Step(vec![row(2, true, 0, &[3, 4, 5])]),
                chunk(1, 0, &prompt),
                chunk(1, 2, &prompt),
                chunk(1, 4, &prompt),
            ],
        );
        assert_eq!(
            events,
            vec![
                Event::Tokens(vec![6]),
                Event::Released,
                Event::Tokens(vec![6]),
                Event::Pending(2),
                Event::Pending(2),
                Event::Tokens(vec![6]),
            ]
        );
    }

    #[test]
    fn prompts_alone_keep_the_big_chunks_and_a_decoding_sequence_makes_them_small() {
        let prompt: Vec<u32> = (1..=5).collect();
        let events = run_actions(
            RunnerConfig {
                shared_rows: 2,
                ..config(2)
            },
            vec![
                chunk(1, 0, &prompt),
                Action::Release(vec![1]),
                chunk(2, 0, &prompt),
                Action::Release(vec![2]),
            ],
        );
        assert_eq!(
            events,
            vec![
                Event::Tokens(vec![6]),
                Event::Released,
                Event::Tokens(vec![6]),
                Event::Released,
            ]
        );
        // Two prompts alternating chunk by chunk, nobody decoding: both take the full chunk size until one is done and
        // decodes, which makes the other's chunks small.
        let long: Vec<u32> = (1..=8).collect();
        let events = run_actions(
            RunnerConfig {
                shared_rows: 2,
                ..config(2)
            },
            vec![
                chunk(1, 0, &long),
                chunk(2, 0, &long),
                chunk(1, 5, &long),
                chunk(2, 5, &long),
                chunk(2, 7, &long),
            ],
        );
        assert_eq!(
            events,
            vec![
                Event::Pending(5),
                Event::Pending(5),
                Event::Tokens(vec![9]),
                Event::Pending(2),
                Event::Tokens(vec![9]),
            ]
        );
    }

    #[test]
    fn attaching_a_runtime_for_other_layers_is_refused() {
        let (link, _) = LoopbackLink::pair();
        let mut runner = Glm5NextRunner::new(FakeModel::new(true, false), config(2), 0, 1, None);
        let runtime = StageRuntime::new(
            "0/2:3@test".parse().unwrap(),
            LAYERS,
            HandoffSpec::hidden(DType::F32, STREAMS * HIDDEN).unwrap(),
            PipelineSchedule::Lockstep,
            link,
            Device::Cpu,
            0,
        )
        .unwrap();
        assert!(runner.attach_stage(runtime).is_err());
    }

    #[test]
    fn ragged_batched_decode_packs_multiple_sequences_of_different_lengths_into_one_pass() {
        let cfg = RunnerConfig {
            microbatches: Glm5NextMicrobatches::One,
            ..config(2)
        };
        let (head_link, tail_link) = LoopbackLink::pair();
        let actions = vec![
            Action::Step(vec![
                row(1, true, 0, &[1, 2, 3]),
                row(2, true, 0, &[5; 9]),
                row(3, true, 0, &[8, 9]),
                row(4, true, 0, &[10; 6]),
            ]),
            Action::Step(vec![
                row(1, false, 3, &[4]),
                row(2, false, 9, &[6]),
                row(3, false, 2, &[10]),
                row(4, false, 6, &[11]),
            ]),
            Action::Step(vec![
                row(1, false, 4, &[5]),
                row(2, false, 10, &[7]),
                row(3, false, 3, &[11]),
                row(4, false, 7, &[12]),
            ]),
        ];
        let tail_actions = actions.clone();
        let tail = std::thread::spawn(move || {
            let mut r1 = runner(1, tail_link, cfg);
            let seen: Vec<Event> = tail_actions.iter().map(|a| act(&mut r1, a, true)).collect();
            (seen, r1.model().max_ragged_batch.load(Ordering::Relaxed))
        });
        let mut r0 = runner(0, head_link, cfg);
        let seen0: Vec<Event> = actions.iter().map(|a| act(&mut r0, a, false)).collect();
        let max0 = r0.model().max_ragged_batch.load(Ordering::Relaxed);
        let (seen1, max1) = tail.join().unwrap();
        assert_eq!(seen0, seen1);
        assert_eq!(max0, 4);
        assert_eq!(max1, 4);
        assert_eq!(
            seen0,
            vec![
                Event::Tokens(vec![4, 6, 10, 11]),
                Event::Tokens(vec![5, 7, 11, 12]),
                Event::Tokens(vec![6, 8, 12, 13]),
            ]
        );
    }

    #[test]
    fn two_microbatch_lookahead_interleaves_warm_steps_and_flushes_cleanly_on_transitions() {
        let cfg = RunnerConfig {
            head: Glm5NextHead::Auto,
            microbatches: Glm5NextMicrobatches::Auto,
            ..config(2)
        };
        let long5: Vec<u32> = (1..=8).collect();
        let actions = vec![
            greedy_chunk(1, 0, &[1, 2, 3]),
            greedy_chunk(2, 0, &[4, 5, 6, 7]),
            greedy_chunk(3, 0, &[8, 9]),
            greedy_chunk(4, 0, &[10, 11, 12, 13, 14]),
            // Cold -> warm -> warm 2x2 microbatches (FakeModel predicts (tok + 1) % 16)
            Action::GreedyStep(vec![
                row(1, false, 3, &[4]),
                row(2, false, 4, &[8]),
                row(3, false, 2, &[10]),
                row(4, false, 5, &[15]),
            ]),
            Action::GreedyStep(vec![
                row(1, false, 4, &[5]),
                row(2, false, 5, &[9]),
                row(3, false, 3, &[11]),
                row(4, false, 6, &[0]),
            ]),
            Action::GreedyStep(vec![
                row(1, false, 5, &[6]),
                row(2, false, 6, &[10]),
                row(3, false, 4, &[12]),
                row(4, false, 7, &[1]),
            ]),
            // Interleave a Pending prefill chunk while mb0=[1, 2] has lookahead in flight!
            greedy_chunk(5, 0, &long5),
            Action::GreedyStep(vec![
                row(1, false, 6, &[7]),
                row(2, false, 7, &[11]),
                row(3, false, 5, &[13]),
                row(4, false, 8, &[2]),
            ]),
            greedy_chunk(5, 5, &long5),
            // 5-sequence 2+3 microbatch decode
            Action::GreedyStep(vec![
                row(1, false, 7, &[8]),
                row(2, false, 8, &[12]),
                row(3, false, 6, &[14]),
                row(4, false, 9, &[3]),
                row(5, false, 8, &[9]),
            ]),
            // Release seq 1 mid-prefetch while mb0=[1, 2] is in flight in the mailbox!
            Action::Release(vec![1]),
            Action::GreedyStep(vec![
                row(2, false, 9, &[13]),
                row(3, false, 7, &[15]),
                row(4, false, 10, &[4]),
                row(5, false, 9, &[10]),
            ]),
            // Stop-token hit on seq 2 (predicts 15) and max_new_remaining == 1 transition on next step
            Action::GreedyStep(vec![
                row_limits(2, false, 10, &[14], 10, &[15]),
                row(3, false, 8, &[0]),
                row(4, false, 11, &[5]),
                row(5, false, 10, &[11]),
            ]),
            Action::Release(vec![2]),
            Action::GreedyStep(vec![
                row_limits(3, false, 9, &[1], 1, &[]),
                row(4, false, 12, &[6]),
                row(5, false, 11, &[12]),
            ]),
        ];
        let events = run_actions(cfg, actions);
        assert_eq!(
            events,
            vec![
                Event::Tokens(vec![4]),
                Event::Tokens(vec![8]),
                Event::Tokens(vec![10]),
                Event::Tokens(vec![15]),
                Event::Tokens(vec![5, 9, 11, 0]),
                Event::Tokens(vec![6, 10, 12, 1]),
                Event::Tokens(vec![7, 11, 13, 2]),
                Event::Pending(5),
                Event::Tokens(vec![8, 12, 14, 3]),
                Event::Tokens(vec![9]),
                Event::Tokens(vec![9, 13, 15, 4, 10]),
                Event::Released,
                Event::Tokens(vec![14, 0, 5, 11]),
                Event::Tokens(vec![15, 1, 6, 12]),
                Event::Released,
                Event::Tokens(vec![2, 7, 13]),
            ]
        );
    }

    #[derive(Default)]
    struct FakeSpecSlot {
        ctx_next: usize,
        ctx_filled: usize,
        round_idx: usize,
        drafts: Vec<u32>,
        pld: crate::models::glm5_next::pld::PldState,
    }

    impl SpecDrafts for FakeSpecSlot {
        fn drafts(&self) -> &[u32] {
            &self.drafts
        }

        fn set_drafts(&mut self, drafts: Vec<u32>) {
            if drafts.is_empty() {
                self.pld.cancel_pending();
            }
            self.drafts = drafts;
        }
    }

    struct FakeSpecCache {
        seqlen: usize,
        seen: Vec<u32>,
        pending_verify: Vec<u32>,
    }

    #[derive(Default)]
    struct FakePrefixStore {
        entries: HashMap<Vec<u32>, Option<Tensor>>,
    }

    impl PrefixSwap<FakeSpecCache> for FakePrefixStore {
        type Hibernated = ();
    }

    struct FakeSpecModel {
        spec: Glm5NextStageSpec,
        device: Device,
        true_draft_cycle: Vec<usize>,
        pld_mode: crate::models::glm5_next::pld::PldMode,
        dflash_present: bool,
        strict_ctx_sync: bool,
    }

    impl FakeSpecModel {
        fn new(embed: bool, head: bool, true_draft_cycle: Vec<usize>) -> Self {
            Self {
                spec: Glm5NextStageSpec {
                    layers: if embed { 0..2 } else { 2..LAYERS },
                    embed,
                    head,
                },
                device: Device::Cpu,
                true_draft_cycle,
                pld_mode: crate::models::glm5_next::pld::PldMode::Off,
                dflash_present: true,
                strict_ctx_sync: false,
            }
        }

        fn row_elems() -> usize {
            STREAMS * SPEC_HIDDEN + FAKE_FIRST_TAPS * SPEC_HIDDEN
        }

        fn encode_ids(&self, ids: &Tensor) -> Result<(Tensor, Vec<u32>)> {
            let flat = ids.flatten_all()?.to_vec1::<u32>()?;
            let batch = ids.dim(0)?;
            let seq_len = ids.dim(1)?;
            let values: Vec<f32> = flat
                .iter()
                .flat_map(|&tok| [tok as f32; STREAMS * SPEC_HIDDEN])
                .collect();
            let streams =
                Tensor::from_vec(values, (batch, seq_len, STREAMS, SPEC_HIDDEN), &self.device)?;
            Ok((streams, flat))
        }

        fn decode_streams(streams: &Tensor) -> Result<Vec<u32>> {
            Ok(streams
                .flatten_all()?
                .to_vec1::<f32>()?
                .chunks(STREAMS * SPEC_HIDDEN)
                .map(|chunk| chunk[0] as u32)
                .collect())
        }

        fn logits_for_tokens(&self, tokens: &[u32]) -> Result<Tensor> {
            let mut buf = vec![0f32; tokens.len() * VOCAB];
            for (row_idx, &tok) in tokens.iter().enumerate() {
                let next = (tok as usize + 1) % VOCAB;
                buf[row_idx * VOCAB + next] = 1.0;
            }
            Ok(Tensor::from_vec(
                buf,
                (1, tokens.len(), VOCAB),
                &self.device,
            )?)
        }

        fn make_taps(&self, tokens: &[u32], count: usize) -> Result<Vec<Tensor>> {
            let vals: Vec<f32> = tokens
                .iter()
                .flat_map(|&t| [t as f32; SPEC_HIDDEN])
                .collect();
            (0..count)
                .map(|_| {
                    Ok(Tensor::from_vec(
                        vals.clone(),
                        (tokens.len(), SPEC_HIDDEN),
                        &self.device,
                    )?)
                })
                .collect()
        }
    }

    impl PassModel for FakeSpecModel {
        type Cache = FakeSpecCache;
        type PrefixCache = FakePrefixStore;
        type SpecState = FakeSpecSlot;

        fn spec(&self) -> &Glm5NextStageSpec {
            &self.spec
        }

        fn device(&self) -> &Device {
            &self.device
        }

        fn vocab_size(&self) -> usize {
            VOCAB
        }

        fn stream_shape(&self) -> (usize, usize) {
            (STREAMS, SPEC_HIDDEN)
        }

        fn new_cache(&self, _capacity: usize, _kv: Glm5NextKvFormat) -> Result<FakeSpecCache> {
            Ok(FakeSpecCache {
                seqlen: 0,
                seen: Vec::new(),
                pending_verify: Vec::new(),
            })
        }

        fn new_spec_state(&self) -> Result<FakeSpecSlot> {
            Ok(FakeSpecSlot::default())
        }

        fn new_prefix_cache(&self, _cfg: &RunnerConfig, _init: PrefixInit) -> FakePrefixStore {
            FakePrefixStore::default()
        }

        fn lookup_prefix(
            &self,
            prefix_cache: &mut FakePrefixStore,
            tokens: &[u32],
            _capacity: usize,
            cache: &mut FakeSpecCache,
        ) -> Result<PrefixMatch> {
            if let Some(saved_logits) = prefix_cache.entries.get(tokens) {
                cache.seqlen = tokens.len();
                cache.seen = tokens.to_vec();
                return Ok(PrefixMatch::Exact {
                    logits: saved_logits.clone(),
                });
            }
            Ok(PrefixMatch::Miss)
        }

        fn save_checkpoint(
            &self,
            prefix_cache: &mut FakePrefixStore,
            _cache: &FakeSpecCache,
            view: CheckpointView<'_>,
        ) -> Result<()> {
            if view.has_exact_logits {
                prefix_cache
                    .entries
                    .insert(view.tokens.to_vec(), view.exact_logits.cloned());
            }
            Ok(())
        }

        fn seqlen(cache: &FakeSpecCache) -> usize {
            cache.seqlen
        }

        fn chunk_rows(_cache: &FakeSpecCache) -> usize {
            CHUNK
        }

        fn forward(
            &self,
            cache: &mut FakeSpecCache,
            input: Glm5NextStageIn<'_>,
            _head: Glm5NextHeadMode,
            _graph: bool,
        ) -> Result<Glm5NextStageOut> {
            let (streams, tokens) = match input {
                Glm5NextStageIn::Ids(ids) => self.encode_ids(ids)?,
                Glm5NextStageIn::Streams(s) => (s.clone(), Self::decode_streams(s)?),
                Glm5NextStageIn::Embeds(_) => unreachable!("fake spec model uses Ids or Streams"),
            };
            cache.seqlen += tokens.len();
            cache.seen.extend(&tokens);
            if !self.spec.head {
                return Ok(Glm5NextStageOut::Streams(streams));
            }
            let last = *tokens.last().unwrap();
            Ok(Glm5NextStageOut::Logits(self.logits_for_tokens(&[last])?))
        }

        fn has_drafter(&self) -> bool {
            true
        }

        fn uses_tapped_handoff(&self) -> bool {
            true
        }

        fn pack_handoff(
            &self,
            streams: &Tensor,
            taps: Option<&[Tensor]>,
            rows: usize,
        ) -> Result<Tensor> {
            let flat = streams.reshape((rows, STREAMS * SPEC_HIDDEN))?;
            let mut parts = vec![flat];
            match taps {
                Some(taps) => {
                    ensure!(taps.len() == FAKE_FIRST_TAPS, "wrong first stage tap count");
                    for tap in taps {
                        parts.push(tap.reshape((rows, SPEC_HIDDEN))?);
                    }
                }
                None => parts.push(Tensor::zeros(
                    (rows, FAKE_FIRST_TAPS * SPEC_HIDDEN),
                    DType::F32,
                    &self.device,
                )?),
            }
            Ok(Tensor::cat(&parts, 1)?)
        }

        fn unpack_handoff(&self, packed: &Tensor, rows: usize) -> Result<(Tensor, Vec<Tensor>)> {
            ensure!(
                packed.dims() == [rows, Self::row_elems()],
                "unexpected packed dims {:?}",
                packed.dims()
            );
            let streams = packed
                .narrow(1, 0, STREAMS * SPEC_HIDDEN)?
                .contiguous()?
                .reshape((1, rows, STREAMS, SPEC_HIDDEN))?;
            let taps = (0..FAKE_FIRST_TAPS)
                .map(|i| {
                    Ok(packed
                        .narrow(1, STREAMS * SPEC_HIDDEN + i * SPEC_HIDDEN, SPEC_HIDDEN)?
                        .contiguous()?)
                })
                .collect::<Result<Vec<_>>>()?;
            Ok((streams, taps))
        }

        fn forward_tapped(
            &self,
            cache: &mut FakeSpecCache,
            input: Glm5NextStageIn<'_>,
            _path: TapPath,
        ) -> Result<(Glm5NextStageOut, Vec<Tensor>)> {
            let (streams, tokens) = match input {
                Glm5NextStageIn::Ids(ids) => self.encode_ids(ids)?,
                Glm5NextStageIn::Streams(s) => (s.clone(), Self::decode_streams(s)?),
                Glm5NextStageIn::Embeds(_) => unreachable!("fake spec model uses Ids or Streams"),
            };
            cache.seqlen += tokens.len();
            cache.seen.extend(&tokens);
            if !self.spec.head {
                let taps = self.make_taps(&tokens, FAKE_FIRST_TAPS)?;
                return Ok((Glm5NextStageOut::Streams(streams), taps));
            }
            let taps = self.make_taps(&tokens, FAKE_OWN_TAPS)?;
            let last = *tokens.last().unwrap();
            Ok((
                Glm5NextStageOut::Logits(self.logits_for_tokens(&[last])?),
                taps,
            ))
        }

        fn forward_verify(
            &self,
            cache: &mut FakeSpecCache,
            _spec: &mut FakeSpecSlot,
            input: Glm5NextStageIn<'_>,
            _graph: bool,
        ) -> Result<(Glm5NextStageOut, Vec<Tensor>)> {
            let (streams, tokens) = match input {
                Glm5NextStageIn::Ids(ids) => self.encode_ids(ids)?,
                Glm5NextStageIn::Streams(s) => (s.clone(), Self::decode_streams(s)?),
                Glm5NextStageIn::Embeds(_) => unreachable!("fake spec model uses Ids or Streams"),
            };
            cache.pending_verify = tokens.clone();
            if !self.spec.head {
                let taps = self.make_taps(&tokens, FAKE_FIRST_TAPS)?;
                return Ok((Glm5NextStageOut::Streams(streams), taps));
            }
            let taps = self.make_taps(&tokens, FAKE_OWN_TAPS)?;
            Ok((
                Glm5NextStageOut::Logits(self.logits_for_tokens(&tokens)?),
                taps,
            ))
        }

        fn commit_verified(&self, cache: &mut FakeSpecCache, accepted_rows: usize) -> Result<()> {
            ensure!(
                accepted_rows >= 1 && accepted_rows <= cache.pending_verify.len(),
                "invalid commit_verified({accepted_rows})"
            );
            cache
                .seen
                .extend_from_slice(&cache.pending_verify[..accepted_rows]);
            cache.seqlen += accepted_rows;
            cache.pending_verify.clear();
            Ok(())
        }

        fn append_drafter_context(&self, spec: &mut FakeSpecSlot, tap: TapInput<'_>) -> Result<()> {
            ensure!(self.spec.head, "only head stage owns drafter");
            if !self.dflash_present {
                return Ok(());
            }
            ensure!(
                tap.front.len() == FAKE_FIRST_TAPS && tap.own.len() == FAKE_OWN_TAPS,
                "expected 2 + 3 taps"
            );
            if spec.ctx_filled > 0 && spec.ctx_next != tap.first_pos {
                ensure!(
                    !self.strict_ctx_sync,
                    "drafter context gap: expected first_pos {}, got {}",
                    spec.ctx_next,
                    tap.first_pos
                );
                spec.ctx_filled = 0;
                spec.ctx_next = 0;
            }
            spec.ctx_filled += tap.len;
            spec.ctx_next = tap.first_pos + tap.len;
            Ok(())
        }

        fn propose_drafts(
            &self,
            spec: &mut FakeSpecSlot,
            tap: Option<TapInput<'_>>,
            anchor: u32,
            last_pos: usize,
            max_drafts: usize,
        ) -> Result<Vec<u32>> {
            if let Some(tap) = tap {
                self.append_drafter_context(spec, tap)?;
            }
            ensure!(
                spec.ctx_filled > 0 && spec.ctx_next == last_pos + 1,
                "drafter context next_pos {} does not match last_pos + 1 = {}",
                spec.ctx_next,
                last_pos + 1
            );
            let k = max_drafts.clamp(1, DRAFTS);
            let good = self.true_draft_cycle[spec.round_idx % self.true_draft_cycle.len()];
            spec.round_idx += 1;
            let mut cur = anchor;
            let mut out = Vec::with_capacity(k);
            for idx in 0..k {
                let true_next = ((cur as usize + 1) % VOCAB) as u32;
                let picked = if idx == good {
                    ((true_next as usize + 7) % VOCAB) as u32
                } else {
                    true_next
                };
                out.push(picked);
                cur = picked;
            }
            Ok(out)
        }

        fn on_spec_recycled(&self, spec: &mut FakeSpecSlot) {
            spec.drafts.clear();
            spec.pld.reset();
            spec.ctx_filled = 0;
            spec.ctx_next = 0;
        }

        fn record_spec_accepted(&self, spec: &mut FakeSpecSlot, accepted: usize) {
            spec.pld.record_round_outcome(accepted);
        }

        fn propose_hybrid_drafts(
            &self,
            spec: &mut FakeSpecSlot,
            req: ProposeRequest<'_>,
        ) -> Result<Vec<u32>> {
            if self.pld_mode.is_enabled(self.dflash_present) {
                let k = req.max_drafts.clamp(1, DRAFTS);
                if let Some(pld_drafts) =
                    spec.pld.propose(crate::models::glm5_next::pld::PldQuery {
                        committed: req.committed,
                        anchor: req.anchor,
                        max_drafts: k,
                        stop_tokens: req.stop_tokens,
                        vocab_size: VOCAB as u32,
                        pad_to_max: true,
                    })
                {
                    if self.dflash_present {
                        if let Some(tap) = req.tap {
                            self.append_drafter_context(spec, tap)?;
                        }
                    }
                    return Ok(pld_drafts);
                }
                if !self.dflash_present {
                    return Ok(Vec::new());
                }
            }
            self.propose_drafts(spec, req.tap, req.anchor, req.last_pos, req.max_drafts)
        }
    }

    fn spec_runner(
        index: usize,
        link: Arc<dyn crate::pipeline_parallel::StageLink>,
        config: RunnerConfig,
        cycle: Vec<usize>,
    ) -> Glm5NextRunner<FakeSpecModel> {
        let model = FakeSpecModel::new(index == 0, index == 1, cycle);
        let mut runner = Glm5NextRunner::new(model, config, 0, 1, None);
        let handoff = HandoffSpec::new(vec![HandoffField {
            name: "streams_taps",
            dtype: DType::F32,
            row_elems: FakeSpecModel::row_elems(),
        }])
        .unwrap();
        let runtime = StageRuntime::new(
            format!("{index}/2:2@spec_test").parse().unwrap(),
            LAYERS,
            handoff,
            PipelineSchedule::Lockstep,
            link,
            Device::Cpu,
            0,
        )
        .unwrap();
        runner.attach_stage(runtime).unwrap();
        runner
    }

    #[test]
    fn speculative_drafter_prefill_verify_stop_truncation_exact_prefix_reseed_and_batch_fallback() {
        let cfg = RunnerConfig {
            head: Glm5NextHead::Auto,
            microbatches: Glm5NextMicrobatches::Auto,
            spec_k: 4,
            ..config(2)
        };
        let prompt: Vec<u32> = (1..=12).collect();
        let actions = vec![
            // 1. Multi-chunk prefill (5 + 5 + 2) -> first=13, cycle[0]=2 true drafts [14, 15, bad, ..]
            greedy_chunk(1, 0, &prompt),
            greedy_chunk(1, 5, &prompt),
            greedy_chunk(1, 10, &prompt),
            // Round 1 (pos 12, t_last=13): accepts 2 drafts -> emits [14, 15, 0] (3 tokens!), commits 3 -> pos 15
            Action::GreedyStep(vec![row(1, false, 12, &[13])]),
            // Round 2 (pos 15, t_last=0, cycle[1]=0 true drafts): accepts 0 -> emits [1], commits 1 -> pos 16
            Action::GreedyStep(vec![row(1, false, 15, &[0])]),
            // Round 3 (pos 16, t_last=1, cycle[2]=4 true drafts): stop token 4 mid-verify truncates [2,3,4,5,6] to [2,3,4]!
            Action::GreedyStep(vec![row_limits(1, false, 16, &[1], 10, &[4])]),
            Action::Release(vec![1]),
            // 2. Exact prefix-cache hit on the same prompt -> 0 passes, drafts empty, emits [13]
            greedy_chunk(2, 0, &prompt),
            // First decode after Exact hit runs 1-token tapped re-seed -> emits [14], seeds drafts (cycle=2 -> [15, 0, bad, ..])
            Action::GreedyStep(vec![row(2, false, 12, &[13])]),
            // Next decode runs full speculative verify -> emits [15, 0, 1]!
            Action::GreedyStep(vec![row(2, false, 13, &[14])]),
            // 3. Second sequence joins -> dynamic fallback to B=2 2-microbatch on the SAME streams_taps runtime!
            greedy_chunk(3, 0, &[2, 3, 4]),
            Action::GreedyStep(vec![row(2, false, 16, &[1]), row(3, false, 3, &[5])]),
            Action::GreedyStep(vec![row(2, false, 17, &[2]), row(3, false, 4, &[6])]),
            // Seq 3 finishes -> seq 2 flushes lookahead cached token (4), then 1-step re-seed (5), then multi-token spec!
            Action::Release(vec![3]),
            Action::GreedyStep(vec![row(2, false, 18, &[3])]),
            Action::GreedyStep(vec![row(2, false, 19, &[4])]),
            Action::GreedyStep(vec![row(2, false, 20, &[5])]),
        ];

        let (head_link, tail_link) = LoopbackLink::pair();
        let tail_actions = actions.clone();
        let cycle = vec![2, 0, 4, 3, 4];
        let cycle_tail = cycle.clone();
        let tail = std::thread::spawn(move || {
            let mut r1 = spec_runner(1, tail_link, cfg, cycle_tail);
            tail_actions
                .iter()
                .map(|a| act(&mut r1, a, true))
                .collect::<Vec<_>>()
        });
        let mut r0 = spec_runner(0, head_link, cfg, cycle);
        let seen0: Vec<Event> = actions.iter().map(|a| act(&mut r0, a, false)).collect();
        let seen1 = tail.join().unwrap();
        assert_eq!(seen0, seen1);
        assert_eq!(
            seen0,
            vec![
                Event::Pending(5),
                Event::Pending(5),
                Event::Tokens(vec![13]),
                Event::Tokens(vec![14, 15, 0]),
                Event::Tokens(vec![1]),
                Event::Tokens(vec![2, 3, 4]),
                Event::Released,
                Event::Tokens(vec![13]),
                Event::Tokens(vec![14]),
                Event::Tokens(vec![15, 0, 1]),
                Event::Tokens(vec![5]),
                Event::Tokens(vec![2, 6]),
                Event::Tokens(vec![3, 7]),
                Event::Released,
                Event::Tokens(vec![4]),
                Event::Tokens(vec![5]),
                Event::Tokens(vec![6, 7, 8, 9, 10]),
            ]
        );
    }

    #[test]
    fn two_stage_real_glm5_chunked_prefix_multiturn_interleaved_exact_and_host_offload() {
        use crate::models::glm5_next::{
            config::Glm5NextLayerType,
            layer::Glm5NextRoutedExperts,
            model::tests::{stage_tensors, tiny_comm, tiny_config, tiny_tensors, TinyWeights},
        };

        let dev = Device::Cpu;
        let cfg = tiny_config(vec![
            Glm5NextLayerType::LinearAttention,
            Glm5NextLayerType::MlaAttention,
            Glm5NextLayerType::LinearAttention,
            Glm5NextLayerType::MlaAttention,
        ]);
        let tensors = tiny_tensors(&cfg, &dev, TinyWeights::Random).unwrap();
        let comm = tiny_comm(&dev).unwrap();
        let whole_vb =
            mistralrs_quant::ShardedSafeTensors::wrap(tensors.clone(), DType::F32, dev.clone());
        let whole_model = Glm5NextModel::new(&cfg, whole_vb, &comm, DType::F32).unwrap();

        let turn1: Vec<u32> = (0..23).map(|i| ((i * 5 + 3) % 31 + 1) as u32).collect();
        let dec1 = 11u32;
        let dec2 = 19u32;
        let mut turn2 = turn1.clone();
        turn2.extend_from_slice(&[dec1, dec2, 7, 13, 21, 4, 9, 25]);
        let bg_prompt: Vec<u32> = (0..18).map(|i| ((i * 7 + 2) % 31 + 1) as u32).collect();

        let mut ref_c1 = whole_model.new_cache().unwrap();
        let ref_t1 = whole_model
            .forward(
                &Tensor::from_vec(turn1.clone(), (1, turn1.len()), &dev).unwrap(),
                &mut ref_c1,
            )
            .unwrap()
            .reshape((1, cfg.vocab_size))
            .unwrap();
        let mut ref_c2 = whole_model.new_cache().unwrap();
        let ref_t2 = whole_model
            .forward(
                &Tensor::from_vec(turn2.clone(), (1, turn2.len()), &dev).unwrap(),
                &mut ref_c2,
            )
            .unwrap()
            .reshape((1, cfg.vocab_size))
            .unwrap();

        let max_diff = |a: &Tensor, b: &Tensor| -> f32 {
            (a - b)
                .unwrap()
                .abs()
                .unwrap()
                .max_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap()
        };

        for (gpu_mib, ram_mib, expect_host) in [(Some(16), 16, false), (Some(0), 16, true)] {
            let runner_cfg = RunnerConfig {
                kv: Glm5NextKvFormat::F16,
                handoff: Glm5NextHandoff::Whole,
                pass_rows: 8,
                shared_rows: 8,
                depth: NonZeroUsize::new(2).unwrap(),
                head: Glm5NextHead::Logits,
                decode: Glm5NextDecode::Eager,
                microbatches: Glm5NextMicrobatches::Auto,
                kv_tokens: 4096,
                gpu_cache_mib: gpu_mib,
                ram_cache_mib: ram_mib,
                serve: Glm5NextServeTuning::BASELINE,
                spec_k: DRAFTS,
            };
            let spec0 = Glm5NextStageSpec {
                layers: 0..2,
                embed: true,
                head: false,
            };
            let spec1 = Glm5NextStageSpec {
                layers: 2..4,
                embed: false,
                head: true,
            };
            let vb0 = mistralrs_quant::ShardedSafeTensors::wrap(
                stage_tensors(&tensors, &spec0),
                DType::F32,
                dev.clone(),
            );
            let vb1 = mistralrs_quant::ShardedSafeTensors::wrap(
                stage_tensors(&tensors, &spec1),
                DType::F32,
                dev.clone(),
            );
            let model0 = Glm5NextModel::new_stage(
                &cfg,
                vb0,
                &comm,
                DType::F32,
                &Glm5NextRoutedExperts::Stacked,
                &spec0,
            )
            .unwrap();
            let model1 = Glm5NextModel::new_stage(
                &cfg,
                vb1,
                &comm,
                DType::F32,
                &Glm5NextRoutedExperts::Stacked,
                &spec1,
            )
            .unwrap();

            let (head_link, tail_link) = LoopbackLink::pair();
            let handoff_elems = cfg.mhc_expansion_rate * cfg.hidden_size;

            let actions = vec![
                Action::Chunk {
                    seq_id: 1,
                    start: 0,
                    tokens: turn1.clone(),
                    capacity: 64,
                },
                Action::Chunk {
                    seq_id: 1,
                    start: 8,
                    tokens: turn1.clone(),
                    capacity: 64,
                },
                Action::Chunk {
                    seq_id: 1,
                    start: 16,
                    tokens: turn1.clone(),
                    capacity: 64,
                },
                Action::Step(vec![row(1, false, 23, &[dec1])]),
                Action::Step(vec![row(1, false, 24, &[dec2])]),
                // Leave 2 unconfirmed chunks in flight across the window, then run a 0-pass Exact hit!
                Action::Chunk {
                    seq_id: 4,
                    start: 0,
                    tokens: bg_prompt.clone(),
                    capacity: 64,
                },
                Action::Chunk {
                    seq_id: 4,
                    start: 8,
                    tokens: bg_prompt.clone(),
                    capacity: 64,
                },
                Action::Chunk {
                    seq_id: 2,
                    start: 0,
                    tokens: turn1.clone(),
                    capacity: 64,
                },
                Action::Chunk {
                    seq_id: 4,
                    start: 16,
                    tokens: bg_prompt.clone(),
                    capacity: 64,
                },
                Action::Release(vec![1, 2, 4]),
                Action::Chunk {
                    seq_id: 3,
                    start: 0,
                    tokens: turn2.clone(),
                    capacity: 64,
                },
            ];

            let tail_actions = actions.clone();
            let dev1 = dev.clone();
            let tail_handle = std::thread::spawn(move || {
                let mut r1 = Glm5NextRunner::new(model1, runner_cfg, 0, 1, None);
                let rt1 = StageRuntime::new(
                    "1/2:2@test".parse().unwrap(),
                    4,
                    HandoffSpec::hidden(DType::F32, handoff_elems).unwrap(),
                    PipelineSchedule::Lockstep,
                    tail_link,
                    dev1,
                    0,
                )
                .unwrap();
                r1.attach_stage(rt1).unwrap();

                let mut events = Vec::new();
                let mut t1_logits = None;
                let mut exact_logits = None;
                let mut t2_logits = None;
                for (idx, action) in tail_actions.iter().enumerate() {
                    match action {
                        Action::Chunk {
                            seq_id,
                            start,
                            tokens,
                            capacity,
                        } => {
                            let req = ChunkRequest {
                                seq_id: *seq_id,
                                start: *start,
                                tokens,
                                capacity: *capacity,
                                max_new_remaining: 1024,
                                stop_tokens: &[],
                                speculate: true,
                            };
                            match r1.run_chunk(req, false).unwrap() {
                                ChunkOutcome::Waiting => events.push(Event::Waiting),
                                ChunkOutcome::Pending { processed } => {
                                    events.push(Event::Pending(processed))
                                }
                                ChunkOutcome::Done { processed, output } => {
                                    let StepOutput::Logits(ref l) = output else {
                                        panic!("expected logits");
                                    };
                                    if idx == 2 {
                                        assert_eq!(processed, 7);
                                        t1_logits = Some(l.copy().unwrap());
                                    } else if idx == 7 {
                                        assert_eq!(processed, 23);
                                        exact_logits = Some(l.copy().unwrap());
                                    } else if idx == 10 {
                                        assert_eq!(processed, 31);
                                        t2_logits = Some(l.copy().unwrap());
                                    }
                                    events.push(settle(&r1, output, 1, true));
                                }
                            }
                        }
                        other => events.push(act(&mut r1, other, true)),
                    }
                }
                (
                    events,
                    r1.prefix_cache().stats(),
                    t1_logits.unwrap(),
                    exact_logits.unwrap(),
                    t2_logits.unwrap(),
                )
            });

            let mut r0 = Glm5NextRunner::new(model0, runner_cfg, 0, 1, None);
            let rt0 = StageRuntime::new(
                "0/2:2@test".parse().unwrap(),
                4,
                HandoffSpec::hidden(DType::F32, handoff_elems).unwrap(),
                PipelineSchedule::Lockstep,
                head_link,
                dev.clone(),
                0,
            )
            .unwrap();
            r0.attach_stage(rt0).unwrap();

            let head_events: Vec<Event> = actions
                .iter()
                .map(|action| act(&mut r0, action, false))
                .collect();
            let stats0 = r0.prefix_cache().stats();

            let (tail_events, stats1, t1_l, exact_l, t2_l) = tail_handle.join().unwrap();
            assert_eq!(head_events, tail_events);
            assert_eq!(stats0, stats1);
            assert_eq!(stats0.exact_hits, 1);
            assert_eq!(stats0.saved_tokens, 23 + 25);
            if expect_host {
                assert_eq!(stats0.host_hits, 2);
                assert!(stats0.demotions >= 2);
            } else {
                assert_eq!(stats0.gpu_hits, 2);
            }
            assert!(max_diff(&t1_l, &ref_t1) < 1e-5);
            assert!(max_diff(&exact_l, &ref_t1) < 1e-5);
            assert!(max_diff(&t2_l, &ref_t2) < 1e-5);
        }
    }

    #[test]
    fn speculative_think_cap_truncates_mid_round_and_promotes_adaptive_spec_k_across_pp2() {
        use super::super::think_guard::ThinkIds;

        let cfg = RunnerConfig {
            head: Glm5NextHead::Auto,
            microbatches: Glm5NextMicrobatches::Auto,
            spec_k: 7,
            ..config(2)
        };
        let policy = ThinkPolicy {
            ids: Some(ThinkIds {
                open: 100,
                close: 101,
            }),
            max_tokens: Some(4),
            detect_loop: true,
            adaptive_spec_k: true,
        };
        let prompt = vec![1, 2, 100, 0];
        let actions = vec![
            greedy_chunk(1, 0, &prompt),
            Action::GreedyStep(vec![row(1, false, 4, &[1])]),
            Action::GreedyStep(vec![row(1, false, 7, &[101])]),
            Action::Release(vec![1]),
        ];

        let (head_link, tail_link) = LoopbackLink::pair();
        let tail_actions = actions.clone();
        let tail = std::thread::spawn(move || {
            let mut r1 = spec_runner(1, tail_link, cfg, vec![99]).with_think_policy(policy);
            tail_actions
                .iter()
                .map(|a| act(&mut r1, a, true))
                .collect::<Vec<_>>()
        });
        let mut r0 = spec_runner(0, head_link, cfg, vec![99]).with_think_policy(policy);
        let seen0: Vec<Event> = actions.iter().map(|a| act(&mut r0, a, false)).collect();
        let seen1 = tail.join().unwrap();
        assert_eq!(seen0, seen1);
        assert_eq!(
            seen0,
            vec![
                Event::Tokens(vec![1]),
                Event::Tokens(vec![2, 3, 101]),
                Event::Tokens(vec![6, 7, 8, 9, 10, 11, 12, 13]),
                Event::Released,
            ]
        );
    }

    #[test]
    fn speculative_think_loop_breaker_catches_period16_spiral_across_pp2() {
        use super::super::think_guard::ThinkIds;

        let cfg = RunnerConfig {
            head: Glm5NextHead::Auto,
            microbatches: Glm5NextMicrobatches::Auto,
            spec_k: 7,
            ..config(2)
        };
        let policy = ThinkPolicy {
            ids: Some(ThinkIds {
                open: 100,
                close: 101,
            }),
            max_tokens: Some(2048),
            detect_loop: true,
            adaptive_spec_k: true,
        };
        let prompt = vec![1, 2, 100];

        let (head_link, tail_link) = LoopbackLink::pair();
        let prompt_tail = prompt.clone();
        let tail = std::thread::spawn(move || {
            let mut r1 = spec_runner(1, tail_link, cfg, vec![0, 1, 0, 2]).with_think_policy(policy);
            let mut transcript = Vec::new();
            let ChunkOutcome::Done { output, .. } = r1
                .run_chunk(
                    ChunkRequest {
                        seq_id: 1,
                        start: 0,
                        tokens: &prompt_tail,
                        capacity: 128,
                        max_new_remaining: 96,
                        stop_tokens: &[],
                        speculate: true,
                    },
                    true,
                )
                .unwrap()
            else {
                panic!("expected single-chunk Done");
            };
            let Event::Tokens(first) = settle(&r1, output, 1, true) else {
                panic!("expected tokens");
            };
            transcript.extend(first);
            while !transcript.contains(&101) {
                let pos = prompt_tail.len() + transcript.len() - 1;
                let last = *transcript.last().unwrap();
                let out = r1.run(&[row(1, false, pos, &[last])], true).unwrap();
                let Event::Tokens(step_toks) = settle(&r1, out, 1, true) else {
                    panic!("expected exchanged tokens");
                };
                transcript.extend(step_toks);
            }
            let pos = prompt_tail.len() + transcript.len() - 1;
            let last = *transcript.last().unwrap();
            let out = r1.run(&[row(1, false, pos, &[last])], true).unwrap();
            let Event::Tokens(after_close) = settle(&r1, out, 1, true) else {
                panic!("expected post-close tokens");
            };
            r1.release(&[1]);
            (transcript, after_close)
        });

        let mut r0 = spec_runner(0, head_link, cfg, vec![0, 1, 0, 2]).with_think_policy(policy);
        let mut transcript0 = Vec::new();
        let ChunkOutcome::Done { output, .. } = r0
            .run_chunk(
                ChunkRequest {
                    seq_id: 1,
                    start: 0,
                    tokens: &prompt,
                    capacity: 128,
                    max_new_remaining: 96,
                    stop_tokens: &[],
                    speculate: true,
                },
                true,
            )
            .unwrap()
        else {
            panic!("expected single-chunk Done");
        };
        let Event::Tokens(first0) = settle(&r0, output, 1, false) else {
            panic!("expected tokens");
        };
        transcript0.extend(first0);
        while !transcript0.contains(&101) {
            let pos = prompt.len() + transcript0.len() - 1;
            let last = *transcript0.last().unwrap();
            let out = r0.run(&[row(1, false, pos, &[last])], true).unwrap();
            let Event::Tokens(step_toks) = settle(&r0, out, 1, false) else {
                panic!("expected exchanged tokens");
            };
            transcript0.extend(step_toks);
        }
        let pos = prompt.len() + transcript0.len() - 1;
        let last = *transcript0.last().unwrap();
        let out = r0.run(&[row(1, false, pos, &[last])], true).unwrap();
        let Event::Tokens(after_close0) = settle(&r0, out, 1, false) else {
            panic!("expected post-close tokens");
        };
        r0.release(&[1]);

        let (transcript1, after_close1) = tail.join().unwrap();
        assert_eq!(transcript0, transcript1);
        assert_eq!(after_close0, after_close1);
        assert_eq!(transcript0.len(), 48);
        assert_eq!(transcript0.last(), Some(&101));
        assert!(!after_close0.is_empty());
    }

    #[test]
    fn dynamic_stage_link_sends_stream_width_without_packing_taps_on_untapped_passes() {
        use std::sync::{Condvar, Mutex};

        type SlotQueue = Mutex<HashMap<u64, (usize, Tensor)>>;

        struct RecordingDynamicLink {
            queue: Arc<(SlotQueue, Condvar)>,
            sent_widths: Arc<Mutex<Vec<(usize, usize)>>>,
            recv_widths: Arc<Mutex<Vec<(usize, usize)>>>,
        }

        impl DynamicStageLink for RecordingDynamicLink {
            fn send_hidden_elems(
                &self,
                ticket: crate::pipeline_parallel::StageTicket,
                rows: usize,
                field: &Tensor,
            ) -> candle_core::Result<()> {
                let row_elems = field.elem_count() / rows.max(1);
                self.sent_widths.lock().unwrap().push((rows, row_elems));
                let (lock, cv) = &*self.queue;
                lock.lock()
                    .unwrap()
                    .insert(ticket.forward, (rows, field.contiguous()?));
                cv.notify_all();
                Ok(())
            }

            fn recv_hidden_elems(
                &self,
                ticket: crate::pipeline_parallel::StageTicket,
                rows: usize,
                row_elems: usize,
                device: &Device,
            ) -> candle_core::Result<Tensor> {
                self.recv_widths.lock().unwrap().push((rows, row_elems));
                let (lock, cv) = &*self.queue;
                let mut map = lock.lock().unwrap();
                let (sent_rows, tensor) = loop {
                    if let Some(item) = map.remove(&ticket.forward) {
                        break item;
                    }
                    map = cv.wait(map).unwrap();
                };
                assert_eq!(sent_rows, rows);
                assert_eq!(tensor.dims(), &[rows, row_elems]);
                tensor.to_device(device)
            }
        }

        let cfg = RunnerConfig {
            head: Glm5NextHead::Auto,
            microbatches: Glm5NextMicrobatches::One,
            spec_k: 0,
            ..config(2)
        };
        let queue = Arc::new((Mutex::new(HashMap::new()), Condvar::new()));
        let sent_widths = Arc::new(Mutex::new(Vec::new()));
        let recv_widths = Arc::new(Mutex::new(Vec::new()));
        let dyn0: Arc<dyn DynamicStageLink> = Arc::new(RecordingDynamicLink {
            queue: Arc::clone(&queue),
            sent_widths: Arc::clone(&sent_widths),
            recv_widths: Arc::clone(&recv_widths),
        });
        let dyn1: Arc<dyn DynamicStageLink> = Arc::new(RecordingDynamicLink {
            queue: Arc::clone(&queue),
            sent_widths: Arc::clone(&sent_widths),
            recv_widths: Arc::clone(&recv_widths),
        });

        let (head_link, tail_link) = LoopbackLink::pair();
        let prompt: Vec<u32> = (1..=8).collect();
        let actions = vec![
            greedy_chunk(1, 0, &prompt),
            greedy_chunk(1, 5, &prompt),
            greedy_chunk(2, 0, &[2, 3, 4]),
            Action::GreedyStep(vec![row(1, false, 8, &[9]), row(2, false, 3, &[5])]),
            Action::Release(vec![1, 2]),
        ];
        let tail_actions = actions.clone();
        let tail = std::thread::spawn(move || {
            let mut r1 = spec_runner(1, tail_link, cfg, vec![2]);
            r1.set_dynamic_link(Some(dyn1));
            tail_actions
                .iter()
                .map(|a| act(&mut r1, a, true))
                .collect::<Vec<_>>()
        });
        let mut r0 = spec_runner(0, head_link, cfg, vec![2]);
        r0.set_dynamic_link(Some(dyn0));
        let seen0: Vec<Event> = actions.iter().map(|a| act(&mut r0, a, false)).collect();
        let seen1 = tail.join().unwrap();
        assert_eq!(seen0, seen1);

        let stream_elems = STREAMS * SPEC_HIDDEN;
        let sent = sent_widths.lock().unwrap().clone();
        let recv = recv_widths.lock().unwrap().clone();
        assert_eq!(sent, recv);
        assert!(!sent.is_empty());
        assert!(sent.iter().all(|&(_, w)| w == stream_elems));
        assert!(sent.iter().all(|&(_, w)| w < FakeSpecModel::row_elems()));
    }

    #[test]
    fn last_chunk_cached_tokens_tracks_miss_partial_and_exact_prefix_hits() {
        use crate::models::glm5_next::{
            config::Glm5NextLayerType,
            model::tests::{tiny_comm, tiny_config, tiny_tensors, TinyWeights},
        };

        let dev = Device::Cpu;
        let cfg = tiny_config(vec![
            Glm5NextLayerType::LinearAttention,
            Glm5NextLayerType::MlaAttention,
        ]);
        let tensors = tiny_tensors(&cfg, &dev, TinyWeights::Random).unwrap();
        let comm = tiny_comm(&dev).unwrap();
        let vb = mistralrs_quant::ShardedSafeTensors::wrap(tensors, DType::F32, dev);
        let model = Glm5NextModel::new(&cfg, vb, &comm, DType::F32).unwrap();
        let runner_cfg = RunnerConfig {
            kv: Glm5NextKvFormat::F16,
            pass_rows: 8,
            shared_rows: 8,
            kv_tokens: 1024,
            gpu_cache_mib: Some(0),
            ram_cache_mib: 16,
            spec_k: 0,
            ..config(1)
        };
        let mut runner = Glm5NextRunner::new(model, runner_cfg, 0, 1, None);
        let base_prompt: Vec<u32> = (0..16).map(|i| (i % 29 + 1) as u32).collect();

        let out0 = runner
            .run_chunk(
                ChunkRequest {
                    seq_id: 1,
                    start: 0,
                    tokens: &base_prompt,
                    capacity: 64,
                    max_new_remaining: 16,
                    stop_tokens: &[],
                    speculate: false,
                },
                false,
            )
            .unwrap();
        assert!(matches!(out0, ChunkOutcome::Pending { processed: 8 }));
        assert_eq!(runner.last_chunk_cached_tokens(), 0);

        let out1 = runner
            .run_chunk(
                ChunkRequest {
                    seq_id: 1,
                    start: 8,
                    tokens: &base_prompt,
                    capacity: 64,
                    max_new_remaining: 16,
                    stop_tokens: &[],
                    speculate: false,
                },
                false,
            )
            .unwrap();
        assert!(matches!(out1, ChunkOutcome::Done { processed: 8, .. }));
        assert_eq!(runner.last_chunk_cached_tokens(), 0);
        runner.release(&[1]);

        let exact = runner
            .run_chunk(
                ChunkRequest {
                    seq_id: 2,
                    start: 0,
                    tokens: &base_prompt,
                    capacity: 64,
                    max_new_remaining: 16,
                    stop_tokens: &[],
                    speculate: false,
                },
                false,
            )
            .unwrap();
        assert!(matches!(exact, ChunkOutcome::Done { processed: 16, .. }));
        assert_eq!(runner.last_chunk_cached_tokens(), 16);
        runner.release(&[2]);

        let mut extended = base_prompt.clone();
        extended.extend_from_slice(&[7, 8, 9, 10, 11, 12, 13, 14, 15, 16]);
        let partial0 = runner
            .run_chunk(
                ChunkRequest {
                    seq_id: 3,
                    start: 0,
                    tokens: &extended,
                    capacity: 64,
                    max_new_remaining: 16,
                    stop_tokens: &[],
                    speculate: false,
                },
                false,
            )
            .unwrap();
        assert!(matches!(partial0, ChunkOutcome::Pending { .. }));
        let partial_hit = runner.last_chunk_cached_tokens();
        assert!(partial_hit > 0 && partial_hit <= 16);

        let next_start = match partial0 {
            ChunkOutcome::Pending { processed } => processed,
            _ => unreachable!(),
        };
        let partial1 = runner
            .run_chunk(
                ChunkRequest {
                    seq_id: 3,
                    start: next_start,
                    tokens: &extended,
                    capacity: 64,
                    max_new_remaining: 16,
                    stop_tokens: &[],
                    speculate: false,
                },
                false,
            )
            .unwrap();
        assert!(matches!(partial1, ChunkOutcome::Done { .. }));
        assert_eq!(runner.last_chunk_cached_tokens(), 0);
        runner.release(&[3]);
    }

    #[test]
    fn eight_rank_pp2_tp4_vote_ring_lockstep_fallback_recovers_shrinks_hibernates_and_aborts() {
        use std::sync::Barrier;

        const MIB_UNIT: usize = 1 << 20;
        const SLOT_BYTES: usize = 512 * MIB_UNIT;
        const MODEL_CHUNK_CAP: usize = 4096;

        struct LockstepCache {
            seqlen: usize,
            seen: Vec<u32>,
            free_bytes: Arc<AtomicUsize>,
            held_bytes: usize,
        }

        impl Drop for LockstepCache {
            fn drop(&mut self) {
                self.free_bytes.fetch_add(self.held_bytes, Ordering::SeqCst);
            }
        }

        #[derive(Clone)]
        struct HibernatedMock {
            seqlen: usize,
            seen: Vec<u32>,
        }

        struct LockstepPrefixStore {
            free_bytes: Arc<AtomicUsize>,
            prefix_gpu_bytes: Arc<AtomicUsize>,
            swap_enabled: bool,
        }

        impl PrefixSwap<LockstepCache> for LockstepPrefixStore {
            type Hibernated = HibernatedMock;

            fn can_hibernate(&self) -> bool {
                self.swap_enabled
            }

            fn hibernate(&mut self, state: &LockstepCache) -> Result<HibernatedMock> {
                Ok(HibernatedMock {
                    seqlen: state.seqlen,
                    seen: state.seen.clone(),
                })
            }

            fn resume(
                &mut self,
                hibernated: HibernatedMock,
                _capacity: usize,
                state: &mut LockstepCache,
            ) -> Result<()> {
                state.seqlen = hibernated.seqlen;
                state.seen = hibernated.seen;
                Ok(())
            }

            fn hibernated_seqlen(hibernated: &HibernatedMock) -> usize {
                hibernated.seqlen
            }
        }

        struct LockstepModel {
            spec: Glm5NextStageSpec,
            device: Device,
            free_bytes: Arc<AtomicUsize>,
            prefix_gpu_bytes: Arc<AtomicUsize>,
        }

        impl StateOps<LockstepCache> for LockstepModel {
            fn recycle(&self, state: &mut LockstepCache) -> Result<()> {
                state.seqlen = 0;
                state.seen.clear();
                Ok(())
            }

            fn grow(&self, _state: &mut LockstepCache, _capacity: usize) -> Result<()> {
                Ok(())
            }

            fn grow_share(&self) -> NonZeroUsize {
                NonZeroUsize::new(4).unwrap()
            }
        }

        impl PassModel for LockstepModel {
            type Cache = LockstepCache;
            type PrefixCache = LockstepPrefixStore;
            type SpecState = ();

            fn spec(&self) -> &Glm5NextStageSpec {
                &self.spec
            }

            fn device(&self) -> &Device {
                &self.device
            }

            fn vocab_size(&self) -> usize {
                VOCAB
            }

            fn stream_shape(&self) -> (usize, usize) {
                (STREAMS, HIDDEN)
            }

            fn new_cache(&self, _capacity: usize, _kv: Glm5NextKvFormat) -> Result<LockstepCache> {
                let mut cur = self.free_bytes.load(Ordering::SeqCst);
                let held_bytes = loop {
                    let next = cur.saturating_sub(SLOT_BYTES);
                    match self.free_bytes.compare_exchange_weak(
                        cur,
                        next,
                        Ordering::SeqCst,
                        Ordering::SeqCst,
                    ) {
                        Ok(_) => break cur - next,
                        Err(actual) => cur = actual,
                    }
                };
                Ok(LockstepCache {
                    seqlen: 0,
                    seen: Vec::new(),
                    free_bytes: Arc::clone(&self.free_bytes),
                    held_bytes,
                })
            }

            fn new_spec_state(&self) -> Result<()> {
                Ok(())
            }

            fn new_prefix_cache(
                &self,
                cfg: &RunnerConfig,
                _init: PrefixInit,
            ) -> LockstepPrefixStore {
                LockstepPrefixStore {
                    free_bytes: Arc::clone(&self.free_bytes),
                    prefix_gpu_bytes: Arc::clone(&self.prefix_gpu_bytes),
                    swap_enabled: cfg.ram_cache_mib > 0,
                }
            }

            fn available_device_bytes(&self) -> Option<usize> {
                Some(self.free_bytes.load(Ordering::SeqCst))
            }

            fn evict_all_prefix_gpu(&self, store: &mut LockstepPrefixStore) -> usize {
                let reclaimed = store.prefix_gpu_bytes.swap(0, Ordering::SeqCst);
                if reclaimed > 0 {
                    store.free_bytes.fetch_add(reclaimed, Ordering::SeqCst);
                    1
                } else {
                    0
                }
            }

            fn pass_cost_bytes(&self, rows: usize) -> usize {
                rows * MIB_UNIT
            }

            fn seqlen(cache: &LockstepCache) -> usize {
                cache.seqlen
            }

            fn chunk_rows(_cache: &LockstepCache) -> usize {
                MODEL_CHUNK_CAP
            }

            fn state_ops(&self) -> Option<&dyn StateOps<LockstepCache>> {
                Some(self)
            }

            fn forward(
                &self,
                cache: &mut LockstepCache,
                input: Glm5NextStageIn<'_>,
                _head: Glm5NextHeadMode,
                _graph: bool,
            ) -> Result<Glm5NextStageOut> {
                let streams = match input {
                    Glm5NextStageIn::Ids(ids) => {
                        let values = ids
                            .flatten_all()?
                            .to_vec1::<u32>()?
                            .into_iter()
                            .flat_map(|token| [token as f32; STREAMS * HIDDEN])
                            .collect::<Vec<_>>();
                        let rows = values.len() / (STREAMS * HIDDEN);
                        Tensor::from_vec(values, (1, rows, STREAMS, HIDDEN), &self.device)?
                    }
                    Glm5NextStageIn::Streams(s) => s.clone(),
                    Glm5NextStageIn::Embeds(_) => unreachable!(),
                };
                let tokens = streams
                    .flatten_all()?
                    .to_vec1::<f32>()?
                    .chunks(STREAMS * HIDDEN)
                    .map(|row| row[0] as u32)
                    .collect::<Vec<_>>();
                cache.seqlen += tokens.len();
                cache.seen.extend(&tokens);
                if !self.spec.head {
                    return Ok(Glm5NextStageOut::Streams(streams));
                }
                let next = (tokens.last().copied().unwrap_or(0) as usize + 1) % VOCAB;
                let mut logits = vec![0f32; VOCAB];
                logits[next] = 1.0;
                Ok(Glm5NextStageOut::Logits(Tensor::from_vec(
                    logits,
                    (1, 1, VOCAB),
                    &self.device,
                )?))
            }

            fn forward_ragged(
                &self,
                caches: &mut [&mut LockstepCache],
                input: Glm5NextStageIn<'_>,
                head: Glm5NextHeadMode,
                graph: bool,
            ) -> Result<Glm5NextStageOut> {
                assert_eq!(caches.len(), 1);
                self.forward(caches[0], input, head, graph)
            }
        }

        static NEXT_SESSION: AtomicUsize = AtomicUsize::new(1);
        let session = format!(
            "glm5_lockstep_vote_{}_{}",
            std::process::id(),
            NEXT_SESSION.fetch_add(1, Ordering::Relaxed)
        );
        let free_controls: Vec<Arc<AtomicUsize>> = (0..8)
            .map(|_| Arc::new(AtomicUsize::new(16 * 1024 * MIB_UNIT)))
            .collect();
        let prefix_controls: Vec<Arc<AtomicUsize>> =
            (0..8).map(|_| Arc::new(AtomicUsize::new(0))).collect();
        let barrier = Arc::new(Barrier::new(8));

        let mut links0 = Vec::new();
        let mut links1 = Vec::new();
        for _ in 0..4 {
            let (h, t) = LoopbackLink::pair();
            links0.push(Some(h));
            links1.push(Some(t));
        }

        let mut handles = Vec::with_capacity(8);
        for global_rank in 0..8usize {
            let stage_idx = global_rank / 4;
            let tp_rank = global_rank % 4;
            let link = if stage_idx == 0 {
                links0[tp_rank].take().unwrap()
            } else {
                links1[tp_rank].take().unwrap()
            };
            let free = Arc::clone(&free_controls[global_rank]);
            let prefix_gpu = Arc::clone(&prefix_controls[global_rank]);
            let all_free = free_controls.clone();
            let all_prefix = prefix_controls.clone();
            let bar = Arc::clone(&barrier);
            let sess = session.clone();

            handles.push(std::thread::spawn(move || {
                let ring = StageVoteRing::open(&sess, 8, global_rank).unwrap();
                bar.wait();

                let model = LockstepModel {
                    spec: Glm5NextStageSpec {
                        layers: if stage_idx == 0 { 0..2 } else { 2..LAYERS },
                        embed: stage_idx == 0,
                        head: stage_idx == 1,
                    },
                    device: Device::Cpu,
                    free_bytes: Arc::clone(&free),
                    prefix_gpu_bytes: Arc::clone(&prefix_gpu),
                };
                let cfg = RunnerConfig {
                    pass_rows: 4096,
                    shared_rows: 4096,
                    kv_tokens: 65_536,
                    ram_cache_mib: 64,
                    serve: Glm5NextServeTuning::default(),
                    spec_k: 0,
                    ..config(2)
                };
                let mut r = Glm5NextRunner::new(model, cfg, 0, 1, None);
                let rt = StageRuntime::new(
                    format!("{stage_idx}/2:2@test").parse().unwrap(),
                    LAYERS,
                    HandoffSpec::hidden(DType::F32, STREAMS * HIDDEN).unwrap(),
                    PipelineSchedule::Lockstep,
                    link,
                    Device::Cpu,
                    0,
                )
                .unwrap();
                r.attach_stage(rt).unwrap();
                r.set_vote_ring(ring);
                let tail = stage_idx == 1;

                // Seed and release seq 1 so an idle state sits in StatePool across all 8 ranks.
                let seed_prompt: Vec<u32> = (0..256).map(|i| (i % 15 + 1) as u32).collect();
                let seed_done = act(&mut r, &chunk(1, 0, &seed_prompt), tail);
                assert!(matches!(seed_done, Event::Tokens(_)));
                r.release(&[1]);
                assert_eq!(r.idle_states(), 1);
                bar.wait();

                // Subcase 1 (Step 1): rank 5 lacks headroom until prefix GPU cache + idle pool are cleared.
                let need_512 = 512 * MIB_UNIT + PREFLIGHT_SAFETY_MARGIN_BYTES;
                if global_rank == 0 {
                    for f in &all_free {
                        f.store(16 * 1024 * MIB_UNIT, Ordering::SeqCst);
                    }
                    // After new_cache subtracts SLOT_BYTES, rank 5 will be 256 MiB short of need_512,
                    // while prefix_gpu (200 MiB) + idle_state drop (512 MiB) reclaims 712 MiB!
                    all_free[5].store(SLOT_BYTES + need_512 - 256 * MIB_UNIT, Ordering::SeqCst);
                    all_prefix[5].store(200 * MIB_UNIT, Ordering::SeqCst);
                }
                bar.wait();
                let p512: Vec<u32> = (0..512).map(|i| (i % 15 + 1) as u32).collect();
                let res1 = r
                    .run_chunk(
                        ChunkRequest {
                            seq_id: 2,
                            start: 0,
                            tokens: &p512,
                            capacity: 2048,
                            max_new_remaining: 64,
                            stop_tokens: &[],
                            speculate: false,
                        },
                        false,
                    )
                    .unwrap();
                let ChunkOutcome::Done { processed, output } = res1 else {
                    panic!("expected full 512-row Done after Step 1 eviction");
                };
                assert_eq!(processed, 512);
                let _ = settle(&r, output, 1, tail);
                assert_eq!(r.idle_states(), 0);
                r.release(&[2]);
                r.clear_idle_states();
                bar.wait();

                // Subcase 2 (Step 2): rank 3 can only afford 512 rows on a 3072-token prompt's 2048-row middle chunk;
                // all 8 ranks must shrink step_rows from 2048 to 512 in lockstep!
                if global_rank == 0 {
                    for f in &all_free {
                        f.store(16 * 1024 * MIB_UNIT, Ordering::SeqCst);
                    }
                }
                bar.wait();
                let p3072: Vec<u32> = (0..3072).map(|i| (i % 15 + 1) as u32).collect();
                let c0 = r
                    .run_chunk(
                        ChunkRequest {
                            seq_id: 3,
                            start: 0,
                            tokens: &p3072,
                            capacity: 4096,
                            max_new_remaining: 64,
                            stop_tokens: &[],
                            speculate: false,
                        },
                        false,
                    )
                    .unwrap();
                assert!(matches!(c0, ChunkOutcome::Pending { processed: 1024 }));
                bar.wait();
                if global_rank == 0 {
                    // Rank 3 can afford 512 rows, not 2048 or 1024.
                    all_free[3].store(
                        600 * MIB_UNIT + PREFLIGHT_SAFETY_MARGIN_BYTES,
                        Ordering::SeqCst,
                    );
                }
                bar.wait();
                let c1 = r
                    .run_chunk(
                        ChunkRequest {
                            seq_id: 3,
                            start: 1024,
                            tokens: &p3072,
                            capacity: 4096,
                            max_new_remaining: 64,
                            stop_tokens: &[],
                            speculate: false,
                        },
                        false,
                    )
                    .unwrap();
                assert!(matches!(c1, ChunkOutcome::Pending { processed: 512 }));
                bar.wait();
                if global_rank == 0 {
                    all_free[3].store(16 * 1024 * MIB_UNIT, Ordering::SeqCst);
                }
                bar.wait();
                let mut cur = 1536usize;
                loop {
                    match r
                        .run_chunk(
                            ChunkRequest {
                                seq_id: 3,
                                start: cur,
                                tokens: &p3072,
                                capacity: 4096,
                                max_new_remaining: 64,
                                stop_tokens: &[],
                                speculate: false,
                            },
                            false,
                        )
                        .unwrap()
                    {
                        ChunkOutcome::Pending { processed } => cur += processed,
                        ChunkOutcome::Done { output, .. } => {
                            let _ = settle(&r, output, 1, tail);
                            break;
                        }
                        ChunkOutcome::Waiting => panic!("unexpected waiting"),
                    }
                }
                r.release(&[3]);
                r.clear_idle_states();
                bar.wait();

                // Subcase 3 (Step 3): keep seq 10 resident in decode; rank 6 cannot fit even 256 rows for seq 11
                // until seq 10 is hibernated to host swap across all 8 ranks!
                let out10 = act(&mut r, &chunk(10, 0, &seed_prompt), tail);
                assert!(matches!(out10, Event::Tokens(_)));
                assert_eq!(r.live_states(), 1);
                assert_eq!(r.swapped_states(), 0);
                bar.wait();
                if global_rank == 0 {
                    // After seq 11 opens its cache (-SLOT_BYTES), rank 6 has 100 MiB left (< 256 MiB + safety);
                    // hibernating seq 10 + clearing idle drops seq 10's cache (+512 MiB -> 612 MiB >= 256 MiB + safety)!
                    all_free[6].store(
                        SLOT_BYTES + 100 * MIB_UNIT + PREFLIGHT_SAFETY_MARGIN_BYTES,
                        Ordering::SeqCst,
                    );
                }
                bar.wait();
                let res11 = r
                    .run_chunk(
                        ChunkRequest {
                            seq_id: 11,
                            start: 0,
                            tokens: &seed_prompt,
                            capacity: 1024,
                            max_new_remaining: 64,
                            stop_tokens: &[],
                            speculate: false,
                        },
                        false,
                    )
                    .unwrap();
                let ChunkOutcome::Done { output, .. } = res11 else {
                    panic!("expected seq 11 Done after Step 3 victim hibernation");
                };
                let _ = settle(&r, output, 1, tail);
                assert_eq!(r.swapped_states(), 1);
                r.release(&[10, 11]);
                r.clear_idle_states();
                bar.wait();

                // Subcase 4 (Step 4): rank 7 has 0 free bytes and no victims exist; all 8 ranks abort seq 12 cleanly
                // with RECOVERABLE_OOM_TAG without stop_group, and subsequent seq 13 runs cleanly!
                if global_rank == 0 {
                    for f in &all_free {
                        f.store(16 * 1024 * MIB_UNIT, Ordering::SeqCst);
                    }
                    all_free[7].store(0, Ordering::SeqCst);
                }
                bar.wait();
                let err12 = r
                    .run_chunk(
                        ChunkRequest {
                            seq_id: 12,
                            start: 0,
                            tokens: &seed_prompt,
                            capacity: 1024,
                            max_new_remaining: 64,
                            stop_tokens: &[],
                            speculate: false,
                        },
                        false,
                    )
                    .err()
                    .expect("expected lockstep recoverable OOM on seq 12");
                let msg12 = format!("{err12:#}");
                assert!(msg12.contains(RECOVERABLE_OOM_TAG), "got: {msg12}");
                assert!(!r.has_live_sequence(12));
                assert_eq!(r.used_positions(), 0);
                bar.wait();

                if global_rank == 0 {
                    all_free[7].store(16 * 1024 * MIB_UNIT, Ordering::SeqCst);
                }
                bar.wait();
                let ok13 = act(&mut r, &chunk(13, 0, &seed_prompt), tail);
                assert!(matches!(ok13, Event::Tokens(_)));
                r.release(&[13]);
            }));
        }

        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn hybrid_and_standalone_pld_across_pp2_stages_preserve_greedy_and_context_sync() {
        use crate::models::glm5_next::pld::PldMode;

        let build_runner = |index: usize,
                            link: Arc<dyn crate::pipeline_parallel::StageLink>,
                            cfg: RunnerConfig,
                            pld_mode: PldMode,
                            dflash_present: bool| {
            let mut model = FakeSpecModel::new(index == 0, index == 1, vec![1]);
            model.pld_mode = pld_mode;
            model.dflash_present = dflash_present;
            model.strict_ctx_sync = dflash_present;
            let mut runner = Glm5NextRunner::new(model, cfg, 0, 1, None);
            let handoff = HandoffSpec::new(vec![HandoffField {
                name: "streams_taps",
                dtype: DType::F32,
                row_elems: FakeSpecModel::row_elems(),
            }])
            .unwrap();
            let runtime = StageRuntime::new(
                format!("{index}/2:2@pld_pp2_test").parse().unwrap(),
                LAYERS,
                handoff,
                PipelineSchedule::Lockstep,
                link,
                Device::Cpu,
                0,
            )
            .unwrap();
            runner.attach_stage(runtime).unwrap();
            runner
        };

        let prefill_all = |r: &mut Glm5NextRunner<FakeSpecModel>,
                           seq_id: usize,
                           toks: &[u32],
                           head: bool|
         -> Vec<u32> {
            let mut cur = 0;
            loop {
                match r
                    .run_chunk(
                        ChunkRequest {
                            seq_id,
                            start: cur,
                            tokens: toks,
                            capacity: 64,
                            max_new_remaining: 32,
                            stop_tokens: &[],
                            speculate: true,
                        },
                        true,
                    )
                    .unwrap()
                {
                    ChunkOutcome::Pending { processed } => cur += processed,
                    ChunkOutcome::Done { output, .. } => {
                        let Event::Tokens(first) = settle(r, output, seq_id, head) else {
                            panic!("expected tokens");
                        };
                        return first;
                    }
                    ChunkOutcome::Waiting => panic!("unexpected Waiting"),
                }
            }
        };

        let cfg = RunnerConfig {
            head: Glm5NextHead::Auto,
            microbatches: Glm5NextMicrobatches::Auto,
            spec_k: 4,
            ..config(2)
        };
        let prompt: Vec<u32> = vec![2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 1, 2, 3];

        // Two PLD rounds advance ctx_next via append_drafter_context before DFlash2 resumes at token 12.
        let (h0, t0) = LoopbackLink::pair();
        let p_tail = prompt.clone();
        let cfg_tail = cfg;
        let tail = std::thread::spawn(move || {
            let mut r1 = build_runner(1, t0, cfg_tail, PldMode::Auto, true);
            let mut gen = prefill_all(&mut r1, 1, &p_tail, true);
            let mut steps = Vec::new();
            while gen.len() < 11 {
                let pos = p_tail.len() + gen.len() - 1;
                let last = *gen.last().unwrap();
                let out = r1.run(&[row(1, false, pos, &[last])], true).unwrap();
                let Event::Tokens(toks) = settle(&r1, out, 1, true) else {
                    panic!("expected tokens");
                };
                steps.push(toks.len());
                gen.extend(toks);
            }
            r1.release(&[1]);
            (gen, steps)
        });

        let mut r0 = build_runner(0, h0, cfg, PldMode::Auto, true);
        let mut gen0 = prefill_all(&mut r0, 1, &prompt, false);
        let mut steps0 = Vec::new();
        while gen0.len() < 11 {
            let pos = prompt.len() + gen0.len() - 1;
            let last = *gen0.last().unwrap();
            let out = r0.run(&[row(1, false, pos, &[last])], true).unwrap();
            let Event::Tokens(toks) = settle(&r0, out, 1, false) else {
                panic!("expected tokens");
            };
            steps0.push(toks.len());
            gen0.extend(toks);
        }
        r0.release(&[1]);
        let (gen1, steps1) = tail.join().unwrap();
        assert_eq!(gen0, gen1);
        assert_eq!(steps0, steps1);
        assert_eq!(steps0, vec![5, 3, 2]);
        assert_eq!(gen0, vec![4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]);

        // Standalone PLD without DFlash2 sends empty wire drafts on miss and re-arms on pattern hit.
        let (sh0, st0) = LoopbackLink::pair();
        let sp_tail = prompt.clone();
        let stail = std::thread::spawn(move || {
            let mut r1 = build_runner(1, st0, cfg_tail, PldMode::On, false);
            let mut gen = prefill_all(&mut r1, 2, &sp_tail, true);
            let mut steps = Vec::new();
            while gen.len() < 22 {
                let pos = sp_tail.len() + gen.len() - 1;
                let last = *gen.last().unwrap();
                let out = r1.run(&[row(2, false, pos, &[last])], true).unwrap();
                let Event::Tokens(toks) = settle(&r1, out, 2, true) else {
                    panic!("expected tokens");
                };
                steps.push(toks.len());
                gen.extend(toks);
            }
            r1.release(&[2]);
            (gen, steps)
        });

        let mut sr0 = build_runner(0, sh0, cfg, PldMode::On, false);
        let mut sgen0 = prefill_all(&mut sr0, 2, &prompt, false);
        let mut ssteps0 = Vec::new();
        while sgen0.len() < 22 {
            let pos = prompt.len() + sgen0.len() - 1;
            let last = *sgen0.last().unwrap();
            let out = sr0.run(&[row(2, false, pos, &[last])], true).unwrap();
            let Event::Tokens(toks) = settle(&sr0, out, 2, false) else {
                panic!("expected tokens");
            };
            ssteps0.push(toks.len());
            sgen0.extend(toks);
        }
        sr0.release(&[2]);
        let (sgen1, ssteps1) = stail.join().unwrap();
        assert_eq!(sgen0, sgen1);
        assert_eq!(ssteps0, ssteps1);
        let want_greedy: Vec<u32> = (0..sgen0.len()).map(|i| ((4 + i) % VOCAB) as u32).collect();
        assert_eq!(sgen0, want_greedy);
        assert!(
            ssteps0.contains(&1) && ssteps0.iter().filter(|&&n| n >= 4).count() >= 2,
            "standalone PLD must alternate 1-token reseed on miss and >=4-token bursts on hit: {ssteps0:?}"
        );
    }

    #[test]
    fn one_hot_logits_preserves_flushed_token_under_stochastic_samplers() {
        for target in [0u32, 7, 15] {
            let logits = one_hot_logits(target, VOCAB, &Device::Cpu).unwrap();
            let row = logits.to_vec2::<f32>().unwrap().pop().unwrap();
            for uniform in [0.0f32, 0.5, 0.999] {
                let topk = RowSampleSpec {
                    kind: RowSampleKind::TopK {
                        inv_temp_bits: 1.0f32.to_bits(),
                        top_k: 4,
                        top_p_bits: 0.95f32.to_bits(),
                        min_p_bits: 0.0f32.to_bits(),
                    },
                    uniform_bits: uniform.to_bits(),
                    flush_uniform_bits: 0,
                };
                let cat = RowSampleSpec {
                    kind: RowSampleKind::Categorical {
                        inv_temp_bits: 1.0f32.to_bits(),
                    },
                    uniform_bits: uniform.to_bits(),
                    flush_uniform_bits: 0,
                };
                assert_eq!(sample_row_cpu(&row, topk).unwrap(), target);
                assert_eq!(sample_row_cpu(&row, cat).unwrap(), target);
            }
        }
    }

    #[test]
    fn stochastic_two_microbatch_lookahead_interleaves_warm_steps_and_flushes_cleanly() {
        let mut cfg = config(2);
        cfg.head = Glm5NextHead::Auto;
        cfg.microbatches = Glm5NextMicrobatches::Auto;
        let long5: Vec<u32> = (1..=8).collect();
        let actions = vec![
            Action::Chunk {
                seq_id: 1,
                start: 0,
                tokens: vec![1, 2, 3],
                capacity: 1024,
            },
            Action::Chunk {
                seq_id: 2,
                start: 0,
                tokens: vec![4, 5, 6, 7],
                capacity: 1024,
            },
            Action::Chunk {
                seq_id: 3,
                start: 0,
                tokens: vec![8, 9],
                capacity: 1024,
            },
            Action::Chunk {
                seq_id: 4,
                start: 0,
                tokens: vec![10, 11, 12, 13, 14],
                capacity: 1024,
            },
            // Cold 2+2 non-greedy microbatches: u=0.05 hits peak_a (+1), u=0.90 hits peak_b (+5).
            Action::Step(vec![
                sampled_row(1, 3, &[4], 0.05, 0.90, &[]),
                sampled_row(2, 4, &[8], 0.90, 0.90, &[]),
                sampled_row(3, 2, &[10], 0.05, 0.05, &[]),
                sampled_row(4, 5, &[15], 0.90, 0.05, &[]),
            ]),
            // Warm 2+2 microbatch step reusing prefetched [1, 2].
            Action::Step(vec![
                sampled_row(1, 4, &[5], 0.90, 0.90, &[]),
                sampled_row(2, 5, &[13], 0.05, 0.90, &[]),
                sampled_row(3, 3, &[11], 0.05, 0.05, &[]),
                sampled_row(4, 6, &[4], 0.90, 0.05, &[]),
            ]),
            // Prompt chunk flushes prefetched [1, 2] using flush_uniform=0.90 -> (+5) = [15, 3].
            Action::Chunk {
                seq_id: 5,
                start: 0,
                tokens: long5.clone(),
                capacity: 1024,
            },
            // Next non-greedy decode uses flushed cached tokens [15, 3] for [1, 2] and peak_a for [3, 4].
            Action::Step(vec![
                sampled_row(1, 5, &[10], 0.05, 0.05, &[]),
                sampled_row(2, 6, &[14], 0.05, 0.05, &[]),
                sampled_row(3, 4, &[12], 0.05, 0.05, &[]),
                sampled_row(4, 7, &[9], 0.05, 0.05, &[]),
            ]),
            Action::Chunk {
                seq_id: 5,
                start: 5,
                tokens: long5,
                capacity: 1024,
            },
            // Resume cold 2+2; seq 1 hits stop token 0 so no prefetch is armed.
            Action::Step(vec![
                sampled_row(1, 6, &[15], 0.05, 0.90, &[0]),
                sampled_row(2, 7, &[3], 0.90, 0.90, &[]),
                sampled_row(3, 5, &[13], 0.90, 0.05, &[]),
                sampled_row(4, 8, &[10], 0.05, 0.05, &[]),
            ]),
            Action::Release(vec![1]),
            // 3-sequence 1+2 microbatch decode continues without releasing/stalling.
            Action::Step(vec![
                sampled_row(2, 8, &[8], 0.05, 0.05, &[]),
                sampled_row(3, 6, &[2], 0.90, 0.05, &[]),
                sampled_row(4, 9, &[11], 0.90, 0.05, &[]),
            ]),
        ];

        fn attach_test_stage(
            runner: &mut Glm5NextRunner<FakeModel>,
            index: usize,
            link: Arc<dyn crate::pipeline_parallel::StageLink>,
        ) {
            let runtime = StageRuntime::new(
                format!("{index}/2:2@test_two_peak").parse().unwrap(),
                LAYERS,
                HandoffSpec::hidden(DType::F32, STREAMS * HIDDEN).unwrap(),
                PipelineSchedule::Lockstep,
                link,
                Device::Cpu,
                0,
            )
            .unwrap();
            runner.attach_stage(runtime).unwrap();
        }
        let (head_link, tail_link) = LoopbackLink::pair();
        let tail_actions = actions.clone();
        let tail = std::thread::spawn(move || {
            let mut r1 = Glm5NextRunner::new(FakeModel::new_two_peak(false, true), cfg, 0, 1, None);
            attach_test_stage(&mut r1, 1, tail_link);
            let events: Vec<Event> = tail_actions.iter().map(|a| act(&mut r1, a, true)).collect();
            (events, r1.model().max_ragged_batch.load(Ordering::Relaxed))
        });

        let mut r0 = Glm5NextRunner::new(FakeModel::new_two_peak(true, false), cfg, 0, 1, None);
        attach_test_stage(&mut r0, 0, head_link);
        let seen0: Vec<Event> = actions.iter().map(|a| act(&mut r0, a, false)).collect();
        let max0 = r0.model().max_ragged_batch.load(Ordering::Relaxed);
        let (seen1, max1) = tail.join().unwrap();

        assert_eq!(seen0, seen1);
        assert_eq!(max0, 2);
        assert_eq!(max1, 2);
        assert_eq!(
            seen0,
            vec![
                Event::Tokens(vec![4]),
                Event::Tokens(vec![8]),
                Event::Tokens(vec![10]),
                Event::Tokens(vec![15]),
                Event::Tokens(vec![5, 13, 11, 4]),
                Event::Tokens(vec![10, 14, 12, 9]),
                Event::Pending(5),
                Event::Tokens(vec![15, 3, 13, 10]),
                Event::Tokens(vec![9]),
                Event::Tokens(vec![0, 8, 2, 11]),
                Event::Released,
                Event::Tokens(vec![9, 7, 0]),
            ]
        );
    }

    #[test]
    fn stochastic_rejection_sampling_preserves_exact_target_distribution() {
        let logits_row = vec![2.1f32, 1.4, 0.9, 0.2, -0.5, -1.2];
        let logits_rows = vec![logits_row.clone(), logits_row.clone()];
        let sparse = SparseDraftProposal {
            token_ids: vec![2, 0, 1, 3, 4, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            probs: vec![
                0.70, 0.10, 0.10, 0.05, 0.03, 0.02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                0.0,
            ],
            drafts: 1,
            width: 16,
        };
        let specs = [
            RowSampleSpec {
                kind: RowSampleKind::Categorical {
                    inv_temp_bits: (1.0f32 / 0.7).to_bits(),
                },
                uniform_bits: 0,
                flush_uniform_bits: 0,
            },
            RowSampleSpec {
                kind: RowSampleKind::TopK {
                    inv_temp_bits: 1.0f32.to_bits(),
                    top_k: 4,
                    top_p_bits: 0.90f32.to_bits(),
                    min_p_bits: 0.0f32.to_bits(),
                },
                uniform_bits: 0,
                flush_uniform_bits: 0,
            },
        ];

        const TRIALS: usize = 32_000;
        for sample in specs {
            let exact = target_row_distribution(&logits_row, sample).unwrap();
            let mut expected = vec![0.0f64; logits_row.len()];
            for (tok, p) in exact {
                expected[tok as usize] = p;
            }
            for use_sparse in [true, false] {
                let mut counts = vec![0usize; logits_row.len()];
                for trial in 0..TRIALS {
                    let seed_bits = derive_spec_uniform(11, trial, 99, 0, 0x1234_5678).to_bits();
                    let draft_u = f64::from(derive_spec_uniform(
                        11,
                        trial,
                        SPEC_DRAFT_STREAM,
                        0,
                        seed_bits,
                    ));
                    let draft = if use_sparse {
                        let mut cum = 0.0f64;
                        let mut picked = sparse.token_ids[0];
                        for slot in 0..6 {
                            picked = sparse.token_ids[slot];
                            cum += f64::from(sparse.probs[slot]);
                            if cum > draft_u {
                                break;
                            }
                        }
                        picked
                    } else {
                        2
                    };
                    let u_acc = derive_spec_uniform(11, trial, SPEC_ACCEPT_STREAM, 0, seed_bits);
                    let u_bon = derive_spec_uniform(11, trial, SPEC_BONUS_STREAM, 0, seed_bits);
                    let (m, bonus) = verify_stochastic_cpu(CpuRejectionArgs {
                        logits_rows: &logits_rows,
                        drafts: &[draft],
                        sparse: use_sparse.then_some(&sparse),
                        sample,
                        accept_uniforms: &[u_acc],
                        bonus_uniform: u_bon,
                    })
                    .unwrap();
                    let first_emitted = if m >= 1 { draft } else { bonus };
                    counts[first_emitted as usize] += 1;
                }
                for (tok, &exp_p) in expected.iter().enumerate() {
                    let emp_p = counts[tok] as f64 / TRIALS as f64;
                    assert!(
                        (emp_p - exp_p).abs() < 0.015,
                        "use_sparse={use_sparse} tok={tok} emp={emp_p:.4} exp={exp_p:.4}"
                    );
                }
            }
        }
    }

    #[test]
    fn oversubscribed_completion_batch_counts_prefilling_pinned_positions() {
        use crate::models::glm5_next::{
            model::tests::{tiny_comm, tiny_config, tiny_tensors, TinyWeights},
            Glm5NextLayerType,
        };

        let dev = Device::Cpu;
        let cfg = tiny_config(vec![
            Glm5NextLayerType::LinearAttention,
            Glm5NextLayerType::MlaAttention,
        ]);
        let tensors = tiny_tensors(&cfg, &dev, TinyWeights::Random).unwrap();
        let comm = tiny_comm(&dev).unwrap();
        let vb = mistralrs_quant::ShardedSafeTensors::wrap(tensors, DType::F32, dev);
        let model = Glm5NextModel::new(&cfg, vb, &comm, DType::F32).unwrap();
        let runner_cfg = RunnerConfig {
            kv: Glm5NextKvFormat::F16,
            pass_rows: 8,
            shared_rows: 8,
            kv_tokens: 160,
            gpu_cache_mib: Some(0),
            ram_cache_mib: 16,
            spec_k: 0,
            ..config(1)
        };
        let mut runner = Glm5NextRunner::new(model, runner_cfg, 0, 1, None);
        let p8: Vec<u32> = (1..=8).collect();
        let p16: Vec<u32> = (1..=16).collect();

        for seq_id in [1usize, 2] {
            let out = runner
                .run_chunk(
                    ChunkRequest {
                        seq_id,
                        start: 0,
                        tokens: &p8,
                        capacity: 64,
                        max_new_remaining: 16,
                        stop_tokens: &[],
                        speculate: false,
                    },
                    false,
                )
                .unwrap();
            assert!(matches!(out, ChunkOutcome::Done { processed: 8, .. }));
        }

        let p3 = runner
            .run_chunk(
                ChunkRequest {
                    seq_id: 3,
                    start: 0,
                    tokens: &p16,
                    capacity: 64,
                    max_new_remaining: 16,
                    stop_tokens: &[],
                    speculate: false,
                },
                false,
            )
            .unwrap();
        assert!(matches!(p3, ChunkOutcome::Pending { processed: 8 }));
        assert_eq!(runner.swapped_states(), 1);

        let decode_rows = vec![
            StepRow {
                seq_id: 1,
                start: 8,
                tokens: vec![3],
                capacity: 64,
                prompt: false,
                max_new_remaining: 15,
                stop_tokens: Vec::new(),
                speculate: false,
                can_lookahead: false,
                microbatch_sample: None,
            },
            StepRow {
                seq_id: 2,
                start: 8,
                tokens: vec![4],
                capacity: 64,
                prompt: false,
                max_new_remaining: 15,
                stop_tokens: Vec::new(),
                speculate: false,
                can_lookahead: false,
                microbatch_sample: None,
            },
        ];
        assert_eq!(runner.rows_simultaneous_capacity(&decode_rows), Some(192));
        runner.run(&decode_rows, true).unwrap();
        runner.release(&[1, 2, 3]);
    }

    #[test]
    fn can_step_completion_sequence_defers_swapped_seq_during_large_prefill() {
        use crate::models::glm5_next::{
            model::tests::{tiny_comm, tiny_config, tiny_tensors, TinyWeights},
            Glm5NextLayerType,
        };

        let dev = Device::Cpu;
        let cfg = tiny_config(vec![
            Glm5NextLayerType::LinearAttention,
            Glm5NextLayerType::MlaAttention,
        ]);
        let tensors = tiny_tensors(&cfg, &dev, TinyWeights::Random).unwrap();
        let comm = tiny_comm(&dev).unwrap();
        let vb = mistralrs_quant::ShardedSafeTensors::wrap(tensors, DType::F32, dev);
        let model = Glm5NextModel::new(&cfg, vb, &comm, DType::F32).unwrap();
        let runner_cfg = RunnerConfig {
            kv: Glm5NextKvFormat::F16,
            pass_rows: 8,
            shared_rows: 8,
            kv_tokens: 160,
            gpu_cache_mib: Some(0),
            ram_cache_mib: 16,
            spec_k: 0,
            ..config(1)
        };
        let mut runner = Glm5NextRunner::new(model, runner_cfg, 0, 1, None);
        let p8: Vec<u32> = (1..=8).collect();
        let p16: Vec<u32> = (1..=16).collect();

        for (seq_id, capacity) in [(1usize, 96usize), (2, 32)] {
            let out = runner
                .run_chunk(
                    ChunkRequest {
                        seq_id,
                        start: 0,
                        tokens: &p8,
                        capacity,
                        max_new_remaining: 16,
                        stop_tokens: &[],
                        speculate: false,
                    },
                    false,
                )
                .unwrap();
            assert!(matches!(out, ChunkOutcome::Done { processed: 8, .. }));
        }

        let p3_0 = runner
            .run_chunk(
                ChunkRequest {
                    seq_id: 3,
                    start: 0,
                    tokens: &p16,
                    capacity: 96,
                    max_new_remaining: 16,
                    stop_tokens: &[],
                    speculate: false,
                },
                false,
            )
            .unwrap();
        assert!(matches!(p3_0, ChunkOutcome::Pending { processed: 8 }));
        assert!(!runner.can_step_completion_sequence(1));
        assert!(runner.can_step_completion_sequence(2));

        let step2 = vec![StepRow {
            seq_id: 2,
            start: 8,
            tokens: vec![5],
            capacity: 32,
            prompt: false,
            max_new_remaining: 15,
            stop_tokens: Vec::new(),
            speculate: false,
            can_lookahead: false,
            microbatch_sample: None,
        }];
        runner.run(&step2, true).unwrap();

        let p3_1 = runner
            .run_chunk(
                ChunkRequest {
                    seq_id: 3,
                    start: 8,
                    tokens: &p16,
                    capacity: 96,
                    max_new_remaining: 16,
                    stop_tokens: &[],
                    speculate: false,
                },
                false,
            )
            .unwrap();
        assert!(matches!(p3_1, ChunkOutcome::Done { processed: 8, .. }));
        assert!(runner.can_step_completion_sequence(1));
        assert!(runner.can_step_completion_sequence(2));

        let step_all = vec![
            StepRow {
                seq_id: 1,
                start: 8,
                tokens: vec![6],
                capacity: 96,
                prompt: false,
                max_new_remaining: 15,
                stop_tokens: Vec::new(),
                speculate: false,
                can_lookahead: false,
                microbatch_sample: None,
            },
            StepRow {
                seq_id: 2,
                start: 9,
                tokens: vec![7],
                capacity: 32,
                prompt: false,
                max_new_remaining: 14,
                stop_tokens: Vec::new(),
                speculate: false,
                can_lookahead: false,
                microbatch_sample: None,
            },
            StepRow {
                seq_id: 3,
                start: 16,
                tokens: vec![8],
                capacity: 96,
                prompt: false,
                max_new_remaining: 15,
                stop_tokens: Vec::new(),
                speculate: false,
                can_lookahead: false,
                microbatch_sample: None,
            },
        ];
        runner.run(&step_all, true).unwrap();
        runner.release(&[1, 2, 3]);
    }

    #[test]
    fn wash_idle_memory_evicts_gpu_prefix_and_clears_idle_pool() {
        use crate::models::glm5_next::{
            model::tests::{tiny_comm, tiny_config, tiny_tensors, TinyWeights},
            Glm5NextLayerType,
        };

        let dev = Device::Cpu;
        let cfg = tiny_config(vec![
            Glm5NextLayerType::LinearAttention,
            Glm5NextLayerType::MlaAttention,
        ]);
        let tensors = tiny_tensors(&cfg, &dev, TinyWeights::Random).unwrap();
        let comm = tiny_comm(&dev).unwrap();
        let vb = mistralrs_quant::ShardedSafeTensors::wrap(tensors, DType::F32, dev);
        let model = Glm5NextModel::new(&cfg, vb, &comm, DType::F32).unwrap();
        let runner_cfg = RunnerConfig {
            kv: Glm5NextKvFormat::F16,
            pass_rows: 8,
            shared_rows: 8,
            kv_tokens: 4096,
            gpu_cache_mib: Some(16),
            ram_cache_mib: 16,
            serve: Glm5NextServeTuning::default(),
            spec_k: 0,
            ..config(1)
        };
        let mut runner = Glm5NextRunner::new(model, runner_cfg, 0, 1, None);
        let p8: Vec<u32> = (1..=8).collect();
        let out = runner
            .run_chunk(
                ChunkRequest {
                    seq_id: 1,
                    start: 0,
                    tokens: &p8,
                    capacity: 64,
                    max_new_remaining: 16,
                    stop_tokens: &[],
                    speculate: false,
                },
                false,
            )
            .unwrap();
        assert!(matches!(out, ChunkOutcome::Done { processed: 8, .. }));
        runner.release(&[1]);
        assert_eq!(runner.idle_states(), 1);

        let report = runner.wash_idle_memory().unwrap();
        assert!(report.cleared_free_states >= 1);
        assert_eq!(report.reaped_orphan_states, 0);
        assert_eq!(runner.idle_states(), 0);
    }

    #[test]
    fn sample_row_cpu_sanitized_recovers_pos_inf_partial_nan_and_all_nan_to_fallback() {
        let topk_spec = RowSampleSpec {
            kind: RowSampleKind::TopK {
                inv_temp_bits: 1.0f32.to_bits(),
                top_k: 4,
                top_p_bits: 1e-12f32.to_bits(),
                min_p_bits: 0.999999f32.to_bits(),
            },
            uniform_bits: 0.5f32.to_bits(),
            flush_uniform_bits: 0.5f32.to_bits(),
        };

        let (tok_inf, diag_inf) =
            sample_row_cpu_sanitized(&[f32::NAN, f32::INFINITY, 2.0, f32::INFINITY], topk_spec, 9);
        assert_eq!(tok_inf, 1);
        assert_eq!(diag_inf.nan, 1);
        assert_eq!(diag_inf.pos_inf, 2);

        let (tok_partial, diag_partial) =
            sample_row_cpu_sanitized(&[f32::NAN, 1.0, 5.0, f32::NEG_INFINITY], topk_spec, 9);
        assert_eq!(tok_partial, 2);
        assert_eq!(diag_partial.finite, 2);
        assert_eq!(diag_partial.neg_inf, 1);

        let (tok_all_nan, diag_all_nan) = sample_row_cpu_sanitized(
            &[f32::NAN, f32::NAN, f32::NEG_INFINITY, f32::NAN],
            topk_spec,
            2,
        );
        assert_eq!(tok_all_nan, 2);
        assert_eq!(diag_all_nan.finite, 0);
        assert_eq!(diag_all_nan.nan, 3);
    }
}
