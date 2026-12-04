use std::any::Any;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use candle_core::{DType, IndexOp, Result, Tensor};
use rand_isaac::Isaac64Rng;

use crate::pipeline::sampling::{
    cache_finished_sequence, finish_or_add_toks_to_seq, sample_sequence,
};
use crate::pipeline::text_models_inputs_processor::InputMetadata;
use crate::pipeline::Pipeline;
use crate::prefix_cacher::PrefixCacheManagerV2;
use crate::sequence::{Sequence, SequenceState};
use crate::IntervalLogger;

use super::autotuner::{DraftOutcome, SpeculativeAutotuner};
use super::cache::{SpeculativeCacheAccess, SpeculativeCacheGuard, SpeculativeCacheOutcome};
use super::proposer::{
    SpeculativeCommitRow, SpeculativeProposalBatch, SpeculativeProposalDistribution,
    SpeculativeProposeBatchCtx, SpeculativeProposePreparation, SpeculativeProposePrepareCtx,
    SpeculativeTokens,
};
use super::staging::{staged_batch_state, StagedBatchState};
#[cfg(feature = "cuda")]
use super::verifier::{
    complete_sparse_rejection_device_verify_batch, greedy_device_verify_batch,
    sparse_rejection_device_verify_batch, try_submit_sparse_rejection_device_verify_batch,
    GreedyDeviceVerifyInput, SparseRejectionVerifyInput,
};
use super::verifier::{
    finish_verified_step, DeviceVerification, VerificationInput, VerificationOutcome,
};
use super::{SpeculativeBatchObservation, SpeculativeBatchPlan};

pub(crate) const SHARDED_VERIFY_TOPK: usize = 64;
pub(crate) const SHARDED_VERIFY_PACKED_COLS: usize = 2 * SHARDED_VERIFY_TOPK;
pub(crate) const SHARDED_VERIFY_FULL_LOGITS_SENTINEL: [(usize, usize); 0] = [];
const SHARDED_VERIFY_VOCAB_ALIGN: usize = 4096;
#[cfg(any(feature = "cuda", test))]
pub(crate) const GREEDY_CHAIN_PREP_MAGIC: usize = usize::MAX - 1;
#[cfg(any(feature = "cuda", test))]
pub(crate) const SPARSE_CHAIN_PREP_MAGIC: usize = usize::MAX - 2;

static LAST_DECODE_PROPOSAL_LEN: AtomicUsize = AtomicUsize::new(0);

pub(crate) struct ShardedVerifyFullLogits(pub(crate) Tensor);

#[cfg(any(feature = "cuda", test))]
pub(crate) struct GreedyChainVerifyRequest {
    pub(crate) seq_id: usize,
    pub(crate) base_len: usize,
    pub(crate) staged_len: usize,
    pub(crate) vocab_bound: usize,
    pub(crate) packed_logits: Tensor,
    pub(crate) prev_drafts: Tensor,
}

#[cfg(any(feature = "cuda", test))]
#[cfg_attr(not(any(feature = "v100", test)), allow(dead_code))]
pub(crate) enum GreedyChainedVerifyOutcome {
    Verified {
        targets: Vec<u32>,
        prev_drafts: Vec<u32>,
        ready: Box<dyn SpeculativeProposePreparation>,
    },
    InvalidStatus {
        prev_drafts: Vec<u32>,
    },
}

#[cfg(any(feature = "cuda", test))]
type GreedyChainedCompleter = Box<dyn FnOnce() -> Result<GreedyChainedVerifyOutcome> + Send>;

#[cfg(any(feature = "cuda", test))]
pub(crate) struct GreedyChainedVerifyHandle {
    completer: std::sync::Mutex<Option<GreedyChainedCompleter>>,
}

#[cfg(any(feature = "cuda", test))]
impl GreedyChainedVerifyHandle {
    #[cfg_attr(not(any(feature = "v100", test)), allow(dead_code))]
    pub(crate) fn new(completer: GreedyChainedCompleter) -> Self {
        Self {
            completer: std::sync::Mutex::new(Some(completer)),
        }
    }

    pub(crate) fn complete(&self) -> Result<GreedyChainedVerifyOutcome> {
        let completer = self
            .completer
            .lock()
            .expect("greedy chain verify completer poisoned")
            .take()
            .ok_or_else(|| {
                candle_core::Error::Msg("greedy chain verify handle already completed".into())
            })?;
        completer()
    }
}

#[cfg(any(feature = "cuda", test))]
std::thread_local! {
    static PENDING_GREEDY_CHAIN_REQ: std::cell::RefCell<Option<GreedyChainVerifyRequest>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(any(feature = "cuda", test))]
struct GreedyChainReqGuard;

#[cfg(any(feature = "cuda", test))]
impl Drop for GreedyChainReqGuard {
    fn drop(&mut self) {
        PENDING_GREEDY_CHAIN_REQ.with(|slot| {
            slot.borrow_mut().take();
        });
    }
}

#[cfg(any(feature = "cuda", test))]
fn install_greedy_chain_verify_request(req: GreedyChainVerifyRequest) -> GreedyChainReqGuard {
    PENDING_GREEDY_CHAIN_REQ.with(|slot| {
        *slot.borrow_mut() = Some(req);
    });
    GreedyChainReqGuard
}

#[cfg(any(feature = "cuda", test))]
#[cfg_attr(not(any(feature = "v100", test)), allow(dead_code))]
pub(crate) fn take_greedy_chain_verify_request() -> Option<GreedyChainVerifyRequest> {
    PENDING_GREEDY_CHAIN_REQ.with(|slot| slot.borrow_mut().take())
}

#[cfg(any(feature = "cuda", test))]
#[cfg_attr(not(any(feature = "v100", test)), allow(dead_code))]
pub(crate) const fn is_greedy_chain_prep_request(ctx: &SpeculativeProposePrepareCtx<'_>) -> bool {
    ctx.seq_ids.len() == 1
        && ctx.base_lens.len() == 1
        && ctx.target_rows.len() == 1
        && ctx.target_rows[0].0 == GREEDY_CHAIN_PREP_MAGIC
}

#[cfg(any(feature = "cuda", test))]
#[derive(Clone, Copy, Debug)]
pub(crate) struct SparseChainSampling {
    pub(crate) inv_temp: f32,
    pub(crate) top_k: usize,
    pub(crate) top_p: f32,
    pub(crate) min_p: f32,
}

#[cfg(any(feature = "cuda", test))]
impl SparseChainSampling {
    #[cfg_attr(not(any(feature = "v100", test)), allow(dead_code))]
    pub(crate) fn bits_key(self) -> (u32, usize, u32, u32) {
        (
            self.inv_temp.to_bits(),
            self.top_k,
            self.top_p.to_bits(),
            self.min_p.to_bits(),
        )
    }
}

#[cfg(any(feature = "cuda", test))]
#[cfg_attr(not(any(feature = "v100", test)), allow(dead_code))]
pub(crate) struct SparseChainVerifyRequest {
    pub(crate) seq_id: usize,
    pub(crate) base_len: usize,
    pub(crate) staged_len: usize,
    pub(crate) vocab_bound: usize,
    pub(crate) packed_logits: Tensor,
    pub(crate) prev_drafts: Tensor,
    pub(crate) q_token_ids: Option<Tensor>,
    pub(crate) q_probs: Option<Tensor>,
    pub(crate) sampling: SparseChainSampling,
    pub(crate) seq_rng: Arc<std::sync::Mutex<Isaac64Rng>>,
}

#[cfg(any(feature = "cuda", test))]
#[cfg_attr(not(any(feature = "v100", test)), allow(dead_code))]
pub(crate) enum SparseChainedVerifyOutcome {
    Verified {
        accepted_drafts: usize,
        continuation_token: u32,
        prev_drafts: Vec<u32>,
        ready: Box<dyn SpeculativeProposePreparation>,
    },
    InvalidStatus {
        status: u32,
        prev_drafts: Vec<u32>,
    },
}

#[cfg(any(feature = "cuda", test))]
type SparseChainedCompleter = Box<dyn FnOnce() -> Result<SparseChainedVerifyOutcome> + Send>;

#[cfg(any(feature = "cuda", test))]
pub(crate) struct SparseChainedVerifyHandle {
    completer: std::sync::Mutex<Option<SparseChainedCompleter>>,
}

#[cfg(any(feature = "cuda", test))]
impl SparseChainedVerifyHandle {
    #[cfg_attr(not(any(feature = "v100", test)), allow(dead_code))]
    pub(crate) fn new(completer: SparseChainedCompleter) -> Self {
        Self {
            completer: std::sync::Mutex::new(Some(completer)),
        }
    }

    pub(crate) fn complete(&self) -> Result<SparseChainedVerifyOutcome> {
        let completer = self
            .completer
            .lock()
            .expect("sparse chain verify completer poisoned")
            .take()
            .ok_or_else(|| {
                candle_core::Error::Msg("sparse chain verify handle already completed".into())
            })?;
        completer()
    }
}

#[cfg(any(feature = "cuda", test))]
std::thread_local! {
    static PENDING_SPARSE_CHAIN_REQ: std::cell::RefCell<Option<SparseChainVerifyRequest>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(any(feature = "cuda", test))]
struct SparseChainReqGuard;

#[cfg(any(feature = "cuda", test))]
impl Drop for SparseChainReqGuard {
    fn drop(&mut self) {
        PENDING_SPARSE_CHAIN_REQ.with(|slot| {
            slot.borrow_mut().take();
        });
    }
}

#[cfg(any(feature = "cuda", test))]
fn install_sparse_chain_verify_request(req: SparseChainVerifyRequest) -> SparseChainReqGuard {
    PENDING_SPARSE_CHAIN_REQ.with(|slot| {
        *slot.borrow_mut() = Some(req);
    });
    SparseChainReqGuard
}

#[cfg(any(feature = "cuda", test))]
#[cfg_attr(not(any(feature = "v100", test)), allow(dead_code))]
pub(crate) fn take_sparse_chain_verify_request() -> Option<SparseChainVerifyRequest> {
    PENDING_SPARSE_CHAIN_REQ.with(|slot| slot.borrow_mut().take())
}

#[cfg(any(feature = "cuda", test))]
#[cfg_attr(not(any(feature = "v100", test)), allow(dead_code))]
pub(crate) const fn is_sparse_chain_prep_request(ctx: &SpeculativeProposePrepareCtx<'_>) -> bool {
    ctx.seq_ids.len() == 1
        && ctx.base_lens.len() == 1
        && ctx.target_rows.len() == 1
        && ctx.target_rows[0].0 == SPARSE_CHAIN_PREP_MAGIC
}

pub(crate) const fn sharded_verify_full_logits_ctx() -> SpeculativeProposePrepareCtx<'static> {
    SpeculativeProposePrepareCtx {
        seq_ids: &[],
        base_lens: &[],
        target_rows: &SHARDED_VERIFY_FULL_LOGITS_SENTINEL,
    }
}

#[cfg_attr(not(any(feature = "v100", test)), allow(dead_code))]
pub(crate) const fn is_sharded_verify_full_logits_request(
    ctx: &SpeculativeProposePrepareCtx<'_>,
) -> bool {
    ctx.seq_ids.is_empty() && ctx.base_lens.is_empty() && ctx.target_rows.is_empty()
}

struct PreparedVerification {
    base_len: usize,
    proposal: SpeculativeTokens,
    proposal_distribution: Option<SpeculativeProposalDistribution>,
}

#[cfg(any(feature = "cuda", test))]
fn materialize_prepared_proposals(prepared: &mut [Option<PreparedVerification>]) -> Result<()> {
    let device_rows = prepared
        .iter()
        .enumerate()
        .filter_map(|(idx, prepared)| {
            prepared
                .as_ref()?
                .proposal
                .as_device()
                .map(|tokens| (idx, tokens.clone()))
        })
        .collect::<Vec<_>>();
    if device_rows.is_empty() {
        return Ok(());
    }
    let device = device_rows[0].1.device();
    if device_rows
        .iter()
        .any(|(_, tokens)| !tokens.device().same_device(device))
    {
        candle_core::bail!("one speculative verification batch cannot span devices");
    }
    let tensors = device_rows
        .iter()
        .map(|(_, tokens)| tokens)
        .collect::<Vec<_>>();
    let rows = Tensor::stack(&tensors, 0)?.to_vec2::<u32>()?;
    for ((idx, _), tokens) in device_rows.into_iter().zip(rows) {
        prepared[idx]
            .as_mut()
            .expect("device proposal row disappeared")
            .proposal = SpeculativeTokens::Host(tokens);
    }
    Ok(())
}

#[cfg(any(feature = "cuda", test))]
fn complete_after_preparation<T, U>(
    preparation: Result<T>,
    complete: impl FnOnce() -> Result<U>,
) -> Result<(T, U)> {
    let completion = complete();
    match preparation {
        Ok(preparation) => Ok((preparation, completion?)),
        Err(error) => Err(error),
    }
}

fn commit_then_publish_verified_batch<T>(
    target: &mut T,
    commit: impl FnOnce(&mut T) -> Result<()>,
    publish: impl FnOnce(&mut T) -> Result<()>,
) -> Result<()> {
    commit(target)?;
    publish(target)
}

pub trait SpeculativePipelineExt: Pipeline {
    fn has_speculative_proposer(&self) -> bool;

    fn speculative_plan(&self, batch_size: usize) -> Option<SpeculativeBatchPlan>;

    fn speculative_depth_candidates(&self) -> Vec<usize>;

    fn speculative_autotuner(&self) -> &std::sync::Mutex<SpeculativeAutotuner>;

    fn speculative_observe(&self, observation: SpeculativeBatchObservation);

    fn speculative_bypass(&mut self, seq_ids: &[usize]) -> Result<()>;

    fn speculative_target_hiddens(&self, rows: &[(usize, usize)]) -> Result<Option<Tensor>>;

    fn speculative_propose(
        &mut self,
        ctx: SpeculativeProposeBatchCtx<'_>,
    ) -> Result<Option<SpeculativeProposalBatch>>;

    fn speculative_prepare_propose(
        &mut self,
        ctx: SpeculativeProposePrepareCtx<'_>,
    ) -> Result<Option<Box<dyn SpeculativeProposePreparation>>>;

    fn speculative_commit(&mut self, rows: &[SpeculativeCommitRow]) -> Result<()>;

    fn build_speculative_verify_inputs(&self, input_meta: InputMetadata) -> Result<Box<dyn Any>>;

    #[cfg(feature = "cuda")]
    fn cuda_sparse_rejection_workspace(
        &self,
    ) -> &std::sync::Mutex<Option<crate::speculative::CudaSparseRejectionWorkspace>>;
}

fn verify_row_count(logits: &Tensor) -> Option<usize> {
    match *logits.dims() {
        [1, rows, _] | [rows, _] => Some(rows),
        [_] => Some(1),
        _ => None,
    }
}

fn has_incomplete_prompt_seq(seqs: &[&mut Sequence]) -> bool {
    seqs.iter().any(|seq| {
        seq.is_prompt()
            && seq.num_computed_tokens() > 0
            && seq.num_computed_tokens() < seq.get_toks().len()
    })
}

fn split_verified_mixed_width(seqs: &[&mut Sequence], logits: &[Tensor]) -> Option<usize> {
    let mut staged_width = None;
    let mut saw_unstaged = false;
    for (seq, row_logits) in seqs.iter().zip(logits.iter()) {
        let len = seq.active_staged_speculative_len();
        let rows = verify_row_count(row_logits)?;
        if len == 0 {
            if rows != 1 {
                return None;
            }
            saw_unstaged = true;
        } else {
            match staged_width {
                None => staged_width = Some(len),
                Some(prev) if prev != len => return None,
                Some(_) => {}
            }
            if rows != len + 1 {
                return None;
            }
        }
    }
    saw_unstaged.then_some(staged_width).flatten()
}

fn clamp_prompt_proposal_len(
    proposal_len: usize,
    effective_hint: Option<usize>,
    is_prompt_batch: bool,
) -> usize {
    if is_prompt_batch && proposal_len > 0 {
        if let Some(hint) = effective_hint.filter(|&h| h > 0) {
            return proposal_len.min(hint);
        }
    }
    proposal_len
}

/// The model's plan for this step, at the depth the autotuner picks for these sequences.
fn plan_speculative_step<P>(
    target: &P,
    seq_ids: &[usize],
    depth_hint: Option<usize>,
    is_prompt_batch: bool,
) -> Option<SpeculativeBatchPlan>
where
    P: SpeculativePipelineExt,
{
    let mut plan = target.speculative_plan(seq_ids.len())?;
    let candidates = target.speculative_depth_candidates();
    let mut tuner = target
        .speculative_autotuner()
        .lock()
        .expect("speculative autotuner poisoned");
    tuner.set_candidates(&candidates);
    let effective_hint = depth_hint.or_else(|| {
        if is_prompt_batch {
            let last = LAST_DECODE_PROPOSAL_LEN.load(Ordering::Relaxed);
            (last > 0).then_some(last)
        } else {
            None
        }
    });
    if tuner.is_active() && plan.proposal_len > 0 {
        plan.proposal_len = tuner.choose_with_hint(seq_ids, plan.proposal_len, effective_hint);
    } else {
        plan.proposal_len =
            clamp_prompt_proposal_len(plan.proposal_len, effective_hint, is_prompt_batch);
    }
    if !is_prompt_batch && plan.proposal_len > 0 {
        LAST_DECODE_PROPOSAL_LEN.store(plan.proposal_len, Ordering::Relaxed);
    }
    Some(plan)
}

/// Drop staged speculative proposals when the next step cannot verify them.
///
/// Staged tokens are only valid for the immediately following speculative
/// verification forward pass. If batching, cache backend choice, or another
/// constraint makes specdec unavailable for that pass, keeping them would let a
/// later step verify tokens against the wrong target state.
pub(crate) fn clear_staged_speculative_tokens(seqs: &mut [&mut Sequence]) {
    #[cfg(feature = "cuda")]
    crate::pipeline::cuda_graph::invalidate_b1_spec_input_ready();
    for seq in seqs.iter_mut() {
        if seq.active_staged_speculative_len() > 0 {
            metrics::counter!("mistralrs_speculative_staged_drops_total").increment(1);
        }
        seq.clear_staged_speculative_tokens();
    }
}

#[allow(clippy::too_many_arguments)]
pub async fn try_sample_speculative_causal_gen<P, C>(
    target: &mut P,
    seqs: &mut [&mut Sequence],
    logits: &[Tensor],
    batched_logits: Option<&Tensor>,
    prefix_cacher: &mut PrefixCacheManagerV2,
    disable_eos_stop: bool,
    rng: Arc<std::sync::Mutex<Isaac64Rng>>,
    cache: &C,
    logger: &IntervalLogger,
) -> Result<bool>
where
    P: SpeculativePipelineExt,
    C: SpeculativeCacheAccess,
{
    #[cfg(not(feature = "cuda"))]
    let _ = batched_logits;

    if !target.has_speculative_proposer() || seqs.is_empty() || logits.len() != seqs.len() {
        clear_staged_speculative_tokens(seqs);
        return Ok(false);
    }
    if has_incomplete_prompt_seq(seqs) {
        return Ok(false);
    }

    let is_prompt_batch = seqs.iter().all(|seq| seq.is_prompt());
    if is_prompt_batch {
        super::autotuner::note_interruption();
    }

    let staged_state = staged_batch_state(seqs);
    match staged_state {
        StagedBatchState::Homogeneous(staged_len) => {
            LAST_DECODE_PROPOSAL_LEN.store(staged_len, Ordering::Relaxed);
            verify_staged_batch(
                target,
                seqs,
                logits,
                batched_logits,
                staged_len,
                prefix_cacher,
                disable_eos_stop,
                rng,
                cache,
                logger,
            )
            .await?;
            Ok(true)
        }
        StagedBatchState::Mixed => {
            if let Some(staged_len) = split_verified_mixed_width(seqs, logits) {
                let unstaged_indices = seqs
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, seq)| {
                        (seq.active_staged_speculative_len() == 0).then_some(idx)
                    })
                    .collect::<Vec<_>>();
                let unstaged_logits =
                    if sharded_verify_vocab_bound(target, logits, &unstaged_indices, 0).is_some() {
                        let (_, full_slices) =
                            fetch_sharded_verify_full_logits(target, seqs.len(), staged_len + 1)?;
                        let mut narrowed = Vec::with_capacity(seqs.len());
                        for slice in full_slices {
                            narrowed.push(slice.narrow(0, 0, 1)?);
                        }
                        Some(narrowed)
                    } else {
                        None
                    };
                verify_staged_batch(
                    target,
                    seqs,
                    logits,
                    None,
                    staged_len,
                    prefix_cacher,
                    disable_eos_stop,
                    rng.clone(),
                    cache,
                    logger,
                )
                .await?;
                sample_unstaged_subset(
                    target,
                    UnstagedSubsetArgs {
                        seqs,
                        logits: unstaged_logits.as_deref().unwrap_or(logits),
                        unstaged_indices: &unstaged_indices,
                        prefix_cacher,
                        disable_eos_stop,
                        rng,
                    },
                )
                .await?;
                return Ok(true);
            }
            let depth_hint = seqs.iter().find_map(|seq| seq.speculative_depth_hint());
            trim_mixed_staged_allocations(seqs, cache)?;
            clear_staged_speculative_tokens(seqs);
            let seq_ids = seqs.iter().map(|seq| *seq.id()).collect::<Vec<_>>();
            let Some(plan) = plan_speculative_step(target, &seq_ids, depth_hint, is_prompt_batch)
            else {
                return Ok(false);
            };
            if plan.proposal_len == 0 {
                mark_batch_bypassed(target, seqs)?;
                return Ok(false);
            }
            bootstrap_staged_batch(
                target,
                seqs,
                logits,
                prefix_cacher,
                disable_eos_stop,
                rng,
                cache,
                plan,
            )
            .await?;
            Ok(true)
        }
        StagedBatchState::None => {
            let depth_hint = seqs.iter().find_map(|seq| seq.speculative_depth_hint());
            let seq_ids = seqs.iter().map(|seq| *seq.id()).collect::<Vec<_>>();
            let Some(plan) = plan_speculative_step(target, &seq_ids, depth_hint, is_prompt_batch)
            else {
                return Ok(false);
            };
            if plan.proposal_len == 0 {
                mark_batch_bypassed(target, seqs)?;
                return Ok(false);
            }
            bootstrap_staged_batch(
                target,
                seqs,
                logits,
                prefix_cacher,
                disable_eos_stop,
                rng,
                cache,
                plan,
            )
            .await?;
            Ok(true)
        }
    }
}

fn trim_mixed_staged_allocations<C>(seqs: &mut [&mut Sequence], cache: &C) -> Result<()>
where
    C: SpeculativeCacheAccess,
{
    for seq in seqs.iter_mut() {
        let staged_len = seq.active_staged_speculative_len();
        if staged_len == 0 {
            continue;
        }
        let Some(base_len) = seq.get_toks().len().checked_sub(1) else {
            continue;
        };
        let mut guard = cache.guard_for_reserved(*seq.id(), base_len, staged_len + 1);
        guard.rollback_to(seq.get_toks().len())?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn bootstrap_staged_batch<P, C>(
    target: &mut P,
    seqs: &mut [&mut Sequence],
    logits: &[Tensor],
    prefix_cacher: &mut PrefixCacheManagerV2,
    disable_eos_stop: bool,
    rng: Arc<std::sync::Mutex<Isaac64Rng>>,
    cache: &C,
    plan: SpeculativeBatchPlan,
) -> Result<()>
where
    P: SpeculativePipelineExt,
    C: SpeculativeCacheAccess,
{
    let general_metadata = target.get_metadata();
    let use_async_pool = seqs.len() > 1;
    let multiple_sequences = use_async_pool || mistralrs_quant::distributed::use_nccl();

    let mut active_indices = Vec::new();
    let mut sampled_tokens = Vec::new();
    let mut base_lens = Vec::new();
    let mut hidden_rows = Vec::new();

    for (idx, (seq, logits)) in seqs.iter_mut().zip(logits.iter()).enumerate() {
        let base_len = seq.get_toks().len();
        let return_logprobs = seq.return_logprobs();
        let eos_tok = seq.effective_eos_tokens(&general_metadata.eos_tok, disable_eos_stop);
        let anchor = sample_sequence(
            logits.clone(),
            seq,
            return_logprobs,
            eos_tok,
            general_metadata.llg_factory.clone(),
            general_metadata.max_seq_len,
            rng.clone(),
            use_async_pool,
            false,
            multiple_sequences,
        )
        .await?;
        let sampled_token = anchor.token;
        finish_or_add_toks_to_seq(target, prefix_cacher, seq, anchor, eos_tok, true).await?;
        if !matches!(seq.getstate(), SequenceState::Done(_)) {
            active_indices.push(idx);
            sampled_tokens.push(sampled_token);
            base_lens.push(base_len);
            hidden_rows.push((idx, 0));
        }
    }

    propose_and_stage_batch(
        target,
        seqs,
        &active_indices,
        &sampled_tokens,
        &base_lens,
        &hidden_rows,
        rng,
        cache,
        None,
        Some(plan),
    )
}

#[allow(clippy::too_many_arguments)]
async fn verify_staged_batch<P, C>(
    target: &mut P,
    seqs: &mut [&mut Sequence],
    logits: &[Tensor],
    batched_logits: Option<&Tensor>,
    staged_len: usize,
    prefix_cacher: &mut PrefixCacheManagerV2,
    disable_eos_stop: bool,
    rng: Arc<std::sync::Mutex<Isaac64Rng>>,
    cache: &C,
    logger: &IntervalLogger,
) -> Result<()>
where
    P: SpeculativePipelineExt,
    C: SpeculativeCacheAccess,
{
    #[cfg(not(feature = "cuda"))]
    let _ = batched_logits;
    #[cfg(feature = "cuda")]
    let mut proposer_preparation: Option<Box<dyn SpeculativeProposePreparation>> = None;
    #[cfg(not(feature = "cuda"))]
    let proposer_preparation: Option<Box<dyn SpeculativeProposePreparation>> = None;

    let mut prepared = Vec::with_capacity(seqs.len());
    let mut cache_guards: Vec<Option<C::Guard>> = Vec::with_capacity(seqs.len());
    for seq in seqs.iter_mut() {
        let Some(base_len) = seq.get_toks().len().checked_sub(1) else {
            cache_guards.push(None);
            prepared.push(None);
            continue;
        };
        let proposal = seq.take_staged_speculative_tokens();
        let proposal_distribution = seq.take_staged_speculative_distribution();
        if proposal.len() != staged_len {
            if !proposal.is_empty() {
                metrics::counter!("mistralrs_speculative_staged_drops_total").increment(1);
            }
            seq.clear_staged_speculative_tokens();
            cache_guards.push(None);
            prepared.push(None);
            continue;
        }

        cache_guards.push(Some(cache.guard_for_reserved(
            *seq.id(),
            base_len,
            staged_len + 1,
        )));
        prepared.push(Some(PreparedVerification {
            base_len,
            proposal,
            proposal_distribution,
        }));
    }

    let verify_active_indices = prepared
        .iter()
        .enumerate()
        .filter_map(|(idx, prepared)| prepared.as_ref().map(|_| idx))
        .collect::<Vec<_>>();
    let sharded_vocab_bound =
        sharded_verify_vocab_bound(target, logits, &verify_active_indices, staged_len);

    #[cfg(feature = "cuda")]
    let mut chained_verifications: Option<Vec<Option<DeviceVerification>>> = None;
    #[cfg(feature = "cuda")]
    if let Some(vocab_bound) = sharded_vocab_bound {
        if seqs.len() == 1 && verify_active_indices.as_slice() == [0] && !seqs[0].is_prompt() {
            if super::verifier::can_greedy_device_verify(seqs[0]) {
                let chain_prep = if let Some(prep0) = prepared[0].as_ref() {
                    if let Some(prev_drafts) = prep0.proposal.as_device() {
                        if prev_drafts.device().is_cuda()
                            && prev_drafts.dtype() == DType::U32
                            && prev_drafts.dims() == [staged_len]
                            && logits[0].device().is_cuda()
                        {
                            let seq_ids = [*seqs[0].id()];
                            let base_lens = [prep0.base_len];
                            let target_rows = [(GREEDY_CHAIN_PREP_MAGIC, staged_len)];
                            let _guard =
                                install_greedy_chain_verify_request(GreedyChainVerifyRequest {
                                    seq_id: seq_ids[0],
                                    base_len: base_lens[0],
                                    staged_len,
                                    vocab_bound,
                                    packed_logits: logits[0].clone(),
                                    prev_drafts: prev_drafts.clone(),
                                });
                            target.speculative_prepare_propose(SpeculativeProposePrepareCtx {
                                seq_ids: &seq_ids,
                                base_lens: &base_lens,
                                target_rows: &target_rows,
                            })?
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some(prep) = chain_prep {
                    if let Some(handle) = prep
                        .as_ref()
                        .as_any()
                        .downcast_ref::<GreedyChainedVerifyHandle>()
                    {
                        match handle.complete()? {
                            GreedyChainedVerifyOutcome::Verified {
                                targets,
                                prev_drafts,
                                ready,
                            } => {
                                prepared[0]
                                    .as_mut()
                                    .expect("active b=1 speculative row disappeared")
                                    .proposal = SpeculativeTokens::Host(prev_drafts);
                                proposer_preparation = Some(ready);
                                chained_verifications =
                                    Some(vec![Some(DeviceVerification::TargetTokens(targets))]);
                            }
                            GreedyChainedVerifyOutcome::InvalidStatus { prev_drafts } => {
                                prepared[0]
                                    .as_mut()
                                    .expect("active b=1 speculative row disappeared")
                                    .proposal = SpeculativeTokens::Host(prev_drafts);
                            }
                        }
                    }
                }
            } else if let Some(plan) = super::verifier::sparse_rejection_plan(seqs[0]) {
                if plan.top_k <= SHARDED_VERIFY_TOPK {
                    let chain_prep = if let Some(prep0) = prepared[0].as_ref() {
                        if let Some(prev_drafts) = prep0.proposal.as_device() {
                            let q_tensors = match prep0.proposal_distribution.as_ref() {
                                None => Some((None, None)),
                                Some(SpeculativeProposalDistribution::SparseProbs(sp)) => {
                                    match *sp.token_ids().dims() {
                                        [positions, width]
                                            if positions == staged_len
                                                && width > 0
                                                && width
                                                    <= crate::cuda::speculative_rejection::SPARSE_REJECTION_MAX_Q_WIDTH
                                                && sp.probs().dims() == [staged_len, width]
                                                && sp.token_ids().is_contiguous()
                                                && sp.probs().is_contiguous()
                                                && sp.token_ids().dtype() == DType::U32
                                                && sp.probs().dtype() == DType::F32
                                                && sp
                                                    .token_ids()
                                                    .device()
                                                    .same_device(logits[0].device())
                                                && sp
                                                    .probs()
                                                    .device()
                                                    .same_device(logits[0].device()) =>
                                        {
                                            Some((
                                                Some(sp.token_ids().clone()),
                                                Some(sp.probs().clone()),
                                            ))
                                        }
                                        _ => None,
                                    }
                                }
                                Some(SpeculativeProposalDistribution::Logits(_)) => None,
                            };
                            if let Some((q_token_ids, q_probs)) = q_tensors {
                                if prev_drafts.device().is_cuda()
                                    && prev_drafts.dtype() == DType::U32
                                    && prev_drafts.is_contiguous()
                                    && prev_drafts.dims() == [staged_len]
                                    && logits[0].device().is_cuda()
                                    && prev_drafts.device().same_device(logits[0].device())
                                {
                                    let seq_ids = [*seqs[0].id()];
                                    let base_lens = [prep0.base_len];
                                    let target_rows = [(SPARSE_CHAIN_PREP_MAGIC, staged_len)];
                                    let _guard = install_sparse_chain_verify_request(
                                        SparseChainVerifyRequest {
                                            seq_id: seq_ids[0],
                                            base_len: base_lens[0],
                                            staged_len,
                                            vocab_bound,
                                            packed_logits: logits[0].clone(),
                                            prev_drafts: prev_drafts.clone(),
                                            q_token_ids,
                                            q_probs,
                                            sampling: SparseChainSampling {
                                                inv_temp: plan.inverse_temperature,
                                                top_k: plan.top_k,
                                                top_p: plan.top_p,
                                                min_p: plan.min_p,
                                            },
                                            seq_rng: seqs[0].sampling_rng(&rng),
                                        },
                                    );
                                    target.speculative_prepare_propose(
                                        SpeculativeProposePrepareCtx {
                                            seq_ids: &seq_ids,
                                            base_lens: &base_lens,
                                            target_rows: &target_rows,
                                        },
                                    )?
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    if let Some(prep) = chain_prep {
                        if let Some(handle) = prep
                            .as_ref()
                            .as_any()
                            .downcast_ref::<SparseChainedVerifyHandle>()
                        {
                            match handle.complete()? {
                                SparseChainedVerifyOutcome::Verified {
                                    accepted_drafts,
                                    continuation_token,
                                    prev_drafts,
                                    ready,
                                } => {
                                    prepared[0]
                                        .as_mut()
                                        .expect("active b=1 speculative row disappeared")
                                        .proposal = SpeculativeTokens::Host(prev_drafts);
                                    proposer_preparation = Some(ready);
                                    metrics::counter!(
                                        "mistralrs_speculative_sparse_gpu_verify_total"
                                    )
                                    .increment(1);
                                    chained_verifications =
                                        Some(vec![Some(DeviceVerification::SparseRejection {
                                            accepted_drafts,
                                            continuation_token,
                                        })]);
                                }
                                SparseChainedVerifyOutcome::InvalidStatus {
                                    status: _,
                                    prev_drafts,
                                } => {
                                    prepared[0]
                                        .as_mut()
                                        .expect("active b=1 speculative row disappeared")
                                        .proposal = SpeculativeTokens::Host(prev_drafts);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[cfg(feature = "cuda")]
    let sharded_fast_verifications = match (chained_verifications, sharded_vocab_bound) {
        (Some(aligned), _) => Some(aligned),
        (None, Some(vocab_bound)) => try_verify_sharded_packed_batch(ShardedPackedVerifyArgs {
            seqs,
            logits,
            batched_logits,
            prepared: &mut prepared,
            active_indices: &verify_active_indices,
            staged_len,
            vocab_bound,
            rng: &rng,
        })?,
        (None, None) => None,
    };
    #[cfg(not(feature = "cuda"))]
    let sharded_fast_verifications: Option<Vec<Option<DeviceVerification>>> = None;

    let fallback_full = if sharded_vocab_bound.is_some() && sharded_fast_verifications.is_none() {
        Some(fetch_sharded_verify_full_logits(
            target,
            seqs.len(),
            staged_len + 1,
        )?)
    } else {
        None
    };
    let effective_logits = match &fallback_full {
        Some((_, slices)) => slices.as_slice(),
        None => logits,
    };
    #[cfg(feature = "cuda")]
    let effective_batched = match &fallback_full {
        Some((full_batched, _)) => Some(full_batched),
        None => batched_logits,
    };

    #[cfg(feature = "cuda")]
    let mut device_verifications = if let Some(aligned) = sharded_fast_verifications {
        materialize_prepared_proposals(&mut prepared)?;
        aligned
    } else {
        let active_indices = verify_active_indices;
        let inputs = active_indices
            .iter()
            .map(|&idx| GreedyDeviceVerifyInput {
                seq: seqs[idx],
                logits: &effective_logits[idx],
            })
            .collect::<Vec<_>>();
        let verified = greedy_device_verify_batch(&inputs)?;
        let mut aligned = std::iter::repeat_with(|| None)
            .take(seqs.len())
            .collect::<Vec<_>>();
        for (idx, tokens) in active_indices.iter().copied().zip(verified) {
            aligned[idx] = tokens.map(DeviceVerification::TargetTokens);
        }
        let mut sparse_indices = Vec::new();
        let mut sparse_inputs = Vec::new();
        for &idx in &active_indices {
            if aligned[idx].is_some() {
                continue;
            }
            let Some(prepared) = prepared[idx].as_ref() else {
                continue;
            };
            sparse_indices.push(idx);
            sparse_inputs.push(SparseRejectionVerifyInput {
                seq: seqs[idx],
                logits: &effective_logits[idx],
                proposal: &prepared.proposal,
                distribution: prepared.proposal_distribution.as_ref(),
            });
        }
        let batched_target_logits = effective_batched.filter(|_| {
            sparse_indices.len() == seqs.len() && sparse_indices.iter().copied().eq(0..seqs.len())
        });
        let pending_sparse = {
            let mut workspace = target
                .cuda_sparse_rejection_workspace()
                .lock()
                .expect("CUDA sparse rejection workspace mutex poisoned");
            try_submit_sparse_rejection_device_verify_batch(
                &sparse_inputs,
                batched_target_logits,
                &rng,
                &mut workspace,
            )?
        };
        let sparse_output = if let Some(pending_sparse) = pending_sparse {
            drop(sparse_inputs);
            let preparation = if sparse_indices.len() == active_indices.len()
                && sparse_indices.iter().eq(active_indices.iter())
                && active_indices.len() == seqs.len()
                && active_indices.iter().copied().eq(0..seqs.len())
            {
                let seq_ids = active_indices
                    .iter()
                    .map(|idx| *seqs[*idx].id())
                    .collect::<Vec<_>>();
                let base_lens = active_indices
                    .iter()
                    .map(|idx| {
                        prepared[*idx]
                            .as_ref()
                            .expect("active speculative row disappeared")
                            .base_len
                    })
                    .collect::<Vec<_>>();
                let target_rows = active_indices
                    .iter()
                    .map(|idx| (*idx, staged_len + 1))
                    .collect::<Vec<_>>();
                target.speculative_prepare_propose(SpeculativeProposePrepareCtx {
                    seq_ids: &seq_ids,
                    base_lens: &base_lens,
                    target_rows: &target_rows,
                })
            } else {
                Ok(None)
            };
            let (preparation, output) = complete_after_preparation(preparation, || {
                let mut workspace = target
                    .cuda_sparse_rejection_workspace()
                    .lock()
                    .expect("CUDA sparse rejection workspace mutex poisoned");
                complete_sparse_rejection_device_verify_batch(pending_sparse, &mut workspace)
            })?;
            proposer_preparation = preparation;
            output
        } else {
            let output = {
                let mut workspace = target
                    .cuda_sparse_rejection_workspace()
                    .lock()
                    .expect("CUDA sparse rejection workspace mutex poisoned");
                sparse_rejection_device_verify_batch(
                    &sparse_inputs,
                    batched_target_logits,
                    &rng,
                    &mut workspace,
                )?
            };
            drop(sparse_inputs);
            output
        };
        for ((idx, verification), proposal) in sparse_indices
            .into_iter()
            .zip(sparse_output.verifications)
            .zip(sparse_output.materialized_proposals)
        {
            aligned[idx] = verification;
            if let Some(proposal) = proposal {
                prepared[idx]
                    .as_mut()
                    .expect("sparse proposal disappeared during verification")
                    .proposal = SpeculativeTokens::Host(proposal);
            }
        }
        materialize_prepared_proposals(&mut prepared)?;
        aligned
    };
    #[cfg(not(feature = "cuda"))]
    let mut device_verifications = std::iter::repeat_with(|| None)
        .take(seqs.len())
        .collect::<Vec<Option<DeviceVerification>>>();

    let mut outcomes: Vec<Option<VerificationOutcome>> = Vec::with_capacity(seqs.len());
    let mut cache_outcomes: Vec<Option<SpeculativeCacheOutcome>> = Vec::with_capacity(seqs.len());
    for (idx, (seq, logits)) in seqs.iter_mut().zip(effective_logits.iter()).enumerate() {
        let Some(prepared) = prepared[idx].take() else {
            cache_outcomes.push(None);
            outcomes.push(None);
            continue;
        };
        let outcome = finish_verified_step(
            target,
            seq,
            VerificationInput {
                verify_logits: logits.clone(),
                proposal: prepared.proposal.into_vec()?,
                proposal_distribution: prepared.proposal_distribution,
                base_len: prepared.base_len,
                anchor_to_emit: None,
                device_verification: device_verifications[idx].take(),
            },
            prefix_cacher,
            disable_eos_stop,
            rng.clone(),
        )
        .await?;
        let accepted_all = outcome.accepted_drafts == outcome.proposed_drafts;
        cache_outcomes.push(Some(SpeculativeCacheOutcome {
            keep_len: outcome.keep_len,
            accepted_all,
        }));
        outcomes.push(Some(outcome));
    }
    cache.finish_verification_batch(&mut cache_guards, seqs, &cache_outcomes)?;
    let commit_rows = outcomes
        .iter()
        .enumerate()
        .filter_map(|(batch_idx, outcome)| {
            outcome.as_ref().map(|outcome| SpeculativeCommitRow {
                batch_idx,
                keep_rows: outcome.accepted_drafts + 1,
                accepted_all: outcome.accepted_drafts == outcome.proposed_drafts,
                terminal: matches!(seqs[batch_idx].getstate(), SequenceState::Done(_)),
            })
        })
        .collect::<Vec<_>>();
    commit_then_publish_verified_batch(
        target,
        |target| target.speculative_commit(&commit_rows),
        |target| {
            for (seq, outcome) in seqs.iter_mut().zip(outcomes.iter()) {
                if let Some(outcome) = outcome {
                    seq.set_num_computed_tokens(outcome.keep_len);
                    if matches!(seq.getstate(), SequenceState::Done(_)) {
                        cache_finished_sequence(target, prefix_cacher, seq)?;
                    }
                }
            }
            Ok(())
        },
    )?;

    let mut active_indices = Vec::new();
    let mut sampled_tokens = Vec::new();
    let mut base_lens = Vec::new();
    let mut hidden_rows = Vec::new();
    let mut num_drafts = 0usize;
    let mut num_draft_tokens = 0usize;
    let mut num_accepted_tokens = 0usize;
    let mut max_proposed = 0usize;
    for outcome in outcomes.iter().flatten() {
        num_drafts += 1;
        num_draft_tokens += outcome.proposed_drafts;
        num_accepted_tokens += outcome.accepted_drafts;
        max_proposed = max_proposed.max(outcome.proposed_drafts);
    }
    let mut accepted_per_pos = vec![0usize; max_proposed];
    for outcome in outcomes.iter().flatten() {
        for count in accepted_per_pos.iter_mut().take(outcome.accepted_drafts) {
            *count += 1;
        }
    }
    logger.add_speculative_stats(
        num_drafts,
        num_draft_tokens,
        num_accepted_tokens,
        &accepted_per_pos,
    );
    {
        let mut tuner = target
            .speculative_autotuner()
            .lock()
            .expect("speculative autotuner poisoned");
        if tuner.is_active() {
            let observed = outcomes
                .iter()
                .enumerate()
                .filter_map(|(idx, outcome)| {
                    outcome.as_ref().map(|outcome| DraftOutcome {
                        seq_id: *seqs[idx].id(),
                        proposed: outcome.proposed_drafts,
                        accepted: outcome.accepted_drafts,
                    })
                })
                .collect::<Vec<_>>();
            tuner.record_verification(std::time::Instant::now(), &observed);
            let finished = outcomes
                .iter()
                .enumerate()
                .filter(|(_, outcome)| {
                    outcome
                        .as_ref()
                        .is_some_and(|outcome| outcome.continuation_token.is_none())
                })
                .map(|(idx, _)| *seqs[idx].id())
                .collect::<Vec<_>>();
            tuner.release(&finished);
        }
    }
    if num_drafts > 0 {
        target.speculative_observe(SpeculativeBatchObservation {
            batch_size: seqs.len(),
            proposal_len: staged_len,
            accepted_drafts: num_accepted_tokens,
            sequences: num_drafts,
            proposed_drafts: num_draft_tokens,
        });
    }
    for (idx, outcome) in outcomes.iter().enumerate() {
        let Some(outcome) = outcome else {
            continue;
        };
        let Some(continuation_token) = outcome.continuation_token else {
            continue;
        };
        active_indices.push(idx);
        sampled_tokens.push(continuation_token);
        base_lens.push(outcome.keep_len);
        hidden_rows.push((idx, outcome.accepted_drafts));
    }

    propose_and_stage_batch(
        target,
        seqs,
        &active_indices,
        &sampled_tokens,
        &base_lens,
        &hidden_rows,
        rng,
        cache,
        proposer_preparation.as_deref(),
        None,
    )
}

struct UnstagedSubsetArgs<'a, 'b> {
    seqs: &'a mut [&'b mut Sequence],
    logits: &'a [Tensor],
    unstaged_indices: &'a [usize],
    prefix_cacher: &'a mut PrefixCacheManagerV2,
    disable_eos_stop: bool,
    rng: Arc<std::sync::Mutex<Isaac64Rng>>,
}

async fn sample_unstaged_subset<P>(target: &mut P, args: UnstagedSubsetArgs<'_, '_>) -> Result<()>
where
    P: SpeculativePipelineExt,
{
    let UnstagedSubsetArgs {
        seqs,
        logits,
        unstaged_indices,
        prefix_cacher,
        disable_eos_stop,
        rng,
    } = args;
    let general_metadata = target.get_metadata();
    let use_async_pool = unstaged_indices.len() > 1;
    let multiple_sequences = use_async_pool || mistralrs_quant::distributed::use_nccl();
    for &idx in unstaged_indices {
        let seq = &mut *seqs[idx];
        let return_logprobs = seq.return_logprobs();
        let eos_tok = seq.effective_eos_tokens(&general_metadata.eos_tok, disable_eos_stop);
        let anchor = sample_sequence(
            logits[idx].clone(),
            seq,
            return_logprobs,
            eos_tok,
            general_metadata.llg_factory.clone(),
            general_metadata.max_seq_len,
            rng.clone(),
            use_async_pool,
            false,
            multiple_sequences,
        )
        .await?;
        finish_or_add_toks_to_seq(target, prefix_cacher, seq, anchor, eos_tok, true).await?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn propose_and_stage_batch<P, C>(
    target: &mut P,
    seqs: &mut [&mut Sequence],
    active_indices: &[usize],
    sampled_tokens: &[u32],
    base_lens: &[usize],
    hidden_rows: &[(usize, usize)],
    rng: Arc<std::sync::Mutex<Isaac64Rng>>,
    cache: &C,
    preparation: Option<&dyn SpeculativeProposePreparation>,
    plan: Option<SpeculativeBatchPlan>,
) -> Result<()>
where
    P: SpeculativePipelineExt,
    C: SpeculativeCacheAccess,
{
    // Staging in one concrete sequence:
    //
    //   1. Target verifies [A B C D E F G].
    //   2. Drafts B..G are accepted, then the verifier samples continuation H
    //      from the last verified row. The cache contains A..G, but not H.
    //   3. We still have the target hidden state for G, and we just sampled H,
    //      so the proposer can immediately draft [I J K L M N].
    //   4. Store [I J K L M N] on the sequence. The next target decode
    //      forward consumes [H I J K L M N], appending H and verifying the
    //      staged tokens in one pass.
    //
    // In a batch, every participating sequence follows the same shape with the
    // same proposal width. Acceptance can still differ per sequence; only the
    // target forward shape is fixed.
    if active_indices.is_empty() {
        return Ok(());
    }
    let is_prompt_batch = active_indices.iter().all(|&idx| seqs[idx].is_prompt());
    let seq_ids = active_indices
        .iter()
        .map(|idx| *seqs[*idx].id())
        .collect::<Vec<_>>();
    let depth_hint = active_indices
        .iter()
        .find_map(|&idx| seqs[idx].speculative_depth_hint());
    let Some(plan) =
        plan.or_else(|| plan_speculative_step(target, &seq_ids, depth_hint, is_prompt_batch))
    else {
        target.speculative_bypass(&seq_ids)?;
        clear_active_staged(seqs, active_indices);
        return Ok(());
    };
    let proposal_len = plan.proposal_len;
    if proposal_len == 0 {
        target.speculative_bypass(&seq_ids)?;
        clear_active_staged(seqs, active_indices);
        return Ok(());
    }

    let can_stage = {
        let sequences = active_indices
            .iter()
            .map(|idx| &*seqs[*idx] as &Sequence)
            .collect::<Vec<_>>();
        cache.can_stage_proposal(&sequences, base_lens, proposal_len)
    };
    if !can_stage {
        target.speculative_bypass(&seq_ids)?;
        clear_active_staged(seqs, active_indices);
        return Ok(());
    }

    let target_hiddens = if plan.needs_target_hiddens {
        match target.speculative_target_hiddens(hidden_rows)? {
            Some(hidden) => Some(hidden),
            None => {
                target.speculative_bypass(&seq_ids)?;
                clear_active_staged(seqs, active_indices);
                return Ok(());
            }
        }
    } else {
        None
    };

    let proposal_batch = {
        let sequences = active_indices
            .iter()
            .map(|idx| &*seqs[*idx] as &Sequence)
            .collect::<Vec<_>>();
        let target_rows = hidden_rows
            .iter()
            .map(|(batch_idx, accepted)| (*batch_idx, accepted + 1))
            .collect::<Vec<_>>();
        if !is_prompt_batch {
            let started = std::time::Instant::now();
            target
                .speculative_autotuner()
                .lock()
                .expect("speculative autotuner poisoned")
                .begin_step(&seq_ids, proposal_len, started);
        }
        target.speculative_propose(SpeculativeProposeBatchCtx {
            proposal_len,
            sampled_tokens,
            sampled_tokens_emitted: true,
            seq_ids: &seq_ids,
            base_lens,
            sequences: &sequences,
            cache: cache.proposer_cache(&sequences)?,
            target_hiddens,
            target_rows: &target_rows,
            preparation,
            rng: rng.clone(),
        })?
    };

    let Some(proposal_batch) = proposal_batch else {
        if !is_prompt_batch {
            target
                .speculative_autotuner()
                .lock()
                .expect("speculative autotuner poisoned")
                .cancel_step();
        }
        target.speculative_bypass(&seq_ids)?;
        clear_active_staged(seqs, active_indices);
        return Ok(());
    };
    if proposal_batch.proposals.len() != active_indices.len() {
        candle_core::bail!(
            "speculative proposer returned {} proposals for {} active sequences",
            proposal_batch.proposals.len(),
            active_indices.len()
        );
    }

    let mut bypassed = Vec::new();
    for (idx, proposal) in active_indices.iter().zip(proposal_batch.proposals) {
        if proposal.tokens.len() == proposal_len {
            seqs[*idx].set_staged_speculative(proposal.tokens, proposal.distribution);
        } else {
            bypassed.push(*seqs[*idx].id());
            seqs[*idx].clear_staged_speculative_tokens();
        }
    }
    if !bypassed.is_empty() {
        if !is_prompt_batch {
            target
                .speculative_autotuner()
                .lock()
                .expect("speculative autotuner poisoned")
                .cancel_step();
        }
        target.speculative_bypass(&bypassed)?;
    }

    Ok(())
}

fn sharded_verify_vocab_bound<P: Pipeline>(
    target: &P,
    logits: &[Tensor],
    active_indices: &[usize],
    staged_len: usize,
) -> Option<usize> {
    if active_indices.is_empty() {
        return None;
    }
    let tok_vocab = target
        .get_metadata()
        .tok_env()
        .map(|env| env.tok_trie().vocab_size())
        .or_else(|| target.tokenizer().map(|tok| tok.get_vocab_size(true)))
        .unwrap_or(0);
    if tok_vocab <= SHARDED_VERIFY_PACKED_COLS {
        return None;
    }
    let expected_rows = staged_len + 1;
    let all_packed = active_indices.iter().all(|&idx| {
        let row = &logits[idx];
        row.dtype() == DType::F32
            && matches!(
                *row.dims(),
                [1, rows, cols] | [rows, cols]
                    if rows == expected_rows && cols == SHARDED_VERIFY_PACKED_COLS
            )
    });
    all_packed.then(|| tok_vocab.next_multiple_of(SHARDED_VERIFY_VOCAB_ALIGN))
}

fn fetch_sharded_verify_full_logits<P: SpeculativePipelineExt>(
    target: &mut P,
    batch_len: usize,
    expected_rows: usize,
) -> Result<(Tensor, Vec<Tensor>)> {
    let prep = target
        .speculative_prepare_propose(sharded_verify_full_logits_ctx())?
        .ok_or_else(|| {
            candle_core::Error::msg(
                "sharded verify target did not materialize fallback full-vocab logits",
            )
        })?;
    let full = prep
        .as_ref()
        .as_any()
        .downcast_ref::<ShardedVerifyFullLogits>()
        .ok_or_else(|| candle_core::Error::msg("unexpected sharded verify fallback payload"))?
        .0
        .clone();
    if full.rank() != 3 || full.dim(0)? < batch_len || full.dim(1)? < expected_rows {
        candle_core::bail!(
            "sharded verify fallback logits shape {:?} smaller than expected [{batch_len}, {expected_rows}, vocab]",
            full.dims()
        );
    }
    let full = if full.dim(0)? > batch_len {
        full.narrow(0, 0, batch_len)?
    } else {
        full
    };
    let full = if full.dim(1)? > expected_rows {
        full.narrow(1, 0, expected_rows)?
    } else {
        full
    };
    let mut slices = Vec::with_capacity(batch_len);
    for idx in 0..batch_len {
        slices.push(full.i(idx)?);
    }
    Ok((full, slices))
}

#[cfg(any(feature = "cuda", test))]
fn decode_sharded_verify_top1_id(raw_id: f32, vocab_bound: usize) -> Result<u32> {
    if !raw_id.is_finite() || raw_id < 0.0 || raw_id.fract() != 0.0 {
        candle_core::bail!("invalid sharded verify top-1 token index {raw_id}");
    }
    let tok = raw_id as u32;
    if (tok as usize) >= vocab_bound {
        candle_core::bail!(
            "sharded verify top-1 token index {tok} exceeds vocab bound {vocab_bound}"
        );
    }
    Ok(tok)
}

#[cfg(test)]
fn decode_sharded_packed_greedy_rows(
    packed_rows: &[Vec<f32>],
    rows_per_seq: usize,
    vocab_bound: usize,
) -> Result<Vec<Vec<u32>>> {
    if rows_per_seq == 0 || !packed_rows.len().is_multiple_of(rows_per_seq) {
        candle_core::bail!(
            "sharded greedy verify row count {} is not a multiple of {rows_per_seq}",
            packed_rows.len()
        );
    }
    let mut out = Vec::with_capacity(packed_rows.len() / rows_per_seq);
    for seq_chunk in packed_rows.chunks_exact(rows_per_seq) {
        let mut seq_tokens = Vec::with_capacity(rows_per_seq);
        for row in seq_chunk {
            if row.len() != SHARDED_VERIFY_PACKED_COLS {
                candle_core::bail!(
                    "sharded greedy verify row width {}, expected {SHARDED_VERIFY_PACKED_COLS}",
                    row.len()
                );
            }
            seq_tokens.push(decode_sharded_verify_top1_id(
                row[SHARDED_VERIFY_TOPK],
                vocab_bound,
            )?);
        }
        out.push(seq_tokens);
    }
    Ok(out)
}

#[cfg(any(feature = "cuda", test))]
fn decode_sharded_packed_greedy_top1_ids(
    top1_ids: &[f32],
    rows_per_seq: usize,
    vocab_bound: usize,
) -> Result<Vec<Vec<u32>>> {
    if rows_per_seq == 0 || !top1_ids.len().is_multiple_of(rows_per_seq) {
        candle_core::bail!(
            "sharded greedy verify top-1 count {} is not a multiple of {rows_per_seq}",
            top1_ids.len()
        );
    }
    let mut out = Vec::with_capacity(top1_ids.len() / rows_per_seq);
    for seq_chunk in top1_ids.chunks_exact(rows_per_seq) {
        let mut seq_tokens = Vec::with_capacity(rows_per_seq);
        for &raw_id in seq_chunk {
            seq_tokens.push(decode_sharded_verify_top1_id(raw_id, vocab_bound)?);
        }
        out.push(seq_tokens);
    }
    Ok(out)
}

#[cfg(any(feature = "cuda", test))]
#[derive(Clone, Copy)]
struct CombinedGreedyLayout {
    num_seqs: usize,
    rows_per_seq: usize,
    num_device_drafts: usize,
    staged_len: usize,
    vocab_bound: usize,
}

#[cfg(any(feature = "cuda", test))]
fn decode_combined_sharded_greedy_u32(
    combined: &[u32],
    layout: CombinedGreedyLayout,
) -> Result<(Vec<Vec<u32>>, Vec<Vec<u32>>)> {
    let top1_elems = layout.num_seqs * layout.rows_per_seq;
    let draft_elems = layout.num_device_drafts * layout.staged_len;
    let expected = top1_elems + draft_elems;
    if layout.rows_per_seq == 0 || combined.len() != expected {
        candle_core::bail!(
            "combined sharded greedy buffer length {} does not match expected {expected}",
            combined.len()
        );
    }
    let mut targets = Vec::with_capacity(layout.num_seqs);
    for seq_chunk in combined[..top1_elems].chunks_exact(layout.rows_per_seq) {
        let mut seq_tokens = Vec::with_capacity(layout.rows_per_seq);
        for &bits in seq_chunk {
            seq_tokens.push(decode_sharded_verify_top1_id(
                f32::from_bits(bits),
                layout.vocab_bound,
            )?);
        }
        targets.push(seq_tokens);
    }
    let mut drafts = Vec::with_capacity(layout.num_device_drafts);
    if layout.staged_len > 0 {
        for draft_chunk in combined[top1_elems..].chunks_exact(layout.staged_len) {
            drafts.push(draft_chunk.to_vec());
        }
    } else {
        drafts.resize_with(layout.num_device_drafts, Vec::new);
    }
    Ok((targets, drafts))
}

#[cfg(feature = "cuda")]
struct ShardedPackedVerifyArgs<'a> {
    seqs: &'a [&'a mut Sequence],
    logits: &'a [Tensor],
    batched_logits: Option<&'a Tensor>,
    prepared: &'a mut [Option<PreparedVerification>],
    active_indices: &'a [usize],
    staged_len: usize,
    vocab_bound: usize,
    rng: &'a Arc<std::sync::Mutex<Isaac64Rng>>,
}

#[cfg(feature = "cuda")]
struct ShardedPackedTopKRejectionLaunch {
    packed_target_ptr: u64,
    draft_ptr: u64,
    q_ids_ptr: u64,
    q_probs_ptr: u64,
    temperature_ptr: u64,
    top_k_ptr: u64,
    top_p_ptr: u64,
    min_p_ptr: u64,
    accept_ptr: u64,
    sample_ptr: u64,
    batch: i32,
    drafts: i32,
    vocab: i32,
    q_width: i32,
}

#[cfg(feature = "cuda")]
impl candle_core::InplaceOp1 for ShardedPackedTopKRejectionLaunch {
    fn name(&self) -> &'static str {
        "sharded_sparse_rejection_topk"
    }

    fn cpu_fwd(
        &self,
        _storage: &mut candle_core::CpuStorage,
        _layout: &candle_core::Layout,
    ) -> Result<()> {
        candle_core::bail!("sharded_sparse_rejection_topk requires CUDA storage")
    }

    fn cuda_fwd(
        &self,
        storage: &mut candle_core::CudaStorage,
        layout: &candle_core::Layout,
    ) -> Result<()> {
        use candle_core::backend::BackendStorage;
        use candle_core::cuda_backend::cudarc::driver::DevicePtrMut;

        let stream = storage.device().cuda_stream();
        let outcomes = storage.as_cuda_slice_mut::<u32>()?;
        let (outcomes_ptr, outcomes_guard) = outcomes.device_ptr_mut(&stream);
        let outcomes_ptr = unsafe { (outcomes_ptr as *mut u32).add(layout.start_offset()) };
        unsafe {
            crate::cuda::ffi::sparse_rejection_topk_f32(
                self.packed_target_ptr as *const f32,
                self.draft_ptr as *const u32,
                self.q_ids_ptr as *const u32,
                self.q_probs_ptr as *const f32,
                self.temperature_ptr as *const f32,
                self.top_k_ptr as *const u32,
                self.top_p_ptr as *const f32,
                self.min_p_ptr as *const f32,
                self.accept_ptr as *const f32,
                self.sample_ptr as *const f32,
                outcomes_ptr,
                self.batch,
                self.drafts,
                self.vocab,
                self.q_width,
                SHARDED_VERIFY_TOPK as i32,
                stream.cu_stream() as i64,
            );
        }
        drop(outcomes_guard);
        Ok(())
    }
}

#[cfg(feature = "cuda")]
fn contiguous_stacked_rows_ptr(rows: Vec<Tensor>) -> Result<(u64, Vec<Tensor>)> {
    if rows.is_empty() {
        candle_core::bail!("cannot stack empty tensor rows");
    }
    if rows.len() == 1 {
        let one = rows[0].unsqueeze(0)?.contiguous()?;
        let ptr = crate::cuda::qwen4_exp::dev_ptr(&one)?;
        return Ok((ptr, vec![one]));
    }
    let first = &rows[0];
    if first.is_contiguous() {
        let first_ptr = crate::cuda::qwen4_exp::dev_ptr(first)?;
        let dtype = first.dtype();
        let elem_count = first.elem_count();
        let row_bytes = (elem_count * dtype.size_in_bytes()) as u64;
        let all_contiguous = rows.iter().enumerate().skip(1).all(|(i, row)| {
            row.is_contiguous()
                && row.dtype() == dtype
                && row.elem_count() == elem_count
                && crate::cuda::qwen4_exp::dev_ptr(row)
                    .is_ok_and(|ptr| ptr == first_ptr + (i as u64) * row_bytes)
        });
        if all_contiguous {
            return Ok((first_ptr, rows));
        }
    }
    let stacked = Tensor::stack(&rows, 0)?.contiguous()?;
    let ptr = crate::cuda::qwen4_exp::dev_ptr(&stacked)?;
    Ok((ptr, vec![stacked]))
}

#[cfg(any(feature = "cuda", test))]
fn build_draft_tokens_tensor(
    prepared: &[Option<PreparedVerification>],
    group_seq_indices: &[usize],
    staged_len: usize,
    device: &candle_core::Device,
) -> Result<Tensor> {
    let mut all_device = true;
    let mut all_host = true;
    for &idx in group_seq_indices {
        let prep = prepared[idx]
            .as_ref()
            .ok_or_else(|| candle_core::Error::msg("missing prepared proposal"))?;
        if prep.proposal.len() != staged_len {
            candle_core::bail!(
                "prepared proposal length {} does not match staged_len {}",
                prep.proposal.len(),
                staged_len
            );
        }
        match &prep.proposal {
            SpeculativeTokens::Device(tokens) => {
                all_host = false;
                if !tokens.device().same_device(device) {
                    all_device = false;
                }
            }
            SpeculativeTokens::Host(_) => {
                all_device = false;
            }
        }
    }
    if all_device {
        if group_seq_indices.len() == 1 {
            let row = prepared[group_seq_indices[0]]
                .as_ref()
                .expect("checked above")
                .proposal
                .as_device()
                .expect("checked above");
            return row.unsqueeze(0)?.to_dtype(DType::U32)?.contiguous();
        }
        let rows = group_seq_indices
            .iter()
            .map(|&idx| {
                prepared[idx]
                    .as_ref()
                    .expect("checked above")
                    .proposal
                    .as_device()
                    .expect("checked above")
                    .to_dtype(DType::U32)
            })
            .collect::<Result<Vec<_>>>()?;
        return Tensor::stack(&rows, 0)?.contiguous();
    }
    if all_host {
        let mut flat = Vec::with_capacity(group_seq_indices.len() * staged_len);
        for &idx in group_seq_indices {
            let host = prepared[idx]
                .as_ref()
                .and_then(|prep| prep.proposal.as_host())
                .expect("checked above");
            flat.extend_from_slice(host);
        }
        return Tensor::from_vec(flat, (group_seq_indices.len(), staged_len), device);
    }
    let rows = group_seq_indices
        .iter()
        .map(|&idx| {
            let prep = prepared[idx].as_ref().expect("checked above");
            match &prep.proposal {
                SpeculativeTokens::Device(tokens) if tokens.device().same_device(device) => {
                    tokens.unsqueeze(0)?.to_dtype(DType::U32)
                }
                SpeculativeTokens::Device(tokens) => {
                    Tensor::from_vec(tokens.to_vec1::<u32>()?, (1, staged_len), device)
                }
                SpeculativeTokens::Host(tokens) => {
                    Tensor::from_vec(tokens.clone(), (1, staged_len), device)
                }
            }
        })
        .collect::<Result<Vec<_>>>()?;
    Tensor::cat(&rows, 0)?.contiguous()
}

#[cfg(any(feature = "cuda", test))]
fn split_combined_outcome_row(
    row: &[u32],
    outcome_width: usize,
    staged_len: usize,
) -> Result<([u32; 3], &[u32])> {
    let expected = outcome_width + staged_len;
    if row.len() != expected || outcome_width != 3 {
        candle_core::bail!(
            "combined sharded outcome row length {} does not match expected {}",
            row.len(),
            expected
        );
    }
    Ok(([row[0], row[1], row[2]], &row[outcome_width..]))
}

#[cfg(feature = "cuda")]
fn try_verify_sharded_packed_batch(
    args: ShardedPackedVerifyArgs<'_>,
) -> Result<Option<Vec<Option<DeviceVerification>>>> {
    use crate::cuda::speculative_rejection::{
        SPARSE_REJECTION_INVALID_VALUE, SPARSE_REJECTION_MAX_Q_WIDTH,
        SPARSE_REJECTION_OUTCOME_WIDTH, SPARSE_REJECTION_STATUS_OK,
    };
    use rand::Rng;

    let ShardedPackedVerifyArgs {
        seqs,
        logits,
        batched_logits,
        prepared,
        active_indices,
        staged_len,
        vocab_bound,
        rng,
    } = args;

    let rows_per_seq = staged_len + 1;
    let mut greedy_indices = Vec::new();
    let mut sparse_rows = Vec::new();

    for &idx in active_indices {
        let row_logits = &logits[idx];
        if !row_logits.device().is_cuda() {
            return Ok(None);
        }
        if super::verifier::can_greedy_device_verify(seqs[idx]) {
            greedy_indices.push(idx);
            continue;
        }
        let Some(plan) = super::verifier::sparse_rejection_plan(seqs[idx]) else {
            return Ok(None);
        };
        if plan.top_k > SHARDED_VERIFY_TOPK {
            return Ok(None);
        }
        let Some(prep) = prepared[idx].as_ref() else {
            return Ok(None);
        };
        let q_width = match prep.proposal_distribution.as_ref() {
            None => 1usize,
            Some(SpeculativeProposalDistribution::SparseProbs(sparse)) => {
                let [positions, width] = *sparse.token_ids().dims() else {
                    return Ok(None);
                };
                if positions != staged_len
                    || width == 0
                    || width > SPARSE_REJECTION_MAX_Q_WIDTH
                    || sparse.probs().dims() != [staged_len, width]
                    || !sparse.token_ids().device().same_device(row_logits.device())
                    || !sparse.probs().device().same_device(row_logits.device())
                {
                    return Ok(None);
                }
                width
            }
            Some(SpeculativeProposalDistribution::Logits(_)) => return Ok(None),
        };
        let is_deterministic = prep.proposal_distribution.is_none();
        sparse_rows.push((idx, plan, is_deterministic, q_width));
    }

    let mut aligned = std::iter::repeat_with(|| None)
        .take(seqs.len())
        .collect::<Vec<Option<DeviceVerification>>>();

    if !greedy_indices.is_empty() {
        use candle_core::cuda_backend::cudarc::driver::result::memcpy_dtod_async;

        let top1 = if let Some(batched) = batched_logits.filter(|b| {
            greedy_indices.len() == seqs.len()
                && greedy_indices.iter().copied().eq(0..seqs.len())
                && b.dtype() == DType::F32
                && b.dims() == [seqs.len(), rows_per_seq, SHARDED_VERIFY_PACKED_COLS]
                && b.is_contiguous()
        }) {
            batched.narrow(2, SHARDED_VERIFY_TOPK, 1)?.contiguous()?
        } else {
            let parts = greedy_indices
                .iter()
                .map(|&idx| {
                    logits[idx]
                        .reshape((rows_per_seq, SHARDED_VERIFY_PACKED_COLS))?
                        .narrow(1, SHARDED_VERIFY_TOPK, 1)
                })
                .collect::<Result<Vec<_>>>()?;
            if parts.len() == 1 {
                parts[0].contiguous()?
            } else {
                Tensor::cat(&parts, 0)?.contiguous()?
            }
        };
        let dev = top1.device().clone();
        let mut device_draft_indices = Vec::new();
        let mut device_draft_rows = Vec::new();
        for &idx in &greedy_indices {
            if let Some(tok) = prepared[idx]
                .as_ref()
                .and_then(|prep| prep.proposal.as_device())
            {
                if tok.device().same_device(&dev) && tok.dims() == [staged_len] {
                    let row = if tok.dtype() == DType::U32 && tok.is_contiguous() {
                        tok.clone()
                    } else {
                        tok.to_dtype(DType::U32)?.contiguous()?
                    };
                    device_draft_indices.push(idx);
                    device_draft_rows.push(row);
                }
            }
        }
        let decoded = if !device_draft_rows.is_empty() && staged_len > 0 {
            let top1_elems = greedy_indices.len() * rows_per_seq;
            let draft_elems = device_draft_rows.len() * staged_len;
            let word_bytes = std::mem::size_of::<u32>();
            // Pack target top-1 f32 bits + u32 draft tokens into one DtoH to avoid a 2nd sync.
            // Safety: both memcpy_dtod_async calls below write every word before readback.
            let combined = unsafe { Tensor::empty((top1_elems + draft_elems,), DType::U32, &dev)? };
            let stream = dev.as_cuda_device()?.cuda_stream().cu_stream();
            let combined_ptr = crate::cuda::qwen4_exp::dev_ptr(&combined)?;
            let top1_ptr = crate::cuda::qwen4_exp::dev_ptr(&top1)?;
            let (drafts_ptr, draft_keep) = contiguous_stacked_rows_ptr(device_draft_rows)?;
            unsafe {
                memcpy_dtod_async(combined_ptr, top1_ptr, top1_elems * word_bytes, stream)
                    .map_err(candle_core::Error::wrap)?;
                memcpy_dtod_async(
                    combined_ptr + (top1_elems * word_bytes) as u64,
                    drafts_ptr,
                    draft_elems * word_bytes,
                    stream,
                )
                .map_err(candle_core::Error::wrap)?;
            }
            let combined_host = combined.to_vec1::<u32>()?;
            drop((top1, draft_keep, combined));
            let (targets, drafts) = decode_combined_sharded_greedy_u32(
                &combined_host,
                CombinedGreedyLayout {
                    num_seqs: greedy_indices.len(),
                    rows_per_seq,
                    num_device_drafts: device_draft_indices.len(),
                    staged_len,
                    vocab_bound,
                },
            )?;
            for (idx, draft_tokens) in device_draft_indices.into_iter().zip(drafts) {
                if let Some(prep) = prepared[idx].as_mut() {
                    prep.proposal = SpeculativeTokens::Host(draft_tokens);
                }
            }
            targets
        } else {
            let top1_host = top1.flatten_all()?.to_vec1::<f32>()?;
            decode_sharded_packed_greedy_top1_ids(&top1_host, rows_per_seq, vocab_bound)?
        };
        for (idx, seq_tokens) in greedy_indices.into_iter().zip(decoded) {
            aligned[idx] = Some(DeviceVerification::TargetTokens(seq_tokens));
        }
    }

    if !sparse_rows.is_empty() {
        let uniforms_by_pos = sparse_rows
            .iter()
            .map(|&(idx, _, _, _)| {
                let seq_rng = seqs[idx].sampling_rng(rng);
                let mut guard = seq_rng.lock().expect("could not lock rng mutex");
                let accept = (0..staged_len)
                    .map(|_| guard.random::<f32>())
                    .collect::<Vec<_>>();
                let sample = guard.random::<f32>();
                (accept, sample)
            })
            .collect::<Vec<_>>();

        let mut done = vec![false; sparse_rows.len()];
        while let Some(seed_pos) = done.iter().position(|&d| !d) {
            let (seed_idx, _, seed_det, seed_q_width) = sparse_rows[seed_pos];
            let device = logits[seed_idx].device().clone();
            let mut group_pos = Vec::new();
            for (pos, &(idx, _, is_det, q_width)) in sparse_rows.iter().enumerate() {
                if !done[pos]
                    && is_det == seed_det
                    && q_width == seed_q_width
                    && logits[idx].device().same_device(&device)
                {
                    done[pos] = true;
                    group_pos.push(pos);
                }
            }

            let group_len = group_pos.len();
            let group_seq_indices = group_pos
                .iter()
                .map(|&p| sparse_rows[p].0)
                .collect::<Vec<_>>();

            let packed_target = if let Some(batched) = batched_logits.filter(|b| {
                group_len == seqs.len()
                    && group_seq_indices.iter().copied().eq(0..seqs.len())
                    && b.dims() == [seqs.len(), rows_per_seq, SHARDED_VERIFY_PACKED_COLS]
                    && b.is_contiguous()
            }) {
                batched.reshape((group_len * rows_per_seq, SHARDED_VERIFY_PACKED_COLS))?
            } else {
                let parts = group_seq_indices
                    .iter()
                    .map(|&idx| logits[idx].reshape((rows_per_seq, SHARDED_VERIFY_PACKED_COLS)))
                    .collect::<Result<Vec<_>>>()?;
                if parts.len() == 1 {
                    parts[0].contiguous()?
                } else {
                    Tensor::cat(&parts, 0)?.contiguous()?
                }
            };

            let mut f32_host = Vec::with_capacity(group_len * (4 + staged_len));
            for &p in &group_pos {
                f32_host.push(sparse_rows[p].1.inverse_temperature);
            }
            for &p in &group_pos {
                f32_host.push(sparse_rows[p].1.top_p);
            }
            for &p in &group_pos {
                f32_host.push(sparse_rows[p].1.min_p);
            }
            for &p in &group_pos {
                f32_host.extend_from_slice(&uniforms_by_pos[p].0);
            }
            for &p in &group_pos {
                f32_host.push(uniforms_by_pos[p].1);
            }

            let mut top_k_host = Vec::with_capacity(group_len);
            for &p in &group_pos {
                let eff_top_k = if sparse_rows[p].1.top_k == 0 {
                    SHARDED_VERIFY_TOPK
                } else {
                    sparse_rows[p].1.top_k
                };
                top_k_host.push(u32::try_from(eff_top_k).map_err(candle_core::Error::wrap)?);
            }

            let _htod_guard = device.as_cuda_device()?.enable_cuda_graph_htod_cache();
            let f32_blob = Tensor::from_vec(f32_host, (group_len * (4 + staged_len),), &device)?;
            let top_k_gpu = Tensor::from_vec(top_k_host, (group_len,), &device)?;
            let draft_gpu =
                build_draft_tokens_tensor(prepared, &group_seq_indices, staged_len, &device)?;

            let inv_temps_gpu = f32_blob.narrow(0, 0, group_len)?;
            let top_p_gpu = f32_blob.narrow(0, group_len, group_len)?;
            let min_p_gpu = f32_blob.narrow(0, 2 * group_len, group_len)?;
            let accept_gpu = f32_blob.narrow(0, 3 * group_len, group_len * staged_len)?;
            let sample_gpu = f32_blob.narrow(0, group_len * (3 + staged_len), group_len)?;

            let (q_ids_ptr, q_probs_ptr, _q_id_keep, _q_prob_keep) = if seed_det {
                let q_ids = draft_gpu.reshape((group_len, staged_len, 1))?;
                let q_probs = Tensor::ones((group_len, staged_len, 1), DType::F32, &device)?;
                let ids_ptr = crate::cuda::qwen4_exp::dev_ptr(&q_ids)?;
                let probs_ptr = crate::cuda::qwen4_exp::dev_ptr(&q_probs)?;
                (ids_ptr, probs_ptr, vec![q_ids], vec![q_probs])
            } else {
                let mut id_rows = Vec::with_capacity(group_len);
                let mut prob_rows = Vec::with_capacity(group_len);
                for &idx in &group_seq_indices {
                    let Some(SpeculativeProposalDistribution::SparseProbs(sp)) = prepared[idx]
                        .as_ref()
                        .and_then(|prep| prep.proposal_distribution.as_ref())
                    else {
                        candle_core::bail!("expected sparse distribution for sharded verify row");
                    };
                    id_rows.push(sp.token_ids().clone());
                    prob_rows.push(sp.probs().clone());
                }
                let (ids_ptr, id_keep) = contiguous_stacked_rows_ptr(id_rows)?;
                let (probs_ptr, prob_keep) = contiguous_stacked_rows_ptr(prob_rows)?;
                (ids_ptr, probs_ptr, id_keep, prob_keep)
            };

            let outcomes = Tensor::zeros(
                (group_len, SPARSE_REJECTION_OUTCOME_WIDTH),
                DType::U32,
                &device,
            )?;
            let launch = ShardedPackedTopKRejectionLaunch {
                packed_target_ptr: crate::cuda::qwen4_exp::dev_ptr(&packed_target)?,
                draft_ptr: crate::cuda::qwen4_exp::dev_ptr(&draft_gpu)?,
                q_ids_ptr,
                q_probs_ptr,
                temperature_ptr: crate::cuda::qwen4_exp::dev_ptr(&inv_temps_gpu)?,
                top_k_ptr: crate::cuda::qwen4_exp::dev_ptr(&top_k_gpu)?,
                top_p_ptr: crate::cuda::qwen4_exp::dev_ptr(&top_p_gpu)?,
                min_p_ptr: crate::cuda::qwen4_exp::dev_ptr(&min_p_gpu)?,
                accept_ptr: crate::cuda::qwen4_exp::dev_ptr(&accept_gpu)?,
                sample_ptr: crate::cuda::qwen4_exp::dev_ptr(&sample_gpu)?,
                batch: i32::try_from(group_len).map_err(candle_core::Error::wrap)?,
                drafts: i32::try_from(staged_len).map_err(candle_core::Error::wrap)?,
                vocab: i32::try_from(vocab_bound).map_err(candle_core::Error::wrap)?,
                q_width: i32::try_from(seed_q_width).map_err(candle_core::Error::wrap)?,
            };
            outcomes.inplace_op1(&launch)?;
            let combined_rows = Tensor::cat(&[&outcomes, &draft_gpu], 1)?.to_vec2::<u32>()?;
            drop((
                packed_target,
                f32_blob,
                top_k_gpu,
                draft_gpu,
                _q_id_keep,
                _q_prob_keep,
            ));

            for (&idx, row) in group_seq_indices.iter().zip(combined_rows) {
                let ([accepted_count, continuation, status], draft_row) =
                    split_combined_outcome_row(&row, SPARSE_REJECTION_OUTCOME_WIDTH, staged_len)?;
                if let Some(prep) = prepared[idx].as_mut() {
                    prep.proposal = SpeculativeTokens::Host(draft_row.to_vec());
                }
                if status != SPARSE_REJECTION_STATUS_OK {
                    candle_core::bail!(
                        "sharded sparse rejection failed with status {status} (accepted={accepted_count}, continuation={continuation})"
                    );
                }
                let accepted_drafts =
                    usize::try_from(accepted_count).map_err(candle_core::Error::wrap)?;
                if accepted_count == SPARSE_REJECTION_INVALID_VALUE
                    || continuation == SPARSE_REJECTION_INVALID_VALUE
                    || accepted_drafts > staged_len
                    || (continuation as usize) >= vocab_bound
                {
                    candle_core::bail!(
                        "sharded sparse rejection invalid outcome: accepted={accepted_count}, continuation={continuation}, drafts={staged_len}, vocab={vocab_bound}"
                    );
                }
                metrics::counter!("mistralrs_speculative_sparse_gpu_verify_total").increment(1);
                aligned[idx] = Some(DeviceVerification::SparseRejection {
                    accepted_drafts,
                    continuation_token: continuation,
                });
            }
        }
    }

    Ok(Some(aligned))
}

fn mark_batch_bypassed<P>(target: &mut P, seqs: &[&mut Sequence]) -> Result<()>
where
    P: SpeculativePipelineExt,
{
    let seq_ids = seqs.iter().map(|seq| *seq.id()).collect::<Vec<_>>();
    target.speculative_bypass(&seq_ids)
}

fn clear_active_staged(seqs: &mut [&mut Sequence], active_indices: &[usize]) {
    for idx in active_indices {
        seqs[*idx].clear_staged_speculative_tokens();
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use candle_core::{DType, Device, Tensor};

    use super::{
        build_draft_tokens_tensor, commit_then_publish_verified_batch, complete_after_preparation,
        decode_combined_sharded_greedy_u32, decode_sharded_packed_greedy_rows,
        decode_sharded_packed_greedy_top1_ids, is_sharded_verify_full_logits_request,
        materialize_prepared_proposals, sharded_verify_full_logits_ctx, split_combined_outcome_row,
        verify_row_count, CombinedGreedyLayout, PreparedVerification, ShardedVerifyFullLogits,
        SHARDED_VERIFY_PACKED_COLS, SHARDED_VERIFY_TOPK,
    };
    use crate::speculative::{
        SpeculativeProposePreparation, SpeculativeProposePrepareCtx, SpeculativeTokens,
    };

    #[test]
    fn materializes_device_proposals_as_one_batch() -> candle_core::Result<()> {
        let device = Device::Cpu;
        let mut prepared = vec![
            Some(PreparedVerification {
                base_len: 0,
                proposal: SpeculativeTokens::from_device(Tensor::new(&[1u32, 2], &device)?)?,
                proposal_distribution: None,
            }),
            Some(PreparedVerification {
                base_len: 0,
                proposal: SpeculativeTokens::Host(vec![3, 4]),
                proposal_distribution: None,
            }),
            Some(PreparedVerification {
                base_len: 0,
                proposal: SpeculativeTokens::from_device(Tensor::new(&[5u32, 6], &device)?)?,
                proposal_distribution: None,
            }),
        ];
        materialize_prepared_proposals(&mut prepared)?;
        let rows = prepared
            .iter()
            .map(|prepared| {
                prepared
                    .as_ref()
                    .expect("prepared row")
                    .proposal
                    .as_host()
                    .expect("host proposal")
            })
            .collect::<Vec<_>>();
        assert_eq!(rows, [&[1, 2][..], &[3, 4][..], &[5, 6][..]]);
        Ok(())
    }

    #[test]
    fn completion_runs_after_preparation_error() {
        let completed = Cell::new(false);
        let preparation = Err::<(), _>(candle_core::Error::msg("preparation failed"));
        let error = complete_after_preparation(preparation, || {
            completed.set(true);
            Ok(())
        })
        .expect_err("preparation must remain the primary error");
        assert!(completed.get());
        assert!(error.to_string().contains("preparation failed"));
    }

    #[test]
    fn recurrent_commit_precedes_finished_prefix_publication() -> candle_core::Result<()> {
        let events = std::cell::RefCell::new(Vec::new());
        commit_then_publish_verified_batch(
            &mut (),
            |_| {
                events.borrow_mut().push("commit");
                Ok(())
            },
            |_| {
                assert_eq!(*events.borrow(), vec!["commit"]);
                events.borrow_mut().push("publish");
                Ok(())
            },
        )?;
        assert_eq!(events.into_inner(), vec!["commit", "publish"]);
        Ok(())
    }

    #[test]
    fn sharded_verify_full_logits_sentinel_round_trips() {
        assert!(is_sharded_verify_full_logits_request(
            &sharded_verify_full_logits_ctx()
        ));
        let non_empty = SpeculativeProposePrepareCtx {
            seq_ids: &[1],
            base_lens: &[10],
            target_rows: &[(0, 5)],
        };
        assert!(!is_sharded_verify_full_logits_request(&non_empty));
    }

    #[test]
    fn boxed_sharded_verify_full_logits_downcasts_through_trait_object() -> candle_core::Result<()>
    {
        let logits = Tensor::zeros((2, 5, 256), DType::F32, &Device::Cpu)?;
        let prep: Box<dyn SpeculativeProposePreparation> =
            Box::new(ShardedVerifyFullLogits(logits));
        let recovered = prep
            .as_ref()
            .as_any()
            .downcast_ref::<ShardedVerifyFullLogits>()
            .expect("boxed ShardedVerifyFullLogits must downcast via trait object");
        assert_eq!(recovered.0.dims(), &[2, 5, 256]);
        Ok(())
    }

    #[test]
    fn decode_sharded_packed_greedy_rows_extracts_global_top1_ids() -> candle_core::Result<()> {
        let expected = [[12u32, 62_081, 180_000, 248_319, 7], [1, 2, 3, 4, 200_500]];
        let mut packed = Vec::new();
        for seq_ids in expected {
            for id in seq_ids {
                let mut row = vec![0.0f32; SHARDED_VERIFY_PACKED_COLS];
                row[0] = 9.5;
                row[SHARDED_VERIFY_TOPK] = id as f32;
                packed.push(row);
            }
        }
        let decoded = decode_sharded_packed_greedy_rows(&packed, 5, 250_000)?;
        assert_eq!(decoded, vec![expected[0].to_vec(), expected[1].to_vec()]);

        let mut bad = packed.clone();
        bad[0][SHARDED_VERIFY_TOPK] = 250_000.0;
        assert!(decode_sharded_packed_greedy_rows(&bad, 5, 250_000).is_err());
        bad[0][SHARDED_VERIFY_TOPK] = 3.5;
        assert!(decode_sharded_packed_greedy_rows(&bad, 5, 250_000).is_err());
        Ok(())
    }

    #[test]
    fn verify_row_count_normalizes_rank_two_and_three_logits() -> candle_core::Result<()> {
        let r3 = Tensor::zeros((1, 5, SHARDED_VERIFY_PACKED_COLS), DType::F32, &Device::Cpu)?;
        let r2 = Tensor::zeros((5, SHARDED_VERIFY_PACKED_COLS), DType::F32, &Device::Cpu)?;
        let r1 = Tensor::zeros((SHARDED_VERIFY_PACKED_COLS,), DType::F32, &Device::Cpu)?;
        assert_eq!(verify_row_count(&r3), Some(5));
        assert_eq!(verify_row_count(&r2), Some(5));
        assert_eq!(verify_row_count(&r1), Some(1));
        Ok(())
    }

    #[test]
    fn combined_outcome_and_draft_readback_decodes_both_device_and_host_rows(
    ) -> candle_core::Result<()> {
        let device = Device::Cpu;
        let prepared = vec![
            Some(PreparedVerification {
                base_len: 10,
                proposal: SpeculativeTokens::from_device(Tensor::new(
                    &[11u32, 12, 13, 14],
                    &device,
                )?)?,
                proposal_distribution: None,
            }),
            None,
            Some(PreparedVerification {
                base_len: 20,
                proposal: SpeculativeTokens::Host(vec![21, 22, 23, 24]),
                proposal_distribution: None,
            }),
        ];
        let draft_gpu = build_draft_tokens_tensor(&prepared, &[0, 2], 4, &device)?;
        let outcomes = Tensor::from_vec(vec![2u32, 99, 0, 4, 88, 0], (2, 3), &device)?;
        let combined = Tensor::cat(&[&outcomes, &draft_gpu], 1)?.to_vec2::<u32>()?;

        let (out0, drafts0) = split_combined_outcome_row(&combined[0], 3, 4)?;
        assert_eq!(out0, [2, 99, 0]);
        assert_eq!(drafts0, &[11, 12, 13, 14]);

        let (out1, drafts1) = split_combined_outcome_row(&combined[1], 3, 4)?;
        assert_eq!(out1, [4, 88, 0]);
        assert_eq!(drafts1, &[21, 22, 23, 24]);
        Ok(())
    }

    #[test]
    fn combined_sharded_greedy_readback_decodes_targets_and_drafts() -> candle_core::Result<()> {
        let targets = [[12u32, 62_081, 180_000, 248_319, 7], [1, 2, 3, 4, 200_500]];
        let drafts = [[12u32, 62_081, 180_000, 248_319], [1, 2, 99, 4]];
        let mut combined = Vec::new();
        for seq_targets in targets {
            for id in seq_targets {
                combined.push((id as f32).to_bits());
            }
        }
        for seq_drafts in drafts {
            combined.extend_from_slice(&seq_drafts);
        }
        let layout = CombinedGreedyLayout {
            num_seqs: 2,
            rows_per_seq: 5,
            num_device_drafts: 2,
            staged_len: 4,
            vocab_bound: 250_000,
        };
        let (got_targets, got_drafts) = decode_combined_sharded_greedy_u32(&combined, layout)?;
        assert_eq!(got_targets, vec![targets[0].to_vec(), targets[1].to_vec()]);
        assert_eq!(got_drafts, vec![drafts[0].to_vec(), drafts[1].to_vec()]);

        let top1_f32: Vec<f32> = targets
            .iter()
            .flat_map(|row| row.iter().map(|&id| id as f32))
            .collect();
        assert_eq!(
            decode_sharded_packed_greedy_top1_ids(&top1_f32, 5, 250_000)?,
            vec![targets[0].to_vec(), targets[1].to_vec()]
        );

        // Reject out-of-range, fractional, negative, NaN, and truncated payloads.
        let mut bad = combined.clone();
        bad[0] = (250_000.0f32).to_bits();
        assert!(decode_combined_sharded_greedy_u32(&bad, layout).is_err());
        bad[0] = (3.5f32).to_bits();
        assert!(decode_combined_sharded_greedy_u32(&bad, layout).is_err());
        bad[0] = (-1.0f32).to_bits();
        assert!(decode_combined_sharded_greedy_u32(&bad, layout).is_err());
        bad[0] = f32::NAN.to_bits();
        assert!(decode_combined_sharded_greedy_u32(&bad, layout).is_err());
        assert!(
            decode_combined_sharded_greedy_u32(&combined[..combined.len() - 1], layout).is_err()
        );
        Ok(())
    }

    #[test]
    fn prompt_bootstrap_clamps_to_active_decode_proposal_width() {
        assert_eq!(super::clamp_prompt_proposal_len(5, Some(4), true), 4);
        assert_eq!(super::clamp_prompt_proposal_len(4, Some(5), true), 4);
        assert_eq!(super::clamp_prompt_proposal_len(5, Some(0), true), 5);
        assert_eq!(super::clamp_prompt_proposal_len(5, None, true), 5);
        assert_eq!(super::clamp_prompt_proposal_len(5, Some(4), false), 5);
    }

    #[test]
    fn greedy_chain_prep_request_and_handle_round_trip() -> candle_core::Result<()> {
        let chain_ctx = SpeculativeProposePrepareCtx {
            seq_ids: &[7],
            base_lens: &[42],
            target_rows: &[(super::GREEDY_CHAIN_PREP_MAGIC, 7)],
        };
        assert!(super::is_greedy_chain_prep_request(&chain_ctx));
        assert!(!super::is_greedy_chain_prep_request(
            &sharded_verify_full_logits_ctx()
        ));
        let normal_ctx = SpeculativeProposePrepareCtx {
            seq_ids: &[7],
            base_lens: &[42],
            target_rows: &[(0, 8)],
        };
        assert!(!super::is_greedy_chain_prep_request(&normal_ctx));

        let packed = Tensor::zeros((8, SHARDED_VERIFY_PACKED_COLS), DType::F32, &Device::Cpu)?;
        let drafts = Tensor::new(&[1u32, 2, 3, 4, 5, 6, 7], &Device::Cpu)?;
        {
            let _guard =
                super::install_greedy_chain_verify_request(super::GreedyChainVerifyRequest {
                    seq_id: 7,
                    base_len: 42,
                    staged_len: 7,
                    vocab_bound: 248_320,
                    packed_logits: packed.clone(),
                    prev_drafts: drafts.clone(),
                });
            let taken = super::take_greedy_chain_verify_request()
                .expect("installed greedy chain request must be retrievable");
            assert_eq!(
                (
                    taken.seq_id,
                    taken.base_len,
                    taken.staged_len,
                    taken.vocab_bound
                ),
                (7, 42, 7, 248_320)
            );
            assert_eq!(taken.packed_logits.dims(), &[8, SHARDED_VERIFY_PACKED_COLS]);
            assert_eq!(taken.prev_drafts.dims(), &[7]);
            assert!(super::take_greedy_chain_verify_request().is_none());
        }
        // Guard drop clears any untaken request cleanly.
        {
            let _guard =
                super::install_greedy_chain_verify_request(super::GreedyChainVerifyRequest {
                    seq_id: 9,
                    base_len: 10,
                    staged_len: 7,
                    vocab_bound: 248_320,
                    packed_logits: packed,
                    prev_drafts: drafts,
                });
        }
        assert!(super::take_greedy_chain_verify_request().is_none());

        let prep: Box<dyn SpeculativeProposePreparation> =
            Box::new(super::GreedyChainedVerifyHandle::new(Box::new(|| {
                Ok(super::GreedyChainedVerifyOutcome::Verified {
                    targets: vec![1, 2, 99, 4, 5, 6, 7, 8],
                    prev_drafts: vec![1, 2, 3, 4, 5, 6, 7],
                    ready: Box::new(42usize),
                })
            })));
        let handle = prep
            .as_ref()
            .as_any()
            .downcast_ref::<super::GreedyChainedVerifyHandle>()
            .expect("GreedyChainedVerifyHandle must downcast via trait object");
        match handle.complete()? {
            super::GreedyChainedVerifyOutcome::Verified {
                targets,
                prev_drafts,
                ready,
            } => {
                assert_eq!(targets, vec![1, 2, 99, 4, 5, 6, 7, 8]);
                assert_eq!(prev_drafts, vec![1, 2, 3, 4, 5, 6, 7]);
                assert_eq!(ready.as_ref().as_any().downcast_ref::<usize>(), Some(&42));
            }
            super::GreedyChainedVerifyOutcome::InvalidStatus { .. } => {
                panic!("expected Verified outcome")
            }
        }
        assert!(handle.complete().is_err());

        let invalid = super::GreedyChainedVerifyHandle::new(Box::new(|| {
            Ok(super::GreedyChainedVerifyOutcome::InvalidStatus {
                prev_drafts: vec![1, 2, 3],
            })
        }));
        match invalid.complete()? {
            super::GreedyChainedVerifyOutcome::InvalidStatus { prev_drafts } => {
                assert_eq!(prev_drafts, vec![1, 2, 3]);
            }
            super::GreedyChainedVerifyOutcome::Verified { .. } => {
                panic!("expected InvalidStatus outcome")
            }
        }
        Ok(())
    }

    #[test]
    fn sparse_chain_prep_request_and_handle_round_trip() -> candle_core::Result<()> {
        use rand::{Rng, SeedableRng};
        use rand_isaac::Isaac64Rng;
        use std::sync::Arc;

        let sparse_ctx = SpeculativeProposePrepareCtx {
            seq_ids: &[11],
            base_lens: &[128],
            target_rows: &[(super::SPARSE_CHAIN_PREP_MAGIC, 7)],
        };
        assert!(super::is_sparse_chain_prep_request(&sparse_ctx));
        assert!(!super::is_greedy_chain_prep_request(&sparse_ctx));
        assert!(!super::is_sparse_chain_prep_request(
            &sharded_verify_full_logits_ctx()
        ));
        let greedy_ctx = SpeculativeProposePrepareCtx {
            seq_ids: &[11],
            base_lens: &[128],
            target_rows: &[(super::GREEDY_CHAIN_PREP_MAGIC, 7)],
        };
        assert!(!super::is_sparse_chain_prep_request(&greedy_ctx));

        let packed = Tensor::zeros((8, SHARDED_VERIFY_PACKED_COLS), DType::F32, &Device::Cpu)?;
        let drafts = Tensor::new(&[10u32, 20, 30, 40, 50, 60, 70], &Device::Cpu)?;
        let q_ids = Tensor::zeros((7, 16), DType::U32, &Device::Cpu)?;
        let q_probs = Tensor::zeros((7, 16), DType::F32, &Device::Cpu)?;
        let sampling = super::SparseChainSampling {
            inv_temp: 1.0 / 0.6,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
        };
        let seq_rng = Arc::new(std::sync::Mutex::new(Isaac64Rng::seed_from_u64(0x5eed)));
        let mut ref_rng = Isaac64Rng::seed_from_u64(0x5eed);
        {
            let _guard =
                super::install_sparse_chain_verify_request(super::SparseChainVerifyRequest {
                    seq_id: 11,
                    base_len: 128,
                    staged_len: 7,
                    vocab_bound: 248_320,
                    packed_logits: packed.clone(),
                    prev_drafts: drafts.clone(),
                    q_token_ids: Some(q_ids.clone()),
                    q_probs: Some(q_probs.clone()),
                    sampling,
                    seq_rng: seq_rng.clone(),
                });
            let taken = super::take_sparse_chain_verify_request()
                .expect("installed sparse chain request must be retrievable");
            assert_eq!(
                (
                    taken.seq_id,
                    taken.base_len,
                    taken.staged_len,
                    taken.vocab_bound
                ),
                (11, 128, 7, 248_320)
            );
            assert_eq!(taken.sampling.bits_key(), sampling.bits_key());
            assert_eq!(taken.packed_logits.dims(), &[8, SHARDED_VERIFY_PACKED_COLS]);
            assert_eq!(taken.prev_drafts.dims(), &[7]);
            assert!(Arc::ptr_eq(&taken.seq_rng, &seq_rng));
            assert_eq!(
                taken.q_token_ids.as_ref().map(|t| t.dims()),
                Some(&[7, 16][..])
            );
            assert_eq!(taken.q_probs.as_ref().map(|t| t.dims()), Some(&[7, 16][..]));
            assert!(super::take_sparse_chain_verify_request().is_none());
        }
        // Guard drop clears any untaken request without advancing RNG.
        {
            let _guard =
                super::install_sparse_chain_verify_request(super::SparseChainVerifyRequest {
                    seq_id: 12,
                    base_len: 16,
                    staged_len: 7,
                    vocab_bound: 248_320,
                    packed_logits: packed,
                    prev_drafts: drafts,
                    q_token_ids: None,
                    q_probs: None,
                    sampling,
                    seq_rng: seq_rng.clone(),
                });
        }
        assert!(super::take_sparse_chain_verify_request().is_none());
        assert_eq!(
            seq_rng.lock().unwrap().random::<u64>(),
            ref_rng.random::<u64>()
        );

        let prep: Box<dyn SpeculativeProposePreparation> =
            Box::new(super::SparseChainedVerifyHandle::new(Box::new(|| {
                Ok(super::SparseChainedVerifyOutcome::Verified {
                    accepted_drafts: 3,
                    continuation_token: 777,
                    prev_drafts: vec![10, 20, 30, 40, 50, 60, 70],
                    ready: Box::new(99usize),
                })
            })));
        let handle = prep
            .as_ref()
            .as_any()
            .downcast_ref::<super::SparseChainedVerifyHandle>()
            .expect("SparseChainedVerifyHandle must downcast via trait object");
        match handle.complete()? {
            super::SparseChainedVerifyOutcome::Verified {
                accepted_drafts,
                continuation_token,
                prev_drafts,
                ready,
            } => {
                assert_eq!((accepted_drafts, continuation_token), (3, 777));
                assert_eq!(prev_drafts, vec![10, 20, 30, 40, 50, 60, 70]);
                assert_eq!(ready.as_ref().as_any().downcast_ref::<usize>(), Some(&99));
            }
            super::SparseChainedVerifyOutcome::InvalidStatus { .. } => {
                panic!("expected Verified outcome")
            }
        }
        assert!(handle.complete().is_err());

        let invalid = super::SparseChainedVerifyHandle::new(Box::new(|| {
            Ok(super::SparseChainedVerifyOutcome::InvalidStatus {
                status: 3,
                prev_drafts: vec![10, 20, 30],
            })
        }));
        match invalid.complete()? {
            super::SparseChainedVerifyOutcome::InvalidStatus {
                status,
                prev_drafts,
            } => {
                assert_eq!(status, 3);
                assert_eq!(prev_drafts, vec![10, 20, 30]);
            }
            super::SparseChainedVerifyOutcome::Verified { .. } => {
                panic!("expected InvalidStatus outcome")
            }
        }
        Ok(())
    }
}
