//! Built-in MTP head proposer shared by hybrid GDN targets (Qwen3.5 / Qwen3.8, Qwen4-Exp).
//!
//! Follows vLLM's EAGLE-style proposer: after every target step the drafter is refreshed over the
//! accepted rows (input token shifted by one, target hidden state, same position), which writes its
//! own paged KV for those positions and yields the first draft; further drafts are chained from the
//! drafter's own hidden state at consecutive positions.

#![allow(clippy::cast_possible_truncation)]

use std::{collections::HashMap, sync::Mutex};

use candle_core::{DType, Device, Result, Tensor};

use crate::{
    attention::AttentionMask,
    get_mut_arcmutex,
    layers::CausalMasker,
    layers_masker::CausalMaskConfig,
    pipeline::text_models_inputs_processor::{
        FlashParams, PagedAttentionInputMetadata, PagedAttentionMeta,
    },
    speculative::{
        hybrid_state::SpecCapture, paged_rows::make_paged_rows_metadata,
        proposer::sample_draft_rows, SpeculativeKvCache, SpeculativePrefillCtx,
        SpeculativePrefixReplay, SpeculativeProposal, SpeculativeProposalBatch,
        SpeculativeProposeBatchCtx, TargetAttentionInputs,
    },
};

const MROPE_DIMS: usize = 3;
// Stands in for the not-yet-sampled next token; the bootstrap refresh rewrites its KV
const PLACEHOLDER_TOKEN: u32 = 0;
// 1-token lookahead block hashing includes token[block_end] so cached MTP KV blocks never alias.
pub(crate) const BUILTIN_MTP_PREFIX_REPLAY: SpeculativePrefixReplay =
    SpeculativePrefixReplay::NextTokenLookahead;
#[cfg(feature = "cuda")]
const DEFAULT_CATEGORICAL_SPARSE_WIDTH: usize = 32;
#[cfg(feature = "cuda")]
const MAX_CHAIN_SPARSE_WIDTH: usize = 32;
#[cfg(feature = "cuda")]
pub(crate) const CHAIN_ROW_PARAM_STRIDE: usize = 4;
#[cfg(any(feature = "cuda", test))]
const MAX_SPARSE_SAMPLE_UNIFORM: f32 = 0.999_999_94;

pub struct MtpAttentionInputs<'a> {
    pub kv_cache: (Tensor, Tensor),
    pub metadata: &'a PagedAttentionInputMetadata,
    pub attention_mask: &'a AttentionMask,
    pub flash_params: &'a FlashParams,
    /// `[start, end)` of each batch row for a prompt-chunk prefill; `None` when every row is its own decode query.
    pub chunk_ranges: Option<&'a [(usize, usize)]>,
}

/// Output of one drafter forward, `[b, rows, *]`.
pub(crate) struct MtpDraftOutput {
    pub(crate) logits_hidden: Tensor,
    // Next chained target-hidden input when it differs from `logits_hidden`
    pub(crate) chain_hidden: Option<Tensor>,
}

impl MtpDraftOutput {
    fn chain(&self) -> &Tensor {
        self.chain_hidden.as_ref().unwrap_or(&self.logits_hidden)
    }
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) struct MtpStepGraphArgs<'a> {
    pub(crate) seq_ids: &'a [usize],
    pub(crate) context_lens: &'a [u32],
    pub(crate) tokens: &'a [u32],
    pub(crate) last_row_indices: Option<&'a [u32]>,
    pub(crate) positions: &'a Tensor,
    pub(crate) target_hidden: &'a Tensor,
    pub(crate) kv_cache: &'a (Tensor, Tensor),
    pub(crate) paged_meta: &'a PagedAttentionMeta,
}

#[cfg(feature = "cuda")]
pub(crate) enum MtpChainSampling<'a> {
    AllGreedy,
    Sparse {
        q_width: usize,
        row_params: &'a [f32],
        uniforms: &'a [f32],
    },
}

#[cfg(feature = "cuda")]
pub(crate) struct MtpChainProposeArgs<'a> {
    pub(crate) seq_ids: &'a [usize],
    pub(crate) base_lens: &'a [usize],
    pub(crate) n_predict: usize,
    pub(crate) pad_width: usize,
    pub(crate) refresh_tokens: &'a [u32],
    pub(crate) refresh_context_lens: &'a [u32],
    pub(crate) last_row_indices: &'a [u32],
    pub(crate) refresh_positions: &'a Tensor,
    pub(crate) refresh_target_hidden: &'a Tensor,
    pub(crate) sampling: MtpChainSampling<'a>,
    pub(crate) kv_cache: &'a (Tensor, Tensor),
    pub(crate) paged_meta: &'a PagedAttentionMeta,
}

#[cfg(feature = "cuda")]
pub(crate) struct MtpChainProposeOut {
    pub(crate) tokens: Tensor,
    pub(crate) sparse: Option<(Tensor, Tensor)>,
}

/// Target-side hooks the built-in MTP proposer drives.
pub(crate) trait BuiltinMtpHost {
    fn mtp_device(&self) -> &Device;
    fn mtp_dtype(&self) -> DType;
    /// Absolute paged-KV layer index the head writes to and reads from.
    fn mtp_kv_layer_idx(&self) -> usize;
    fn mtp_embed_tokens(&self, tokens: &Tensor) -> Result<Tensor>;
    /// `positions` are `[3, b, rows]` MRoPE ids; `target_hidden` is the capture (or chained) hidden.
    fn mtp_forward(
        &self,
        input_embeds: &Tensor,
        target_hidden: &Tensor,
        positions: &Tensor,
        attention: MtpAttentionInputs<'_>,
    ) -> Result<MtpDraftOutput>;
    fn mtp_prefill_kv_only(
        &self,
        input_embeds: &Tensor,
        target_hidden: &Tensor,
        positions: &Tensor,
        attention: MtpAttentionInputs<'_>,
    ) -> Result<()> {
        self.mtp_forward(input_embeds, target_hidden, positions, attention)
            .map(|_| ())
    }
    fn mtp_prefill_needs_causal_mask(&self) -> bool {
        true
    }
    /// `[1, rows, hidden]` -> `[rows, vocab]`
    fn mtp_draft_logits(&self, hidden: &Tensor) -> Result<Tensor>;
    /// Optional CUDA-graph fast path for one drafter step + logit projection.
    fn mtp_try_step_graph(&self, _args: MtpStepGraphArgs<'_>) -> Result<Option<(Tensor, Tensor)>> {
        Ok(None)
    }
    #[cfg(feature = "cuda")]
    fn mtp_supports_propose_chain(
        &self,
        _batch: usize,
        _pad_width: usize,
        _paged_meta: &PagedAttentionMeta,
    ) -> bool {
        false
    }
    #[cfg(feature = "cuda")]
    fn mtp_try_propose_chain(
        &self,
        _args: MtpChainProposeArgs<'_>,
    ) -> Result<Option<MtpChainProposeOut>> {
        Ok(None)
    }
    fn mtp_spec_capture(&self) -> Option<SpecCapture>;
    fn mtp_full_capture(&self) -> Option<SpecCapture>;
}

/// The last prompt position of a sequence: its next token is only known once sampled, so the
/// drafter processes it during bootstrap instead of prefill.
pub(crate) struct PendingPromptTail {
    pub(crate) position: usize,
    pub(crate) hidden: Tensor,
    pub(crate) positions: Tensor,
}

struct DrafterRowBatch<'a> {
    seq_ids: &'a [usize],
    context_lens: &'a [usize],
    tokens: &'a Tensor,
    positions: &'a Tensor,
    target_hidden: &'a Tensor,
    kv_cache: &'a (Tensor, Tensor),
    paged_meta: &'a PagedAttentionMeta,
}

#[derive(Default)]
pub(crate) struct BuiltinMtpProposer {
    pending_prompt_tails: Mutex<HashMap<usize, PendingPromptTail>>,
    #[cfg(feature = "cuda")]
    ranked_topk_workspace: Mutex<Option<crate::ops::CudaRankedTopKPackedWorkspace>>,
}

impl BuiltinMtpProposer {
    fn take_prompt_tails(&self, seq_ids: &[usize]) -> Vec<Option<PendingPromptTail>> {
        let mut tails = self
            .pending_prompt_tails
            .lock()
            .expect("mtp tails poisoned");
        seq_ids.iter().map(|seq_id| tails.remove(seq_id)).collect()
    }

    pub(crate) fn release_sequences(&self, seq_ids: &[usize]) {
        drop(self.take_prompt_tails(seq_ids));
    }

    /// Runs the drafter over flattened `[1, rows]` tokens and `[3, 1, rows]` positions,
    /// writing drafter KV at each row's position.
    fn drafter_forward<H: BuiltinMtpHost + ?Sized>(
        host: &H,
        rows: DrafterRowBatch<'_>,
    ) -> Result<MtpDraftOutput> {
        let device = host.mtp_device();
        let metadata =
            make_paged_rows_metadata(rows.seq_ids, rows.context_lens, rows.paged_meta, device)?;
        let embeds = host
            .mtp_embed_tokens(rows.tokens)?
            .to_dtype(host.mtp_dtype())?;
        let target_hidden = rows
            .target_hidden
            .to_device(device)?
            .to_dtype(host.mtp_dtype())?
            .contiguous()?;
        let positions = rows.positions.contiguous()?;
        host.mtp_forward(
            &embeds,
            &target_hidden,
            &positions,
            MtpAttentionInputs {
                kv_cache: rows.kv_cache.clone(),
                metadata: &metadata,
                attention_mask: &AttentionMask::None,
                flash_params: &FlashParams::empty(false),
                chunk_ranges: None,
            },
        )
    }

    fn drafter_prefill_rows<H: BuiltinMtpHost + ?Sized>(
        host: &H,
        rows: DrafterRowBatch<'_>,
    ) -> Result<()> {
        let device = host.mtp_device();
        let metadata =
            make_paged_rows_metadata(rows.seq_ids, rows.context_lens, rows.paged_meta, device)?;
        let embeds = host
            .mtp_embed_tokens(rows.tokens)?
            .to_dtype(host.mtp_dtype())?;
        let target_hidden = rows
            .target_hidden
            .to_device(device)?
            .to_dtype(host.mtp_dtype())?
            .contiguous()?;
        let positions = rows.positions.contiguous()?;
        host.mtp_prefill_kv_only(
            &embeds,
            &target_hidden,
            &positions,
            MtpAttentionInputs {
                kv_cache: rows.kv_cache.clone(),
                metadata: &metadata,
                attention_mask: &AttentionMask::None,
                flash_params: &FlashParams::empty(false),
                chunk_ranges: None,
            },
        )
    }

    /// Catch the drafter up over a whole prompt chunk with the target's own attention inputs: one causal
    /// prefill instead of one decode query per prompt row. Row p is fed token p+1; the last row of a
    /// final chunk has no next token yet, so it gets a placeholder whose KV the bootstrap refresh rewrites.
    fn drafter_prefill_chunk<H: BuiltinMtpHost + ?Sized>(
        host: &H,
        ctx: &SpeculativePrefillCtx<'_>,
        target: TargetAttentionInputs<'_>,
        capture: &SpecCapture,
        kv_cache: &(Tensor, Tensor),
    ) -> Result<()> {
        let device = host.mtp_device();
        let (batch, seq_len, _) = capture.hidden.dims3()?;
        if batch != ctx.chunk_ranges.len() {
            candle_core::bail!(
                "MTP prefill capture has {batch} rows for {} sequences",
                ctx.chunk_ranges.len()
            );
        }
        let mut shifted = Vec::with_capacity(batch * seq_len);
        let mut offsets = Vec::with_capacity(batch);
        for ((start, end), toks) in ctx.chunk_ranges.iter().zip(ctx.tokens.iter()) {
            offsets.push(*start);
            for row in 0..seq_len {
                let position = start + row;
                let token = (position + 1 < *end || !ctx.is_final_prompt_chunk)
                    .then(|| toks.get(position + 1).copied())
                    .flatten();
                shifted.push(token.unwrap_or(PLACEHOLDER_TOKEN));
            }
        }
        let tokens = Tensor::from_vec(shifted, (batch, seq_len), device)?;
        let embeds = host.mtp_embed_tokens(&tokens)?.to_dtype(host.mtp_dtype())?;
        let target_hidden = capture
            .hidden
            .to_device(device)?
            .to_dtype(host.mtp_dtype())?;
        let positions = capture.positions.to_device(device)?;
        // Same mask policy as the target's prompt forward: explicit causal mask on the first chunk only
        let attention_mask = if target.metadata.is_first_prompt_chunk {
            if !host.mtp_prefill_needs_causal_mask() && tokens.dim(1)? > 1 {
                AttentionMask::CausalFlash
            } else {
                CausalMasker.make_causal_mask(
                    &tokens,
                    &offsets.as_slice(),
                    host.mtp_dtype(),
                    &CausalMaskConfig::default(),
                )?
            }
        } else {
            AttentionMask::None
        };
        host.mtp_prefill_kv_only(
            &embeds,
            &target_hidden,
            &positions,
            MtpAttentionInputs {
                kv_cache: kv_cache.clone(),
                metadata: target.metadata,
                attention_mask: &attention_mask,
                flash_params: target.flash_params,
                chunk_ranges: Some(ctx.chunk_ranges),
            },
        )?;
        Ok(())
    }

    pub(crate) fn propose<H: BuiltinMtpHost + ?Sized>(
        &self,
        host: &H,
        ctx: SpeculativeProposeBatchCtx<'_>,
        max_n: usize,
    ) -> Result<Option<SpeculativeProposalBatch>> {
        let n_predict = ctx.proposal_len;
        let batch = ctx.sequences.len();
        if batch == 0 || max_n == 0 {
            return Ok(None);
        }
        if n_predict == 0 || n_predict > max_n {
            candle_core::bail!(
                "MTP proposal length {n_predict} is outside the configured range 1..={max_n}"
            );
        }
        if ctx.target_rows.len() != batch || ctx.base_lens.len() != batch {
            candle_core::bail!(
                "MTP batch shape mismatch: sequences={batch}, target_rows={}, base_lens={}",
                ctx.target_rows.len(),
                ctx.base_lens.len()
            );
        }
        let SpeculativeKvCache::Paged {
            metadata: paged_meta,
            kv_cache,
        } = ctx.cache;
        let kv_cache = kv_cache
            .get(host.mtp_kv_layer_idx())
            .ok_or_else(|| candle_core::Error::msg("paged cache has no MTP layer"))?
            .clone();
        let Some(capture) = host.mtp_spec_capture() else {
            return Ok(None);
        };
        let device = host.mtp_device();
        let hidden = capture_hidden(&capture)?;
        let mrope_positions = capture_positions_mrope(&capture.positions, device)?;

        // Reserve blocks for the drafter's chained positions and the next verify step up front.
        {
            let mut kv_mgr = get_mut_arcmutex!(paged_meta.kv_cache_manager);
            for (seq_id, base_len) in ctx.seq_ids.iter().zip(ctx.base_lens.iter()) {
                if kv_mgr
                    .allocate_slots(*seq_id, base_len + n_predict, &[])
                    .is_none()
                {
                    return Ok(None);
                }
            }
        }

        let pending_tails = self.take_prompt_tails(ctx.seq_ids);
        let mut tails = Vec::with_capacity(batch);
        let mut seq_tokens = Vec::with_capacity(batch);
        #[cfg(feature = "cuda")]
        let mut max_seq_rows = 1usize;
        for (i, (seq, tail)) in ctx.sequences.iter().zip(pending_tails).enumerate() {
            let (_batch_idx, count) = ctx.target_rows[i];
            let base_len = ctx.base_lens[i];
            let toks = seq.get_toks();
            if count == 0 || base_len < count || toks.len() <= base_len {
                candle_core::bail!(
                    "MTP refresh rows out of range: base_len={base_len}, count={count}, toks={}",
                    toks.len()
                );
            }
            let tail = active_prompt_tail(tail, base_len, count, toks.len());
            #[cfg(feature = "cuda")]
            {
                max_seq_rows = max_seq_rows.max(usize::from(tail.is_some()) + count);
            }
            tails.push(tail);
            seq_tokens.push(toks);
        }
        #[cfg(feature = "cuda")]
        let pad_width = (n_predict + 1).max(max_seq_rows);

        let needs_logits = ctx
            .sequences
            .iter()
            .map(|seq| !seq.sampler().is_argmax())
            .collect::<Vec<_>>();
        let any_needs_logits = needs_logits.iter().any(|&need| need);

        #[cfg(feature = "cuda")]
        let cuda_row_plans = if device.is_cuda() && any_needs_logits {
            resolve_cuda_mtp_row_plans(ctx.sequences)
        } else {
            None
        };

        #[cfg(feature = "cuda")]
        let mut cached_padded: Option<PaddedRefreshBatch> = None;
        #[cfg(feature = "cuda")]
        if device.is_cuda() && host.mtp_supports_propose_chain(batch, pad_width, paged_meta) {
            let all_cuda_greedy = !any_needs_logits
                && ctx.sequences.iter().all(|seq| {
                    seq.sampler()
                        .cuda_batch_sampling_plan(false)
                        .is_some_and(|plan| {
                            matches!(plan.kind, crate::sampler::CudaBatchSamplingKind::Greedy)
                        })
                });
            let chain_sparse = if all_cuda_greedy {
                None
            } else {
                cuda_row_plans.as_deref().and_then(|plans| {
                    prepare_chain_sparse_sampling(plans, ctx.sequences, &ctx.rng, n_predict)
                })
            };
            if all_cuda_greedy || chain_sparse.is_some() {
                let padded = build_padded_refresh_batch(PaddedRefreshInputs {
                    seq_ids: ctx.seq_ids,
                    base_lens: ctx.base_lens,
                    target_rows: ctx.target_rows,
                    seq_tokens: &seq_tokens,
                    tails: &tails,
                    hidden: &hidden,
                    mrope_positions: &mrope_positions,
                    pad_width,
                    device,
                    dtype: host.mtp_dtype(),
                })?;
                let sampling = match &chain_sparse {
                    None => MtpChainSampling::AllGreedy,
                    Some(sp) => MtpChainSampling::Sparse {
                        q_width: sp.q_width,
                        row_params: &sp.row_params,
                        uniforms: &sp.uniforms,
                    },
                };
                if let Some(out) = host.mtp_try_propose_chain(MtpChainProposeArgs {
                    seq_ids: ctx.seq_ids,
                    base_lens: ctx.base_lens,
                    n_predict,
                    pad_width,
                    refresh_tokens: &padded.tokens,
                    refresh_context_lens: &padded.context_lens,
                    last_row_indices: &padded.last_row_indices,
                    refresh_positions: &padded.positions,
                    refresh_target_hidden: &padded.target_hidden,
                    sampling,
                    kv_cache: &kv_cache,
                    paged_meta,
                })? {
                    let proposals = finish_chain_proposals(out, chain_sparse.as_ref())?;
                    return Ok(Some(SpeculativeProposalBatch::new(proposals)));
                }
                cached_padded = Some(padded);
            }
        }

        let mut next_step_logits = None;
        #[cfg(feature = "cuda")]
        let step_graph_refreshed = if device.is_cuda() {
            let padded = match cached_padded {
                Some(padded) => padded,
                None => build_padded_refresh_batch(PaddedRefreshInputs {
                    seq_ids: ctx.seq_ids,
                    base_lens: ctx.base_lens,
                    target_rows: ctx.target_rows,
                    seq_tokens: &seq_tokens,
                    tails: &tails,
                    hidden: &hidden,
                    mrope_positions: &mrope_positions,
                    pad_width,
                    device,
                    dtype: host.mtp_dtype(),
                })?,
            };
            if let Some((step_logits, chain_hidden)) =
                host.mtp_try_step_graph(MtpStepGraphArgs {
                    seq_ids: &padded.seq_ids,
                    context_lens: &padded.context_lens,
                    tokens: &padded.tokens,
                    last_row_indices: Some(&padded.last_row_indices),
                    positions: &padded.positions,
                    target_hidden: &padded.target_hidden,
                    kv_cache: &kv_cache,
                    paged_meta,
                })?
            {
                next_step_logits = Some(step_logits);
                let last_idx = Tensor::from_slice(&padded.last_row_indices, (batch,), device)?;
                let selected_pos = padded
                    .positions
                    .contiguous()?
                    .index_select(&last_idx, 2)?
                    .contiguous()?;
                Some((
                    MtpDraftOutput {
                        logits_hidden: chain_hidden.clone(),
                        chain_hidden: Some(chain_hidden),
                    },
                    selected_pos,
                ))
            } else {
                None
            }
        } else {
            None
        };
        #[cfg(not(feature = "cuda"))]
        let step_graph_refreshed: Option<(MtpDraftOutput, Tensor)> = None;

        let (mut hidden, mut chain_positions) = if let Some(refreshed) = step_graph_refreshed {
            refreshed
        } else {
            // Refresh over the anchor + accepted rows of every sequence, flattened into one forward.
            let mut refresh_seq_ids = Vec::with_capacity(batch);
            let mut refresh_context_lens = Vec::with_capacity(batch);
            let mut refresh_tokens = Vec::with_capacity(batch);
            let mut pos_rows = Vec::with_capacity(batch);
            let mut hidden_rows = Vec::with_capacity(batch);
            let mut last_row_idx = Vec::with_capacity(batch);
            for (i, tail) in tails.iter().enumerate() {
                let (batch_idx, count) = ctx.target_rows[i];
                let base_len = ctx.base_lens[i];
                let toks = seq_tokens[i];
                if let Some(tail) = tail {
                    refresh_seq_ids.push(ctx.seq_ids[i]);
                    refresh_context_lens.push(tail.position + 1);
                    refresh_tokens.push(toks[tail.position + 1]);
                    pos_rows.push(tail.positions.to_device(device)?);
                    hidden_rows.push(tail.hidden.to_device(device)?);
                }
                for r in 0..count {
                    let position = base_len - count + r;
                    refresh_seq_ids.push(ctx.seq_ids[i]);
                    refresh_context_lens.push(position + 1);
                    refresh_tokens.push(toks[position + 1]);
                }
                pos_rows.push(
                    mrope_positions
                        .narrow(1, batch_idx, 1)?
                        .narrow(2, 0, count)?,
                );
                hidden_rows.push(hidden.narrow(0, batch_idx, 1)?.narrow(1, 0, count)?);
                last_row_idx.push(refresh_tokens.len() - 1);
            }
            let total_rows = refresh_tokens.len();
            let refresh_tokens = Tensor::from_vec(refresh_tokens, (1, total_rows), device)?;
            let refresh_positions = cat_or_single_contiguous(pos_rows, 2)?;
            let target_hidden = cat_or_single_contiguous(hidden_rows, 1)?;
            let refreshed = Self::drafter_forward(
                host,
                DrafterRowBatch {
                    seq_ids: &refresh_seq_ids,
                    context_lens: &refresh_context_lens,
                    tokens: &refresh_tokens,
                    positions: &refresh_positions,
                    target_hidden: &target_hidden,
                    kv_cache: &kv_cache,
                    paged_meta,
                },
            )?;
            if total_rows == batch {
                (refreshed, refresh_positions)
            } else if batch == 1 {
                let idx = last_row_idx[0];
                (
                    MtpDraftOutput {
                        logits_hidden: refreshed.logits_hidden.narrow(1, idx, 1)?.contiguous()?,
                        chain_hidden: refreshed
                            .chain_hidden
                            .map(|chain| chain.narrow(1, idx, 1)?.contiguous())
                            .transpose()?,
                    },
                    refresh_positions.narrow(2, idx, 1)?.contiguous()?,
                )
            } else {
                let last_idx = Tensor::from_vec(
                    last_row_idx.iter().map(|i| *i as u32).collect::<Vec<_>>(),
                    (batch,),
                    refreshed.logits_hidden.device(),
                )?;
                (
                    MtpDraftOutput {
                        logits_hidden: refreshed
                            .logits_hidden
                            .contiguous()?
                            .index_select(&last_idx, 1)?
                            .contiguous()?,
                        chain_hidden: refreshed
                            .chain_hidden
                            .map(|chain| {
                                chain.contiguous()?.index_select(&last_idx, 1)?.contiguous()
                            })
                            .transpose()?,
                    },
                    refresh_positions
                        .contiguous()?
                        .index_select(&last_idx, 2)?
                        .contiguous()?,
                )
            }
        };
        let mut chain_context_lens = ctx.base_lens.to_vec();
        let mut chain_context_lens_u32 = Vec::with_capacity(batch);

        #[cfg(feature = "cuda")]
        let skip_context_clone = cuda_row_plans.is_some();
        #[cfg(not(feature = "cuda"))]
        let skip_context_clone = false;

        let mut contexts = ctx
            .sequences
            .iter()
            .map(|seq| {
                let is_cuda_greedy = device.is_cuda() && {
                    #[cfg(feature = "cuda")]
                    {
                        seq.sampler()
                            .cuda_batch_sampling_plan(false)
                            .is_some_and(|plan| {
                                matches!(plan.kind, crate::sampler::CudaBatchSamplingKind::Greedy)
                            })
                    }
                    #[cfg(not(feature = "cuda"))]
                    {
                        false
                    }
                };
                if is_cuda_greedy || skip_context_clone {
                    Vec::new()
                } else {
                    seq.get_toks().to_vec()
                }
            })
            .collect::<Vec<_>>();

        let mut tokens: Vec<Vec<u32>> = vec![Vec::with_capacity(n_predict); batch];
        let mut logits = if any_needs_logits {
            Vec::with_capacity(n_predict)
        } else {
            Vec::new()
        };
        #[cfg(feature = "cuda")]
        let mut sparse_acc: Option<CudaMtpSparseAccumulator> = None;

        for step in 0..n_predict {
            let step_logits = match next_step_logits.take() {
                Some(logits) => logits,
                None => host.mtp_draft_logits(&hidden.logits_hidden)?,
            };
            #[cfg(feature = "cuda")]
            if step == 0 {
                if let Some(plans) = cuda_row_plans.as_deref() {
                    sparse_acc =
                        init_cuda_mtp_sparse_accumulator(&step_logits, plans, batch, n_predict)?;
                    if sparse_acc.is_none() {
                        for (row_idx, seq) in ctx.sequences.iter().enumerate() {
                            if needs_logits[row_idx] {
                                contexts[row_idx] = seq.get_toks().to_vec();
                            }
                        }
                    }
                }
            }
            let drafts = {
                #[cfg(feature = "cuda")]
                {
                    if let Some(acc) = sparse_acc.as_mut() {
                        let mut ws = self
                            .ranked_topk_workspace
                            .lock()
                            .expect("mtp ranked topk workspace poisoned");
                        sample_cuda_mtp_sparse_step(
                            &step_logits,
                            ctx.sequences,
                            &ctx.rng,
                            acc,
                            &mut ws,
                        )?
                    } else {
                        let d = sample_draft_rows(
                            &step_logits,
                            ctx.sequences,
                            &mut contexts,
                            &ctx.rng,
                        )?;
                        if any_needs_logits {
                            logits.push(step_logits.copy()?);
                        }
                        d
                    }
                }
                #[cfg(not(feature = "cuda"))]
                {
                    let d =
                        sample_draft_rows(&step_logits, ctx.sequences, &mut contexts, &ctx.rng)?;
                    if any_needs_logits {
                        logits.push(step_logits.copy()?);
                    }
                    d
                }
            };
            for (i, draft) in drafts.iter().enumerate() {
                tokens[i].push(*draft);
            }
            if step + 1 == n_predict {
                break;
            }
            chain_context_lens_u32.clear();
            for len in &mut chain_context_lens {
                *len += 1;
                chain_context_lens_u32.push(u32::try_from(*len).map_err(candle_core::Error::wrap)?);
            }
            chain_positions = (chain_positions + 1.0)?;
            if let Some((step_logits, chain_hidden)) =
                host.mtp_try_step_graph(MtpStepGraphArgs {
                    seq_ids: ctx.seq_ids,
                    context_lens: &chain_context_lens_u32,
                    tokens: &drafts,
                    last_row_indices: None,
                    positions: &chain_positions,
                    target_hidden: hidden.chain(),
                    kv_cache: &kv_cache,
                    paged_meta,
                })?
            {
                next_step_logits = Some(step_logits);
                hidden = MtpDraftOutput {
                    logits_hidden: chain_hidden.clone(),
                    chain_hidden: Some(chain_hidden),
                };
            } else {
                let draft_tokens = Tensor::from_vec(drafts, (1, batch), device)?;
                hidden = Self::drafter_forward(
                    host,
                    DrafterRowBatch {
                        seq_ids: ctx.seq_ids,
                        context_lens: &chain_context_lens,
                        tokens: &draft_tokens,
                        positions: &chain_positions,
                        target_hidden: hidden.chain(),
                        kv_cache: &kv_cache,
                        paged_meta,
                    },
                )?;
            }
        }

        #[cfg(feature = "cuda")]
        if let Some(acc) = sparse_acc {
            let proposals = finish_cuda_mtp_sparse_proposals(tokens, acc, n_predict, device)?;
            return Ok(Some(SpeculativeProposalBatch::new(proposals)));
        }

        let proposals = if any_needs_logits {
            // [n_predict, batch, vocab] -> per sequence [n_predict, vocab]
            let logits = Tensor::stack(&logits, 1)?.contiguous()?;
            tokens
                .into_iter()
                .enumerate()
                .map(|(row, tokens)| {
                    if needs_logits[row] {
                        Ok(SpeculativeProposal::with_logits(tokens, logits.get(row)?))
                    } else {
                        Ok(SpeculativeProposal::new(tokens))
                    }
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            tokens
                .into_iter()
                .map(SpeculativeProposal::new)
                .collect::<Vec<_>>()
        };
        Ok(Some(SpeculativeProposalBatch::new(proposals)))
    }

    /// Catch the drafter up over a prompt chunk: every position gets (next token, target hidden),
    /// except the last prompt position whose next token is only known once sampled (bootstrap).
    pub(crate) fn prefill<H: BuiltinMtpHost + ?Sized>(
        &self,
        host: &H,
        ctx: SpeculativePrefillCtx<'_>,
    ) -> Result<()> {
        let SpeculativeKvCache::Paged {
            metadata: paged_meta,
            kv_cache,
        } = ctx.cache;
        let kv_cache = kv_cache
            .get(host.mtp_kv_layer_idx())
            .ok_or_else(|| candle_core::Error::msg("paged cache has no MTP layer"))?
            .clone();
        let Some(capture) = host.mtp_full_capture() else {
            return Ok(());
        };
        let device = host.mtp_device();
        let hidden = capture_hidden(&capture)?;
        let mrope_positions = capture_positions_mrope(&capture.positions, device)?;

        let mut prefill_seq_ids = Vec::new();
        let mut prefill_context_lens = Vec::new();
        let mut prefill_tokens = Vec::new();
        let mut pos_rows = Vec::new();
        let mut hidden_rows = Vec::new();
        let mut pending_tails = self
            .pending_prompt_tails
            .lock()
            .expect("mtp tails poisoned");
        for (i, seq_id) in ctx.seq_ids.iter().enumerate() {
            let batch_idx = ctx.batch_indices[i];
            let toks = ctx.tokens[i];
            let (start, end) = ctx.chunk_ranges[i];
            if end <= start || hidden.dim(1)? < end - start {
                candle_core::bail!(
                    "MTP prefill rows out of range: chunk=({start}, {end}), hidden rows={}",
                    hidden.dim(1)?
                );
            }
            let last = if ctx.is_final_prompt_chunk {
                let tail_row = end - 1 - start;
                pending_tails.insert(
                    *seq_id,
                    PendingPromptTail {
                        position: end - 1,
                        hidden: hidden
                            .narrow(0, batch_idx, 1)?
                            .narrow(1, tail_row, 1)?
                            .copy()?,
                        positions: mrope_positions
                            .narrow(1, batch_idx, 1)?
                            .narrow(2, tail_row, 1)?
                            .copy()?,
                    },
                );
                end - 1
            } else {
                end
            };
            if ctx.target_attention.is_some() {
                continue;
            }
            let count = last - start;
            if count == 0 {
                continue;
            }
            if toks.len() <= last {
                candle_core::bail!(
                    "MTP prefill tokens out of range: chunk=({start}, {end}), toks={}",
                    toks.len()
                );
            }
            for r in 0..count {
                let position = start + r;
                prefill_seq_ids.push(*seq_id);
                prefill_context_lens.push(position + 1);
                prefill_tokens.push(toks[position + 1]);
            }
            pos_rows.push(
                mrope_positions
                    .narrow(1, batch_idx, 1)?
                    .narrow(2, 0, count)?,
            );
            hidden_rows.push(hidden.narrow(0, batch_idx, 1)?.narrow(1, 0, count)?);
        }
        drop(pending_tails);
        if let Some(target) = ctx.target_attention {
            return Self::drafter_prefill_chunk(host, &ctx, target, &capture, &kv_cache);
        }
        if prefill_tokens.is_empty() {
            return Ok(());
        }
        let total_rows = prefill_tokens.len();
        let tokens = Tensor::from_vec(prefill_tokens, (1, total_rows), device)?;
        let positions = cat_or_single_contiguous(pos_rows, 2)?;
        let target_hidden = cat_or_single_contiguous(hidden_rows, 1)?;
        Self::drafter_prefill_rows(
            host,
            DrafterRowBatch {
                seq_ids: &prefill_seq_ids,
                context_lens: &prefill_context_lens,
                tokens: &tokens,
                positions: &positions,
                target_hidden: &target_hidden,
                kv_cache: &kv_cache,
                paged_meta,
            },
        )?;
        Ok(())
    }
}

fn active_prompt_tail(
    tail: Option<PendingPromptTail>,
    base_len: usize,
    count: usize,
    toks_len: usize,
) -> Option<PendingPromptTail> {
    tail.filter(|tail| {
        tail.position < base_len.saturating_sub(count) && tail.position + 1 < toks_len
    })
}

#[cfg(any(feature = "cuda", test))]
struct PaddedRefreshInputs<'a> {
    seq_ids: &'a [usize],
    base_lens: &'a [usize],
    target_rows: &'a [(usize, usize)],
    seq_tokens: &'a [&'a [u32]],
    tails: &'a [Option<PendingPromptTail>],
    hidden: &'a Tensor,
    mrope_positions: &'a Tensor,
    pad_width: usize,
    device: &'a Device,
    dtype: DType,
}

#[cfg(any(feature = "cuda", test))]
struct PaddedRefreshBatch {
    seq_ids: Vec<usize>,
    context_lens: Vec<u32>,
    tokens: Vec<u32>,
    last_row_indices: Vec<u32>,
    positions: Tensor,
    target_hidden: Tensor,
}

#[cfg(any(feature = "cuda", test))]
fn build_padded_refresh_batch(inputs: PaddedRefreshInputs<'_>) -> Result<PaddedRefreshBatch> {
    let batch = inputs.seq_ids.len();
    let total_padded = batch * inputs.pad_width;
    let mut seq_ids = Vec::with_capacity(total_padded);
    let mut context_lens = Vec::with_capacity(total_padded);
    let mut tokens = Vec::with_capacity(total_padded);
    let mut last_row_indices = Vec::with_capacity(batch);

    for i in 0..batch {
        let (_batch_idx, count) = inputs.target_rows[i];
        let base_len = inputs.base_lens[i];
        let toks = inputs.seq_tokens[i];
        let row_base = i * inputs.pad_width;
        let mut written = 0usize;
        if let Some(tail) = &inputs.tails[i] {
            seq_ids.push(inputs.seq_ids[i]);
            context_lens.push(u32::try_from(tail.position + 1).map_err(candle_core::Error::wrap)?);
            tokens.push(toks[tail.position + 1]);
            written += 1;
        }
        for r in 0..count {
            let position = base_len - count + r;
            seq_ids.push(inputs.seq_ids[i]);
            context_lens.push(u32::try_from(position + 1).map_err(candle_core::Error::wrap)?);
            tokens.push(toks[position + 1]);
            written += 1;
        }
        last_row_indices
            .push(u32::try_from(row_base + written - 1).map_err(candle_core::Error::wrap)?);
        for _ in written..inputs.pad_width {
            seq_ids.push(inputs.seq_ids[i]);
            context_lens.push(0);
            tokens.push(PLACEHOLDER_TOKEN);
        }
    }

    let hc_hidden = inputs.hidden.dim(2)?;
    let can_zero_copy = inputs.tails.iter().all(Option::is_none)
        && inputs.hidden.dims() == [batch, inputs.pad_width, hc_hidden]
        && inputs.hidden.dtype() == inputs.dtype
        && inputs.hidden.device().same_device(inputs.device)
        && inputs.hidden.is_contiguous()
        && inputs.mrope_positions.dims() == [MROPE_DIMS, batch, inputs.pad_width]
        && inputs.mrope_positions.is_contiguous()
        && inputs
            .target_rows
            .iter()
            .enumerate()
            .all(|(i, &(b_idx, count))| b_idx == i && count <= inputs.pad_width);

    let (positions, target_hidden) = if can_zero_copy {
        (
            inputs
                .mrope_positions
                .reshape((MROPE_DIMS, 1, total_padded))?,
            inputs.hidden.reshape((1, total_padded, hc_hidden))?,
        )
    } else {
        let mut pos_rows = Vec::with_capacity(2 * batch);
        let mut hidden_rows = Vec::with_capacity(2 * batch);
        for i in 0..batch {
            let (batch_idx, count) = inputs.target_rows[i];
            if inputs.tails[i].is_none()
                && inputs.hidden.dim(1)? >= inputs.pad_width
                && inputs.mrope_positions.dim(2)? >= inputs.pad_width
            {
                pos_rows.push(inputs.mrope_positions.narrow(1, batch_idx, 1)?.narrow(
                    2,
                    0,
                    inputs.pad_width,
                )?);
                hidden_rows.push(
                    inputs
                        .hidden
                        .narrow(0, batch_idx, 1)?
                        .narrow(1, 0, inputs.pad_width)?
                        .to_device(inputs.device)?
                        .to_dtype(inputs.dtype)?,
                );
                continue;
            }
            if let Some(tail) = &inputs.tails[i] {
                pos_rows.push(
                    tail.positions
                        .to_device(inputs.device)?
                        .to_dtype(DType::F32)?,
                );
                hidden_rows.push(
                    tail.hidden
                        .to_device(inputs.device)?
                        .to_dtype(inputs.dtype)?,
                );
            }
            pos_rows.push(
                inputs
                    .mrope_positions
                    .narrow(1, batch_idx, 1)?
                    .narrow(2, 0, count)?,
            );
            hidden_rows.push(
                inputs
                    .hidden
                    .narrow(0, batch_idx, 1)?
                    .narrow(1, 0, count)?
                    .to_device(inputs.device)?
                    .to_dtype(inputs.dtype)?,
            );
            let written = usize::from(inputs.tails[i].is_some()) + count;
            let pad = inputs.pad_width - written;
            if pad > 0 {
                pos_rows.push(Tensor::zeros(
                    (MROPE_DIMS, 1, pad),
                    DType::F32,
                    inputs.device,
                )?);
                hidden_rows.push(Tensor::zeros(
                    (1, pad, hc_hidden),
                    inputs.dtype,
                    inputs.device,
                )?);
            }
        }
        (
            cat_or_single_contiguous(pos_rows, 2)?,
            cat_or_single_contiguous(hidden_rows, 1)?,
        )
    };

    Ok(PaddedRefreshBatch {
        seq_ids,
        context_lens,
        tokens,
        last_row_indices,
        positions,
        target_hidden,
    })
}

pub(crate) fn capture_hidden(capture: &SpecCapture) -> Result<Tensor> {
    match capture.hidden.rank() {
        3 => Ok(capture.hidden.clone()),
        2 => capture.hidden.unsqueeze(1),
        rank => candle_core::bail!("unexpected MTP hidden rank {rank}"),
    }
}

fn cat_or_single_contiguous(mut rows: Vec<Tensor>, dim: usize) -> Result<Tensor> {
    if rows.len() == 1 {
        rows.pop().expect("rows checked non-empty").contiguous()
    } else {
        Tensor::cat(&rows, dim)?.contiguous()
    }
}

fn capture_positions_mrope(positions: &Tensor, device: &Device) -> Result<Tensor> {
    let positions = positions.to_device(device)?.to_dtype(DType::F32)?;
    match positions.rank() {
        3 => positions.contiguous(),
        2 => {
            let (b, s) = positions.dims2()?;
            positions
                .unsqueeze(0)?
                .broadcast_as((MROPE_DIMS, b, s))?
                .contiguous()
        }
        rank => candle_core::bail!("unexpected MTP position rank {rank}"),
    }
}

pub(crate) struct CaptureView {
    pub(crate) hidden: Tensor,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) mrope: Vec<Vec<Vec<u32>>>,
}

pub(crate) fn capture_view(capture: &SpecCapture) -> Result<CaptureView> {
    let hidden = capture_hidden(capture)?;
    let positions = capture.positions.to_dtype(candle_core::DType::U32)?;
    let mrope = match positions.rank() {
        3 => positions.to_vec3::<u32>()?,
        2 => {
            let positions = positions.to_vec2::<u32>()?;
            vec![positions.clone(), positions.clone(), positions]
        }
        rank => candle_core::bail!("unexpected MTP position rank {rank}"),
    };
    Ok(CaptureView { hidden, mrope })
}

#[cfg(any(feature = "cuda", test))]
struct RankedSparseRowArgs<'a> {
    values: &'a [f32],
    raw_ids: &'a [f32],
    vocab: usize,
    active_k: usize,
    inverse_temperature: f32,
    top_p: f32,
    min_p: f32,
    uniform: f32,
}

#[cfg(any(feature = "cuda", test))]
fn sample_ranked_sparse_row(args: RankedSparseRowArgs<'_>) -> Result<(u32, Vec<u32>, Vec<f32>)> {
    let width = args.values.len();
    if width == 0 || args.raw_ids.len() != width || args.active_k == 0 || args.active_k > width {
        candle_core::bail!(
            "invalid ranked sparse row dimensions: width={width}, raw_ids={}, active_k={}",
            args.raw_ids.len(),
            args.active_k
        );
    }
    let inv_t = f64::from(args.inverse_temperature);
    if !(inv_t > 0.0) || !inv_t.is_finite() {
        candle_core::bail!(
            "invalid MTP sparse inverse temperature {}",
            args.inverse_temperature
        );
    }
    let mut ids = Vec::with_capacity(width);
    for &raw_id in args.raw_ids {
        if !raw_id.is_finite() || raw_id < 0.0 || raw_id.fract() != 0.0 {
            candle_core::bail!("invalid packed top-k token index {raw_id}");
        }
        let tok = raw_id as u32;
        if (tok as usize) >= args.vocab {
            candle_core::bail!(
                "packed top-k token index {tok} exceeds vocab {}",
                args.vocab
            );
        }
        ids.push(tok);
    }

    let mut probs = vec![0.0f32; width];
    let top_val = args.values[0];
    if !top_val.is_finite() {
        probs[0] = 1.0;
        return Ok((ids[0], ids, probs));
    }

    let max_s = f64::from(top_val) * inv_t;
    let mut weights = vec![0.0f64; args.active_k];
    let mut sum = 0.0f64;
    for (rank, &val) in args.values[..args.active_k].iter().enumerate() {
        if val.is_finite() {
            let w = (f64::from(val) * inv_t - max_s).exp();
            if w > 0.0 && w.is_finite() {
                weights[rank] = w;
                sum += w;
            }
        }
    }
    if !(sum > 0.0) || !sum.is_finite() {
        probs[0] = 1.0;
        return Ok((ids[0], ids, probs));
    }

    if args.top_p > 0.0 && args.top_p < 1.0 {
        let cutoff = f64::from(args.top_p) * sum;
        let mut cum = 0.0f64;
        for (rank, w) in weights.iter_mut().enumerate() {
            if rank > 0 && cum >= cutoff {
                *w = 0.0;
            } else {
                cum += *w;
            }
        }
    }
    if args.min_p > 0.0 && args.min_p < 1.0 {
        let floor = weights[0] * f64::from(args.min_p);
        for w in weights.iter_mut().skip(1) {
            if *w <= floor {
                *w = 0.0;
            }
        }
    }

    let kept_sum: f64 = weights.iter().sum();
    if !(kept_sum > 0.0) || !kept_sum.is_finite() {
        probs[0] = 1.0;
        return Ok((ids[0], ids, probs));
    }
    let mut f32_sum = 0.0f32;
    for (rank, &w) in weights.iter().enumerate() {
        if w > 0.0 {
            let p = (w / kept_sum) as f32;
            if p > 0.0 && p.is_finite() {
                probs[rank] = p;
                f32_sum += p;
            }
        }
    }
    if !(f32_sum > 0.0) || !f32_sum.is_finite() {
        probs.fill(0.0);
        probs[0] = 1.0;
        return Ok((ids[0], ids, probs));
    }
    for p in &mut probs[..args.active_k] {
        *p /= f32_sum;
    }

    let total_f32: f32 = probs[..args.active_k].iter().sum();
    let target = args.uniform.clamp(0.0, MAX_SPARSE_SAMPLE_UNIFORM) * total_f32;
    let mut cum = 0.0f32;
    let mut chosen_slot = 0usize;
    for (rank, &p) in probs[..args.active_k].iter().enumerate() {
        if p <= 0.0 {
            continue;
        }
        chosen_slot = rank;
        cum += p;
        if cum > target {
            break;
        }
    }
    Ok((ids[chosen_slot], ids, probs))
}

#[cfg(feature = "cuda")]
#[derive(Clone, Copy)]
enum CudaMtpRowPlan {
    Greedy,
    Sparse(crate::sampler::CudaSpeculativeSamplingPlan),
}

#[cfg(feature = "cuda")]
struct CudaMtpSparseAccumulator {
    plans: Vec<CudaMtpRowPlan>,
    sparse_slot_of_row: Vec<Option<usize>>,
    cand_ids: Vec<Vec<u32>>,
    cand_probs: Vec<Vec<f32>>,
    q_width: usize,
    vocab: usize,
}

#[cfg(feature = "cuda")]
fn resolve_cuda_mtp_row_plans(
    sequences: &[&crate::sequence::Sequence],
) -> Option<Vec<CudaMtpRowPlan>> {
    use crate::speculative::verifier::{can_greedy_device_verify, sparse_rejection_plan};

    let mut plans = Vec::with_capacity(sequences.len());
    let mut has_sparse = false;
    for &seq in sequences {
        if can_greedy_device_verify(seq) {
            plans.push(CudaMtpRowPlan::Greedy);
        } else if let Some(plan) = sparse_rejection_plan(seq) {
            has_sparse = true;
            plans.push(CudaMtpRowPlan::Sparse(plan));
        } else {
            return None;
        }
    }
    has_sparse.then_some(plans)
}

#[cfg(feature = "cuda")]
fn init_cuda_mtp_sparse_accumulator(
    step_logits: &Tensor,
    plans: &[CudaMtpRowPlan],
    batch: usize,
    n_predict: usize,
) -> Result<Option<CudaMtpSparseAccumulator>> {
    use crate::cuda::speculative_rejection::SPARSE_REJECTION_MAX_Q_WIDTH;
    use crate::ops::cuda_topk_ranked_packed_max_k;

    if !step_logits.device().is_cuda()
        || !matches!(step_logits.dtype(), DType::BF16 | DType::F16 | DType::F32)
    {
        return Ok(None);
    }
    let (rows, vocab) = step_logits.dims2()?;
    if rows != batch {
        return Ok(None);
    }
    let Some(max_ranked_k) = cuda_topk_ranked_packed_max_k(vocab) else {
        return Ok(None);
    };
    let cap_k = max_ranked_k.min(SPARSE_REJECTION_MAX_Q_WIDTH);
    if cap_k == 0 {
        return Ok(None);
    }
    let mut q_width = 0usize;
    let mut sparse_slot_of_row = Vec::with_capacity(batch);
    let mut n_sparse = 0usize;
    for &plan in plans {
        match plan {
            CudaMtpRowPlan::Greedy => sparse_slot_of_row.push(None),
            CudaMtpRowPlan::Sparse(sp) => {
                let row_k = if sp.top_k > 0 {
                    if sp.top_k > cap_k {
                        return Ok(None);
                    }
                    sp.top_k
                } else {
                    DEFAULT_CATEGORICAL_SPARSE_WIDTH.min(cap_k)
                };
                q_width = q_width.max(row_k);
                sparse_slot_of_row.push(Some(n_sparse));
                n_sparse += 1;
            }
        }
    }
    if n_sparse == 0 || q_width == 0 {
        return Ok(None);
    }
    let per_seq_elems = n_predict * q_width;
    Ok(Some(CudaMtpSparseAccumulator {
        plans: plans.to_vec(),
        sparse_slot_of_row,
        cand_ids: vec![Vec::with_capacity(per_seq_elems); n_sparse],
        cand_probs: vec![Vec::with_capacity(per_seq_elems); n_sparse],
        q_width,
        vocab,
    }))
}

#[cfg(feature = "cuda")]
fn sample_cuda_mtp_sparse_step(
    step_logits: &Tensor,
    sequences: &[&crate::sequence::Sequence],
    rng: &std::sync::Arc<Mutex<rand_isaac::Isaac64Rng>>,
    acc: &mut CudaMtpSparseAccumulator,
    workspace: &mut Option<crate::ops::CudaRankedTopKPackedWorkspace>,
) -> Result<Vec<u32>> {
    use rand::Rng;

    let ranked = crate::ops::cuda_topk_ranked_packed_batched_with_workspace(
        &step_logits.contiguous()?,
        acc.q_width,
        workspace,
    )?;
    let packed_rows = ranked.packed.to_vec2::<f32>()?;
    let batch = sequences.len();
    if packed_rows.len() != batch {
        candle_core::bail!(
            "CUDA MTP ranked top-k returned {} rows for batch {batch}",
            packed_rows.len()
        );
    }
    let mut drafts = Vec::with_capacity(batch);
    let q_width = acc.q_width;
    for row_idx in 0..batch {
        let packed = &packed_rows[row_idx];
        if packed.len() != 2 * q_width {
            candle_core::bail!(
                "CUDA MTP ranked top-k row width {}, expected {}",
                packed.len(),
                2 * q_width
            );
        }
        let (values, raw_ids) = packed.split_at(q_width);
        match acc.plans[row_idx] {
            CudaMtpRowPlan::Greedy => {
                let raw_top = raw_ids[0];
                if !raw_top.is_finite()
                    || raw_top < 0.0
                    || raw_top.fract() != 0.0
                    || (raw_top as usize) >= acc.vocab
                {
                    candle_core::bail!("invalid greedy packed top-k token index {raw_top}");
                }
                drafts.push(raw_top as u32);
            }
            CudaMtpRowPlan::Sparse(plan) => {
                let seq_rng = sequences[row_idx].sampling_rng(rng);
                let uniform = seq_rng
                    .lock()
                    .expect("could not lock sequence sampling rng")
                    .random::<f32>();
                let active_k = if plan.top_k > 0 {
                    plan.top_k.min(q_width)
                } else {
                    q_width
                };
                let (draft, ids, probs) = sample_ranked_sparse_row(RankedSparseRowArgs {
                    values,
                    raw_ids,
                    vocab: acc.vocab,
                    active_k,
                    inverse_temperature: plan.inverse_temperature,
                    top_p: plan.top_p,
                    min_p: plan.min_p,
                    uniform,
                })?;
                let slot = acc.sparse_slot_of_row[row_idx]
                    .expect("sparse plan row missing sparse accumulator slot");
                acc.cand_ids[slot].extend_from_slice(&ids);
                acc.cand_probs[slot].extend_from_slice(&probs);
                drafts.push(draft);
            }
        }
    }
    Ok(drafts)
}

#[cfg(feature = "cuda")]
fn finish_cuda_mtp_sparse_proposals(
    tokens: Vec<Vec<u32>>,
    acc: CudaMtpSparseAccumulator,
    n_predict: usize,
    device: &Device,
) -> Result<Vec<SpeculativeProposal>> {
    let n_sparse = acc.cand_ids.len();
    let flat_ids: Vec<u32> = acc.cand_ids.into_iter().flatten().collect();
    let flat_probs: Vec<f32> = acc.cand_probs.into_iter().flatten().collect();
    let all_ids = Tensor::from_vec(flat_ids, (n_sparse, n_predict, acc.q_width), device)?;
    let all_probs = Tensor::from_vec(flat_probs, (n_sparse, n_predict, acc.q_width), device)?;
    tokens
        .into_iter()
        .enumerate()
        .map(|(row_idx, row_tokens)| {
            if let Some(slot) = acc.sparse_slot_of_row[row_idx] {
                SpeculativeProposal::with_sparse_probs(
                    row_tokens,
                    all_ids.get(slot)?,
                    all_probs.get(slot)?,
                )
            } else {
                Ok(SpeculativeProposal::new(row_tokens))
            }
        })
        .collect()
}

#[cfg(feature = "cuda")]
struct ChainSparseSampling {
    q_width: usize,
    is_sparse_row: Vec<bool>,
    row_params: Vec<f32>,
    uniforms: Vec<f32>,
}

#[cfg(feature = "cuda")]
fn prepare_chain_sparse_sampling(
    plans: &[CudaMtpRowPlan],
    sequences: &[&crate::sequence::Sequence],
    rng: &std::sync::Arc<Mutex<rand_isaac::Isaac64Rng>>,
    n_predict: usize,
) -> Option<ChainSparseSampling> {
    use rand::Rng;

    let batch = plans.len();
    if batch == 0 || sequences.len() != batch {
        return None;
    }
    let mut q_width = 0usize;
    let mut is_sparse_row = Vec::with_capacity(batch);
    for &plan in plans {
        match plan {
            CudaMtpRowPlan::Greedy => is_sparse_row.push(false),
            CudaMtpRowPlan::Sparse(sp) => {
                if !sp.inverse_temperature.is_finite() || sp.inverse_temperature <= 0.0 {
                    return None;
                }
                let row_k = if sp.top_k > 0 {
                    if sp.top_k > MAX_CHAIN_SPARSE_WIDTH {
                        return None;
                    }
                    sp.top_k
                } else {
                    DEFAULT_CATEGORICAL_SPARSE_WIDTH.min(MAX_CHAIN_SPARSE_WIDTH)
                };
                q_width = q_width.max(row_k);
                is_sparse_row.push(true);
            }
        }
    }
    if q_width == 0 {
        return None;
    }

    let mut row_params = Vec::with_capacity(batch * CHAIN_ROW_PARAM_STRIDE);
    for &plan in plans {
        match plan {
            CudaMtpRowPlan::Greedy => {
                row_params.extend_from_slice(&[1.0, 1.0, 1.0, 0.0]);
            }
            CudaMtpRowPlan::Sparse(sp) => {
                let active_k = if sp.top_k > 0 {
                    sp.top_k.min(q_width)
                } else {
                    q_width
                };
                row_params.extend_from_slice(&[
                    active_k as f32,
                    sp.inverse_temperature,
                    sp.top_p,
                    sp.min_p,
                ]);
            }
        }
    }

    let mut uniforms = Vec::with_capacity(n_predict * batch);
    for _step in 0..n_predict {
        for (row_idx, &sparse) in is_sparse_row.iter().enumerate() {
            if sparse {
                let seq_rng = sequences[row_idx].sampling_rng(rng);
                let draw = seq_rng
                    .lock()
                    .expect("could not lock sequence sampling rng")
                    .random::<f32>();
                uniforms.push(draw);
            } else {
                uniforms.push(0.0);
            }
        }
    }

    Some(ChainSparseSampling {
        q_width,
        is_sparse_row,
        row_params,
        uniforms,
    })
}

#[cfg(feature = "cuda")]
fn finish_chain_proposals(
    out: MtpChainProposeOut,
    sparse_plan: Option<&ChainSparseSampling>,
) -> Result<Vec<SpeculativeProposal>> {
    let batch = out.tokens.dim(0)?;
    match (out.sparse, sparse_plan) {
        (Some((cand_ids, cand_probs)), Some(plan)) => (0..batch)
            .map(|row_idx| {
                let row_tokens = out.tokens.get(row_idx)?;
                if plan.is_sparse_row[row_idx] {
                    SpeculativeProposal::with_device_sparse_probs(
                        row_tokens,
                        cand_ids.get(row_idx)?,
                        cand_probs.get(row_idx)?,
                    )
                } else {
                    SpeculativeProposal::from_device(row_tokens)
                }
            })
            .collect(),
        (None, None) => (0..batch)
            .map(|row_idx| SpeculativeProposal::from_device(out.tokens.get(row_idx)?))
            .collect(),
        _ => candle_core::bail!("MTP chain proposal output mismatched sampling mode"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_replay_rejects_interior_blocks_with_different_shifted_tokens() {
        let cached = [0, 1, 2, 3, 4, 5, 6, 7, 8];
        let next = [0, 1, 2, 3, 9, 5, 6, 7, 8];
        let lookahead = BUILTIN_MTP_PREFIX_REPLAY.block_hash_lookahead();
        assert_eq!(lookahead, 1);
        let hashes_cached = crate::paged_attention::block_hash::compute_block_hashes_with_lookahead(
            &cached,
            4,
            &[],
            &[],
            lookahead,
        );
        let hashes_next = crate::paged_attention::block_hash::compute_block_hashes_with_lookahead(
            &next,
            4,
            &[],
            &[],
            lookahead,
        );
        assert_ne!(hashes_cached[0], hashes_next[0]);

        let target_cached_tokens = 8;
        assert_eq!(
            crate::speculative::target::clamp_speculative_prefix_cache_hit(
                target_cached_tokens,
                4,
                BUILTIN_MTP_PREFIX_REPLAY,
            ),
            8
        );
        assert_eq!(
            crate::speculative::target::clamp_speculative_prefix_cache_hit(
                target_cached_tokens,
                4,
                SpeculativePrefixReplay::Full,
            ),
            0
        );
    }

    #[test]
    fn interleaved_batches_preserve_pending_prompt_tails() -> Result<()> {
        let proposer = BuiltinMtpProposer::default();
        for seq_id in [1, 2, 3] {
            proposer.pending_prompt_tails.lock().unwrap().insert(
                seq_id,
                PendingPromptTail {
                    position: seq_id,
                    hidden: Tensor::zeros((1, 1, 1), DType::F32, &Device::Cpu)?,
                    positions: Tensor::zeros((MROPE_DIMS, 1, 1), DType::F32, &Device::Cpu)?,
                },
            );
        }
        let first = proposer.take_prompt_tails(&[1]);
        assert_eq!(first[0].as_ref().unwrap().position, 1);
        proposer.release_sequences(&[3]);
        let second = proposer.take_prompt_tails(&[2, 3]);
        assert_eq!(second[0].as_ref().unwrap().position, 2);
        assert!(second[1].is_none());
        assert!(proposer
            .take_prompt_tails(&[1, 2])
            .iter()
            .all(Option::is_none));
        Ok(())
    }

    #[test]
    fn mtp_prefill_kv_only_skips_full_forward_when_overridden() -> Result<()> {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountingHost {
            forward_calls: AtomicUsize,
            kv_only_calls: AtomicUsize,
        }

        impl BuiltinMtpHost for CountingHost {
            fn mtp_device(&self) -> &Device {
                &Device::Cpu
            }

            fn mtp_dtype(&self) -> DType {
                DType::F32
            }

            fn mtp_kv_layer_idx(&self) -> usize {
                0
            }

            fn mtp_embed_tokens(&self, tokens: &Tensor) -> Result<Tensor> {
                let (b, s) = tokens.dims2()?;
                Tensor::zeros((b, s, 4), DType::F32, &Device::Cpu)
            }

            fn mtp_forward(
                &self,
                input_embeds: &Tensor,
                _target_hidden: &Tensor,
                _positions: &Tensor,
                _attention: MtpAttentionInputs<'_>,
            ) -> Result<MtpDraftOutput> {
                self.forward_calls.fetch_add(1, Ordering::Relaxed);
                Ok(MtpDraftOutput {
                    logits_hidden: input_embeds.clone(),
                    chain_hidden: None,
                })
            }

            fn mtp_prefill_kv_only(
                &self,
                _input_embeds: &Tensor,
                _target_hidden: &Tensor,
                _positions: &Tensor,
                _attention: MtpAttentionInputs<'_>,
            ) -> Result<()> {
                self.kv_only_calls.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }

            fn mtp_draft_logits(&self, hidden: &Tensor) -> Result<Tensor> {
                Ok(hidden.clone())
            }

            fn mtp_spec_capture(&self) -> Option<SpecCapture> {
                None
            }

            fn mtp_full_capture(&self) -> Option<SpecCapture> {
                None
            }
        }

        let host = CountingHost {
            forward_calls: AtomicUsize::new(0),
            kv_only_calls: AtomicUsize::new(0),
        };
        let embeds = Tensor::zeros((1, 4, 4), DType::F32, &Device::Cpu)?;
        let hidden = Tensor::zeros((1, 4, 16), DType::F32, &Device::Cpu)?;
        let positions = Tensor::zeros((MROPE_DIMS, 1, 4), DType::F32, &Device::Cpu)?;
        let kv = (
            Tensor::zeros((1, 4), DType::F32, &Device::Cpu)?,
            Tensor::zeros((1, 4), DType::F32, &Device::Cpu)?,
        );
        let metadata = PagedAttentionInputMetadata::dummy(&Device::Cpu)?;
        let flash_params = FlashParams::empty(false);
        host.mtp_prefill_kv_only(
            &embeds,
            &hidden,
            &positions,
            MtpAttentionInputs {
                kv_cache: kv,
                metadata: &metadata,
                attention_mask: &AttentionMask::None,
                flash_params: &flash_params,
                chunk_ranges: Some(&[(0, 4)]),
            },
        )?;
        assert_eq!(host.forward_calls.load(Ordering::Relaxed), 0);
        assert_eq!(host.kv_only_calls.load(Ordering::Relaxed), 1);
        Ok(())
    }

    #[test]
    fn asymmetric_multi_sequence_refresh_positions_and_logits_are_contiguous() -> Result<()> {
        let pos0 = Tensor::zeros((MROPE_DIMS, 2, 5), DType::F32, &Device::Cpu)?
            .narrow(1, 0, 1)?
            .narrow(2, 0, 4)?;
        let pos1 = Tensor::ones((MROPE_DIMS, 2, 5), DType::F32, &Device::Cpu)?
            .narrow(1, 1, 1)?
            .narrow(2, 0, 2)?;
        let refresh_positions = cat_or_single_contiguous(vec![pos0, pos1], 2)?;
        assert!(refresh_positions.is_contiguous());
        let last_idx = Tensor::from_vec(vec![3u32, 5u32], (2,), &Device::Cpu)?;
        let selected_pos = refresh_positions
            .contiguous()?
            .index_select(&last_idx, 2)?
            .contiguous()?;
        assert_eq!(selected_pos.dims(), &[MROPE_DIMS, 1, 2]);
        assert!(selected_pos.is_contiguous());

        let step_logits: Vec<Tensor> = (0..4)
            .map(|_| Tensor::zeros((2, 16), DType::F32, &Device::Cpu))
            .collect::<Result<Vec<_>>>()?;
        let stacked = Tensor::stack(&step_logits, 1)?.contiguous()?;
        assert_eq!(stacked.dims(), &[2, 4, 16]);
        for row in 0..2 {
            assert!(stacked.get(row)?.is_contiguous());
        }
        Ok(())
    }

    #[test]
    fn sample_ranked_sparse_row_applies_top_p_min_p_and_pads_tail() -> Result<()> {
        let values = [4.0f32, 3.5, 1.0, -5.0];
        let raw_ids = [10.0f32, 25.0, 42.0, 99.0];
        let (draft, ids, probs) = sample_ranked_sparse_row(RankedSparseRowArgs {
            values: &values,
            raw_ids: &raw_ids,
            vocab: 248_320,
            active_k: 3,
            inverse_temperature: 1.0,
            top_p: 0.90,
            min_p: 0.10,
            uniform: 0.80,
        })?;
        assert_eq!(ids, vec![10, 25, 42, 99]);
        assert_eq!(draft, 25);
        assert!(probs[0] > 0.0 && probs[1] > 0.0);
        assert_eq!(probs[2], 0.0);
        assert_eq!(probs[3], 0.0);
        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6, "sum={sum}");
        Ok(())
    }

    #[test]
    fn prompt_bootstrap_deduplicates_tail_while_post_decode_bootstrap_retains_it() -> Result<()> {
        let make_tail = |position| -> Result<PendingPromptTail> {
            Ok(PendingPromptTail {
                position,
                hidden: Tensor::zeros((1, 1, 4), DType::F32, &Device::Cpu)?,
                positions: Tensor::zeros((MROPE_DIMS, 1, 1), DType::F32, &Device::Cpu)?,
            })
        };
        assert!(active_prompt_tail(Some(make_tail(9)?), 10, 1, 11).is_none());
        let retained = active_prompt_tail(Some(make_tail(9)?), 11, 1, 12);
        assert_eq!(retained.expect("tail retained").position, 9);
        Ok(())
    }

    #[test]
    fn padded_refresh_batch_masks_unused_slots_and_tracks_last_rows() -> Result<()> {
        let hidden = Tensor::ones((2, 5, 4), DType::F32, &Device::Cpu)?;
        let mrope = Tensor::from_vec(
            (0..30).map(|v| v as f32).collect::<Vec<_>>(),
            (MROPE_DIMS, 2, 5),
            &Device::Cpu,
        )?;
        let toks0 = [10u32, 11, 12, 13, 14, 15];
        let toks1 = [20u32, 21, 22, 23, 24, 25, 26];
        let seq_tokens: [&[u32]; 2] = [&toks0, &toks1];
        let tails = [None, None];
        let padded = build_padded_refresh_batch(PaddedRefreshInputs {
            seq_ids: &[100, 200],
            base_lens: &[5, 6],
            target_rows: &[(0, 2), (1, 4)],
            seq_tokens: &seq_tokens,
            tails: &tails,
            hidden: &hidden,
            mrope_positions: &mrope,
            pad_width: 5,
            device: &Device::Cpu,
            dtype: DType::F32,
        })?;
        assert_eq!(
            padded.seq_ids,
            vec![100, 100, 100, 100, 100, 200, 200, 200, 200, 200]
        );
        assert_eq!(padded.context_lens, vec![4, 5, 0, 0, 0, 3, 4, 5, 6, 0]);
        assert_eq!(padded.tokens, vec![14, 15, 0, 0, 0, 23, 24, 25, 26, 0]);
        assert_eq!(padded.last_row_indices, vec![1, 8]);
        assert_eq!(padded.positions.dims(), &[MROPE_DIMS, 1, 10]);
        assert_eq!(padded.target_hidden.dims(), &[1, 10, 4]);
        Ok(())
    }
}
