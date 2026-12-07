use std::sync::OnceLock;

use anyhow::{bail, ensure, Context, Result};
use candle_core::Tensor;

use super::{
    super::{
        inputs::{
            derive_spec_uniform, RowSampleKind, RowSampleSpec, SPEC_ACCEPT_STREAM,
            SPEC_BONUS_STREAM, SPEC_DRAFT_STREAM,
        },
        options::{Glm5NextDecode, Glm5NextMicrobatches},
        pipeline::{sampled_logprobs, Glm5NextHfPipeline},
        stage_model::{Glm5NextSpecState, Glm5NextStageModel},
    },
    decide_stochastic_verify_slot, decide_verify_slot, exchange_tokens, microbatch_sample_specs,
    pad_wire_drafts, Glm5NextRunner, PassModel, Slot, SparseDraftProposal, SpecDrafts, StepOutput,
    StepRow, StochasticBatchVerifyArgs, TapInput, VerifyDecisionArgs, DRAFTS, GROW_AHEAD,
    MAX_BLOCK, MIN_MICROBATCH_DEPTH,
};
use crate::{
    models::glm5_next::{
        pld::{unpack_wire_drafts, PldMode, PldQuery, PldState},
        spec::{accept_prefix, TapPath, VerifyHead},
        spec_multi::{
            decode_tree_wire, encode_tree_wire, verify_tree_longest_path, MultiSlotSlice,
            SpecTreePlan, MAX_MULTI_SPEC_SLOTS, MAX_MULTI_VERIFY_ROWS, MAX_TREE_VERIFY_ROWS,
            MIN_TREE_SPEC_K, SPARSE_VERIFY_TOPK, TREE_WIRE_WORDS,
        },
        stage::{Glm5NextStageIn, Glm5NextStageOut},
        Glm5NextCache,
    },
    pipeline::sampling::finish_or_add_toks_to_seq,
    pipeline::MetadataMixin,
    pipeline_parallel::StageRuntime,
    prefix_cacher::PrefixCacheManagerV2,
    sequence::Sequence,
};

#[cfg(feature = "v100")]
use super::{
    super::stage_model::{ensure_contiguous_taps, tap_refs, HEAD_DTYPE},
    MAX_STOCHASTIC_UNIFORM,
};
#[cfg(feature = "v100")]
use crate::models::glm5_next::{
    drafter::{SampleDraftSpec, TAP_LAYERS},
    spec::Glm5NextVerifyGraphs,
    spec_multi::{
        compact_tap_rows, configured_spec_tree_mode, MultiDraftReq, MultiSparseVerifyArgs,
        MultiVerifyGraphArgs, SparseTopKVerifyOut, SparseVerifySlotSpec, SpecTreeMode,
    },
};

pub const THINK_GEAR_PROMOTE_EMA: f32 = 0.58;
pub const THINK_GEAR_DEMOTE_EMA: f32 = 0.45;
const THINK_GEAR_EMA_ALPHA: f32 = 0.40;
const THINK_GEAR_EMA_INIT: f32 = THINK_GEAR_PROMOTE_EMA;

pub(in crate::pipeline::glm5_next_hf) struct ThinkGearState {
    ema: f32,
    high_gear: bool,
    pld: Option<Box<PldState>>,
}

impl Default for ThinkGearState {
    fn default() -> Self {
        Self::new()
    }
}

impl ThinkGearState {
    pub(in crate::pipeline::glm5_next_hf) const fn new() -> Self {
        Self {
            ema: THINK_GEAR_EMA_INIT,
            high_gear: true,
            pld: None,
        }
    }

    pub(in crate::pipeline::glm5_next_hf) const fn is_high_gear(&self) -> bool {
        self.high_gear
    }

    #[cfg(test)]
    pub(in crate::pipeline::glm5_next_hf) const fn ema(&self) -> f32 {
        self.ema
    }

    pub(in crate::pipeline::glm5_next_hf) fn on_enter_think(&mut self) {
        self.ema = THINK_GEAR_EMA_INIT;
        self.high_gear = true;
    }

    pub(in crate::pipeline::glm5_next_hf) fn on_exit_think(&mut self) {
        self.ema = THINK_GEAR_EMA_INIT;
        self.high_gear = true;
    }

    pub(in crate::pipeline::glm5_next_hf) fn record_round(
        &mut self,
        in_think: bool,
        accepted: usize,
        proposed: usize,
    ) {
        if !in_think || proposed == 0 {
            return;
        }
        let acc = f32::from(u8::try_from(accepted.min(u8::MAX as usize)).unwrap_or(u8::MAX));
        let prop = f32::from(u8::try_from(proposed.min(u8::MAX as usize)).unwrap_or(u8::MAX));
        let ratio = (acc / prop).clamp(0.0, 1.0);
        self.ema = THINK_GEAR_EMA_ALPHA.mul_add(ratio, (1.0 - THINK_GEAR_EMA_ALPHA) * self.ema);
        if self.ema >= THINK_GEAR_PROMOTE_EMA {
            self.high_gear = true;
        } else if self.ema < THINK_GEAR_DEMOTE_EMA {
            self.high_gear = false;
        }
    }

    pub(in crate::pipeline::glm5_next_hf) fn record_pld_outcome(&mut self, accepted: usize) {
        if let Some(pld) = self.pld.as_mut() {
            pld.record_round_outcome(accepted);
        }
    }

    pub(in crate::pipeline::glm5_next_hf) fn cancel_pld(&mut self) {
        if let Some(pld) = self.pld.as_mut() {
            pld.cancel_pending();
        }
    }

    fn propose_pld(&mut self, query: PldQuery<'_>) -> Option<Vec<u32>> {
        self.pld
            .get_or_insert_with(|| Box::new(PldState::new()))
            .propose(query)
    }
}

enum PrefetchedSingleKind {
    Linear,
    Tree(SpecTreePlan),
}

pub(in crate::pipeline::glm5_next_hf) struct PrefetchedSingleSpec {
    pub(in crate::pipeline::glm5_next_hf) seq_id: usize,
    start: usize,
    verify_ids: Vec<u32>,
    kind: PrefetchedSingleKind,
    streams: Tensor,
    taps: Vec<Tensor>,
}

pub(super) struct HeldSingleSpec {
    start: usize,
    verify_ids: Vec<u32>,
    kind: PrefetchedSingleKind,
    streams: Tensor,
    taps: Vec<Tensor>,
}

pub(super) struct LinearSpecAheadCtx<'a> {
    pub(super) row: &'a StepRow,
    pub(super) next_start: usize,
    pub(super) emitted: &'a [u32],
    pub(super) next_k: usize,
    pub(super) stopped: bool,
    pub(super) graph: bool,
}

pub(super) struct LinearSpecSettleCtx<'a> {
    pub(super) row: &'a StepRow,
    pub(super) next_start: usize,
    pub(super) emitted: &'a [u32],
    pub(super) final_drafts: &'a [u32],
    pub(super) stopped: bool,
    pub(super) graph: bool,
}

struct TreeSpecAheadCtx<'a> {
    row: &'a StepRow,
    next_start: usize,
    emitted: &'a [u32],
    next_k: usize,
    stopped: bool,
    graph: bool,
}

struct TreeSpecSettleCtx<'a> {
    row: &'a StepRow,
    next_start: usize,
    emitted: &'a [u32],
    final_tree: Option<&'a SpecTreePlan>,
    stopped: bool,
    graph: bool,
}

#[cfg_attr(not(feature = "v100"), allow(dead_code))]
pub(super) struct SingleSparseVerifyCtx<'a> {
    pub(super) seq_id: usize,
    pub(super) start: usize,
    pub(super) verify_ids: &'a [u32],
    pub(super) sample: RowSampleSpec,
    pub(super) graph: bool,
}

#[cfg_attr(not(feature = "v100"), allow(dead_code))]
fn sample_to_sparse_topk_params(sample: RowSampleSpec) -> Option<(f32, u32, f32, f32)> {
    match sample.kind {
        RowSampleKind::Greedy => Some((1.0, 1, 1.0, 0.0)),
        RowSampleKind::TopK {
            inv_temp_bits,
            top_k,
            top_p_bits,
            min_p_bits,
        } if (1..=SPARSE_VERIFY_TOPK as u32).contains(&top_k) => Some((
            f32::from_bits(inv_temp_bits),
            top_k,
            f32::from_bits(top_p_bits),
            f32::from_bits(min_p_bits),
        )),
        _ => None,
    }
}

#[cfg_attr(not(feature = "v100"), allow(dead_code))]
fn sparse_proposal_views(
    sparse: Option<&SparseDraftProposal>,
    k_eff: usize,
) -> (Option<&[u32]>, Option<&[f32]>, usize) {
    let Some(sp) = sparse else {
        return (None, None, 0);
    };
    if k_eff == 0 || sp.width == 0 || sp.drafts < k_eff {
        return (None, None, 0);
    }
    let elems = k_eff * sp.width;
    if sp.token_ids.len() < elems || sp.probs.len() < elems {
        return (None, None, 0);
    }
    (
        Some(&sp.token_ids[..elems]),
        Some(&sp.probs[..elems]),
        sp.width,
    )
}

#[cfg_attr(not(feature = "v100"), allow(dead_code))]
pub struct MultiVerifyPass<'a, 'c, 's, C, S> {
    pub slices: &'a [MultiSlotSlice],
    pub caches: &'a mut [&'c mut C],
    pub specs: &'a mut [&'s mut S],
    pub input: Glm5NextStageIn<'a>,
    pub head: VerifyHead,
    pub graph: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MultiProposeItem {
    pub offset: usize,
    pub len: usize,
    pub first_pos: usize,
    pub last_pos: usize,
    pub anchor: u32,
    pub max_drafts: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MultiSampledProposeItem {
    pub item: MultiProposeItem,
    pub sample: RowSampleSpec,
    pub uniforms: [f32; DRAFTS],
}

impl Glm5NextHfPipeline {
    pub(in crate::pipeline::glm5_next_hf) async fn sample_exchanged_multi(
        &self,
        seqs: &mut [&mut Sequence],
        per_seq: Vec<Vec<u32>>,
        prefix_cacher: &mut PrefixCacheManagerV2,
        disable_eos_stop: bool,
    ) -> candle_core::Result<()> {
        if per_seq.len() != seqs.len() {
            candle_core::bail!(
                "exchanged {} speculative token lists for {} sequences",
                per_seq.len(),
                seqs.len()
            );
        }
        let metadata = self.get_metadata();
        for (tokens, seq) in std::iter::zip(per_seq, seqs.iter_mut()) {
            if tokens.is_empty() {
                candle_core::bail!("exchanged multi-slot speculative step returned zero tokens");
            }
            for token in tokens {
                if seq.is_finished_paged_attn() {
                    break;
                }
                let eos_tok = seq.effective_eos_tokens(&metadata.eos_tok, disable_eos_stop);
                finish_or_add_toks_to_seq(
                    self,
                    prefix_cacher,
                    seq,
                    sampled_logprobs(token),
                    eos_tok,
                    true,
                )
                .await?;
            }
        }
        Ok(())
    }
}

impl Glm5NextStageModel {
    pub(in crate::pipeline::glm5_next_hf) fn supports_multi_spec_impl(&self) -> bool {
        #[cfg(feature = "v100")]
        {
            self.dflash_enabled
        }
        #[cfg(not(feature = "v100"))]
        {
            false
        }
    }

    pub(in crate::pipeline::glm5_next_hf) fn supports_tree_spec_impl(&self) -> bool {
        #[cfg(feature = "v100")]
        {
            self.dflash_enabled
                && self.model.tp_plan().dcp_size == 1
                && configured_spec_tree_mode() == SpecTreeMode::Auto
        }
        #[cfg(not(feature = "v100"))]
        {
            false
        }
    }

    pub(in crate::pipeline::glm5_next_hf) fn forward_multi_verify_head_impl(
        &self,
        pass: MultiVerifyPass<'_, '_, '_, Glm5NextCache, Glm5NextSpecState>,
    ) -> Result<(Glm5NextStageOut, Vec<Tensor>)> {
        #[cfg(feature = "v100")]
        {
            let MultiVerifyPass {
                slices,
                caches,
                specs,
                input,
                head,
                graph,
            } = pass;
            ensure!(
                caches.len() == specs.len(),
                "multi-slot verify got {} caches and {} spec states",
                caches.len(),
                specs.len()
            );
            if graph {
                let mut vg_refs: Vec<&mut Glm5NextVerifyGraphs> = Vec::with_capacity(specs.len());
                for spec in specs.iter_mut() {
                    let cuda = (&mut **spec).cuda_mut()?;
                    vg_refs.push(&mut cuda.verify_graphs);
                }
                return Ok(self
                    .model
                    .forward_stage_multi_verify_graph(MultiVerifyGraphArgs {
                        input,
                        slices,
                        caches,
                        verify_graphs: &mut vg_refs,
                        taps_of: &self.tap_layers,
                        head,
                    })?);
            }
            for (cache, spec) in caches.iter_mut().zip(specs.iter_mut()) {
                let cuda = (&mut **spec).cuda_mut()?;
                self.model
                    .sync_verify_past(&mut **cache, &cuda.verify_graphs)?;
            }
            return Ok(self.model.forward_stage_multi_verify(
                input,
                slices,
                caches,
                &self.tap_layers,
                head,
            )?);
        }
        #[cfg(not(feature = "v100"))]
        {
            let _ = pass;
            bail!("multi-slot verify forwards need the v100 build")
        }
    }

    pub(in crate::pipeline::glm5_next_hf) fn propose_multi_sampled_drafts_impl(
        &self,
        specs: &mut [&mut Glm5NextSpecState],
        front_taps: &[Tensor],
        own_taps: &[Tensor],
        items: &[MultiSampledProposeItem],
    ) -> Result<Vec<(Vec<u32>, Option<SparseDraftProposal>)>> {
        #[cfg(feature = "v100")]
        {
            ensure!(
                specs.len() == items.len(),
                "propose_multi_sampled_drafts got {} specs for {} items",
                specs.len(),
                items.len()
            );
            if items.is_empty() {
                return Ok(Vec::new());
            }
            if items.iter().all(|it| it.sample.is_greedy()) {
                let plain: Vec<MultiProposeItem> = items.iter().map(|it| it.item).collect();
                return Ok(self
                    .propose_multi_drafts_impl(specs, front_taps, own_taps, &plain)?
                    .into_iter()
                    .map(|d| (d, None))
                    .collect());
            }
            let Some(loaded) = &self.draft else {
                bail!("only the head stage holds the DFlash2 drafter");
            };
            let tap_view = TapInput {
                front: front_taps,
                own: own_taps,
                offset: 0,
                len: 0,
                first_pos: 0,
            };
            let owned = ensure_contiguous_taps(&tap_view)?;
            let refs = tap_refs(&tap_view, &owned);
            let anchors: Vec<u32> = items.iter().map(|it| it.item.anchor).collect();
            let all_anchor_embeds = loaded.embedding.rows(&anchors)?;
            let mask_embed = loaded.embedding.mask_embed();
            let mut reqs = Vec::with_capacity(items.len());
            let mut sampled = Vec::with_capacity(items.len());
            for (idx, (spec, s_item)) in specs.iter_mut().zip(items.iter()).enumerate() {
                let item = s_item.item;
                let k = item.max_drafts.clamp(1, DRAFTS);
                let cuda = (&mut **spec).cuda_mut()?;
                let state = Self::ensure_drafter_state(loaded, cuda, item.first_pos)?;
                let anchor_embed = all_anchor_embeds.narrow(0, idx, 1)?.contiguous()?;
                let draft_spec = s_item.sample.to_draft_spec().unwrap_or(SampleDraftSpec {
                    inverse_temperature: 1.0,
                    top_k: 1,
                    top_p: 1.0,
                    min_p: 0.0,
                });
                reqs.push(MultiDraftReq {
                    state,
                    tap_offset: item.offset,
                    tap_len: item.len,
                    first_pos: item.first_pos,
                    anchor: item.anchor,
                    anchor_embed,
                    count: k,
                });
                sampled.push((draft_spec, s_item.uniforms));
            }
            let out_rounds = loaded.drafter.propose_multi_sampled_rounds_with(
                &mut reqs,
                &sampled,
                &refs,
                mask_embed,
                |h| Ok(self.model.head_candidates(h)?),
            )?;
            for (req, s_item) in reqs.iter().zip(items.iter()) {
                ensure!(
                    req.state.next_pos() == s_item.item.last_pos + 1,
                    "drafter context ends at {}, expected {}",
                    req.state.next_pos(),
                    s_item.item.last_pos + 1
                );
            }
            let mut out = Vec::with_capacity(out_rounds.len());
            for (sd, s_item) in out_rounds.into_iter().zip(items.iter()) {
                let k = sd.drafts.len();
                let sparse = (!s_item.sample.is_greedy()).then_some(SparseDraftProposal {
                    token_ids: sd.cand_ids,
                    probs: sd.cand_probs,
                    drafts: k,
                    width: sd.width,
                });
                out.push((sd.drafts, sparse));
            }
            if loaded.draft_sync_comm.is_some() {
                let total_words: usize = out
                    .iter()
                    .map(|(d, sp)| {
                        d.len() + sp.as_ref().map_or(0, |s| s.token_ids.len() + s.probs.len())
                    })
                    .sum();
                let mut words = Vec::with_capacity(total_words);
                for (d, sp) in &out {
                    words.extend_from_slice(d);
                    if let Some(s) = sp {
                        words.extend_from_slice(&s.token_ids);
                        words.extend(s.probs.iter().map(|p| p.to_bits()));
                    }
                }
                self.sync_u32_across_islands(&mut words)?;
                let mut off = 0usize;
                for (d, sp) in &mut out {
                    let n_d = d.len();
                    d.copy_from_slice(&words[off..off + n_d]);
                    off += n_d;
                    if let Some(s) = sp {
                        let n_t = s.token_ids.len();
                        s.token_ids.copy_from_slice(&words[off..off + n_t]);
                        off += n_t;
                        let n_p = s.probs.len();
                        for (dst, &bits) in s.probs.iter_mut().zip(&words[off..off + n_p]) {
                            *dst = f32::from_bits(bits);
                        }
                        off += n_p;
                    }
                }
            }
            return Ok(out);
        }
        #[cfg(not(feature = "v100"))]
        {
            let _ = (specs, front_taps, own_taps, items);
            bail!("multi-slot sampled drafter proposals need the v100 build")
        }
    }

    pub(in crate::pipeline::glm5_next_hf) fn propose_multi_drafts_impl(
        &self,
        specs: &mut [&mut Glm5NextSpecState],
        front_taps: &[Tensor],
        own_taps: &[Tensor],
        items: &[MultiProposeItem],
    ) -> Result<Vec<Vec<u32>>> {
        #[cfg(feature = "v100")]
        {
            ensure!(
                specs.len() == items.len(),
                "propose_multi_drafts got {} specs for {} items",
                specs.len(),
                items.len()
            );
            if items.is_empty() {
                return Ok(Vec::new());
            }
            let Some(loaded) = &self.draft else {
                bail!("only the head stage holds the DFlash2 drafter");
            };
            let tap_view = TapInput {
                front: front_taps,
                own: own_taps,
                offset: 0,
                len: 0,
                first_pos: 0,
            };
            let owned = ensure_contiguous_taps(&tap_view)?;
            let refs = tap_refs(&tap_view, &owned);
            let anchors: Vec<u32> = items.iter().map(|it| it.anchor).collect();
            let all_anchor_embeds = loaded.embedding.rows(&anchors)?;
            let mask_embed = loaded.embedding.mask_embed();
            let mut reqs = Vec::with_capacity(items.len());
            for (idx, (spec, item)) in specs.iter_mut().zip(items.iter()).enumerate() {
                let k = item.max_drafts.clamp(1, DRAFTS);
                let cuda = (&mut **spec).cuda_mut()?;
                let state = Self::ensure_drafter_state(loaded, cuda, item.first_pos)?;
                let anchor_embed = all_anchor_embeds.narrow(0, idx, 1)?.contiguous()?;
                reqs.push(MultiDraftReq {
                    state,
                    tap_offset: item.offset,
                    tap_len: item.len,
                    first_pos: item.first_pos,
                    anchor: item.anchor,
                    anchor_embed,
                    count: k,
                });
            }
            let mut drafts =
                loaded
                    .drafter
                    .propose_multi_rounds_with(&mut reqs, &refs, mask_embed, |h| {
                        Ok(self.model.head_candidates(h)?)
                    })?;
            for (req, item) in reqs.iter().zip(items.iter()) {
                ensure!(
                    req.state.next_pos() == item.last_pos + 1,
                    "drafter context ends at {}, expected {}",
                    req.state.next_pos(),
                    item.last_pos + 1
                );
            }
            if loaded.draft_sync_comm.is_some() {
                let total_words: usize = drafts.iter().map(Vec::len).sum();
                let mut words = Vec::with_capacity(total_words);
                for d in &drafts {
                    words.extend_from_slice(d);
                }
                self.sync_u32_across_islands(&mut words)?;
                let mut off = 0usize;
                for d in &mut drafts {
                    let len = d.len();
                    d.copy_from_slice(&words[off..off + len]);
                    off += len;
                }
            }
            return Ok(drafts);
        }
        #[cfg(not(feature = "v100"))]
        {
            let _ = (specs, front_taps, own_taps, items);
            bail!("multi-slot drafter proposals need the v100 build")
        }
    }

    pub(in crate::pipeline::glm5_next_hf) fn forward_tree_verify_graph_impl(
        &self,
        cache: &mut Glm5NextCache,
        spec: &mut Glm5NextSpecState,
        plan: &SpecTreePlan,
        input: Glm5NextStageIn<'_>,
        graph: bool,
    ) -> Result<(Glm5NextStageOut, Vec<Tensor>)> {
        #[cfg(feature = "v100")]
        {
            let cuda = spec.cuda_mut()?;
            return Ok(self.model.forward_stage_tree_verify_graph(
                input,
                cache,
                &mut cuda.verify_graphs,
                plan,
                &self.tap_layers,
                VerifyHead::Greedy,
                graph,
            )?);
        }
        #[cfg(not(feature = "v100"))]
        {
            let _ = (cache, spec, plan, input, graph);
            bail!("tree verify forwards need the v100 build")
        }
    }

    pub(in crate::pipeline::glm5_next_hf) fn forward_tree_verify_impl(
        &self,
        cache: &mut Glm5NextCache,
        spec: &mut Glm5NextSpecState,
        plan: &SpecTreePlan,
        input: Glm5NextStageIn<'_>,
    ) -> Result<(Glm5NextStageOut, Vec<Tensor>)> {
        self.forward_tree_verify_graph_impl(cache, spec, plan, input, false)
    }

    #[cfg(feature = "v100")]
    pub(in crate::pipeline::glm5_next_hf) fn forward_multi_verify_sparse_topk_impl(
        &self,
        slices: &[MultiSlotSlice],
        caches: &mut [&mut Glm5NextCache],
        specs: &mut [&mut Glm5NextSpecState],
        input: Glm5NextStageIn<'_>,
        graph: bool,
    ) -> Result<(SparseTopKVerifyOut, Vec<Tensor>)> {
        ensure!(
            caches.len() == specs.len(),
            "multi-slot sparse verify got {} caches and {} spec states",
            caches.len(),
            specs.len()
        );
        let mut cache_refs: Vec<&mut Glm5NextCache> = caches.iter_mut().map(|c| &mut **c).collect();
        let mut vg_refs: Vec<&mut Glm5NextVerifyGraphs> = Vec::with_capacity(specs.len());
        for spec in specs.iter_mut() {
            let cuda = (&mut **spec).cuda_mut()?;
            vg_refs.push(&mut cuda.verify_graphs);
        }
        Ok(self
            .model
            .forward_stage_multi_verify_sparse_topk(MultiSparseVerifyArgs {
                input,
                slices,
                caches: &mut cache_refs,
                verify_graphs: &mut vg_refs,
                taps_of: &self.tap_layers,
                graph,
            })?)
    }

    #[cfg(feature = "v100")]
    pub(in crate::pipeline::glm5_next_hf) fn forward_verify_sparse_topk_impl(
        &self,
        cache: &mut Glm5NextCache,
        spec: &mut Glm5NextSpecState,
        input: Glm5NextStageIn<'_>,
        graph: bool,
    ) -> Result<(SparseTopKVerifyOut, Vec<Tensor>)> {
        let cuda = spec.cuda_mut()?;
        Ok(self.model.forward_stage_verify_sparse_topk(
            input,
            cache,
            &mut cuda.verify_graphs,
            &self.tap_layers,
            graph,
        )?)
    }

    pub(in crate::pipeline::glm5_next_hf) fn commit_tree_verified_impl(
        &self,
        cache: &mut Glm5NextCache,
        path: &[usize],
    ) -> Result<()> {
        #[cfg(feature = "v100")]
        {
            return Ok(self.model.commit_tree_verified(cache, path)?);
        }
        #[cfg(not(feature = "v100"))]
        {
            let _ = (cache, path);
            bail!("tree verify commits need the v100 build")
        }
    }

    pub(in crate::pipeline::glm5_next_hf) fn propose_tree_drafts_impl(
        &self,
        spec: &mut Glm5NextSpecState,
        tap: Option<TapInput<'_>>,
        path: Option<&[usize]>,
        anchor: u32,
        last_pos: usize,
        max_drafts: usize,
    ) -> Result<SpecTreePlan> {
        #[cfg(feature = "v100")]
        {
            let Some(loaded) = &self.draft else {
                bail!("only the head stage holds the DFlash2 drafter");
            };
            let k = max_drafts.clamp(1, DRAFTS);
            let anchor_embed = loaded.embedding.rows(&[anchor])?;
            let mask_embed = loaded.embedding.mask_embed();
            let cuda = spec.cuda_mut()?;
            let mut plan = match tap {
                Some(tap) => {
                    let owned = ensure_contiguous_taps(&tap)?;
                    let refs = tap_refs(&tap, &owned);
                    let packed = if let Some(nodes) = path {
                        let compacted = refs
                            .iter()
                            .map(|t| Ok(compact_tap_rows(t, nodes)?))
                            .collect::<Result<Vec<_>>>()?;
                        let comp_refs: [&Tensor; TAP_LAYERS.len()] =
                            std::array::from_fn(|i| &compacted[i]);
                        crate::v100::glm5_drafter::pack_taps_rows(&comp_refs, 0, nodes.len(), None)?
                    } else {
                        crate::v100::glm5_drafter::pack_taps_rows(&refs, tap.offset, tap.len, None)?
                    };
                    let state = Self::ensure_drafter_state(loaded, cuda, tap.first_pos)?;
                    let plan = loaded.drafter.propose_tree_round_with(
                        state,
                        &packed,
                        tap.first_pos,
                        anchor,
                        &anchor_embed,
                        mask_embed,
                        k,
                        |h| Ok(self.model.head_candidates(h)?),
                    )?;
                    ensure!(
                        state.next_pos() == last_pos + 1,
                        "drafter context ends at {}, expected {}",
                        state.next_pos(),
                        last_pos + 1
                    );
                    plan
                }
                None => {
                    let state = cuda
                        .drafter_state
                        .as_mut()
                        .ok_or_else(|| anyhow::anyhow!("drafter context was not seeded"))?;
                    let hidden =
                        loaded
                            .drafter
                            .block_hidden(state, &anchor_embed, mask_embed, last_pos)?;
                    let cands = self.model.head_candidates(
                        &hidden.narrow(0, 1, k)?.to_dtype(HEAD_DTYPE)?.contiguous()?,
                    )?;
                    loaded.drafter.select_tree(&hidden, &cands, anchor, k)?
                }
            };
            ensure!(
                plan.primary.len() == k,
                "the tree drafter proposed {} primary drafts, expected {k}",
                plan.primary.len()
            );
            if loaded.draft_sync_comm.is_some() {
                const TREE_NO_FORK: u32 = u32::MAX;
                const TREE_MAX_SECONDARY: usize = DRAFTS;
                let mut words = vec![0u32; k + 2 + TREE_MAX_SECONDARY];
                words[..k].copy_from_slice(&plan.primary);
                words[k] = plan.fork_parent.map_or(TREE_NO_FORK, |p| p as u32);
                let sec_len = plan.secondary.len().min(TREE_MAX_SECONDARY);
                words[k + 1] = sec_len as u32;
                words[k + 2..k + 2 + sec_len].copy_from_slice(&plan.secondary[..sec_len]);
                self.sync_u32_across_islands(&mut words)?;
                plan.primary.copy_from_slice(&words[..k]);
                plan.fork_parent = (words[k] != TREE_NO_FORK).then_some(words[k] as usize);
                let synced_sec = (words[k + 1] as usize).min(TREE_MAX_SECONDARY);
                plan.secondary.clear();
                plan.secondary
                    .extend_from_slice(&words[k + 2..k + 2 + synced_sec]);
            }
            return Ok(plan);
        }
        #[cfg(not(feature = "v100"))]
        {
            let _ = (spec, tap, path, anchor, last_pos, max_drafts);
            bail!("tree drafter proposals need the v100 build")
        }
    }
}

struct TreeVerifyDecisionArgs<'a> {
    plan: &'a SpecTreePlan,
    verify_ids: &'a [u32],
    raw_argmax: &'a [u32],
    max_new_remaining: usize,
    stop_tokens: &'a [u32],
}

fn decide_tree_verify_slot<S, P>(
    args: TreeVerifyDecisionArgs<'_>,
    slot: &mut Slot<S, P>,
    gear: &mut ThinkGearState,
) -> Result<(Vec<usize>, Vec<u32>, Vec<u32>, bool)> {
    let TreeVerifyDecisionArgs {
        plan,
        verify_ids,
        raw_argmax,
        max_new_remaining,
        stop_tokens,
    } = args;
    let raw = verify_tree_longest_path(plan, raw_argmax)?;
    let round_in_think = slot.think.in_think();
    let mut emitted = Vec::with_capacity(raw.emitted_tokens.len());
    let mut m = raw.accepted_drafts;
    let mut stopped = false;
    for (idx, &cand) in raw.emitted_tokens.iter().enumerate() {
        let (tok, ev) = slot.think.observe_emitted(cand, true);
        match ev {
            super::ThinkEvent::EnteredThink => {
                slot.adaptive_spec.on_enter_think();
                gear.on_enter_think();
            }
            super::ThinkEvent::ExitedThink | super::ThinkEvent::TrippedClose => {
                slot.adaptive_spec.on_exit_think();
                gear.on_exit_think();
            }
            super::ThinkEvent::None => {}
        }
        slot.tool_json.observe_emitted(tok);
        emitted.push(tok);
        let hit_stop = stop_tokens.contains(&tok) || idx + 1 >= max_new_remaining;
        if hit_stop || ev == super::ThinkEvent::TrippedClose {
            m = idx;
            stopped = hit_stop;
            break;
        }
    }
    let accepted_nodes = raw.accepted_nodes[..=m].to_vec();
    let committed_tokens = accepted_nodes.iter().map(|&idx| verify_ids[idx]).collect();
    slot.adaptive_spec
        .record_round_phase(round_in_think, m, plan.primary.len());
    gear.record_round(
        round_in_think && slot.think.in_think(),
        m,
        plan.primary.len(),
    );
    Ok((accepted_nodes, committed_tokens, emitted, stopped))
}

fn boost_tree_plan<S, P>(
    slot: &Slot<S, P>,
    plan: &mut SpecTreePlan,
    max_k: usize,
    stop_tokens: &[u32],
) {
    if !slot.tool_json.is_active() || max_k == 0 {
        return;
    }
    let before = plan.primary.clone();
    slot.tool_json
        .boost_drafts(&mut plan.primary, max_k, stop_tokens);
    if let Some(fp) = plan.fork_parent {
        if fp >= plan.primary.len()
            || plan.primary[..=fp] != before[..=fp.min(before.len().saturating_sub(1))]
        {
            plan.fork_parent = None;
            plan.secondary.clear();
        }
    }
}

fn read_verify_argmax<M: PassModel>(model: &M, out: Glm5NextStageOut) -> Result<Vec<u32>> {
    match out {
        Glm5NextStageOut::Logits(logits) => model.verify_greedy_ids(&logits),
        Glm5NextStageOut::Tokens(tokens) => Ok(tokens.read()?),
        Glm5NextStageOut::Streams(_) => {
            bail!("head stage verify pass returned streams instead of head output")
        }
    }
}

pub const MULTI_SPEC_MAX_SLOTS_ENV: &str = "GLM5_MULTI_SPEC_MAX_SLOTS";
pub const PP_MULTI_SPEC_MAX_SLOTS_ENV: &str = "GLM5_PP_MULTI_SPEC_MAX_SLOTS";
pub const PP_MULTI_SPEC_ROWS_ENV: &str = "GLM5_PP_MULTI_SPEC_ROWS";
pub const PP_MULTI_THINK_ROWS_ENV: &str = "GLM5_PP_MULTI_THINK_ROWS";
const PP_MULTI_SPEC_BASE_SLOTS: usize = 4;
const PP_MULTI_SPEC_MB_MAX_SLOTS: usize = MAX_MULTI_SPEC_SLOTS;
pub const MAX_MULTI_SPEC_BATCH_SLOTS: usize = 2 * MAX_MULTI_SPEC_SLOTS;
pub const DEFAULT_PP_MULTI_SPEC_MAX_SLOTS: usize = 2 * PP_MULTI_SPEC_MB_MAX_SLOTS;
pub const DEFAULT_PP_MULTI_SPEC_ROWS: usize = PP_MULTI_SPEC_BASE_SLOTS * (1 + DRAFTS);
pub const DEFAULT_PP_MULTI_THINK_ROWS: usize = 16;
const SINGLE_STAGE_GRAPH_MULTI_SPEC_MAX_SLOTS: usize = MAX_MULTI_SPEC_BATCH_SLOTS;
const MAX_MULTI_DECODE_ROWS: usize = MAX_MULTI_VERIFY_ROWS;
const ADAPTIVE_SPEC_K_MID_ENV: &str = "GLM5_ADAPTIVE_SPEC_K_MID";
const ADAPTIVE_SPEC_K_LARGE_ENV: &str = "GLM5_ADAPTIVE_SPEC_K_LARGE";
const ADAPTIVE_SPEC_K_XLARGE_ENV: &str = "GLM5_ADAPTIVE_SPEC_K_XLARGE";
const ADAPTIVE_SPEC_K_SMALL_BATCH: usize = 7;
const ADAPTIVE_SPEC_K_MID_BATCH: usize = 7;
const ADAPTIVE_SPEC_K_LARGE_BATCH: usize = 7;
const ADAPTIVE_SPEC_K_XLARGE_BATCH: usize = 3;
const ADAPTIVE_SPEC_SMALL_MAX_SLOTS: usize = 2;
const ADAPTIVE_SPEC_MID_MAX_SLOTS: usize = 4;
const ADAPTIVE_SPEC_LARGE_MAX_SLOTS: usize = MAX_MULTI_SPEC_SLOTS;

fn configured_adaptive_spec_k_mid() -> usize {
    static MID: OnceLock<usize> = OnceLock::new();
    *MID.get_or_init(|| {
        std::env::var(ADAPTIVE_SPEC_K_MID_ENV)
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
            .unwrap_or(ADAPTIVE_SPEC_K_MID_BATCH)
            .clamp(1, MAX_BLOCK)
    })
}

fn configured_adaptive_spec_k_large() -> usize {
    static LARGE: OnceLock<usize> = OnceLock::new();
    *LARGE.get_or_init(|| {
        std::env::var(ADAPTIVE_SPEC_K_LARGE_ENV)
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
            .unwrap_or(ADAPTIVE_SPEC_K_LARGE_BATCH)
            .clamp(1, MAX_BLOCK)
    })
}

fn configured_adaptive_spec_k_xlarge() -> usize {
    static XLARGE: OnceLock<usize> = OnceLock::new();
    *XLARGE.get_or_init(|| {
        std::env::var(ADAPTIVE_SPEC_K_XLARGE_ENV)
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
            .unwrap_or(ADAPTIVE_SPEC_K_XLARGE_BATCH)
            .clamp(1, MAX_BLOCK)
    })
}

// Purely derived from active batch size and process-global env so all HTP8 ranks stay lockstep within 64 rows.
pub(crate) fn adaptive_multi_spec_k(active_slots: usize) -> usize {
    if active_slots <= ADAPTIVE_SPEC_SMALL_MAX_SLOTS {
        ADAPTIVE_SPEC_K_SMALL_BATCH
    } else if active_slots <= ADAPTIVE_SPEC_MID_MAX_SLOTS {
        configured_adaptive_spec_k_mid()
    } else if active_slots <= ADAPTIVE_SPEC_LARGE_MAX_SLOTS {
        configured_adaptive_spec_k_large()
    } else {
        configured_adaptive_spec_k_xlarge()
    }
}

pub(crate) fn multi_spec_chunk_ranges(total_slots: usize) -> Vec<std::ops::Range<usize>> {
    if total_slots == 0 {
        return Vec::new();
    }
    if total_slots <= MAX_MULTI_SPEC_SLOTS {
        return vec![0..total_slots];
    }
    if total_slots <= MAX_MULTI_SPEC_BATCH_SLOTS {
        let split = total_slots.div_ceil(2);
        return vec![0..split, split..total_slots];
    }
    (0..total_slots)
        .step_by(MAX_MULTI_SPEC_SLOTS)
        .map(|start| start..(start + MAX_MULTI_SPEC_SLOTS).min(total_slots))
        .collect()
}

fn configured_multi_spec_max_slots() -> Option<usize> {
    static ENV_CAP: OnceLock<Option<usize>> = OnceLock::new();
    *ENV_CAP.get_or_init(|| {
        std::env::var(MULTI_SPEC_MAX_SLOTS_ENV)
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
    })
}

fn configured_pp_multi_spec_max_slots() -> usize {
    static PP_ENV_CAP: OnceLock<usize> = OnceLock::new();
    *PP_ENV_CAP.get_or_init(|| {
        std::env::var(PP_MULTI_SPEC_MAX_SLOTS_ENV)
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_PP_MULTI_SPEC_MAX_SLOTS)
            .min(DEFAULT_PP_MULTI_SPEC_MAX_SLOTS)
    })
}

fn configured_pp_multi_spec_rows() -> usize {
    static PP_ENV_ROWS: OnceLock<usize> = OnceLock::new();
    *PP_ENV_ROWS.get_or_init(|| {
        std::env::var(PP_MULTI_SPEC_ROWS_ENV)
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_PP_MULTI_SPEC_ROWS)
            .clamp(PP_MULTI_SPEC_MB_MAX_SLOTS, MAX_MULTI_DECODE_ROWS)
    })
}

fn configured_pp_multi_think_rows() -> usize {
    static PP_THINK_ROWS: OnceLock<usize> = OnceLock::new();
    *PP_THINK_ROWS.get_or_init(|| {
        std::env::var(PP_MULTI_THINK_ROWS_ENV)
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_PP_MULTI_THINK_ROWS)
            .clamp(PP_MULTI_SPEC_MB_MAX_SLOTS, MAX_MULTI_DECODE_ROWS)
    })
}

fn multi_chunk_hw_k_cap(n_slots: usize) -> usize {
    (MAX_MULTI_VERIFY_ROWS / n_slots.max(1))
        .saturating_sub(1)
        .min(MAX_BLOCK)
}

fn multi_chunk_k_cap(n_slots: usize) -> usize {
    let max_rows = configured_pp_multi_spec_rows().min(MAX_MULTI_VERIFY_ROWS);
    (max_rows / n_slots.max(1))
        .saturating_sub(1)
        .min(multi_chunk_hw_k_cap(n_slots))
}

struct PreparedMultiChunk {
    slices: Vec<MultiSlotSlice>,
    verify_ids: Vec<u32>,
    slot_verify: Vec<Vec<u32>>,
    total_rows: usize,
    k_cap: usize,
    record_rows: usize,
}

struct PrefetchedMultiEntry {
    seq_id: usize,
    start: usize,
    input_token: u32,
}

pub(super) struct PrefetchedMultiSpec {
    entries: Vec<PrefetchedMultiEntry>,
    prep: PreparedMultiChunk,
    all_greedy: bool,
    invalidated: bool,
}

struct PrefetchMultiMb0<'a> {
    rows: &'a [StepRow],
    emitted: &'a [Vec<u32>],
    stopped: &'a [bool],
    all_greedy: bool,
}

struct MultiSpecStage0Commit<'a> {
    rows: &'a [StepRow],
    specs: &'a [RowSampleSpec],
    prep: &'a PreparedMultiChunk,
    exchanged: &'a [u32],
}

struct MultiSpecStage1Mb<'a> {
    rows: &'a [StepRow],
    specs: &'a [RowSampleSpec],
    prep: &'a PreparedMultiChunk,
    all_greedy: bool,
}

impl<M: PassModel> Glm5NextRunner<M> {
    pub(super) fn spec_step_span(&self, batch_rows: usize) -> usize {
        if batch_rows == 1 && self.model.supports_tree_spec() {
            MAX_TREE_VERIFY_ROWS
        } else {
            1 + DRAFTS
        }
    }

    fn multi_spec_max_slots(&self) -> usize {
        if let Some(cap) = configured_multi_spec_max_slots() {
            return cap.min(MAX_MULTI_SPEC_BATCH_SLOTS);
        }
        if self.cfg.decode == Glm5NextDecode::Eager {
            return MAX_MULTI_SPEC_BATCH_SLOTS;
        }
        // Pipelined graph decode uses two-microbatch multi-slot speculation via `can_two_microbatch_multi_spec`.
        if self.stage.is_some() {
            0
        } else {
            SINGLE_STAGE_GRAPH_MULTI_SPEC_MAX_SLOTS
        }
    }

    pub(super) fn can_multi_speculate_decode(&self, rows: &[StepRow], greedy: bool) -> bool {
        let max_slots = self.multi_spec_max_slots();
        let sample_ok =
            greedy || (self.stage.is_none() && microbatch_sample_specs(rows, false).is_some());
        rows.len() >= 2
            && rows.len() <= max_slots
            && sample_ok
            && self.model.supports_multi_spec()
            && rows
                .iter()
                .all(|row| self.can_speculate_decode(row, greedy))
    }

    pub(super) fn can_two_microbatch_multi_spec(&self, rows: &[StepRow], greedy: bool) -> bool {
        let max_slots = configured_pp_multi_spec_max_slots();
        self.stage.is_some()
            && self.cfg.decode == Glm5NextDecode::Graph
            && self.cfg.microbatches != Glm5NextMicrobatches::One
            && self.cfg.depth.get() >= MIN_MICROBATCH_DEPTH
            && rows.len() >= 2
            && rows.len() <= max_slots
            && self.model.supports_multi_spec()
            && microbatch_sample_specs(rows, greedy).is_some()
            && rows
                .iter()
                .all(|row| row.can_lookahead && self.can_speculate_decode(row, greedy))
    }

    fn checkout_multi_slots(
        &mut self,
        chunk: &[StepRow],
    ) -> Result<Vec<(usize, Slot<M::Cache, M::SpecState>)>> {
        let mut slots = Vec::with_capacity(chunk.len());
        for row in chunk {
            match self.states.checkout(row.seq_id) {
                Ok(slot) => slots.push((row.seq_id, slot)),
                Err(err) => {
                    for (id, s) in slots {
                        self.states.put_back(id, s);
                    }
                    return Err(err);
                }
            }
        }
        Ok(slots)
    }

    fn multi_slot_draft_budget(
        &self,
        seq_id: usize,
        slot: &Slot<M::Cache, M::SpecState>,
        n_slots: usize,
        k_cap: usize,
    ) -> usize {
        if slot.think.in_think() {
            let high_budget = self.cfg.spec_k.clamp(1, DRAFTS).min(k_cap);
            if !self.think_policy.adaptive_spec_k
                || self
                    .think_gears
                    .get(&seq_id)
                    .is_none_or(ThinkGearState::is_high_gear)
            {
                return high_budget;
            }
            let think_cap = (configured_pp_multi_think_rows() / n_slots.max(1))
                .saturating_sub(1)
                .max(1);
            return high_budget.min(think_cap);
        }
        self.active_draft_budget(slot).min(k_cap)
    }

    fn prepare_pp_multi_chunk(
        &mut self,
        chunk: &[StepRow],
        slots: &mut [(usize, Slot<M::Cache, M::SpecState>)],
        _all_greedy: bool,
    ) -> PreparedMultiChunk {
        let n_slots = chunk.len();
        let k_cap = multi_chunk_k_cap(n_slots);
        let mut slot_verify = Vec::with_capacity(n_slots);
        let mut gear_target = 1usize;
        for (row, (_, slot)) in chunk.iter().zip(slots.iter_mut()) {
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
            let slot_budget = self.multi_slot_draft_budget(row.seq_id, slot, n_slots, k_cap);
            gear_target = gear_target.max(1 + slot_budget);
            let max_k = slot_budget
                .min(slot.capacity.saturating_sub(p + cap_margin))
                .min(row.max_new_remaining.saturating_sub(1));
            let k_eff = slot.spec.drafts().len().min(max_k);
            let valid_rows = 1 + k_eff;
            gear_target = gear_target.max(valid_rows);
            let mut ids_b = Vec::with_capacity(valid_rows);
            ids_b.push(t_last);
            ids_b.extend_from_slice(&slot.spec.drafts()[..k_eff]);
            slot_verify.push(ids_b);
        }
        let pad_rows = (self.cfg.decode == Glm5NextDecode::Graph
            && n_slots * gear_target <= MAX_MULTI_VERIFY_ROWS
            && chunk
                .iter()
                .zip(slots.iter())
                .all(|(row, (_, slot))| slot.capacity.saturating_sub(row.start) >= gear_target))
        .then_some(gear_target);
        let mut slices = Vec::with_capacity(n_slots);
        let mut verify_ids = Vec::with_capacity(n_slots * gear_target);
        let mut offset = 0usize;
        for ids_b in &slot_verify {
            let valid_rows = ids_b.len();
            let v_rows = pad_rows.unwrap_or(valid_rows).max(valid_rows);
            verify_ids.extend_from_slice(ids_b);
            if v_rows > valid_rows {
                verify_ids.extend(std::iter::repeat_n(0u32, v_rows - valid_rows));
            }
            slices.push(MultiSlotSlice {
                offset,
                rows: v_rows,
            });
            offset += v_rows;
        }
        let verify_wire_len = 2 * n_slots;
        let wire_stride = k_cap.min(DRAFTS);
        PreparedMultiChunk {
            slices,
            verify_ids,
            slot_verify,
            total_rows: offset,
            k_cap,
            record_rows: verify_wire_len + n_slots * wire_stride,
        }
    }

    fn stage0_send_multi_spec_mb(
        &mut self,
        runtime: &StageRuntime,
        prep: &PreparedMultiChunk,
        slots: &mut [(usize, Slot<M::Cache, M::SpecState>)],
    ) -> Result<()> {
        let ids = Tensor::from_slice(&prep.verify_ids, (1, prep.total_rows), self.model.device())?;
        let graph = self.cfg.decode == Glm5NextDecode::Graph;
        let (out, taps) = {
            let mut cache_refs: Vec<&mut M::Cache> = Vec::with_capacity(slots.len());
            let mut spec_refs: Vec<&mut M::SpecState> = Vec::with_capacity(slots.len());
            for (_, slot) in slots.iter_mut() {
                cache_refs.push(&mut slot.state);
                spec_refs.push(&mut slot.spec);
            }
            self.model.forward_multi_verify_head(MultiVerifyPass {
                slices: &prep.slices,
                caches: &mut cache_refs,
                specs: &mut spec_refs,
                input: Glm5NextStageIn::Ids(&ids),
                head: VerifyHead::Greedy,
                graph,
            })?
        };
        let Glm5NextStageOut::Streams(streams) = out else {
            bail!("first stage multi-slot verify microbatch did not return streams");
        };
        while self.window.must_wait() {
            self.collect_ack(runtime)?;
        }
        let forward = runtime.begin_forward();
        self.hand_off_tapped(&forward, &streams, Some(&taps), prep.total_rows)?;
        forward.finish()?;
        self.window.sent(0);
        Ok(())
    }

    pub(super) fn is_unflushed_prefetched_multi(&self, seq_id: usize) -> bool {
        self.prefetched_multi
            .as_ref()
            .is_some_and(|pf| pf.entries.iter().any(|e| e.seq_id == seq_id))
    }

    pub(super) fn invalidate_prefetched_multi(
        &mut self,
        seq_ids: &[usize],
        prefetched_ids: &mut std::collections::HashSet<usize>,
    ) {
        if let Some(pf) = &mut self.prefetched_multi {
            for entry in &pf.entries {
                if seq_ids.contains(&entry.seq_id) {
                    pf.invalidated = true;
                    prefetched_ids.insert(entry.seq_id);
                }
            }
        }
    }

    pub(super) fn flush_prefetched_multi(&mut self) -> Result<()> {
        let Some(pf) = self.prefetched_multi.take() else {
            return Ok(());
        };
        let runtime = self
            .stage
            .clone()
            .context("prefetched multi-spec lookahead requires a pipeline stage runtime")?;
        if self.embed && !self.head {
            for entry in &pf.entries {
                if let Some(slot) = self.states.get_mut(entry.seq_id) {
                    self.model.discard_uncommitted_verify(&mut slot.state);
                }
            }
            self.window
                .acked()
                .context("prefetched multi-spec handoff missing from window")?;
            runtime.exchange_outcomes(0, Vec::new)?;
            return Ok(());
        }
        let forward = runtime.begin_forward();
        let _ = self.receive_tapped(&forward, pf.prep.total_rows)?;
        forward.finish()?;
        runtime.exchange_outcomes(0, Vec::new)?;
        Ok(())
    }

    pub(super) fn matches_warm_two_microbatch_multi_spec(
        &self,
        rows: &[StepRow],
        greedy: bool,
    ) -> bool {
        let Some(pf) = &self.prefetched_multi else {
            return false;
        };
        if pf.invalidated || !self.can_two_microbatch_multi_spec(rows, greedy) {
            return false;
        }
        let Some(specs) = microbatch_sample_specs(rows, greedy) else {
            return false;
        };
        let all_greedy = specs.iter().all(|s| s.is_greedy());
        let split = rows.len() / 2;
        if all_greedy != pf.all_greedy || split != pf.entries.len() {
            return false;
        }
        for (i, (entry, row)) in pf.entries.iter().zip(&rows[..split]).enumerate() {
            if entry.seq_id != row.seq_id
                || entry.start != row.start
                || row.tokens.len() != 1
                || row.tokens[0] != entry.input_token
            {
                return false;
            }
            let Some(slot) = self.states.get(row.seq_id) else {
                return false;
            };
            let valid_rows = pf.prep.slot_verify[i].len();
            let k_eff = valid_rows.saturating_sub(1);
            if row.max_new_remaining < valid_rows
                || slot.capacity < row.start + pf.prep.slices[i].rows
                || slot.spec.drafts().len() < k_eff
                || slot.spec.drafts()[..k_eff] != pf.prep.slot_verify[i][1..]
            {
                return false;
            }
        }
        true
    }

    fn build_prefetched_multi_mb0(
        &mut self,
        ctx: PrefetchMultiMb0<'_>,
        slots: &mut [(usize, Slot<M::Cache, M::SpecState>)],
    ) -> Option<(PreparedMultiChunk, Vec<PrefetchedMultiEntry>)> {
        if self.cfg.decode != Glm5NextDecode::Graph
            || !self.prefilling.is_empty()
            || self.lookahead.has_prompts()
        {
            return None;
        }
        let n_slots = ctx.rows.len();
        let k_cap = multi_chunk_k_cap(n_slots);
        let mut next_rows = Vec::with_capacity(n_slots);
        let mut entries = Vec::with_capacity(n_slots);
        for i in 0..n_slots {
            if ctx.stopped[i] || ctx.emitted[i].is_empty() {
                return None;
            }
            let row = &ctx.rows[i];
            let next_start = row.start + ctx.emitted[i].len();
            let next_rem = row.max_new_remaining.saturating_sub(ctx.emitted[i].len());
            let slot_cap = slots[i].1.capacity;
            let no_grow = slot_cap.saturating_sub(next_start + 1 + DRAFTS) >= GROW_AHEAD
                || row.capacity <= slot_cap;
            if next_rem <= 1
                || !no_grow
                || next_start + 1 + k_cap > slot_cap
                || !self.model.supports_discardable_verify(&slots[i].1.state)
            {
                return None;
            }
            let input_token = *ctx.emitted[i].last()?;
            entries.push(PrefetchedMultiEntry {
                seq_id: row.seq_id,
                start: next_start,
                input_token,
            });
            next_rows.push(StepRow {
                seq_id: row.seq_id,
                prompt: false,
                start: next_start,
                tokens: vec![input_token],
                capacity: row.capacity,
                max_new_remaining: next_rem,
                stop_tokens: row.stop_tokens.clone(),
                can_lookahead: true,
                speculate: true,
                microbatch_sample: row.microbatch_sample,
            });
        }
        let next_prep = self.prepare_pp_multi_chunk(&next_rows, slots, ctx.all_greedy);
        Some((next_prep, entries))
    }

    fn stage0_commit_multi_spec_mb(
        &mut self,
        commit: MultiSpecStage0Commit<'_>,
        slots: &mut [(usize, Slot<M::Cache, M::SpecState>)],
    ) -> Result<(Vec<Vec<u32>>, Vec<bool>)> {
        let MultiSpecStage0Commit {
            rows,
            specs,
            prep,
            exchanged,
        } = commit;
        let n_slots = rows.len();
        let verify_wire_len = 2 * n_slots;
        let wire_stride = prep.k_cap.min(DRAFTS);
        let (verify_wire, drafts_all) = exchanged.split_at(verify_wire_len);
        let mut emitted_per_slot = Vec::with_capacity(n_slots);
        let mut stopped_flags = Vec::with_capacity(n_slots);
        let mut accepted_per_slot = Vec::with_capacity(n_slots);
        for i in 0..n_slots {
            let drafts_i = &prep.slot_verify[i][1..];
            let raw_m = verify_wire[2 * i] as usize;
            let raw_bonus = verify_wire[2 * i + 1];
            if !drafts_i.is_empty() {
                self.model.record_spec_accepted(&mut slots[i].1.spec, raw_m);
            }
            let (m, emitted, stopped) = {
                let gear = self.think_gears.entry(rows[i].seq_id).or_default();
                decide_stochastic_verify_slot(
                    VerifyDecisionArgs {
                        drafts: drafts_i,
                        raw_m,
                        bonus_token: raw_bonus,
                        greedy: specs[i].is_greedy(),
                        max_new_remaining: rows[i].max_new_remaining,
                        stop_tokens: &rows[i].stop_tokens,
                    },
                    &mut slots[i].1,
                    gear,
                )?
            };
            let accepted_rows = 1 + m;
            accepted_per_slot.push(accepted_rows);
            slots[i]
                .1
                .tokens
                .extend_from_slice(&prep.slot_verify[i][..accepted_rows]);
            if stopped {
                slots[i].1.spec.set_drafts(Vec::new());
            } else {
                let next_k =
                    self.multi_slot_draft_budget(rows[i].seq_id, &slots[i].1, n_slots, prep.k_cap);
                let wire_b = &drafts_all[(i * wire_stride)..((i + 1) * wire_stride)];
                slots[i]
                    .1
                    .spec
                    .set_drafts(unpack_wire_drafts(wire_b, next_k));
            }
            emitted_per_slot.push(emitted);
            stopped_flags.push(stopped);
        }
        {
            let mut cache_refs: Vec<&mut M::Cache> =
                slots.iter_mut().map(|(_, s)| &mut s.state).collect();
            self.model
                .commit_multi_verified(&mut cache_refs, &accepted_per_slot)?;
        }
        Ok((emitted_per_slot, stopped_flags))
    }

    fn stage1_recv_multi_spec_mb(
        &mut self,
        runtime: &StageRuntime,
        mb: MultiSpecStage1Mb<'_>,
        slots: &mut [(usize, Slot<M::Cache, M::SpecState>)],
    ) -> Result<(Vec<Vec<u32>>, Vec<bool>)> {
        let MultiSpecStage1Mb {
            rows,
            specs,
            prep,
            all_greedy,
        } = mb;
        let n_slots = rows.len();
        let forward = runtime.begin_forward();
        let (streams, front_taps) = self.receive_tapped(&forward, prep.total_rows)?;
        let graph = self.cfg.decode == Glm5NextDecode::Graph;

        let mut verify_wire = Vec::with_capacity(2 * n_slots);
        let mut emitted_per_slot = Vec::with_capacity(n_slots);
        let mut stopped_flags = Vec::with_capacity(n_slots);
        let mut next_ks = Vec::with_capacity(n_slots);
        let mut accepted_per_slot = Vec::with_capacity(n_slots);
        let mut active_indices = Vec::with_capacity(n_slots);
        let mut active_sampled = Vec::with_capacity(n_slots);

        let own_taps = if all_greedy {
            let (out, own_taps) = {
                let mut cache_refs: Vec<&mut M::Cache> = Vec::with_capacity(n_slots);
                let mut spec_refs: Vec<&mut M::SpecState> = Vec::with_capacity(n_slots);
                for (_, slot) in slots.iter_mut() {
                    cache_refs.push(&mut slot.state);
                    spec_refs.push(&mut slot.spec);
                }
                self.model.forward_multi_verify_head(MultiVerifyPass {
                    slices: &prep.slices,
                    caches: &mut cache_refs,
                    specs: &mut spec_refs,
                    input: Glm5NextStageIn::Streams(&streams),
                    head: VerifyHead::Greedy,
                    graph,
                })?
            };
            forward.finish()?;
            let raw_argmax = read_verify_argmax(&self.model, out)?;
            ensure!(
                raw_argmax.len() == prep.total_rows,
                "multi-slot verify produced {} greedy ids, expected {}",
                raw_argmax.len(),
                prep.total_rows
            );
            for i in 0..n_slots {
                let slice = prep.slices[i];
                let valid_rows = prep.slot_verify[i].len();
                let drafts_i = &prep.slot_verify[i][1..];
                let argmax_b = &raw_argmax[slice.offset..(slice.offset + valid_rows)];
                let raw_m = accept_prefix(drafts_i, argmax_b);
                verify_wire.push(raw_m as u32);
                verify_wire.push(argmax_b[raw_m]);
                if !drafts_i.is_empty() {
                    self.model.record_spec_accepted(&mut slots[i].1.spec, raw_m);
                }
                let (m, emitted, stopped) = {
                    let gear = self.think_gears.entry(rows[i].seq_id).or_default();
                    decide_verify_slot(
                        drafts_i,
                        argmax_b,
                        rows[i].max_new_remaining,
                        &rows[i].stop_tokens,
                        &mut slots[i].1,
                        gear,
                    )?
                };
                let accepted_rows = 1 + m;
                accepted_per_slot.push(accepted_rows);
                slots[i]
                    .1
                    .tokens
                    .extend_from_slice(&prep.slot_verify[i][..accepted_rows]);
                let next_k =
                    self.multi_slot_draft_budget(rows[i].seq_id, &slots[i].1, n_slots, prep.k_cap);
                if !stopped && next_k > 0 {
                    let bonus = *emitted
                        .last()
                        .context("multi-slot verify emitted no token")?;
                    let p = rows[i].start;
                    active_indices.push(i);
                    active_sampled.push(MultiSampledProposeItem {
                        item: MultiProposeItem {
                            offset: slice.offset,
                            len: accepted_rows,
                            first_pos: p,
                            last_pos: p + m,
                            anchor: bonus,
                            max_drafts: next_k,
                        },
                        sample: RowSampleSpec::greedy(),
                        uniforms: [0.0; DRAFTS],
                    });
                }
                emitted_per_slot.push(emitted);
                stopped_flags.push(stopped);
                next_ks.push(next_k);
            }
            own_taps
        } else {
            let (outcomes, own_taps) = if let Some(pair) = self.try_multi_sparse_topk_verify(
                &mb,
                slots,
                Glm5NextStageIn::Streams(&streams),
                graph,
            )? {
                forward.finish()?;
                pair
            } else {
                let (out, own_taps) = {
                    let mut cache_refs: Vec<&mut M::Cache> = Vec::with_capacity(n_slots);
                    let mut spec_refs: Vec<&mut M::SpecState> = Vec::with_capacity(n_slots);
                    for (_, slot) in slots.iter_mut() {
                        cache_refs.push(&mut slot.state);
                        spec_refs.push(&mut slot.spec);
                    }
                    self.model.forward_multi_verify_head(MultiVerifyPass {
                        slices: &prep.slices,
                        caches: &mut cache_refs,
                        specs: &mut spec_refs,
                        input: Glm5NextStageIn::Streams(&streams),
                        head: VerifyHead::Logits,
                        graph,
                    })?
                };
                forward.finish()?;
                let Glm5NextStageOut::Logits(logits) = out else {
                    bail!("stochastic head stage multi-slot verify did not return logits");
                };
                let outcomes = self.verify_multi_stochastic_logits(&mb, slots, logits)?;
                (outcomes, own_taps)
            };

            for i in 0..n_slots {
                let (raw_m, raw_bonus) = outcomes[i];
                verify_wire.push(raw_m as u32);
                verify_wire.push(raw_bonus);
                let drafts_i = &prep.slot_verify[i][1..];
                if !drafts_i.is_empty() {
                    self.model.record_spec_accepted(&mut slots[i].1.spec, raw_m);
                }
                let (m, emitted, stopped) = {
                    let gear = self.think_gears.entry(rows[i].seq_id).or_default();
                    decide_stochastic_verify_slot(
                        VerifyDecisionArgs {
                            drafts: drafts_i,
                            raw_m,
                            bonus_token: raw_bonus,
                            greedy: specs[i].is_greedy(),
                            max_new_remaining: rows[i].max_new_remaining,
                            stop_tokens: &rows[i].stop_tokens,
                        },
                        &mut slots[i].1,
                        gear,
                    )?
                };
                let accepted_rows = 1 + m;
                accepted_per_slot.push(accepted_rows);
                slots[i]
                    .1
                    .tokens
                    .extend_from_slice(&prep.slot_verify[i][..accepted_rows]);
                let next_k =
                    self.multi_slot_draft_budget(rows[i].seq_id, &slots[i].1, n_slots, prep.k_cap);
                if !stopped && next_k > 0 {
                    let bonus = *emitted
                        .last()
                        .context("stochastic multi-slot verify emitted no token")?;
                    let p = rows[i].start;
                    let bits = specs[i].uniform_bits;
                    let uniforms = std::array::from_fn(|idx| {
                        derive_spec_uniform(rows[i].seq_id, p + m, SPEC_DRAFT_STREAM, idx, bits)
                    });
                    active_indices.push(i);
                    active_sampled.push(MultiSampledProposeItem {
                        item: MultiProposeItem {
                            offset: prep.slices[i].offset,
                            len: accepted_rows,
                            first_pos: p,
                            last_pos: p + m,
                            anchor: bonus,
                            max_drafts: next_k,
                        },
                        sample: specs[i],
                        uniforms,
                    });
                }
                emitted_per_slot.push(emitted);
                stopped_flags.push(stopped);
                next_ks.push(next_k);
            }
            own_taps
        };
        {
            let mut cache_refs: Vec<&mut M::Cache> =
                slots.iter_mut().map(|(_, s)| &mut s.state).collect();
            self.model
                .commit_multi_verified(&mut cache_refs, &accepted_per_slot)?;
        }

        let mut wire_per_slot = vec![pad_wire_drafts(&[]); n_slots];
        let mut sparse_per_slot: Vec<Option<SparseDraftProposal>> = vec![None; n_slots];
        if !active_sampled.is_empty() {
            let mut active_specs: Vec<&mut M::SpecState> = Vec::with_capacity(active_sampled.len());
            let mut next_active = 0usize;
            for (idx, (_, slot)) in slots.iter_mut().enumerate() {
                if active_indices.get(next_active) == Some(&idx) {
                    active_specs.push(&mut slot.spec);
                    next_active += 1;
                }
            }
            let proposed = if all_greedy {
                let plain: Vec<MultiProposeItem> = active_sampled.iter().map(|s| s.item).collect();
                self.model
                    .propose_multi_drafts(&mut active_specs, &front_taps, &own_taps, &plain)?
                    .into_iter()
                    .map(|d| (d, None))
                    .collect()
            } else {
                self.model.propose_multi_sampled_drafts(
                    &mut active_specs,
                    &front_taps,
                    &own_taps,
                    &active_sampled,
                )?
            };
            ensure!(
                proposed.len() == active_indices.len(),
                "multi-slot drafter returned {} draft vectors for {} active slots",
                proposed.len(),
                active_indices.len()
            );
            for (&slot_idx, (mut drafts, mut sparse)) in
                active_indices.iter().zip(proposed.into_iter())
            {
                let before = drafts.clone();
                slots[slot_idx].1.tool_json.boost_drafts(
                    &mut drafts,
                    next_ks[slot_idx],
                    &rows[slot_idx].stop_tokens,
                );
                if drafts != before {
                    sparse = None;
                }
                wire_per_slot[slot_idx] = pad_wire_drafts(&drafts);
                sparse_per_slot[slot_idx] = sparse;
            }
        }

        let wire_stride = prep.k_cap.min(DRAFTS);
        let mut published = verify_wire;
        for wire in &wire_per_slot {
            published.extend_from_slice(&wire[..wire_stride]);
        }
        let exchanged = exchange_tokens(runtime, prep.record_rows, Some(&published))?;
        let verify_wire_len = 2 * n_slots;
        let final_flat = &exchanged[verify_wire_len..];
        for i in 0..n_slots {
            if stopped_flags[i] {
                slots[i].1.spec.set_drafts(Vec::new());
            } else {
                let next_k = next_ks[i];
                let wire_b = &final_flat[(i * wire_stride)..((i + 1) * wire_stride)];
                slots[i].1.spec.set_sampled_drafts(
                    unpack_wire_drafts(wire_b, next_k),
                    sparse_per_slot[i].take(),
                );
            }
        }
        Ok((emitted_per_slot, stopped_flags))
    }

    pub(super) fn run_two_microbatch_multi_spec(
        &mut self,
        rows: &[StepRow],
        warm: bool,
        greedy: bool,
    ) -> Result<StepOutput> {
        let runtime = self
            .stage
            .clone()
            .context("two-microbatch multi-spec decode requires a pipeline stage runtime")?;
        let warm_pf = if warm {
            Some(
                self.prefetched_multi
                    .take()
                    .context("warm multi-spec missing prefetched state")?,
            )
        } else {
            self.finish_zero_pass_step()?;
            None
        };
        let specs = microbatch_sample_specs(rows, greedy)
            .context("two-microbatch multi-spec decode requires uniform sample specs")?;
        let all_greedy = specs.iter().all(|s| s.is_greedy());
        let split = rows.len() / 2;
        let (mb0_rows, mb1_rows) = rows.split_at(split);
        let (mb0_specs, mb1_specs) = specs.split_at(split);

        let mut mb0_slots = self.checkout_multi_slots(mb0_rows)?;
        let mut mb1_slots = match self.checkout_multi_slots(mb1_rows) {
            Ok(s) => s,
            Err(err) => {
                for (id, slot) in mb0_slots {
                    self.states.put_back(id, slot);
                }
                return Err(err);
            }
        };

        let prep0 = match warm_pf {
            Some(pf) => pf.prep,
            None => self.prepare_pp_multi_chunk(mb0_rows, &mut mb0_slots, all_greedy),
        };
        let prep1 = self.prepare_pp_multi_chunk(mb1_rows, &mut mb1_slots, all_greedy);

        let res = if self.embed && !self.head {
            let send0 = if warm {
                Ok(())
            } else {
                self.stage0_send_multi_spec_mb(&runtime, &prep0, &mut mb0_slots)
            };
            send0
                .and_then(|()| self.stage0_send_multi_spec_mb(&runtime, &prep1, &mut mb1_slots))
                .and_then(|()| {
                    self.window
                        .acked()
                        .context("multi-spec microbatch 0 handoff missing from window")?;
                    let ex0 = exchange_tokens(&runtime, prep0.record_rows, None)?;
                    let (em0, stopped0) = self.stage0_commit_multi_spec_mb(
                        MultiSpecStage0Commit {
                            rows: mb0_rows,
                            specs: mb0_specs,
                            prep: &prep0,
                            exchanged: &ex0,
                        },
                        &mut mb0_slots,
                    )?;
                    if let Some((next_prep0, entries)) = self.build_prefetched_multi_mb0(
                        PrefetchMultiMb0 {
                            rows: mb0_rows,
                            emitted: &em0,
                            stopped: &stopped0,
                            all_greedy,
                        },
                        &mut mb0_slots,
                    ) {
                        self.stage0_send_multi_spec_mb(&runtime, &next_prep0, &mut mb0_slots)?;
                        self.prefetched_multi = Some(PrefetchedMultiSpec {
                            entries,
                            prep: next_prep0,
                            all_greedy,
                            invalidated: false,
                        });
                    }
                    self.window
                        .acked()
                        .context("multi-spec microbatch 1 handoff missing from window")?;
                    let ex1 = exchange_tokens(&runtime, prep1.record_rows, None)?;
                    let (em1, _) = self.stage0_commit_multi_spec_mb(
                        MultiSpecStage0Commit {
                            rows: mb1_rows,
                            specs: mb1_specs,
                            prep: &prep1,
                            exchanged: &ex1,
                        },
                        &mut mb1_slots,
                    )?;
                    let mut all = em0;
                    all.extend(em1);
                    Ok(StepOutput::ExchangedMultiTokens(all))
                })
        } else {
            self.stage1_recv_multi_spec_mb(
                &runtime,
                MultiSpecStage1Mb {
                    rows: mb0_rows,
                    specs: mb0_specs,
                    prep: &prep0,
                    all_greedy,
                },
                &mut mb0_slots,
            )
            .and_then(|(em0, stopped0)| {
                if let Some((next_prep0, entries)) = self.build_prefetched_multi_mb0(
                    PrefetchMultiMb0 {
                        rows: mb0_rows,
                        emitted: &em0,
                        stopped: &stopped0,
                        all_greedy,
                    },
                    &mut mb0_slots,
                ) {
                    self.prefetched_multi = Some(PrefetchedMultiSpec {
                        entries,
                        prep: next_prep0,
                        all_greedy,
                        invalidated: false,
                    });
                }
                let (em1, _) = self.stage1_recv_multi_spec_mb(
                    &runtime,
                    MultiSpecStage1Mb {
                        rows: mb1_rows,
                        specs: mb1_specs,
                        prep: &prep1,
                        all_greedy,
                    },
                    &mut mb1_slots,
                )?;
                let mut all = em0;
                all.extend(em1);
                Ok(StepOutput::ExchangedMultiTokens(all))
            })
        };

        for (id, slot) in mb0_slots {
            self.states.put_back(id, slot);
        }
        for (id, slot) in mb1_slots {
            self.states.put_back(id, slot);
        }
        res
    }

    pub(super) fn maybe_send_spec_ahead(&mut self) -> Result<()> {
        if self.embed && !self.head && self.lookahead.sends_behind() {
            let _ = self.send_ahead()?;
        }
        Ok(())
    }

    pub(super) fn run_multi_speculative_decode(&mut self, rows: &[StepRow]) -> Result<StepOutput> {
        self.finish_zero_pass_step()?;
        self.plan_ahead(rows)?;
        let total_slots = rows.len();
        let mut all_emitted = Vec::with_capacity(total_slots);
        for range in multi_spec_chunk_ranges(total_slots) {
            let chunk = &rows[range];
            let mut slots = self.checkout_multi_slots(chunk)?;
            let res = self.run_multi_speculative_chunk(chunk, total_slots, &mut slots);
            for (id, slot) in slots {
                self.states.put_back(id, slot);
            }
            all_emitted.extend(res?);
        }
        self.maybe_send_spec_ahead()?;
        Ok(StepOutput::ExchangedMultiTokens(all_emitted))
    }

    fn prepare_adaptive_multi_chunk(
        &mut self,
        chunk: &[StepRow],
        total_slots: usize,
        slots: &mut [(usize, Slot<M::Cache, M::SpecState>)],
    ) -> PreparedMultiChunk {
        let n_slots = chunk.len();
        let k_cap = adaptive_multi_spec_k(total_slots).min(multi_chunk_hw_k_cap(n_slots));
        let mut slot_verify: Vec<Vec<u32>> = Vec::with_capacity(n_slots);
        let mut gear_target = 1usize;
        for (row, (_, slot)) in chunk.iter().zip(slots.iter_mut()) {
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
            let slot_budget = self.active_draft_budget(slot).min(k_cap);
            gear_target = gear_target.max(1 + slot_budget);
            let max_k = slot_budget
                .min(slot.capacity.saturating_sub(p + cap_margin))
                .min(row.max_new_remaining.saturating_sub(1));
            let k_eff = slot.spec.drafts().len().min(max_k);
            let valid_rows = 1 + k_eff;
            gear_target = gear_target.max(valid_rows);
            let mut ids_b = Vec::with_capacity(valid_rows);
            ids_b.push(t_last);
            ids_b.extend_from_slice(&slot.spec.drafts()[..k_eff]);
            slot_verify.push(ids_b);
        }
        let pad_rows = (self.stage.is_none()
            && self.cfg.decode == Glm5NextDecode::Graph
            && n_slots * gear_target <= MAX_MULTI_VERIFY_ROWS
            && chunk
                .iter()
                .zip(slots.iter())
                .all(|(row, (_, slot))| slot.capacity.saturating_sub(row.start) >= gear_target))
        .then_some(gear_target);
        let mut slices = Vec::with_capacity(n_slots);
        let mut verify_ids = Vec::with_capacity(n_slots * gear_target);
        let mut offset = 0usize;
        for ids_b in &slot_verify {
            let valid_rows = ids_b.len();
            let v_rows = pad_rows.unwrap_or(valid_rows).max(valid_rows);
            verify_ids.extend_from_slice(ids_b);
            if v_rows > valid_rows {
                verify_ids.extend(std::iter::repeat_n(0u32, v_rows - valid_rows));
            }
            slices.push(MultiSlotSlice {
                offset,
                rows: v_rows,
            });
            offset += v_rows;
        }
        PreparedMultiChunk {
            slices,
            verify_ids,
            slot_verify,
            total_rows: offset,
            k_cap,
            record_rows: offset + n_slots * DRAFTS,
        }
    }

    fn verify_multi_stochastic_logits(
        &mut self,
        mb: &MultiSpecStage1Mb<'_>,
        slots: &[(usize, Slot<M::Cache, M::SpecState>)],
        logits: Tensor,
    ) -> Result<Vec<(usize, u32)>> {
        let n_slots = mb.rows.len();
        let prep = mb.prep;
        let rows = mb.rows;
        let specs = mb.specs;
        let all_reseed = prep.slot_verify.iter().all(|v| v.len() == 1);
        let first_len = prep.slot_verify.first().map_or(0, Vec::len);
        let all_uniform_drafted =
            first_len > 1 && prep.slot_verify.iter().all(|v| v.len() == first_len);
        if all_reseed {
            let reseed_logits = if prep.total_rows == n_slots {
                logits
            } else {
                let mut anchor_rows = Vec::with_capacity(n_slots);
                for slice in &prep.slices {
                    anchor_rows.push(logits.narrow(1, slice.offset, 1)?);
                }
                Tensor::cat(&anchor_rows, 1)?
            };
            let fallbacks: Vec<u32> = rows
                .iter()
                .map(|row| row.stop_tokens.first().copied().unwrap_or(0))
                .collect();
            return Ok(self
                .sample_microbatch_out(Glm5NextStageOut::Logits(reseed_logits), specs, &fallbacks)?
                .into_iter()
                .map(|tok| (0usize, tok))
                .collect());
        }
        if all_uniform_drafted {
            let batch_logits = if prep.total_rows == n_slots * first_len {
                logits
            } else {
                let mut parts = Vec::with_capacity(n_slots);
                for slice in &prep.slices {
                    parts.push(logits.narrow(1, slice.offset, first_len)?);
                }
                Tensor::cat(&parts, 1)?
            };
            let slot_drafts: Vec<&[u32]> = prep.slot_verify.iter().map(|v| &v[1..]).collect();
            let slot_sparse: Vec<Option<SparseDraftProposal>> = slots
                .iter()
                .map(|(_, s)| s.spec.sparse_proposal().cloned())
                .collect();
            let mut accept_uniforms = Vec::with_capacity(n_slots);
            let mut bonus_uniforms = Vec::with_capacity(n_slots);
            for i in 0..n_slots {
                let k_eff = slot_drafts[i].len();
                let p = rows[i].start;
                let bits = specs[i].uniform_bits;
                accept_uniforms.push(
                    (0..k_eff)
                        .map(|idx| {
                            derive_spec_uniform(rows[i].seq_id, p, SPEC_ACCEPT_STREAM, idx, bits)
                        })
                        .collect(),
                );
                bonus_uniforms.push(derive_spec_uniform(
                    rows[i].seq_id,
                    p,
                    SPEC_BONUS_STREAM,
                    0,
                    bits,
                ));
            }
            return self.verify_stochastic_batch(StochasticBatchVerifyArgs {
                logits: &batch_logits,
                slot_drafts: &slot_drafts,
                slot_sparse: &slot_sparse,
                samples: specs,
                accept_uniforms: &accept_uniforms,
                bonus_uniforms: &bonus_uniforms,
            });
        }
        let mut mixed = Vec::with_capacity(n_slots);
        for i in 0..n_slots {
            let slice = prep.slices[i];
            let valid_rows = prep.slot_verify[i].len();
            let logits_b = logits.narrow(1, slice.offset, valid_rows)?;
            let drafts_i = &prep.slot_verify[i][1..];
            if drafts_i.is_empty() {
                let fallback = [rows[i].stop_tokens.first().copied().unwrap_or(0)];
                let sampled = self.sample_microbatch_out(
                    Glm5NextStageOut::Logits(logits_b),
                    std::slice::from_ref(&specs[i]),
                    &fallback,
                )?;
                mixed.push((0usize, sampled[0]));
            } else {
                let p = rows[i].start;
                let bits = specs[i].uniform_bits;
                let accept_u: Vec<f32> = (0..drafts_i.len())
                    .map(|idx| {
                        derive_spec_uniform(rows[i].seq_id, p, SPEC_ACCEPT_STREAM, idx, bits)
                    })
                    .collect();
                let bonus_u = derive_spec_uniform(rows[i].seq_id, p, SPEC_BONUS_STREAM, 0, bits);
                let sp = slots[i].1.spec.sparse_proposal().cloned();
                mixed.push(self.verify_stochastic_logits(super::StochasticVerifyArgs {
                    logits: &logits_b,
                    drafts: drafts_i,
                    sparse: sp.as_ref(),
                    sample: specs[i],
                    accept_uniforms: &accept_u,
                    bonus_uniform: bonus_u,
                })?);
            }
        }
        Ok(mixed)
    }

    fn run_multi_speculative_chunk(
        &mut self,
        chunk: &[StepRow],
        total_slots: usize,
        slots: &mut [(usize, Slot<M::Cache, M::SpecState>)],
    ) -> Result<Vec<Vec<u32>>> {
        let n_slots = chunk.len();
        let prep = self.prepare_adaptive_multi_chunk(chunk, total_slots, slots);
        let specs: Vec<RowSampleSpec> =
            if self.stage.is_none() && chunk.iter().all(|row| row.microbatch_sample.is_some()) {
                chunk
                    .iter()
                    .map(|row| row.microbatch_sample.expect("checked sample spec"))
                    .collect()
            } else {
                vec![RowSampleSpec::greedy(); n_slots]
            };
        let all_greedy = specs.iter().all(|s| s.is_greedy());
        let stage = self.stage.clone();
        let runtime = stage.as_deref();
        let forward = runtime.map(StageRuntime::begin_forward);

        if self.embed && !self.head {
            let (Some(runtime), Some(forward)) = (runtime, &forward) else {
                bail!("a speculative stage without the head needs a pipeline link");
            };
            let ids =
                Tensor::from_slice(&prep.verify_ids, (1, prep.total_rows), self.model.device())?;
            let graph = self.cfg.decode == Glm5NextDecode::Graph;
            let (out, taps) = {
                let mut cache_refs: Vec<&mut M::Cache> = Vec::with_capacity(n_slots);
                let mut spec_refs: Vec<&mut M::SpecState> = Vec::with_capacity(n_slots);
                for (_, slot) in slots.iter_mut() {
                    cache_refs.push(&mut slot.state);
                    spec_refs.push(&mut slot.spec);
                }
                self.model.forward_multi_verify_head(MultiVerifyPass {
                    slices: &prep.slices,
                    caches: &mut cache_refs,
                    specs: &mut spec_refs,
                    input: Glm5NextStageIn::Ids(&ids),
                    head: VerifyHead::Greedy,
                    graph,
                })?
            };
            let Glm5NextStageOut::Streams(streams) = out else {
                bail!("first stage multi-slot verify pass did not return streams");
            };
            self.hand_off_tapped(forward, &streams, Some(&taps), prep.total_rows)?;
            self.warm_ahead()?;
            let exchanged = exchange_tokens(runtime, prep.record_rows, None)?;
            forward.finish()?;
            let (argmax_all, drafts_all) = exchanged.split_at(prep.total_rows);
            let mut emitted_per_slot = Vec::with_capacity(n_slots);
            let mut stopped_flags = Vec::with_capacity(n_slots);
            let mut accepted_per_slot = Vec::with_capacity(n_slots);
            for i in 0..n_slots {
                let slice = prep.slices[i];
                let valid_rows = prep.slot_verify[i].len();
                let argmax_b = &argmax_all[slice.offset..(slice.offset + valid_rows)];
                let (m, emitted, stopped) = {
                    let gear = self.think_gears.entry(chunk[i].seq_id).or_default();
                    decide_verify_slot(
                        &prep.slot_verify[i][1..],
                        argmax_b,
                        chunk[i].max_new_remaining,
                        &chunk[i].stop_tokens,
                        &mut slots[i].1,
                        gear,
                    )?
                };
                let accepted_rows = 1 + m;
                accepted_per_slot.push(accepted_rows);
                slots[i]
                    .1
                    .tokens
                    .extend_from_slice(&prep.slot_verify[i][..accepted_rows]);
                emitted_per_slot.push(emitted);
                stopped_flags.push(stopped);
            }
            {
                let mut cache_refs: Vec<&mut M::Cache> =
                    slots.iter_mut().map(|(_, s)| &mut s.state).collect();
                self.model
                    .commit_multi_verified(&mut cache_refs, &accepted_per_slot)?;
            }
            let active_count = stopped_flags.iter().filter(|&&s| !s).count();
            let next_total = total_slots.saturating_sub(n_slots.saturating_sub(active_count));
            let next_k_cap = adaptive_multi_spec_k(next_total).min(multi_chunk_hw_k_cap(n_slots));
            for i in 0..n_slots {
                if stopped_flags[i] {
                    slots[i].1.spec.set_drafts(Vec::new());
                } else {
                    let next_k = self.active_draft_budget(&slots[i].1).min(next_k_cap);
                    let wire_b = &drafts_all[(i * DRAFTS)..((i + 1) * DRAFTS)];
                    slots[i]
                        .1
                        .spec
                        .set_drafts(unpack_wire_drafts(wire_b, next_k));
                }
            }
            return Ok(emitted_per_slot);
        }

        let (incoming, front_taps) = match &forward {
            Some(forward) if !self.embed => {
                let (streams, taps) = self.receive_tapped(forward, prep.total_rows)?;
                (Some(streams), taps)
            }
            _ => (None, Vec::new()),
        };
        let ids_tensor;
        let stage_in = match &incoming {
            Some(streams) => Glm5NextStageIn::Streams(streams),
            None => {
                ids_tensor = Tensor::from_slice(
                    &prep.verify_ids,
                    (1, prep.total_rows),
                    self.model.device(),
                )?;
                Glm5NextStageIn::Ids(&ids_tensor)
            }
        };
        let graph = self.cfg.decode == Glm5NextDecode::Graph;

        let mut emitted_per_slot = Vec::with_capacity(n_slots);
        let mut stopped_flags = Vec::with_capacity(n_slots);
        let mut accepted_per_slot = Vec::with_capacity(n_slots);

        let (own_taps, raw_argmax_opt) = if all_greedy {
            let (out, own_taps) = {
                let mut cache_refs: Vec<&mut M::Cache> = Vec::with_capacity(n_slots);
                let mut spec_refs: Vec<&mut M::SpecState> = Vec::with_capacity(n_slots);
                for (_, slot) in slots.iter_mut() {
                    cache_refs.push(&mut slot.state);
                    spec_refs.push(&mut slot.spec);
                }
                self.model.forward_multi_verify_head(MultiVerifyPass {
                    slices: &prep.slices,
                    caches: &mut cache_refs,
                    specs: &mut spec_refs,
                    input: stage_in,
                    head: VerifyHead::Greedy,
                    graph,
                })?
            };
            let raw_argmax = read_verify_argmax(&self.model, out)?;
            ensure!(
                raw_argmax.len() == prep.total_rows,
                "multi-slot verify produced {} greedy ids, expected {}",
                raw_argmax.len(),
                prep.total_rows
            );
            for i in 0..n_slots {
                let slice = prep.slices[i];
                let valid_rows = prep.slot_verify[i].len();
                let drafts_i = &prep.slot_verify[i][1..];
                let argmax_b = &raw_argmax[slice.offset..(slice.offset + valid_rows)];
                if !drafts_i.is_empty() {
                    let raw_m = accept_prefix(drafts_i, argmax_b);
                    self.model.record_spec_accepted(&mut slots[i].1.spec, raw_m);
                }
                let (m, emitted, stopped) = {
                    let gear = self.think_gears.entry(chunk[i].seq_id).or_default();
                    decide_verify_slot(
                        drafts_i,
                        argmax_b,
                        chunk[i].max_new_remaining,
                        &chunk[i].stop_tokens,
                        &mut slots[i].1,
                        gear,
                    )?
                };
                let accepted_rows = 1 + m;
                accepted_per_slot.push(accepted_rows);
                slots[i]
                    .1
                    .tokens
                    .extend_from_slice(&prep.slot_verify[i][..accepted_rows]);
                emitted_per_slot.push(emitted);
                stopped_flags.push(stopped);
            }
            (own_taps, Some(raw_argmax))
        } else {
            let mb = MultiSpecStage1Mb {
                rows: chunk,
                specs: &specs,
                prep: &prep,
                all_greedy: false,
            };
            let (outcomes, own_taps) = if let Some(pair) =
                self.try_multi_sparse_topk_verify(&mb, slots, stage_in, graph)?
            {
                pair
            } else {
                let (out, own_taps) = {
                    let mut cache_refs: Vec<&mut M::Cache> = Vec::with_capacity(n_slots);
                    let mut spec_refs: Vec<&mut M::SpecState> = Vec::with_capacity(n_slots);
                    for (_, slot) in slots.iter_mut() {
                        cache_refs.push(&mut slot.state);
                        spec_refs.push(&mut slot.spec);
                    }
                    self.model.forward_multi_verify_head(MultiVerifyPass {
                        slices: &prep.slices,
                        caches: &mut cache_refs,
                        specs: &mut spec_refs,
                        input: stage_in,
                        head: VerifyHead::Logits,
                        graph,
                    })?
                };
                let Glm5NextStageOut::Logits(logits) = out else {
                    bail!("stochastic multi-slot verify did not return logits");
                };
                let outcomes = self.verify_multi_stochastic_logits(&mb, slots, logits)?;
                (outcomes, own_taps)
            };
            for i in 0..n_slots {
                let (raw_m, raw_bonus) = outcomes[i];
                let drafts_i = &prep.slot_verify[i][1..];
                if !drafts_i.is_empty() {
                    self.model.record_spec_accepted(&mut slots[i].1.spec, raw_m);
                }
                let (m, emitted, stopped) = {
                    let gear = self.think_gears.entry(chunk[i].seq_id).or_default();
                    decide_stochastic_verify_slot(
                        VerifyDecisionArgs {
                            drafts: drafts_i,
                            raw_m,
                            bonus_token: raw_bonus,
                            greedy: specs[i].is_greedy(),
                            max_new_remaining: chunk[i].max_new_remaining,
                            stop_tokens: &chunk[i].stop_tokens,
                        },
                        &mut slots[i].1,
                        gear,
                    )?
                };
                let accepted_rows = 1 + m;
                accepted_per_slot.push(accepted_rows);
                slots[i]
                    .1
                    .tokens
                    .extend_from_slice(&prep.slot_verify[i][..accepted_rows]);
                emitted_per_slot.push(emitted);
                stopped_flags.push(stopped);
            }
            (own_taps, None)
        };

        {
            let mut cache_refs: Vec<&mut M::Cache> =
                slots.iter_mut().map(|(_, s)| &mut s.state).collect();
            self.model
                .commit_multi_verified(&mut cache_refs, &accepted_per_slot)?;
        }

        let active_count = stopped_flags.iter().filter(|&&s| !s).count();
        let next_total = total_slots.saturating_sub(n_slots.saturating_sub(active_count));
        let next_k_cap = adaptive_multi_spec_k(next_total).min(multi_chunk_hw_k_cap(n_slots));
        let mut next_ks = Vec::with_capacity(n_slots);
        let mut active_indices = Vec::with_capacity(active_count);
        let mut active_sampled = Vec::with_capacity(active_count);
        for i in 0..n_slots {
            let next_k = self.active_draft_budget(&slots[i].1).min(next_k_cap);
            if !stopped_flags[i] && next_k > 0 {
                let bonus = *emitted_per_slot[i]
                    .last()
                    .context("multi-slot verify emitted no token")?;
                let p = chunk[i].start;
                let m = accepted_per_slot[i] - 1;
                let uniforms = if specs[i].is_greedy() {
                    [0.0; DRAFTS]
                } else {
                    let bits = specs[i].uniform_bits;
                    std::array::from_fn(|idx| {
                        derive_spec_uniform(chunk[i].seq_id, p + m, SPEC_DRAFT_STREAM, idx, bits)
                    })
                };
                active_indices.push(i);
                active_sampled.push(MultiSampledProposeItem {
                    item: MultiProposeItem {
                        offset: prep.slices[i].offset,
                        len: accepted_per_slot[i],
                        first_pos: p,
                        last_pos: p + m,
                        anchor: bonus,
                        max_drafts: next_k,
                    },
                    sample: specs[i],
                    uniforms,
                });
            }
            next_ks.push(next_k);
        }

        let mut drafts_per_slot: Vec<Vec<u32>> = vec![Vec::new(); n_slots];
        let mut sparse_per_slot: Vec<Option<SparseDraftProposal>> = vec![None; n_slots];
        if !active_sampled.is_empty() {
            let mut active_specs: Vec<&mut M::SpecState> = Vec::with_capacity(active_sampled.len());
            let mut next_active = 0usize;
            for (idx, (_, slot)) in slots.iter_mut().enumerate() {
                if active_indices.get(next_active) == Some(&idx) {
                    active_specs.push(&mut slot.spec);
                    next_active += 1;
                }
            }
            let proposed = if all_greedy {
                let plain: Vec<MultiProposeItem> = active_sampled.iter().map(|s| s.item).collect();
                self.model
                    .propose_multi_drafts(&mut active_specs, &front_taps, &own_taps, &plain)?
                    .into_iter()
                    .map(|d| (d, None))
                    .collect()
            } else {
                self.model.propose_multi_sampled_drafts(
                    &mut active_specs,
                    &front_taps,
                    &own_taps,
                    &active_sampled,
                )?
            };
            ensure!(
                proposed.len() == active_indices.len(),
                "propose_multi_drafts returned {} draft vectors for {} active slots",
                proposed.len(),
                active_indices.len()
            );
            for (&slot_idx, (mut drafts, mut sparse)) in
                active_indices.iter().zip(proposed.into_iter())
            {
                let before = drafts.clone();
                slots[slot_idx].1.tool_json.boost_drafts(
                    &mut drafts,
                    next_ks[slot_idx],
                    &chunk[slot_idx].stop_tokens,
                );
                drafts.truncate(next_ks[slot_idx]);
                if drafts != before {
                    sparse = None;
                }
                drafts_per_slot[slot_idx] = drafts;
                sparse_per_slot[slot_idx] = sparse;
            }
        }

        if let Some(runtime) = runtime {
            let mut published = raw_argmax_opt
                .context("two-stage multi-slot verify expected greedy argmax for exchange")?;
            for drafts in &drafts_per_slot {
                published.extend_from_slice(&pad_wire_drafts(drafts));
            }
            let exchanged = exchange_tokens(runtime, prep.record_rows, Some(&published))?;
            if let Some(forward) = &forward {
                forward.finish()?;
            }
            let final_flat = &exchanged[prep.total_rows..];
            for i in 0..n_slots {
                if stopped_flags[i] {
                    slots[i].1.spec.set_drafts(Vec::new());
                } else {
                    let next_k = next_ks[i];
                    let wire_b = &final_flat[(i * DRAFTS)..((i + 1) * DRAFTS)];
                    slots[i]
                        .1
                        .spec
                        .set_drafts(unpack_wire_drafts(wire_b, next_k));
                }
            }
        } else {
            for i in 0..n_slots {
                if stopped_flags[i] {
                    slots[i].1.spec.set_drafts(Vec::new());
                } else {
                    slots[i].1.spec.set_sampled_drafts(
                        std::mem::take(&mut drafts_per_slot[i]),
                        sparse_per_slot[i].take(),
                    );
                }
            }
        }
        Ok(emitted_per_slot)
    }

    fn is_real_stage_model(&self) -> bool {
        (&self.model as &dyn std::any::Any).is::<Glm5NextStageModel>()
    }

    pub(super) fn flush_prefetched_single(&mut self) {
        let Some(pf) = self.prefetched_single.take() else {
            return;
        };
        if self.embed && !self.head {
            if let Some(slot) = self.states.get_mut(pf.seq_id) {
                self.model.discard_uncommitted_verify(&mut slot.state);
            }
        }
    }

    pub(super) fn discard_prefetched_single_for(&mut self, seq_ids: &[usize]) {
        if self
            .prefetched_single
            .as_ref()
            .is_some_and(|pf| seq_ids.contains(&pf.seq_id))
        {
            self.flush_prefetched_single();
        }
    }

    pub(super) fn discard_prefetched_single_checked_out(
        &mut self,
        seq_id: usize,
        slot: &mut Slot<M::Cache, M::SpecState>,
    ) {
        let Some(pf) = self.prefetched_single.take() else {
            return;
        };
        if self.embed && !self.head {
            if pf.seq_id == seq_id {
                self.model.discard_uncommitted_verify(&mut slot.state);
            } else if let Some(other) = self.states.get_mut(pf.seq_id) {
                self.model.discard_uncommitted_verify(&mut other.state);
            }
        }
    }

    pub(super) fn predict_stage0_pld_drafts(
        &mut self,
        seq_id: usize,
        committed: &[u32],
        anchor: u32,
        max_drafts: usize,
        stop_tokens: &[u32],
    ) -> Option<Vec<u32>> {
        if !self.is_real_stage_model() || self.cfg.serve.pld.effective() != PldMode::On {
            return None;
        }
        let k = max_drafts.clamp(1, DRAFTS);
        let vocab_size = u32::try_from(self.model.vocab_size()).unwrap_or(u32::MAX);
        self.think_gears
            .entry(seq_id)
            .or_default()
            .propose_pld(PldQuery {
                committed,
                anchor,
                max_drafts: k,
                stop_tokens,
                vocab_size,
                pad_to_max: true,
            })
    }

    pub(super) fn take_matching_linear_prefetch(
        &mut self,
        seq_id: usize,
        start: usize,
        verify_ids: &[u32],
        slot: &mut Slot<M::Cache, M::SpecState>,
    ) -> Option<(Tensor, Vec<Tensor>)> {
        let pf = self.prefetched_single.take()?;
        if pf.seq_id == seq_id
            && pf.start == start
            && matches!(pf.kind, PrefetchedSingleKind::Linear)
            && pf.verify_ids == verify_ids
        {
            return Some((pf.streams, pf.taps));
        }
        if pf.seq_id == seq_id {
            self.model.discard_uncommitted_verify(&mut slot.state);
        } else if let Some(other) = self.states.get_mut(pf.seq_id) {
            self.model.discard_uncommitted_verify(&mut other.state);
        }
        None
    }

    fn take_matching_tree_prefetch(
        &mut self,
        seq_id: usize,
        start: usize,
        verify_ids: &[u32],
        plan: &SpecTreePlan,
        slot: &mut Slot<M::Cache, M::SpecState>,
    ) -> Option<(Tensor, Vec<Tensor>)> {
        let pf = self.prefetched_single.take()?;
        if pf.seq_id == seq_id
            && pf.start == start
            && pf.verify_ids == verify_ids
            && matches!(&pf.kind, PrefetchedSingleKind::Tree(saved) if saved == plan)
        {
            return Some((pf.streams, pf.taps));
        }
        if pf.seq_id == seq_id {
            self.model.discard_uncommitted_verify(&mut slot.state);
        } else if let Some(other) = self.states.get_mut(pf.seq_id) {
            self.model.discard_uncommitted_verify(&mut other.state);
        }
        None
    }

    fn next_single_spec_budget(
        &self,
        row: &StepRow,
        next_start: usize,
        emitted_len: usize,
        next_k: usize,
        slot_cap: usize,
    ) -> Option<usize> {
        let next_rem = row.max_new_remaining.saturating_sub(emitted_len);
        let no_grow = slot_cap.saturating_sub(next_start + MAX_TREE_VERIFY_ROWS) >= GROW_AHEAD
            || row.capacity <= slot_cap;
        if next_rem <= 1 || !no_grow {
            return None;
        }
        let cap_margin = if self.caps.capacity(row.seq_id).is_some()
            && next_rem > slot_cap.saturating_sub(next_start)
        {
            GROW_AHEAD
        } else {
            1
        };
        let next_max_k = next_k
            .min(MAX_BLOCK)
            .min(slot_cap.saturating_sub(next_start + cap_margin))
            .min(next_rem.saturating_sub(1));
        (next_max_k > 0).then_some(next_max_k)
    }

    pub(super) fn try_stage0_linear_spec_ahead(
        &mut self,
        ctx: LinearSpecAheadCtx<'_>,
        slot: &mut Slot<M::Cache, M::SpecState>,
    ) -> Result<Option<HeldSingleSpec>> {
        if ctx.stopped || ctx.emitted.is_empty() {
            return Ok(None);
        }
        let bonus = *ctx.emitted.last().expect("checked non-empty");
        let pld_pred = self.predict_stage0_pld_drafts(
            ctx.row.seq_id,
            &slot.tokens,
            bonus,
            ctx.next_k,
            &ctx.row.stop_tokens,
        );
        if !ctx.row.can_lookahead
            || !self.prefilling.is_empty()
            || self.lookahead.has_prompts()
            || !self.model.supports_discardable_verify(&slot.state)
        {
            return Ok(None);
        }
        let Some(next_max_k) = self.next_single_spec_budget(
            ctx.row,
            ctx.next_start,
            ctx.emitted.len(),
            ctx.next_k,
            slot.capacity,
        ) else {
            return Ok(None);
        };
        let predicted = self
            .model
            .propose_spec_ahead_drafts(
                &slot.spec,
                &slot.tokens,
                bonus,
                ctx.next_k,
                &ctx.row.stop_tokens,
            )
            .or(pld_pred);
        let Some(mut drafts) = predicted else {
            return Ok(None);
        };
        slot.tool_json
            .boost_drafts(&mut drafts, ctx.next_k, &ctx.row.stop_tokens);
        let k_eff = drafts.len().min(next_max_k);
        if k_eff == 0 {
            return Ok(None);
        }
        let v_rows = 1 + k_eff;
        let mut verify_ids = Vec::with_capacity(v_rows);
        verify_ids.push(bonus);
        verify_ids.extend_from_slice(&drafts[..k_eff]);
        let ids = Tensor::from_slice(&verify_ids, (1, v_rows), self.model.device())?;
        let (out, taps) = self.model.forward_verify_head(
            &mut slot.state,
            &mut slot.spec,
            Glm5NextStageIn::Ids(&ids),
            VerifyHead::Greedy,
            ctx.graph,
        )?;
        let Glm5NextStageOut::Streams(streams) = out else {
            bail!("first stage spec-ahead verify pass did not return streams");
        };
        Ok(Some(HeldSingleSpec {
            start: ctx.next_start,
            verify_ids,
            kind: PrefetchedSingleKind::Linear,
            streams,
            taps,
        }))
    }

    pub(super) fn settle_stage0_linear_spec_ahead(
        &mut self,
        ctx: LinearSpecSettleCtx<'_>,
        slot: &mut Slot<M::Cache, M::SpecState>,
        held: Option<HeldSingleSpec>,
    ) -> Result<()> {
        if ctx.stopped || ctx.emitted.is_empty() {
            if held.is_some() {
                self.model.discard_uncommitted_verify(&mut slot.state);
            }
            return Ok(());
        }
        let Some(next_max_k) = self.next_single_spec_budget(
            ctx.row,
            ctx.next_start,
            ctx.emitted.len(),
            ctx.final_drafts.len(),
            slot.capacity,
        ) else {
            if held.is_some() {
                self.model.discard_uncommitted_verify(&mut slot.state);
            }
            return Ok(());
        };
        let k_eff = ctx.final_drafts.len().min(next_max_k);
        if k_eff == 0 {
            if held.is_some() {
                self.model.discard_uncommitted_verify(&mut slot.state);
            }
            return Ok(());
        }
        let bonus = *ctx.emitted.last().expect("checked non-empty");
        let mut expected_ids = Vec::with_capacity(1 + k_eff);
        expected_ids.push(bonus);
        expected_ids.extend_from_slice(&ctx.final_drafts[..k_eff]);
        if let Some(held) = held {
            if held.start == ctx.next_start && held.verify_ids == expected_ids {
                self.prefetched_single = Some(PrefetchedSingleSpec {
                    seq_id: ctx.row.seq_id,
                    start: held.start,
                    verify_ids: held.verify_ids,
                    kind: held.kind,
                    streams: held.streams,
                    taps: held.taps,
                });
                return Ok(());
            }
            self.model.discard_uncommitted_verify(&mut slot.state);
        }
        if ctx.graph
            && ctx.row.can_lookahead
            && self.prefilling.is_empty()
            && !self.lookahead.has_prompts()
            && self.is_real_stage_model()
            && self.model.supports_discardable_verify(&slot.state)
        {
            let v_rows = expected_ids.len();
            let ids = Tensor::from_slice(&expected_ids, (1, v_rows), self.model.device())?;
            let (out, taps) = self.model.forward_verify_head(
                &mut slot.state,
                &mut slot.spec,
                Glm5NextStageIn::Ids(&ids),
                VerifyHead::Greedy,
                true,
            )?;
            let Glm5NextStageOut::Streams(streams) = out else {
                bail!("first stage post-exchange verify prefetch did not return streams");
            };
            self.prefetched_single = Some(PrefetchedSingleSpec {
                seq_id: ctx.row.seq_id,
                start: ctx.next_start,
                verify_ids: expected_ids,
                kind: PrefetchedSingleKind::Linear,
                streams,
                taps,
            });
        }
        Ok(())
    }

    fn forward_tree_verify_mode(
        &self,
        cache: &mut M::Cache,
        spec: &mut M::SpecState,
        plan: &SpecTreePlan,
        input: Glm5NextStageIn<'_>,
        graph: bool,
    ) -> Result<(Glm5NextStageOut, Vec<Tensor>)> {
        #[cfg(feature = "v100")]
        if let (Some(sm), Some(c), Some(sp)) = (
            (&self.model as &dyn std::any::Any).downcast_ref::<Glm5NextStageModel>(),
            (cache as &mut dyn std::any::Any).downcast_mut::<Glm5NextCache>(),
            (spec as &mut dyn std::any::Any).downcast_mut::<Glm5NextSpecState>(),
        ) {
            return sm.forward_tree_verify_graph_impl(c, sp, plan, input, graph);
        }
        let _ = graph;
        self.model.forward_tree_verify(cache, spec, plan, input)
    }

    fn try_stage0_tree_spec_ahead(
        &mut self,
        ctx: TreeSpecAheadCtx<'_>,
        slot: &mut Slot<M::Cache, M::SpecState>,
    ) -> Result<Option<HeldSingleSpec>> {
        if ctx.stopped
            || ctx.emitted.is_empty()
            || ctx.next_k >= MIN_TREE_SPEC_K
            || !ctx.row.can_lookahead
            || !self.prefilling.is_empty()
            || self.lookahead.has_prompts()
            || !self.model.supports_discardable_verify(&slot.state)
        {
            return Ok(None);
        }
        let Some(next_max_k) = self.next_single_spec_budget(
            ctx.row,
            ctx.next_start,
            ctx.emitted.len(),
            ctx.next_k,
            slot.capacity,
        ) else {
            return Ok(None);
        };
        let bonus = *ctx.emitted.last().expect("checked non-empty");
        let Some(mut drafts) = self.model.propose_spec_ahead_drafts(
            &slot.spec,
            &slot.tokens,
            bonus,
            ctx.next_k,
            &ctx.row.stop_tokens,
        ) else {
            return Ok(None);
        };
        slot.tool_json
            .boost_drafts(&mut drafts, ctx.next_k, &ctx.row.stop_tokens);
        let next_max_verify_rows = slot
            .capacity
            .saturating_sub(ctx.next_start)
            .min(MAX_TREE_VERIFY_ROWS);
        let plan =
            SpecTreePlan::linear(drafts).truncate_for_budget(next_max_k, next_max_verify_rows);
        if plan.primary.is_empty() {
            return Ok(None);
        }
        let verify_ids = plan.verify_tokens(bonus);
        let v_rows = verify_ids.len();
        let ids = Tensor::from_slice(&verify_ids, (1, v_rows), self.model.device())?;
        let (out, taps) = self.forward_tree_verify_mode(
            &mut slot.state,
            &mut slot.spec,
            &plan,
            Glm5NextStageIn::Ids(&ids),
            ctx.graph,
        )?;
        let Glm5NextStageOut::Streams(streams) = out else {
            bail!("first stage tree spec-ahead pass did not return streams");
        };
        Ok(Some(HeldSingleSpec {
            start: ctx.next_start,
            verify_ids,
            kind: PrefetchedSingleKind::Tree(plan),
            streams,
            taps,
        }))
    }

    fn settle_stage0_tree_spec_ahead(
        &mut self,
        ctx: TreeSpecSettleCtx<'_>,
        slot: &mut Slot<M::Cache, M::SpecState>,
        held: Option<HeldSingleSpec>,
    ) -> Result<()> {
        let Some(final_tree) = ctx
            .final_tree
            .filter(|_| !ctx.stopped && !ctx.emitted.is_empty())
        else {
            if held.is_some() {
                self.model.discard_uncommitted_verify(&mut slot.state);
            }
            return Ok(());
        };
        let Some(next_max_k) = self.next_single_spec_budget(
            ctx.row,
            ctx.next_start,
            ctx.emitted.len(),
            self.active_draft_budget(slot),
            slot.capacity,
        ) else {
            if held.is_some() {
                self.model.discard_uncommitted_verify(&mut slot.state);
            }
            return Ok(());
        };
        let next_max_verify_rows = slot
            .capacity
            .saturating_sub(ctx.next_start)
            .min(MAX_TREE_VERIFY_ROWS);
        let expected_plan = final_tree.truncate_for_budget(next_max_k, next_max_verify_rows);
        if expected_plan.primary.is_empty() {
            if held.is_some() {
                self.model.discard_uncommitted_verify(&mut slot.state);
            }
            return Ok(());
        }
        let bonus = *ctx.emitted.last().expect("checked non-empty");
        let expected_ids = expected_plan.verify_tokens(bonus);
        if let Some(held) = held {
            if held.start == ctx.next_start
                && held.verify_ids == expected_ids
                && matches!(&held.kind, PrefetchedSingleKind::Tree(saved) if saved == &expected_plan)
            {
                self.prefetched_single = Some(PrefetchedSingleSpec {
                    seq_id: ctx.row.seq_id,
                    start: held.start,
                    verify_ids: held.verify_ids,
                    kind: held.kind,
                    streams: held.streams,
                    taps: held.taps,
                });
                return Ok(());
            }
            self.model.discard_uncommitted_verify(&mut slot.state);
        }
        if ctx.graph
            && ctx.row.can_lookahead
            && self.prefilling.is_empty()
            && !self.lookahead.has_prompts()
            && self.is_real_stage_model()
            && self.model.supports_discardable_verify(&slot.state)
        {
            let v_rows = expected_ids.len();
            let ids = Tensor::from_slice(&expected_ids, (1, v_rows), self.model.device())?;
            let (out, taps) = self.forward_tree_verify_mode(
                &mut slot.state,
                &mut slot.spec,
                &expected_plan,
                Glm5NextStageIn::Ids(&ids),
                true,
            )?;
            let Glm5NextStageOut::Streams(streams) = out else {
                bail!("first stage post-exchange tree prefetch did not return streams");
            };
            self.prefetched_single = Some(PrefetchedSingleSpec {
                seq_id: ctx.row.seq_id,
                start: ctx.next_start,
                verify_ids: expected_ids,
                kind: PrefetchedSingleKind::Tree(expected_plan),
                streams,
                taps,
            });
        }
        Ok(())
    }

    pub(super) fn try_single_sparse_topk_verify(
        &self,
        ctx: SingleSparseVerifyCtx<'_>,
        slot: &mut Slot<M::Cache, M::SpecState>,
        stage_in: Glm5NextStageIn<'_>,
    ) -> Result<Option<((usize, u32), Vec<Tensor>)>> {
        #[cfg(feature = "v100")]
        {
            let Some((inv_temperature, top_k, top_p, min_p)) =
                sample_to_sparse_topk_params(ctx.sample)
            else {
                return Ok(None);
            };
            let (Some(sm), Some(cache), Some(spec)) = (
                (&self.model as &dyn std::any::Any).downcast_ref::<Glm5NextStageModel>(),
                (&mut slot.state as &mut dyn std::any::Any).downcast_mut::<Glm5NextCache>(),
                (&mut slot.spec as &mut dyn std::any::Any).downcast_mut::<Glm5NextSpecState>(),
            ) else {
                return Ok(None);
            };
            let (sparse_out, own_taps) =
                sm.forward_verify_sparse_topk_impl(cache, spec, stage_in, ctx.graph)?;
            let drafts = &ctx.verify_ids[1..];
            let k_eff = drafts.len();
            let bits = ctx.sample.uniform_bits;
            let accept_uniforms: Vec<f32> = (0..k_eff)
                .map(|idx| {
                    derive_spec_uniform(ctx.seq_id, ctx.start, SPEC_ACCEPT_STREAM, idx, bits)
                        .clamp(0.0, MAX_STOCHASTIC_UNIFORM)
                })
                .collect();
            let bonus_uniform =
                derive_spec_uniform(ctx.seq_id, ctx.start, SPEC_BONUS_STREAM, 0, bits)
                    .clamp(0.0, MAX_STOCHASTIC_UNIFORM);
            let sparse_snap = SpecDrafts::sparse_proposal(spec).cloned();
            let (q_token_ids, q_probs, q_width) =
                sparse_proposal_views(sparse_snap.as_ref(), k_eff);
            let outcomes = sparse_out.reject_and_sample_slots(&[SparseVerifySlotSpec {
                row_offset: 0,
                drafts,
                q_token_ids,
                q_probs,
                q_width,
                inv_temperature,
                top_k,
                top_p,
                min_p,
                accept_uniforms: &accept_uniforms,
                bonus_uniform,
            }])?;
            let outcome = *outcomes
                .first()
                .context("sparse top-k single-slot verify produced no outcome")?;
            return Ok(Some((outcome, own_taps)));
        }
        #[cfg(not(feature = "v100"))]
        {
            let _ = (ctx, slot, stage_in);
            Ok(None)
        }
    }

    fn try_multi_sparse_topk_verify(
        &self,
        mb: &MultiSpecStage1Mb<'_>,
        slots: &mut [(usize, Slot<M::Cache, M::SpecState>)],
        stage_in: Glm5NextStageIn<'_>,
        graph: bool,
    ) -> Result<Option<(Vec<(usize, u32)>, Vec<Tensor>)>> {
        #[cfg(feature = "v100")]
        {
            let n_slots = mb.rows.len();
            let mut params = Vec::with_capacity(n_slots);
            for &sample in mb.specs {
                let Some(p) = sample_to_sparse_topk_params(sample) else {
                    return Ok(None);
                };
                params.push(p);
            }
            let Some(sm) = (&self.model as &dyn std::any::Any).downcast_ref::<Glm5NextStageModel>()
            else {
                return Ok(None);
            };
            let (sparse_out, own_taps) = {
                let mut cache_refs: Vec<&mut Glm5NextCache> = Vec::with_capacity(n_slots);
                let mut spec_refs: Vec<&mut Glm5NextSpecState> = Vec::with_capacity(n_slots);
                for (_, slot) in slots.iter_mut() {
                    let (Some(c), Some(sp)) = (
                        (&mut slot.state as &mut dyn std::any::Any).downcast_mut::<Glm5NextCache>(),
                        (&mut slot.spec as &mut dyn std::any::Any)
                            .downcast_mut::<Glm5NextSpecState>(),
                    ) else {
                        return Ok(None);
                    };
                    cache_refs.push(c);
                    spec_refs.push(sp);
                }
                sm.forward_multi_verify_sparse_topk_impl(
                    &mb.prep.slices,
                    &mut cache_refs,
                    &mut spec_refs,
                    stage_in,
                    graph,
                )?
            };
            let mut accept_vecs: Vec<Vec<f32>> = Vec::with_capacity(n_slots);
            let mut bonus_uniforms: Vec<f32> = Vec::with_capacity(n_slots);
            for i in 0..n_slots {
                let drafts_i = &mb.prep.slot_verify[i][1..];
                let p = mb.rows[i].start;
                let bits = mb.specs[i].uniform_bits;
                if drafts_i.is_empty() {
                    accept_vecs.push(Vec::new());
                    bonus_uniforms.push(mb.specs[i].uniform().clamp(0.0, MAX_STOCHASTIC_UNIFORM));
                } else {
                    accept_vecs.push(
                        (0..drafts_i.len())
                            .map(|idx| {
                                derive_spec_uniform(
                                    mb.rows[i].seq_id,
                                    p,
                                    SPEC_ACCEPT_STREAM,
                                    idx,
                                    bits,
                                )
                                .clamp(0.0, MAX_STOCHASTIC_UNIFORM)
                            })
                            .collect(),
                    );
                    bonus_uniforms.push(
                        derive_spec_uniform(mb.rows[i].seq_id, p, SPEC_BONUS_STREAM, 0, bits)
                            .clamp(0.0, MAX_STOCHASTIC_UNIFORM),
                    );
                }
            }
            let mut slot_specs = Vec::with_capacity(n_slots);
            for i in 0..n_slots {
                let drafts_i = &mb.prep.slot_verify[i][1..];
                let (inv_temperature, top_k, top_p, min_p) = params[i];
                let (q_token_ids, q_probs, q_width) =
                    sparse_proposal_views(slots[i].1.spec.sparse_proposal(), drafts_i.len());
                slot_specs.push(SparseVerifySlotSpec {
                    row_offset: mb.prep.slices[i].offset,
                    drafts: drafts_i,
                    q_token_ids,
                    q_probs,
                    q_width,
                    inv_temperature,
                    top_k,
                    top_p,
                    min_p,
                    accept_uniforms: &accept_vecs[i],
                    bonus_uniform: bonus_uniforms[i],
                });
            }
            let outcomes = sparse_out.reject_and_sample_slots(&slot_specs)?;
            return Ok(Some((outcomes, own_taps)));
        }
        #[cfg(not(feature = "v100"))]
        {
            let _ = (mb, slots, stage_in, graph);
            Ok(None)
        }
    }

    pub(super) fn run_tree_speculative_slot(
        &mut self,
        row: &StepRow,
        slot: &mut Slot<M::Cache, M::SpecState>,
        max_k: usize,
    ) -> Result<StepOutput> {
        let p = row.start;
        let t_last = row.tokens[0];
        let max_verify_rows = slot.capacity.saturating_sub(p).min(MAX_TREE_VERIFY_ROWS);
        let base_plan = match slot.spec.tree() {
            Some(tree) => tree.clone(),
            None => SpecTreePlan::linear(slot.spec.drafts().to_vec()),
        };
        let plan = base_plan.truncate_for_budget(max_k, max_verify_rows);
        if plan.primary.is_empty() {
            self.discard_prefetched_single_checked_out(row.seq_id, slot);
            return self.run_tree_speculative_reseed(p, t_last, row, slot);
        }

        let verify_ids = plan.verify_tokens(t_last);
        let v_rows = verify_ids.len();
        let graph = self.cfg.decode == Glm5NextDecode::Graph;
        let stage = self.stage.clone();
        let runtime = stage.as_deref();
        let forward = runtime.map(StageRuntime::begin_forward);

        if self.embed && !self.head {
            let (Some(runtime), Some(forward)) = (runtime, &forward) else {
                bail!("a speculative stage without the head needs a pipeline link");
            };
            let (streams, taps) =
                match self.take_matching_tree_prefetch(row.seq_id, p, &verify_ids, &plan, slot) {
                    Some(pair) => pair,
                    None => {
                        let ids =
                            Tensor::from_slice(&verify_ids, (1, v_rows), self.model.device())?;
                        let (out, taps) = self.forward_tree_verify_mode(
                            &mut slot.state,
                            &mut slot.spec,
                            &plan,
                            Glm5NextStageIn::Ids(&ids),
                            graph,
                        )?;
                        let Glm5NextStageOut::Streams(streams) = out else {
                            bail!("first stage tree verify pass did not return streams");
                        };
                        (streams, taps)
                    }
                };
            self.hand_off_tapped(forward, &streams, Some(&taps), v_rows)?;
            let argmax = exchange_tokens(runtime, v_rows, None)?;
            let (accepted_nodes, committed, emitted, stopped) = {
                let gear = self.think_gears.entry(row.seq_id).or_default();
                decide_tree_verify_slot(
                    TreeVerifyDecisionArgs {
                        plan: &plan,
                        verify_ids: &verify_ids,
                        raw_argmax: &argmax,
                        max_new_remaining: row.max_new_remaining,
                        stop_tokens: &row.stop_tokens,
                    },
                    slot,
                    gear,
                )?
            };
            self.model
                .commit_tree_verified(&mut slot.state, &accepted_nodes)?;
            slot.tokens.extend_from_slice(&committed);
            self.warm_ahead()?;
            let next_k = self.active_draft_budget(slot);
            let held = self.try_stage0_tree_spec_ahead(
                TreeSpecAheadCtx {
                    row,
                    next_start: p + committed.len(),
                    emitted: &emitted,
                    next_k,
                    stopped,
                    graph,
                },
                slot,
            )?;
            let wire_words = exchange_tokens(runtime, TREE_WIRE_WORDS, None)?;
            forward.finish()?;
            if stopped {
                if let Err(err) = self.settle_stage0_tree_spec_ahead(
                    TreeSpecSettleCtx {
                        row,
                        next_start: p + committed.len(),
                        emitted: &emitted,
                        final_tree: None,
                        stopped: true,
                        graph,
                    },
                    slot,
                    held,
                ) {
                    if !crate::utils::cuda_oom_ctx::cuda_context_is_healthy()
                        || crate::utils::cuda_oom_ctx::is_sticky_device_rendered(&format!(
                            "{err:#}"
                        ))
                    {
                        return Err(err);
                    }
                    self.model.discard_uncommitted_verify(&mut slot.state);
                    self.discard_prefetched_single_checked_out(row.seq_id, slot);
                    tracing::warn!(
                        seq = row.seq_id,
                        "stage0 tree spec prefetch degraded: {err:#}"
                    );
                }
                slot.spec.set_drafts(Vec::new());
            } else {
                let next_tree = decode_tree_wire(&wire_words, next_k)?;
                if let Err(err) = self.settle_stage0_tree_spec_ahead(
                    TreeSpecSettleCtx {
                        row,
                        next_start: p + committed.len(),
                        emitted: &emitted,
                        final_tree: Some(&next_tree),
                        stopped: false,
                        graph,
                    },
                    slot,
                    held,
                ) {
                    if !crate::utils::cuda_oom_ctx::cuda_context_is_healthy()
                        || crate::utils::cuda_oom_ctx::is_sticky_device_rendered(&format!(
                            "{err:#}"
                        ))
                    {
                        return Err(err);
                    }
                    self.model.discard_uncommitted_verify(&mut slot.state);
                    self.discard_prefetched_single_checked_out(row.seq_id, slot);
                    tracing::warn!(
                        seq = row.seq_id,
                        "stage0 tree spec prefetch degraded: {err:#}"
                    );
                }
                slot.spec.set_tree(Some(next_tree));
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
        let (out, own_taps) =
            self.forward_tree_verify_mode(&mut slot.state, &mut slot.spec, &plan, stage_in, graph)?;
        let raw_argmax = read_verify_argmax(&self.model, out)?;
        if let Some(runtime) = runtime {
            let _ = exchange_tokens(runtime, v_rows, Some(&raw_argmax))?;
        }
        let (accepted_nodes, committed, emitted, stopped) = {
            let gear = self.think_gears.entry(row.seq_id).or_default();
            decide_tree_verify_slot(
                TreeVerifyDecisionArgs {
                    plan: &plan,
                    verify_ids: &verify_ids,
                    raw_argmax: &raw_argmax,
                    max_new_remaining: row.max_new_remaining,
                    stop_tokens: &row.stop_tokens,
                },
                slot,
                gear,
            )?
        };
        self.model
            .commit_tree_verified(&mut slot.state, &accepted_nodes)?;
        slot.tokens.extend_from_slice(&committed);
        let next_k = self.active_draft_budget(slot);
        let m = accepted_nodes.len() - 1;
        let wire_words = if stopped {
            [0u32; TREE_WIRE_WORDS]
        } else {
            let bonus = *emitted
                .last()
                .context("tree speculative verify emitted no token")?;
            let mut proposed = self.model.propose_tree_drafts(
                &mut slot.spec,
                Some(TapInput {
                    front: &front_taps,
                    own: &own_taps,
                    offset: 0,
                    len: v_rows,
                    first_pos: p,
                }),
                Some(&accepted_nodes),
                bonus,
                p + m,
                next_k,
            )?;
            boost_tree_plan(slot, &mut proposed, next_k, &row.stop_tokens);
            encode_tree_wire(&proposed)
        };
        let final_tree = if let Some(runtime) = runtime {
            let ex_words = exchange_tokens(runtime, TREE_WIRE_WORDS, Some(&wire_words))?;
            if let Some(forward) = &forward {
                forward.finish()?;
            }
            decode_tree_wire(&ex_words, next_k)?
        } else {
            decode_tree_wire(&wire_words, next_k)?
        };
        if stopped {
            slot.spec.set_drafts(Vec::new());
        } else {
            slot.spec.set_tree(Some(final_tree));
        }
        Ok(StepOutput::ExchangedTokens(emitted))
    }

    pub(super) fn run_tree_speculative_reseed(
        &mut self,
        p: usize,
        t_last: u32,
        row: &StepRow,
        slot: &mut Slot<M::Cache, M::SpecState>,
    ) -> Result<StepOutput> {
        Self::catch_up_slot_with_current(&mut self.think_gears, row.seq_id, slot, t_last);
        let record_rows = 1 + TREE_WIRE_WORDS;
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
            let first = self.observe_seq_token(row.seq_id, slot, exchanged[0], true);
            if row.stop_tokens.contains(&first) || row.max_new_remaining <= 1 {
                slot.spec.set_drafts(Vec::new());
            } else {
                let next_k = self.active_draft_budget(slot);
                let next_tree = decode_tree_wire(&exchanged[1..], next_k)?;
                slot.spec.set_tree(Some(next_tree));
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
        let (out, own_taps) =
            self.model
                .forward_tapped(&mut slot.state, stage_in, TapPath::Decode)?;
        slot.tokens.push(t_last);
        let Glm5NextStageOut::Logits(logits) = out else {
            bail!("head stage tapped decode did not return logits");
        };
        let raw_first = *self
            .model
            .verify_greedy_ids(&logits)?
            .last()
            .context("tapped decode produced no logits")?;
        let first = self.observe_seq_token(row.seq_id, slot, raw_first, true);
        let stopped = row.stop_tokens.contains(&first) || row.max_new_remaining <= 1;
        let next_k = self.active_draft_budget(slot);
        let wire_words = if stopped {
            [0u32; TREE_WIRE_WORDS]
        } else {
            let mut proposed = self.model.propose_tree_drafts(
                &mut slot.spec,
                Some(TapInput {
                    front: &front_taps,
                    own: &own_taps,
                    offset: 0,
                    len: 1,
                    first_pos: p,
                }),
                None,
                first,
                p,
                next_k,
            )?;
            boost_tree_plan(slot, &mut proposed, next_k, &row.stop_tokens);
            encode_tree_wire(&proposed)
        };
        let final_tree = if let Some(runtime) = runtime {
            let mut published = Vec::with_capacity(record_rows);
            published.push(raw_first);
            published.extend_from_slice(&wire_words);
            let exchanged = exchange_tokens(runtime, record_rows, Some(&published))?;
            if let Some(forward) = &forward {
                forward.finish()?;
            }
            decode_tree_wire(&exchanged[1..], next_k)?
        } else {
            decode_tree_wire(&wire_words, next_k)?
        };
        if stopped {
            slot.spec.set_drafts(Vec::new());
        } else {
            slot.spec.set_tree(Some(final_tree));
        }
        Ok(StepOutput::ExchangedTokens(vec![first]))
    }

    pub(super) fn finish_tree_speculative_prefill(
        &mut self,
        seq_id: usize,
        slot: &mut Slot<M::Cache, M::SpecState>,
        raw_logits: Option<Tensor>,
        prompt_len: usize,
        stop_tokens: &[u32],
    ) -> Result<StepOutput> {
        let record_rows = 1 + TREE_WIRE_WORDS;
        let stage = self.stage.clone();
        if self.embed && !self.head {
            let runtime = stage
                .as_deref()
                .context("speculative first stage requires a pipeline link")?;
            let exchanged = exchange_tokens(runtime, record_rows, None)?;
            let first = self.observe_seq_token(seq_id, slot, exchanged[0], true);
            if stop_tokens.contains(&first) {
                slot.spec.set_drafts(Vec::new());
            } else {
                let next_k = self.active_draft_budget(slot);
                let next_tree = decode_tree_wire(&exchanged[1..], next_k)?;
                slot.spec.set_tree(Some(next_tree));
            }
            return Ok(StepOutput::ExchangedTokens(vec![first]));
        }

        let logits = raw_logits.context("speculative prefill on head stage produced no logits")?;
        let raw_first = *self
            .model
            .verify_greedy_ids(&logits)?
            .last()
            .context("speculative prefill produced empty logits")?;
        let first = self.observe_seq_token(seq_id, slot, raw_first, true);
        let stopped = stop_tokens.contains(&first);
        let next_k = self.active_draft_budget(slot);
        let wire_words = if stopped {
            [0u32; TREE_WIRE_WORDS]
        } else {
            let mut proposed = self.model.propose_tree_drafts(
                &mut slot.spec,
                None,
                None,
                first,
                prompt_len - 1,
                next_k,
            )?;
            boost_tree_plan(slot, &mut proposed, next_k, stop_tokens);
            encode_tree_wire(&proposed)
        };
        let final_tree = if let Some(runtime) = stage.as_deref() {
            let mut published = Vec::with_capacity(record_rows);
            published.push(raw_first);
            published.extend_from_slice(&wire_words);
            let exchanged = exchange_tokens(runtime, record_rows, Some(&published))?;
            decode_tree_wire(&exchanged[1..], next_k)?
        } else {
            decode_tree_wire(&wire_words, next_k)?
        };
        if stopped {
            slot.spec.set_drafts(Vec::new());
        } else {
            slot.spec.set_tree(Some(final_tree));
        }
        Ok(StepOutput::ExchangedTokens(vec![first]))
    }
}

#[cfg(test)]
mod spec_runner_tests {
    use std::{
        collections::HashMap,
        num::NonZeroUsize,
        sync::{
            atomic::{AtomicUsize, Ordering},
            Arc, Mutex,
        },
    };

    use candle_core::{DType, Device, Tensor};

    use super::{
        super::{
            super::{
                options::{
                    Glm5NextDecode, Glm5NextHandoff, Glm5NextHead, Glm5NextMicrobatches,
                    DEFAULT_SHARED_ROWS,
                },
                serve_tuning::{Glm5NextServeTuning, Glm5NextSwitch},
            },
            CheckpointView, ChunkOutcome, ChunkRequest, PrefixInit, RunnerConfig,
        },
        *,
    };
    use crate::{
        models::glm5_next::{
            config::Glm5NextKvFormat,
            prefix_cache::PrefixMatch,
            spec_multi::compact_tap_rows,
            stage::{Glm5NextHeadMode, Glm5NextStageSpec},
        },
        pipeline_parallel::{HandoffField, HandoffSpec, LoopbackLink, PipelineSchedule},
    };

    const VOCAB: usize = 32;
    const STREAMS: usize = 4;
    const SPEC_HIDDEN: usize = 16;
    const FIRST_TAPS: usize = 2;
    const OWN_TAPS: usize = 3;
    const LAYERS: usize = 4;
    const LARGE_STATE_CHUNK: usize = 4096;

    #[derive(Default)]
    struct FakeMultiCache {
        seqlen: usize,
        seen: Vec<u32>,
        pending: Vec<u32>,
    }

    #[derive(Default)]
    struct FakePrefix {
        entries: HashMap<Vec<u32>, Option<Tensor>>,
    }

    impl super::super::PrefixSwap<FakeMultiCache> for FakePrefix {
        type Hibernated = ();
    }

    #[derive(Default)]
    struct FakeSpecSlotState {
        drafts: Vec<u32>,
        sparse: Option<super::super::SparseDraftProposal>,
        tree: Option<SpecTreePlan>,
        ctx_filled: usize,
        ctx_next: usize,
        round_idx: usize,
    }

    impl SpecDrafts for FakeSpecSlotState {
        fn drafts(&self) -> &[u32] {
            &self.drafts
        }

        fn set_drafts(&mut self, drafts: Vec<u32>) {
            self.drafts = drafts;
            self.sparse = None;
            self.tree = None;
        }

        fn sparse_proposal(&self) -> Option<&super::super::SparseDraftProposal> {
            self.sparse.as_ref()
        }

        fn set_sampled_drafts(
            &mut self,
            drafts: Vec<u32>,
            sparse: Option<super::super::SparseDraftProposal>,
        ) {
            self.drafts = drafts;
            self.sparse = sparse;
            self.tree = None;
        }

        fn tree(&self) -> Option<&SpecTreePlan> {
            self.tree.as_ref()
        }

        fn set_tree(&mut self, tree: Option<SpecTreePlan>) {
            self.drafts = tree
                .as_ref()
                .map_or_else(Vec::new, |plan| plan.primary.clone());
            self.tree = tree;
        }
    }

    #[derive(Default)]
    struct FakeTelemetry {
        verify_calls: AtomicUsize,
        discard_calls: AtomicUsize,
        multi_verify_calls: AtomicUsize,
        multi_verify_max_slots: AtomicUsize,
        multi_verify_max_rows: AtomicUsize,
        multi_propose_calls: AtomicUsize,
        tree_verify_calls: AtomicUsize,
        tree_verify_max_rows: AtomicUsize,
        prefill_chunk_lengths: Mutex<Vec<usize>>,
        spec_ahead_queue: Mutex<std::collections::VecDeque<Option<Vec<u32>>>>,
    }

    struct FakeMultiTreeModel {
        spec: Glm5NextStageSpec,
        device: Device,
        multi_enabled: bool,
        tree_enabled: bool,
        has_cold_tier: bool,
        evicted_cold_blocks: bool,
        good_cycle: Vec<usize>,
        telemetry: Arc<FakeTelemetry>,
    }

    impl FakeMultiTreeModel {
        fn new(
            embed: bool,
            head: bool,
            multi_enabled: bool,
            tree_enabled: bool,
            good_cycle: Vec<usize>,
            telemetry: Arc<FakeTelemetry>,
        ) -> Self {
            Self {
                spec: Glm5NextStageSpec {
                    layers: if embed && head {
                        0..LAYERS
                    } else if embed {
                        0..2
                    } else {
                        2..LAYERS
                    },
                    embed,
                    head,
                },
                device: Device::Cpu,
                multi_enabled,
                tree_enabled,
                has_cold_tier: false,
                evicted_cold_blocks: false,
                good_cycle,
                telemetry,
            }
        }

        fn with_cold_tier(mut self, has_cold_tier: bool, evicted_cold_blocks: bool) -> Self {
            self.has_cold_tier = has_cold_tier;
            self.evicted_cold_blocks = evicted_cold_blocks;
            self
        }

        fn own_tap_count(&self) -> usize {
            if self.spec.embed && self.spec.head {
                FIRST_TAPS + OWN_TAPS
            } else if self.spec.head {
                OWN_TAPS
            } else {
                FIRST_TAPS
            }
        }

        fn row_elems() -> usize {
            STREAMS * SPEC_HIDDEN + FIRST_TAPS * SPEC_HIDDEN
        }

        fn encode_ids(&self, ids: &Tensor) -> Result<(Tensor, Vec<u32>)> {
            let tokens = ids.flatten_all()?.to_vec1::<u32>()?;
            let rows = tokens.len();
            let mut vals = Vec::with_capacity(rows * STREAMS * SPEC_HIDDEN);
            for &tok in &tokens {
                vals.extend(std::iter::repeat_n(tok as f32, STREAMS * SPEC_HIDDEN));
            }
            Ok((
                Tensor::from_vec(vals, (1, rows, STREAMS, SPEC_HIDDEN), &self.device)?,
                tokens,
            ))
        }

        fn decode_streams(streams: &Tensor) -> Result<Vec<u32>> {
            let flat = streams.flatten_all()?.to_vec1::<f32>()?;
            Ok(flat
                .chunks(STREAMS * SPEC_HIDDEN)
                .map(|chunk| chunk[0] as u32)
                .collect())
        }

        fn make_taps(&self, tokens: &[u32], count: usize) -> Result<Vec<Tensor>> {
            let rows = tokens.len();
            let mut out = Vec::with_capacity(count);
            for tap_idx in 0..count {
                let mut vals = Vec::with_capacity(rows * SPEC_HIDDEN);
                for &tok in tokens {
                    vals.extend(std::iter::repeat_n(
                        (tok as usize * 10 + tap_idx) as f32,
                        SPEC_HIDDEN,
                    ));
                }
                out.push(Tensor::from_vec(vals, (rows, SPEC_HIDDEN), &self.device)?);
            }
            Ok(out)
        }

        fn logits_for_tokens(&self, tokens: &[u32]) -> Result<Tensor> {
            let mut vals = vec![0.0f32; tokens.len() * VOCAB];
            for (row, &tok) in tokens.iter().enumerate() {
                let next = (tok as usize + 1) % VOCAB;
                vals[row * VOCAB + next] = 10.0;
            }
            Ok(Tensor::from_vec(
                vals,
                (1, tokens.len(), VOCAB),
                &self.device,
            )?)
        }

        fn advance_drafter_ctx(
            &self,
            spec: &mut FakeSpecSlotState,
            tap: &TapInput<'_>,
        ) -> Result<()> {
            ensure!(self.spec.head, "only head stage owns drafter");
            let expected_front = if self.spec.embed { 0 } else { FIRST_TAPS };
            let expected_own = self.own_tap_count();
            ensure!(
                tap.front.len() == expected_front && tap.own.len() == expected_own,
                "expected {expected_front} + {expected_own} taps"
            );
            if spec.ctx_filled > 0 && spec.ctx_next != tap.first_pos {
                spec.ctx_filled = 0;
                spec.ctx_next = 0;
            }
            spec.ctx_filled += tap.len;
            spec.ctx_next = tap.first_pos + tap.len;
            Ok(())
        }
    }

    impl PassModel for FakeMultiTreeModel {
        type Cache = FakeMultiCache;
        type PrefixCache = FakePrefix;
        type SpecState = FakeSpecSlotState;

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

        fn new_cache(&self, _capacity: usize, _kv: Glm5NextKvFormat) -> Result<FakeMultiCache> {
            Ok(FakeMultiCache::default())
        }

        fn new_spec_state(&self) -> Result<FakeSpecSlotState> {
            Ok(FakeSpecSlotState::default())
        }

        fn new_prefix_cache(&self, _cfg: &RunnerConfig, _init: PrefixInit) -> FakePrefix {
            FakePrefix::default()
        }

        fn lookup_prefix(
            &self,
            prefix_cache: &mut FakePrefix,
            tokens: &[u32],
            _capacity: usize,
            cache: &mut FakeMultiCache,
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

        fn ensure_prefix_lookup_capacity(
            &self,
            prefix_cache: &FakePrefix,
            tokens: &[u32],
            _capacity: usize,
            _cache: &mut FakeMultiCache,
        ) -> Result<usize> {
            Ok(if prefix_cache.entries.contains_key(tokens) {
                tokens.len()
            } else {
                0
            })
        }

        fn save_checkpoint(
            &self,
            prefix_cache: &mut FakePrefix,
            _cache: &FakeMultiCache,
            view: CheckpointView<'_>,
        ) -> Result<()> {
            if view.has_exact_logits {
                prefix_cache
                    .entries
                    .insert(view.tokens.to_vec(), view.exact_logits.cloned());
            }
            Ok(())
        }

        fn seqlen(cache: &FakeMultiCache) -> usize {
            cache.seqlen
        }

        fn chunk_rows(_cache: &FakeMultiCache) -> usize {
            LARGE_STATE_CHUNK
        }

        fn forward(
            &self,
            cache: &mut FakeMultiCache,
            input: Glm5NextStageIn<'_>,
            _head: Glm5NextHeadMode,
            _graph: bool,
        ) -> Result<Glm5NextStageOut> {
            let (streams, tokens) = match input {
                Glm5NextStageIn::Ids(ids) => self.encode_ids(ids)?,
                Glm5NextStageIn::Streams(s) => (s.clone(), Self::decode_streams(s)?),
                Glm5NextStageIn::Embeds(_) => bail!("unexpected embeds"),
            };
            if tokens.len() > 1 {
                self.telemetry
                    .prefill_chunk_lengths
                    .lock()
                    .unwrap()
                    .push(tokens.len());
            }
            cache.seqlen += tokens.len();
            cache.seen.extend_from_slice(&tokens);
            if !self.spec.head {
                return Ok(Glm5NextStageOut::Streams(streams));
            }
            let last = *tokens.last().context("empty forward")?;
            Ok(Glm5NextStageOut::Logits(self.logits_for_tokens(&[last])?))
        }

        fn has_drafter(&self) -> bool {
            true
        }

        fn supports_multi_spec(&self) -> bool {
            self.multi_enabled
        }

        fn supports_tree_spec(&self) -> bool {
            self.tree_enabled
        }

        fn supports_tree_spec_slot(&self, _cache: &FakeMultiCache) -> bool {
            let staged = !(self.spec.embed && self.spec.head);
            self.tree_enabled
                && crate::pipeline::glm5_next_hf::stage_model::staged_supports_tree_spec(
                    staged,
                    self.has_cold_tier,
                    false,
                    !self.evicted_cold_blocks,
                )
        }

        fn supports_discardable_verify(&self, _cache: &FakeMultiCache) -> bool {
            let staged = !(self.spec.embed && self.spec.head);
            crate::pipeline::glm5_next_hf::stage_model::staged_supports_discardable_verify(
                staged,
                self.has_cold_tier,
                !self.evicted_cold_blocks,
            )
        }

        fn discard_uncommitted_verify(&self, cache: &mut FakeMultiCache) {
            self.telemetry.discard_calls.fetch_add(1, Ordering::Relaxed);
            cache.pending.clear();
        }

        fn propose_spec_ahead_drafts(
            &self,
            _spec: &FakeSpecSlotState,
            _committed: &[u32],
            _anchor: u32,
            max_drafts: usize,
            _stop_tokens: &[u32],
        ) -> Option<Vec<u32>> {
            let next = self
                .telemetry
                .spec_ahead_queue
                .lock()
                .unwrap()
                .pop_front()?;
            next.map(|mut d| {
                d.truncate(max_drafts);
                d
            })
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
                    ensure!(taps.len() == FIRST_TAPS, "wrong first-stage tap count");
                    for tap in taps {
                        parts.push(tap.reshape((rows, SPEC_HIDDEN))?);
                    }
                }
                None => parts.push(Tensor::zeros(
                    (rows, FIRST_TAPS * SPEC_HIDDEN),
                    DType::F32,
                    &self.device,
                )?),
            }
            Ok(Tensor::cat(&parts, 1)?)
        }

        fn unpack_handoff(&self, packed: &Tensor, rows: usize) -> Result<(Tensor, Vec<Tensor>)> {
            let streams = packed
                .narrow(1, 0, STREAMS * SPEC_HIDDEN)?
                .contiguous()?
                .reshape((1, rows, STREAMS, SPEC_HIDDEN))?;
            let taps = (0..FIRST_TAPS)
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
            cache: &mut FakeMultiCache,
            input: Glm5NextStageIn<'_>,
            _path: TapPath,
        ) -> Result<(Glm5NextStageOut, Vec<Tensor>)> {
            let (streams, tokens) = match input {
                Glm5NextStageIn::Ids(ids) => self.encode_ids(ids)?,
                Glm5NextStageIn::Streams(s) => (s.clone(), Self::decode_streams(s)?),
                Glm5NextStageIn::Embeds(_) => bail!("unexpected embeds"),
            };
            if tokens.len() > 1 {
                self.telemetry
                    .prefill_chunk_lengths
                    .lock()
                    .unwrap()
                    .push(tokens.len());
            }
            cache.seqlen += tokens.len();
            cache.seen.extend_from_slice(&tokens);
            if !self.spec.head {
                let taps = self.make_taps(&tokens, FIRST_TAPS)?;
                return Ok((Glm5NextStageOut::Streams(streams), taps));
            }
            let taps = self.make_taps(&tokens, self.own_tap_count())?;
            let last = *tokens.last().context("empty tapped forward")?;
            Ok((
                Glm5NextStageOut::Logits(self.logits_for_tokens(&[last])?),
                taps,
            ))
        }

        fn forward_verify(
            &self,
            cache: &mut FakeMultiCache,
            _spec: &mut FakeSpecSlotState,
            input: Glm5NextStageIn<'_>,
            _graph: bool,
        ) -> Result<(Glm5NextStageOut, Vec<Tensor>)> {
            let (streams, tokens) = match input {
                Glm5NextStageIn::Ids(ids) => self.encode_ids(ids)?,
                Glm5NextStageIn::Streams(s) => (s.clone(), Self::decode_streams(s)?),
                Glm5NextStageIn::Embeds(_) => bail!("unexpected embeds"),
            };
            self.telemetry.verify_calls.fetch_add(1, Ordering::Relaxed);
            cache.pending = tokens.clone();
            if !self.spec.head {
                let taps = self.make_taps(&tokens, FIRST_TAPS)?;
                return Ok((Glm5NextStageOut::Streams(streams), taps));
            }
            let taps = self.make_taps(&tokens, self.own_tap_count())?;
            Ok((
                Glm5NextStageOut::Logits(self.logits_for_tokens(&tokens)?),
                taps,
            ))
        }

        fn commit_verified(&self, cache: &mut FakeMultiCache, accepted_rows: usize) -> Result<()> {
            ensure!(
                accepted_rows >= 1 && accepted_rows <= cache.pending.len(),
                "invalid commit_verified({accepted_rows}) for pending len {}",
                cache.pending.len()
            );
            cache
                .seen
                .extend_from_slice(&cache.pending[..accepted_rows]);
            cache.seqlen += accepted_rows;
            cache.pending.clear();
            Ok(())
        }

        fn append_drafter_context(
            &self,
            spec: &mut FakeSpecSlotState,
            tap: TapInput<'_>,
        ) -> Result<()> {
            self.advance_drafter_ctx(spec, &tap)
        }

        fn propose_drafts(
            &self,
            spec: &mut FakeSpecSlotState,
            tap: Option<TapInput<'_>>,
            anchor: u32,
            last_pos: usize,
            max_drafts: usize,
        ) -> Result<Vec<u32>> {
            if let Some(tap) = tap {
                self.advance_drafter_ctx(spec, &tap)?;
            }
            ensure!(
                spec.ctx_filled > 0 && spec.ctx_next == last_pos + 1,
                "ctx_next {} != {}",
                spec.ctx_next,
                last_pos + 1
            );
            let k = max_drafts.clamp(1, DRAFTS);
            let good = self.good_cycle[spec.round_idx % self.good_cycle.len()];
            spec.round_idx += 1;
            let mut cur = anchor;
            let mut out = Vec::with_capacity(k);
            for idx in 0..k {
                let true_next = ((cur as usize + 1) % VOCAB) as u32;
                let picked = if idx == good {
                    ((true_next as usize + 9) % VOCAB) as u32
                } else {
                    true_next
                };
                out.push(picked);
                cur = picked;
            }
            Ok(out)
        }

        fn propose_sampled_hybrid_drafts(
            &self,
            spec: &mut FakeSpecSlotState,
            req: super::super::ProposeRequest<'_>,
            _sample: crate::pipeline::glm5_next_hf::inputs::RowSampleSpec,
            uniforms: &[f32],
        ) -> Result<(Vec<u32>, Option<super::super::SparseDraftProposal>)> {
            let drafts =
                self.propose_drafts(spec, req.tap, req.anchor, req.last_pos, req.max_drafts)?;
            let k = drafts.len();
            let width = 16usize;
            let mut token_ids = Vec::with_capacity(k * width);
            let mut probs = Vec::with_capacity(k * width);
            let mut sampled_drafts = Vec::with_capacity(k);
            for (step, &primary) in drafts.iter().enumerate() {
                let alt = ((primary as usize + 3) % VOCAB) as u32;
                let u = uniforms.get(step).copied().unwrap_or(0.0);
                let chosen = if u < 0.75 { primary } else { alt };
                sampled_drafts.push(chosen);
                token_ids.push(primary);
                token_ids.push(alt);
                probs.push(0.75);
                probs.push(0.25);
                for slot in 2..width {
                    token_ids.push(((primary as usize + slot + 4) % VOCAB) as u32);
                    probs.push(0.0);
                }
            }
            Ok((
                sampled_drafts,
                Some(super::super::SparseDraftProposal {
                    token_ids,
                    probs,
                    drafts: k,
                    width,
                }),
            ))
        }

        fn forward_multi_verify(
            &self,
            slices: &[MultiSlotSlice],
            caches: &mut [&mut FakeMultiCache],
            _specs: &mut [&mut FakeSpecSlotState],
            input: Glm5NextStageIn<'_>,
        ) -> Result<(Glm5NextStageOut, Vec<Tensor>)> {
            let (streams, tokens) = match input {
                Glm5NextStageIn::Ids(ids) => self.encode_ids(ids)?,
                Glm5NextStageIn::Streams(s) => (s.clone(), Self::decode_streams(s)?),
                Glm5NextStageIn::Embeds(_) => bail!("unexpected embeds"),
            };
            self.telemetry
                .multi_verify_calls
                .fetch_add(1, Ordering::Relaxed);
            self.telemetry
                .multi_verify_max_slots
                .fetch_max(slices.len(), Ordering::Relaxed);
            self.telemetry
                .multi_verify_max_rows
                .fetch_max(tokens.len(), Ordering::Relaxed);
            for (slice, cache) in slices.iter().zip(caches.iter_mut()) {
                cache.pending = tokens[slice.offset..(slice.offset + slice.rows)].to_vec();
            }
            if !self.spec.head {
                let taps = self.make_taps(&tokens, FIRST_TAPS)?;
                return Ok((Glm5NextStageOut::Streams(streams), taps));
            }
            let taps = self.make_taps(&tokens, self.own_tap_count())?;
            Ok((
                Glm5NextStageOut::Logits(self.logits_for_tokens(&tokens)?),
                taps,
            ))
        }

        fn propose_multi_drafts(
            &self,
            specs: &mut [&mut FakeSpecSlotState],
            front_taps: &[Tensor],
            own_taps: &[Tensor],
            items: &[MultiProposeItem],
        ) -> Result<Vec<Vec<u32>>> {
            self.telemetry
                .multi_propose_calls
                .fetch_add(1, Ordering::Relaxed);
            let mut out = Vec::with_capacity(items.len());
            for (spec, item) in specs.iter_mut().zip(items.iter()) {
                let s = &mut **spec;
                let tap = TapInput {
                    front: front_taps,
                    own: own_taps,
                    offset: item.offset,
                    len: item.len,
                    first_pos: item.first_pos,
                };
                out.push(self.propose_drafts(
                    s,
                    Some(tap),
                    item.anchor,
                    item.last_pos,
                    item.max_drafts,
                )?);
            }
            Ok(out)
        }

        fn propose_multi_sampled_drafts(
            &self,
            specs: &mut [&mut FakeSpecSlotState],
            front_taps: &[Tensor],
            own_taps: &[Tensor],
            items: &[MultiSampledProposeItem],
        ) -> Result<Vec<(Vec<u32>, Option<super::super::SparseDraftProposal>)>> {
            self.telemetry
                .multi_propose_calls
                .fetch_add(1, Ordering::Relaxed);
            let mut out = Vec::with_capacity(items.len());
            for (spec, s_item) in specs.iter_mut().zip(items.iter()) {
                let item = s_item.item;
                let s = &mut **spec;
                let tap = TapInput {
                    front: front_taps,
                    own: own_taps,
                    offset: item.offset,
                    len: item.len,
                    first_pos: item.first_pos,
                };
                out.push(self.propose_sampled_hybrid_drafts(
                    s,
                    super::super::ProposeRequest {
                        tap: Some(tap),
                        committed: &[],
                        stop_tokens: &[],
                        anchor: item.anchor,
                        last_pos: item.last_pos,
                        max_drafts: item.max_drafts,
                    },
                    s_item.sample,
                    &s_item.uniforms[..item.max_drafts],
                )?);
            }
            Ok(out)
        }

        fn forward_tree_verify(
            &self,
            cache: &mut FakeMultiCache,
            _spec: &mut FakeSpecSlotState,
            plan: &SpecTreePlan,
            input: Glm5NextStageIn<'_>,
        ) -> Result<(Glm5NextStageOut, Vec<Tensor>)> {
            let (streams, tokens) = match input {
                Glm5NextStageIn::Ids(ids) => self.encode_ids(ids)?,
                Glm5NextStageIn::Streams(s) => (s.clone(), Self::decode_streams(s)?),
                Glm5NextStageIn::Embeds(_) => bail!("unexpected embeds"),
            };
            ensure!(tokens.len() == plan.total_rows(), "tree row mismatch");
            self.telemetry
                .tree_verify_calls
                .fetch_add(1, Ordering::Relaxed);
            self.telemetry
                .tree_verify_max_rows
                .fetch_max(tokens.len(), Ordering::Relaxed);
            cache.pending = tokens.clone();
            if !self.spec.head {
                let taps = self.make_taps(&tokens, FIRST_TAPS)?;
                return Ok((Glm5NextStageOut::Streams(streams), taps));
            }
            let taps = self.make_taps(&tokens, self.own_tap_count())?;
            Ok((
                Glm5NextStageOut::Logits(self.logits_for_tokens(&tokens)?),
                taps,
            ))
        }

        fn commit_tree_verified(&self, cache: &mut FakeMultiCache, path: &[usize]) -> Result<()> {
            for &idx in path {
                ensure!(idx < cache.pending.len(), "tree commit idx out of bounds");
                cache.seen.push(cache.pending[idx]);
            }
            cache.seqlen += path.len();
            cache.pending.clear();
            Ok(())
        }

        fn propose_tree_drafts(
            &self,
            spec: &mut FakeSpecSlotState,
            tap: Option<TapInput<'_>>,
            path: Option<&[usize]>,
            anchor: u32,
            last_pos: usize,
            max_drafts: usize,
        ) -> Result<SpecTreePlan> {
            if let Some(tap) = tap {
                if let Some(nodes) = path {
                    for t in tap.front.iter().chain(tap.own.iter()) {
                        let compacted =
                            Tensor::zeros((nodes.len(), SPEC_HIDDEN), DType::F16, &self.device)?;
                        let c = compact_tap_rows(&t.to_dtype(DType::F16)?, nodes)?;
                        ensure!(c.dims() == compacted.dims(), "compacted tap dims mismatch");
                    }
                    let eff_tap = TapInput {
                        len: nodes.len(),
                        ..tap
                    };
                    self.advance_drafter_ctx(spec, &eff_tap)?;
                } else {
                    self.advance_drafter_ctx(spec, &tap)?;
                }
            }
            ensure!(
                spec.ctx_filled > 0 && spec.ctx_next == last_pos + 1,
                "tree drafter ctx_next {} != {}",
                spec.ctx_next,
                last_pos + 1
            );
            let k = max_drafts.clamp(1, DRAFTS);
            spec.round_idx += 1;
            let mut primary = Vec::with_capacity(k);
            let mut cur = anchor;
            for idx in 0..k {
                let true_next = ((cur as usize + 1) % VOCAB) as u32;
                let picked = if idx == 1 {
                    ((true_next as usize + 11) % VOCAB) as u32
                } else {
                    true_next
                };
                primary.push(picked);
                cur = picked;
            }
            if k < 4 {
                return Ok(SpecTreePlan::linear(primary));
            }
            let sec_len = (k - 1).min(MAX_TREE_VERIFY_ROWS - (1 + k));
            let mut secondary = Vec::with_capacity(sec_len);
            let mut sec_cur = primary[0];
            for idx in 0..sec_len {
                let true_next = ((sec_cur as usize + 1) % VOCAB) as u32;
                let picked = if idx == 4 {
                    ((true_next as usize + 13) % VOCAB) as u32
                } else {
                    true_next
                };
                secondary.push(picked);
                sec_cur = picked;
            }
            Ok(SpecTreePlan {
                primary,
                fork_parent: Some(1),
                secondary,
            })
        }
    }

    fn build_stage_runner(
        stage_idx: usize,
        link: Arc<dyn crate::pipeline_parallel::StageLink>,
        cfg: RunnerConfig,
        multi_enabled: bool,
        tree_enabled: bool,
        good_cycle: Vec<usize>,
        telemetry: Arc<FakeTelemetry>,
    ) -> Glm5NextRunner<FakeMultiTreeModel> {
        let model = FakeMultiTreeModel::new(
            stage_idx == 0,
            stage_idx == 1,
            multi_enabled,
            tree_enabled,
            good_cycle,
            telemetry,
        );
        let mut runner = Glm5NextRunner::new(model, cfg, 0, 1, None);
        let handoff = HandoffSpec::new(vec![HandoffField {
            name: "streams_taps",
            dtype: DType::F32,
            row_elems: FakeMultiTreeModel::row_elems(),
        }])
        .unwrap();
        let runtime = StageRuntime::new(
            format!("{stage_idx}/2:2@w2_spec_test").parse().unwrap(),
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

    fn decode_row(
        seq_id: usize,
        start: usize,
        last_tok: u32,
        max_new_remaining: usize,
        stop_tokens: &[u32],
    ) -> StepRow {
        StepRow {
            seq_id,
            prompt: false,
            start,
            tokens: vec![last_tok],
            capacity: 2048,
            max_new_remaining,
            stop_tokens: stop_tokens.to_vec(),
            can_lookahead: true,
            speculate: true,
            microbatch_sample: None,
        }
    }

    #[test]
    fn multi_slot_speculative_decode_batches_verify_and_draft_across_stages() {
        let cfg = RunnerConfig {
            kv: Glm5NextKvFormat::default(),
            handoff: Glm5NextHandoff::Whole,
            pass_rows: 4096,
            shared_rows: DEFAULT_SHARED_ROWS,
            depth: NonZeroUsize::new(2).unwrap(),
            head: Glm5NextHead::Auto,
            decode: Glm5NextDecode::Eager,
            microbatches: Glm5NextMicrobatches::Auto,
            kv_tokens: usize::MAX,
            gpu_cache_mib: None,
            ram_cache_mib: 0,
            serve: Glm5NextServeTuning::BASELINE,
            spec_k: 4,
        };
        let prompt_a = vec![1u32, 2, 3, 4];
        let prompt_c = vec![10u32, 11, 12];
        let (l0, l1) = LoopbackLink::pair();
        let tel0 = Arc::new(FakeTelemetry::default());
        let tel1 = Arc::new(FakeTelemetry::default());

        let run_stage = |idx: usize,
                         link: Arc<dyn crate::pipeline_parallel::StageLink>,
                         tel: Arc<FakeTelemetry>| {
            let mut r = build_stage_runner(idx, link, cfg, true, false, vec![3, 2, 4, 1], tel);
            let ChunkOutcome::Done { output: out_a, .. } = r
                .run_chunk(
                    ChunkRequest {
                        seq_id: 1,
                        start: 0,
                        tokens: &prompt_a,
                        capacity: 2048,
                        max_new_remaining: 64,
                        stop_tokens: &[],
                        speculate: true,
                    },
                    true,
                )
                .unwrap()
            else {
                panic!("expected single-chunk Done for seq 1");
            };
            let StepOutput::ExchangedTokens(first_a) = out_a else {
                panic!("expected ExchangedTokens");
            };
            assert_eq!(first_a, vec![5]);

            let ChunkOutcome::Done {
                output: out_b,
                processed: proc_b,
            } = r
                .run_chunk(
                    ChunkRequest {
                        seq_id: 2,
                        start: 0,
                        tokens: &prompt_a,
                        capacity: 2048,
                        max_new_remaining: 64,
                        stop_tokens: &[],
                        speculate: true,
                    },
                    true,
                )
                .unwrap()
            else {
                panic!("expected exact hit Done for seq 2");
            };
            assert_eq!(proc_b, prompt_a.len());
            if idx == 1 {
                let StepOutput::Tokens(first_b) = out_b else {
                    panic!("expected Tokens on head exact hit");
                };
                assert_eq!(first_b, vec![5]);
            } else {
                assert!(matches!(out_b, StepOutput::Placeholder));
            }

            let ChunkOutcome::Done { output: out_c, .. } = r
                .run_chunk(
                    ChunkRequest {
                        seq_id: 3,
                        start: 0,
                        tokens: &prompt_c,
                        capacity: 2048,
                        max_new_remaining: 64,
                        stop_tokens: &[],
                        speculate: true,
                    },
                    true,
                )
                .unwrap()
            else {
                panic!("expected Done for seq 3");
            };
            let StepOutput::ExchangedTokens(first_c) = out_c else {
                panic!("expected ExchangedTokens");
            };
            assert_eq!(first_c, vec![13]);

            let batch1 = vec![
                decode_row(1, 4, 5, 64, &[]),
                decode_row(2, 4, 5, 64, &[]),
                decode_row(3, 3, 13, 64, &[15]),
            ];
            let StepOutput::ExchangedMultiTokens(step1) = r.run(&batch1, true).unwrap() else {
                panic!("expected ExchangedMultiTokens on B=3 batch");
            };
            assert_eq!(step1.len(), 3);
            assert_eq!(step1[0], vec![6, 7, 8, 9]);
            assert_eq!(step1[1], vec![6]);
            assert_eq!(step1[2], vec![14, 15]);
            r.release(&[3]);

            let batch2 = vec![decode_row(1, 8, 9, 64, &[]), decode_row(2, 5, 6, 64, &[])];
            let StepOutput::ExchangedMultiTokens(step2) = r.run(&batch2, true).unwrap() else {
                panic!("expected ExchangedMultiTokens on B=2 batch");
            };
            assert_eq!(step2.len(), 2);
            assert!(step2[0].len() >= 2);
            assert!(step2[1].len() >= 2);
            r.release(&[1, 2]);
            (step1, step2)
        };

        let tel1_bg = Arc::clone(&tel1);
        let tel0_bg = Arc::clone(&tel0);
        let (head_out, tail_out) = std::thread::scope(|s| {
            let tail = s.spawn(|| run_stage(1, l1, tel1_bg));
            let head = run_stage(0, l0, tel0_bg);
            (head, tail.join().unwrap())
        });
        assert_eq!(head_out, tail_out);
        assert_eq!(tel0.multi_verify_calls.load(Ordering::Relaxed), 2);
        assert_eq!(tel1.multi_verify_calls.load(Ordering::Relaxed), 2);
        assert_eq!(tel1.multi_verify_max_slots.load(Ordering::Relaxed), 3);
        assert_eq!(tel1.multi_verify_max_rows.load(Ordering::Relaxed), 11);
        assert_eq!(tel1.multi_propose_calls.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn tree_speculative_decode_accepts_secondary_branch_across_stages() {
        let cfg = RunnerConfig {
            kv: Glm5NextKvFormat::default(),
            handoff: Glm5NextHandoff::Whole,
            pass_rows: 4096,
            shared_rows: DEFAULT_SHARED_ROWS,
            depth: NonZeroUsize::new(2).unwrap(),
            head: Glm5NextHead::Auto,
            decode: Glm5NextDecode::Eager,
            microbatches: Glm5NextMicrobatches::Auto,
            kv_tokens: usize::MAX,
            gpu_cache_mib: None,
            ram_cache_mib: 0,
            serve: Glm5NextServeTuning::BASELINE,
            spec_k: DRAFTS,
        };
        let prompt = vec![2u32, 3, 4, 5];
        let (l0, l1) = LoopbackLink::pair();
        let tel0 = Arc::new(FakeTelemetry::default());
        let tel1 = Arc::new(FakeTelemetry::default());

        let run_stage = |idx: usize,
                         link: Arc<dyn crate::pipeline_parallel::StageLink>,
                         tel: Arc<FakeTelemetry>| {
            let mut r = build_stage_runner(idx, link, cfg, true, true, vec![7], tel);
            let ChunkOutcome::Done { output, .. } = r
                .run_chunk(
                    ChunkRequest {
                        seq_id: 1,
                        start: 0,
                        tokens: &prompt,
                        capacity: 2048,
                        max_new_remaining: 64,
                        stop_tokens: &[],
                        speculate: true,
                    },
                    true,
                )
                .unwrap()
            else {
                panic!("expected prefill Done");
            };
            let StepOutput::ExchangedTokens(first) = output else {
                panic!("expected ExchangedTokens");
            };
            assert_eq!(first, vec![6]);

            let StepOutput::ExchangedTokens(round1) =
                r.run(&[decode_row(1, 4, 6, 64, &[])], true).unwrap()
            else {
                panic!("expected ExchangedTokens");
            };
            assert_eq!(round1, vec![7, 8, 9, 10, 11, 12]);

            let last = *round1.last().unwrap();
            let next_pos = prompt.len() + round1.len();
            let StepOutput::ExchangedTokens(round2) = r
                .run(&[decode_row(1, next_pos, last, 64, &[])], true)
                .unwrap()
            else {
                panic!("expected ExchangedTokens");
            };
            assert_eq!(round2, vec![13, 14, 15, 16, 17, 18]);
            r.release(&[1]);
            (round1, round2)
        };

        let tel1_bg = Arc::clone(&tel1);
        let tel0_bg = Arc::clone(&tel0);
        let (head_out, tail_out) = std::thread::scope(|s| {
            let tail = s.spawn(|| run_stage(1, l1, tel1_bg));
            let head = run_stage(0, l0, tel0_bg);
            (head, tail.join().unwrap())
        });
        assert_eq!(head_out, tail_out);
        assert_eq!(tel0.tree_verify_calls.load(Ordering::Relaxed), 2);
        assert_eq!(tel1.tree_verify_calls.load(Ordering::Relaxed), 2);
        assert_eq!(tel1.tree_verify_max_rows.load(Ordering::Relaxed), 14);
    }

    #[test]
    fn speculative_decode_overlaps_2048_row_warm_ahead_chunk() {
        let cfg = RunnerConfig {
            kv: Glm5NextKvFormat::default(),
            handoff: Glm5NextHandoff::Whole,
            pass_rows: 4096,
            shared_rows: DEFAULT_SHARED_ROWS,
            depth: NonZeroUsize::new(2).unwrap(),
            head: Glm5NextHead::Auto,
            decode: Glm5NextDecode::Eager,
            microbatches: Glm5NextMicrobatches::Auto,
            kv_tokens: usize::MAX,
            gpu_cache_mib: None,
            ram_cache_mib: 0,
            serve: Glm5NextServeTuning {
                lookahead: Glm5NextSwitch::On,
                ..Glm5NextServeTuning::BASELINE
            },
            spec_k: 4,
        };
        let short_prompt = vec![1u32, 2, 3, 4];
        let long_prompt: Vec<u32> = (0..7000).map(|i| (i % VOCAB) as u32).collect();
        let (l0, l1) = LoopbackLink::pair();
        let tel0 = Arc::new(FakeTelemetry::default());
        let tel1 = Arc::new(FakeTelemetry::default());

        let run_stage = |idx: usize,
                         link: Arc<dyn crate::pipeline_parallel::StageLink>,
                         tel: Arc<FakeTelemetry>| {
            let mut r = build_stage_runner(idx, link, cfg, true, true, vec![4], tel);
            let ChunkOutcome::Done { output, .. } = r
                .run_chunk(
                    ChunkRequest {
                        seq_id: 1,
                        start: 0,
                        tokens: &short_prompt,
                        capacity: 2048,
                        max_new_remaining: 64,
                        stop_tokens: &[],
                        speculate: true,
                    },
                    true,
                )
                .unwrap()
            else {
                panic!("expected short prompt Done");
            };
            let StepOutput::ExchangedTokens(first) = output else {
                panic!("expected ExchangedTokens");
            };
            assert_eq!(first, vec![5]);

            let ChunkOutcome::Pending { processed: p1 } = r
                .run_chunk(
                    ChunkRequest {
                        seq_id: 2,
                        start: 0,
                        tokens: &long_prompt,
                        capacity: 8192,
                        max_new_remaining: 64,
                        stop_tokens: &[],
                        speculate: true,
                    },
                    true,
                )
                .unwrap()
            else {
                panic!("expected first chunk Pending");
            };
            assert_eq!(p1, 2048);

            let StepOutput::ExchangedTokens(dec1) =
                r.run(&[decode_row(1, 4, 5, 64, &[])], true).unwrap()
            else {
                panic!("expected ExchangedTokens");
            };
            assert!(!dec1.is_empty());

            let stage0_chunks_after_spec = if idx == 0 {
                r.model
                    .telemetry
                    .prefill_chunk_lengths
                    .lock()
                    .unwrap()
                    .clone()
            } else {
                Vec::new()
            };

            let ChunkOutcome::Pending { processed: p2 } = r
                .run_chunk(
                    ChunkRequest {
                        seq_id: 2,
                        start: 2048,
                        tokens: &long_prompt,
                        capacity: 8192,
                        max_new_remaining: 64,
                        stop_tokens: &[],
                        speculate: true,
                    },
                    true,
                )
                .unwrap()
            else {
                panic!("expected second chunk Pending");
            };
            assert_eq!(p2, 2048);

            let ChunkOutcome::Pending { processed: p3 } = r
                .run_chunk(
                    ChunkRequest {
                        seq_id: 2,
                        start: 4096,
                        tokens: &long_prompt,
                        capacity: 8192,
                        max_new_remaining: 64,
                        stop_tokens: &[],
                        speculate: true,
                    },
                    true,
                )
                .unwrap()
            else {
                panic!("expected third chunk Pending");
            };
            assert_eq!(p3, 2048);

            let ChunkOutcome::Done {
                processed: p4,
                output: out2,
            } = r
                .run_chunk(
                    ChunkRequest {
                        seq_id: 2,
                        start: 6144,
                        tokens: &long_prompt,
                        capacity: 8192,
                        max_new_remaining: 64,
                        stop_tokens: &[],
                        speculate: true,
                    },
                    true,
                )
                .unwrap()
            else {
                panic!("expected final chunk Done");
            };
            assert_eq!(p4, 7000 - 6144);
            let StepOutput::ExchangedTokens(first2) = out2 else {
                panic!("expected ExchangedTokens");
            };
            assert_eq!(first2.len(), 1);
            r.release(&[1, 2]);
            stage0_chunks_after_spec
        };

        let tel1_bg = Arc::clone(&tel1);
        let tel0_bg = Arc::clone(&tel0);
        let stage0_chunks_after_spec = std::thread::scope(|s| {
            let tail = s.spawn(|| run_stage(1, l1, tel1_bg));
            let head = run_stage(0, l0, tel0_bg);
            let _ = tail.join().unwrap();
            head
        });

        assert_eq!(stage0_chunks_after_spec, vec![4, 2048, 2048]);
        let all_chunks_s0 = tel0.prefill_chunk_lengths.lock().unwrap().clone();
        let all_chunks_s1 = tel1.prefill_chunk_lengths.lock().unwrap().clone();
        assert_eq!(all_chunks_s0, all_chunks_s1);
    }

    #[test]
    fn stochastic_speculative_prefill_decode_and_reseed_stay_in_lockstep_across_stages() {
        use crate::pipeline::glm5_next_hf::inputs::{RowSampleKind, RowSampleSpec};

        let sample_for_step = |step: usize| RowSampleSpec {
            kind: RowSampleKind::TopK {
                inv_temp_bits: (1.0f32 / 0.7).to_bits(),
                top_k: 8,
                top_p_bits: 0.95f32.to_bits(),
                min_p_bits: 0.0f32.to_bits(),
            },
            uniform_bits: (((step as f32 * 0.37) % 1.0).clamp(0.01, 0.98)).to_bits(),
            flush_uniform_bits: 0.25f32.to_bits(),
        };

        let cfg = RunnerConfig {
            kv: Glm5NextKvFormat::default(),
            handoff: Glm5NextHandoff::Whole,
            pass_rows: 4096,
            shared_rows: DEFAULT_SHARED_ROWS,
            depth: NonZeroUsize::new(2).unwrap(),
            head: Glm5NextHead::Auto,
            decode: Glm5NextDecode::Eager,
            microbatches: Glm5NextMicrobatches::Auto,
            kv_tokens: 4096,
            gpu_cache_mib: None,
            ram_cache_mib: 0,
            serve: Glm5NextServeTuning::BASELINE,
            spec_k: DRAFTS,
        };

        let tel0 = Arc::new(FakeTelemetry::default());
        let tel1 = Arc::new(FakeTelemetry::default());
        let (l0, l1) = LoopbackLink::pair();

        let run_stage = |idx: usize,
                         link: Arc<dyn crate::pipeline_parallel::StageLink>,
                         tel: Arc<FakeTelemetry>|
         -> (Vec<u32>, Vec<u32>) {
            let mut r = build_stage_runner(idx, link, cfg, true, true, vec![2, 7, 1], tel);

            let prompt = vec![1u32, 2, 3, 4];
            let p_sample = sample_for_step(0);
            r.set_prompt_sample(1, p_sample);
            let ChunkOutcome::Done { output, .. } = r
                .run_chunk(
                    ChunkRequest {
                        seq_id: 1,
                        start: 0,
                        tokens: &prompt,
                        capacity: 128,
                        max_new_remaining: 32,
                        stop_tokens: &[],
                        speculate: true,
                    },
                    false,
                )
                .unwrap()
            else {
                panic!("expected stochastic speculative prefill Done");
            };
            let StepOutput::ExchangedTokens(first) = output else {
                panic!("expected ExchangedTokens from stochastic speculative prefill");
            };
            assert_eq!(first.len(), 1);

            let mut all_emitted = first;
            let mut pos = prompt.len();
            for step in 1..=5 {
                if step == 4 {
                    // Force an empty draft round on both stages to exercise stochastic reseed.
                    if let Some(slot) = r.states.get_mut(1) {
                        slot.spec.set_drafts(Vec::new());
                    }
                }
                let mut row = decode_row(
                    1,
                    pos,
                    *all_emitted.last().unwrap(),
                    32usize.saturating_sub(all_emitted.len()),
                    &[],
                );
                row.microbatch_sample = Some(sample_for_step(step));
                let StepOutput::ExchangedTokens(chunk) = r.run(&[row], false).unwrap() else {
                    panic!("expected ExchangedTokens on stochastic decode step {step}");
                };
                assert!(!chunk.is_empty());
                pos += chunk.len();
                all_emitted.extend(chunk);
            }
            let seen = r.states.get(1).unwrap().state.seen.clone();
            r.release(&[1]);
            (all_emitted, seen)
        };

        let (res0, res1) = std::thread::scope(|s| {
            let tail = s.spawn(|| run_stage(1, l1, tel1));
            let head = run_stage(0, l0, tel0);
            (head, tail.join().unwrap())
        });

        assert_eq!(res0.0, res1.0, "stage0 and stage1 emitted tokens diverged");
        assert_eq!(res0.1, res1.1, "stage0 and stage1 KV histories diverged");
        assert!(
            res0.0.len() > 6,
            "stochastic speculation accepted multiple draft tokens: len={}",
            res0.0.len()
        );
    }

    #[test]
    fn two_microbatch_multi_spec_decode_runs_greedy_and_stochastic_lockstep() {
        use crate::pipeline::glm5_next_hf::inputs::{RowSampleKind, RowSampleSpec};

        for greedy_mode in [true, false] {
            let cfg = RunnerConfig {
                kv: Glm5NextKvFormat::default(),
                handoff: Glm5NextHandoff::Whole,
                pass_rows: 4096,
                shared_rows: DEFAULT_SHARED_ROWS,
                depth: NonZeroUsize::new(2).unwrap(),
                head: Glm5NextHead::Auto,
                decode: Glm5NextDecode::Graph,
                microbatches: Glm5NextMicrobatches::Auto,
                kv_tokens: usize::MAX,
                gpu_cache_mib: None,
                ram_cache_mib: 0,
                serve: Glm5NextServeTuning::BASELINE,
                spec_k: DRAFTS,
            };

            let sample_for = |seq_id: usize, step: usize| RowSampleSpec {
                kind: RowSampleKind::TopK {
                    inv_temp_bits: 1.0f32.to_bits(),
                    top_k: 8,
                    top_p_bits: 0.95f32.to_bits(),
                    min_p_bits: 0.0f32.to_bits(),
                },
                uniform_bits: ((((seq_id * 13 + step * 7) as f32 * 0.19) % 1.0).clamp(0.02, 0.97))
                    .to_bits(),
                flush_uniform_bits: 0.33f32.to_bits(),
            };

            let tel0 = Arc::new(FakeTelemetry::default());
            let tel1 = Arc::new(FakeTelemetry::default());
            let (l0, l1) = LoopbackLink::pair();

            let run_stage = |idx: usize,
                             link: Arc<dyn crate::pipeline_parallel::StageLink>,
                             tel: Arc<FakeTelemetry>| {
                let mut r = build_stage_runner(idx, link, cfg, true, false, vec![4, 3, 2], tel);
                let mut last_toks = vec![0u32; 8];
                let mut positions = vec![0usize; 8];
                let mut total_emitted = vec![Vec::<u32>::new(); 8];

                for i in 0..8 {
                    let prompt = vec![(i as u32) * 3 + 1, (i as u32) * 3 + 2, (i as u32) * 3 + 3];
                    if !greedy_mode {
                        r.set_prompt_sample(i + 1, sample_for(i + 1, 0));
                    }
                    let speculate = i % 2 == 0;
                    let ChunkOutcome::Done { output, .. } = r
                        .run_chunk(
                            ChunkRequest {
                                seq_id: i + 1,
                                start: 0,
                                tokens: &prompt,
                                capacity: 256,
                                max_new_remaining: if speculate { 64 } else { 1 },
                                stop_tokens: &[],
                                speculate,
                            },
                            greedy_mode,
                        )
                        .unwrap()
                    else {
                        panic!("expected single-chunk prefill Done");
                    };
                    let first = match output {
                        StepOutput::ExchangedTokens(t) => t[0],
                        StepOutput::Tokens(t) => t[0],
                        StepOutput::Logits(_) => ((prompt[2] as usize + 1) % VOCAB) as u32,
                        StepOutput::Placeholder => ((prompt[2] as usize + 1) % VOCAB) as u32,
                        StepOutput::ExchangedMultiTokens(_) => panic!("unexpected multi on prompt"),
                    };
                    positions[i] = prompt.len();
                    last_toks[i] = first;
                    total_emitted[i].push(first);
                }

                for step in 1..=4 {
                    let count = if step <= 2 { 8 } else { 4 };
                    let mut batch = Vec::with_capacity(count);
                    for i in 0..count {
                        let mut row = decode_row(i + 1, positions[i], last_toks[i], 64, &[]);
                        if !greedy_mode {
                            row.microbatch_sample = Some(sample_for(i + 1, step));
                        }
                        batch.push(row);
                    }
                    let StepOutput::ExchangedMultiTokens(per_seq) =
                        r.run(&batch, greedy_mode).unwrap()
                    else {
                        panic!("expected ExchangedMultiTokens on two-microbatch multi-spec");
                    };
                    assert_eq!(per_seq.len(), count);
                    for (i, emitted) in per_seq.into_iter().enumerate() {
                        assert!(!emitted.is_empty());
                        positions[i] += emitted.len();
                        last_toks[i] = *emitted.last().unwrap();
                        total_emitted[i].extend(emitted);
                    }
                }

                let histories: Vec<Vec<u32>> = (1..=8)
                    .map(|id| r.states.get(id).unwrap().state.seen.clone())
                    .collect();
                let ids: Vec<usize> = (1..=8).collect();
                r.release(&ids);
                (total_emitted, histories)
            };

            let tel0_bg = Arc::clone(&tel0);
            let tel1_bg = Arc::clone(&tel1);
            let (s0, s1) = std::thread::scope(|s| {
                let tail = s.spawn(|| run_stage(1, l1, tel1_bg));
                let head = run_stage(0, l0, tel0_bg);
                (head, tail.join().unwrap())
            });

            assert_eq!(s0.0, s1.0, "emitted tokens diverged (greedy={greedy_mode})");
            assert_eq!(s0.1, s1.1, "KV histories diverged (greedy={greedy_mode})");
            assert!(
                tel0.multi_verify_calls.load(Ordering::Relaxed) >= 8,
                "expected 2 microbatches per step across 4 steps"
            );
            assert!(
                tel0.multi_verify_max_rows.load(Ordering::Relaxed) <= MAX_MULTI_DECODE_ROWS,
                "exceeded 16-row MoE route budget"
            );
            assert!(
                s0.0[0].len() >= 8,
                "expected multi-token speculative speedup (greedy={greedy_mode}): {:?}",
                s0.0[0]
            );
        }
    }

    #[test]
    fn two_microbatch_pp2_two_gear_think_to_output_transition_parity() {
        use crate::pipeline::glm5_next_hf::{
            inputs::{RowSampleKind, RowSampleSpec},
            think_guard::{ThinkIds, ThinkPolicy},
        };

        let think_policy = ThinkPolicy {
            ids: Some(ThinkIds {
                open: 20,
                close: 31,
            }),
            max_tokens: Some(4),
            detect_loop: false,
            adaptive_spec_k: true,
        };

        for greedy_mode in [true, false] {
            let cfg = RunnerConfig {
                kv: Glm5NextKvFormat::default(),
                handoff: Glm5NextHandoff::Whole,
                pass_rows: 4096,
                shared_rows: DEFAULT_SHARED_ROWS,
                depth: NonZeroUsize::new(2).unwrap(),
                head: Glm5NextHead::Auto,
                decode: Glm5NextDecode::Graph,
                microbatches: Glm5NextMicrobatches::Auto,
                kv_tokens: usize::MAX,
                gpu_cache_mib: None,
                ram_cache_mib: 0,
                serve: Glm5NextServeTuning::BASELINE,
                spec_k: DRAFTS,
            };

            let sample_for = |seq_id: usize, step: usize| RowSampleSpec {
                kind: RowSampleKind::TopK {
                    inv_temp_bits: 1.0f32.to_bits(),
                    top_k: 8,
                    top_p_bits: 0.95f32.to_bits(),
                    min_p_bits: 0.0f32.to_bits(),
                },
                uniform_bits: ((((seq_id * 11 + step * 5) as f32 * 0.17) % 1.0).clamp(0.02, 0.97))
                    .to_bits(),
                flush_uniform_bits: 0.33f32.to_bits(),
            };

            let tel0 = Arc::new(FakeTelemetry::default());
            let tel1 = Arc::new(FakeTelemetry::default());
            let (l0, l1) = LoopbackLink::pair();

            let run_stage = |idx: usize,
                             link: Arc<dyn crate::pipeline_parallel::StageLink>,
                             tel: Arc<FakeTelemetry>| {
                let mut r = build_stage_runner(idx, link, cfg, true, false, vec![1, 5, 5], tel)
                    .with_think_policy(think_policy);
                let mut last_toks = vec![0u32; 8];
                let mut positions = vec![0usize; 8];
                let mut total_emitted = vec![Vec::<u32>::new(); 8];

                for i in 0..8 {
                    let prompt = vec![(i as u32) + 1, 20];
                    if !greedy_mode {
                        r.set_prompt_sample(i + 1, sample_for(i + 1, 0));
                    }
                    let ChunkOutcome::Done { output, .. } = r
                        .run_chunk(
                            ChunkRequest {
                                seq_id: i + 1,
                                start: 0,
                                tokens: &prompt,
                                capacity: 256,
                                max_new_remaining: 64,
                                stop_tokens: &[],
                                speculate: true,
                            },
                            greedy_mode,
                        )
                        .unwrap()
                    else {
                        panic!("expected single-chunk prefill Done");
                    };
                    let first = match output {
                        StepOutput::ExchangedTokens(t) => t[0],
                        StepOutput::Tokens(t) => t[0],
                        StepOutput::Logits(_) => ((prompt[1] as usize + 1) % VOCAB) as u32,
                        StepOutput::Placeholder => ((prompt[1] as usize + 1) % VOCAB) as u32,
                        StepOutput::ExchangedMultiTokens(_) => panic!("unexpected multi on prompt"),
                    };
                    positions[i] = prompt.len();
                    last_toks[i] = first;
                    total_emitted[i].push(first);
                }

                let mut step_max_rows = Vec::new();
                for step in 1..=5 {
                    let mut batch = Vec::with_capacity(8);
                    for i in 0..8 {
                        let mut row = decode_row(i + 1, positions[i], last_toks[i], 64, &[]);
                        if !greedy_mode {
                            row.microbatch_sample = Some(sample_for(i + 1, step));
                        }
                        batch.push(row);
                    }
                    let StepOutput::ExchangedMultiTokens(per_seq) =
                        r.run(&batch, greedy_mode).unwrap()
                    else {
                        panic!("expected ExchangedMultiTokens on two-gear multi-spec");
                    };
                    for (i, emitted) in per_seq.into_iter().enumerate() {
                        assert!(!emitted.is_empty());
                        positions[i] += emitted.len();
                        last_toks[i] = *emitted.last().unwrap();
                        total_emitted[i].extend(emitted);
                    }
                    step_max_rows.push(r.prefetched_multi.as_ref().map(|pf| pf.prep.total_rows));
                }

                let histories: Vec<Vec<u32>> = (1..=8)
                    .map(|id| r.states.get(id).unwrap().state.seen.clone())
                    .collect();
                let ids: Vec<usize> = (1..=8).collect();
                r.release(&ids);
                (total_emitted, histories, step_max_rows)
            };

            let tel0_bg = Arc::clone(&tel0);
            let tel1_bg = Arc::clone(&tel1);
            let (s0, s1) = std::thread::scope(|s| {
                let tail = s.spawn(|| run_stage(1, l1, tel1_bg));
                let head = run_stage(0, l0, tel0_bg);
                (head, tail.join().unwrap())
            });

            assert_eq!(s0.0, s1.0, "emitted tokens diverged (greedy={greedy_mode})");
            assert_eq!(s0.1, s1.1, "KV histories diverged (greedy={greedy_mode})");
            assert_eq!(s0.2, s1.2, "prefetched row gears diverged");
            assert!(
                s0.2.contains(&Some(DEFAULT_PP_MULTI_THINK_ROWS)),
                "expected low think gear ({DEFAULT_PP_MULTI_THINK_ROWS} rows), got {:?}",
                s0.2
            );
            assert!(
                    s0.2.contains(&Some(DEFAULT_PP_MULTI_SPEC_ROWS)),
                    "expected high output gear ({DEFAULT_PP_MULTI_SPEC_ROWS} rows) after </think>, got {:?}",
                    s0.2
                );
        }
    }

    #[test]
    fn two_microbatch_prefetched_multi_survives_cancel_prompt_and_mixed_sampling_fallbacks() {
        use crate::pipeline::glm5_next_hf::inputs::{RowSampleKind, RowSampleSpec};

        let cfg = RunnerConfig {
            kv: Glm5NextKvFormat::default(),
            handoff: Glm5NextHandoff::Whole,
            pass_rows: 4096,
            shared_rows: DEFAULT_SHARED_ROWS,
            depth: NonZeroUsize::new(2).unwrap(),
            head: Glm5NextHead::Auto,
            decode: Glm5NextDecode::Graph,
            microbatches: Glm5NextMicrobatches::Auto,
            kv_tokens: usize::MAX,
            gpu_cache_mib: None,
            ram_cache_mib: 0,
            serve: Glm5NextServeTuning {
                lookahead: Glm5NextSwitch::On,
                ..Glm5NextServeTuning::BASELINE
            },
            spec_k: DRAFTS,
        };

        let topk_spec = |seq_id: usize, step: usize| RowSampleSpec {
            kind: RowSampleKind::TopK {
                inv_temp_bits: 1.0f32.to_bits(),
                top_k: 8,
                top_p_bits: 0.95f32.to_bits(),
                min_p_bits: 0.0f32.to_bits(),
            },
            uniform_bits: ((((seq_id * 7 + step * 3) as f32 * 0.13) % 1.0).clamp(0.02, 0.97))
                .to_bits(),
            flush_uniform_bits: 0.25f32.to_bits(),
        };
        let cat_spec = |step: usize| RowSampleSpec {
            kind: RowSampleKind::Categorical {
                inv_temp_bits: (1.0f32 / 0.8).to_bits(),
            },
            uniform_bits: (((step as f32 * 0.29) % 1.0).clamp(0.05, 0.95)).to_bits(),
            flush_uniform_bits: 0.4f32.to_bits(),
        };

        let tel0 = Arc::new(FakeTelemetry::default());
        let tel1 = Arc::new(FakeTelemetry::default());
        let (l0, l1) = LoopbackLink::pair();

        let run_stage = |idx: usize,
                         link: Arc<dyn crate::pipeline_parallel::StageLink>,
                         tel: Arc<FakeTelemetry>| {
            let mut r = build_stage_runner(idx, link, cfg, true, false, vec![4, 3, 5], tel);
            let mut last_toks = vec![0u32; 10];
            let mut positions = vec![0usize; 10];
            let mut total_emitted = vec![Vec::<u32>::new(); 10];

            for id in 1..=8 {
                let prompt = vec![(id as u32) * 2 + 1, (id as u32) * 2 + 2];
                let ChunkOutcome::Done { output, .. } = r
                    .run_chunk(
                        ChunkRequest {
                            seq_id: id,
                            start: 0,
                            tokens: &prompt,
                            capacity: 256,
                            max_new_remaining: 64,
                            stop_tokens: &[],
                            speculate: true,
                        },
                        true,
                    )
                    .unwrap()
                else {
                    panic!("expected Done");
                };
                let StepOutput::ExchangedTokens(t) = output else {
                    panic!("expected ExchangedTokens");
                };
                positions[id] = prompt.len();
                last_toks[id] = t[0];
                total_emitted[id].push(t[0]);
            }

            // Step 1: B=8 greedy arms `prefetched_multi` for mb0 (seqs 1..=4).
            let batch8: Vec<StepRow> = (1..=8)
                .map(|id| decode_row(id, positions[id], last_toks[id], 64, &[]))
                .collect();
            let StepOutput::ExchangedMultiTokens(out1) = r.run(&batch8, true).unwrap() else {
                panic!("expected ExchangedMultiTokens");
            };
            for (id, em) in (1..=8).zip(out1) {
                positions[id] += em.len();
                last_toks[id] = *em.last().unwrap();
                total_emitted[id].extend(em);
            }
            assert!(r.prefetched_multi.is_some());

            // Transition A: cancel seq 2 (inside mb0) while `prefetched_multi` is armed, then run odd B=7.
            r.release(&[2]);
            let live7 = [1usize, 3, 4, 5, 6, 7, 8];
            let batch7: Vec<StepRow> = live7
                .iter()
                .map(|&id| decode_row(id, positions[id], last_toks[id], 64, &[]))
                .collect();
            let StepOutput::ExchangedMultiTokens(out2) = r.run(&batch7, true).unwrap() else {
                panic!("expected ExchangedMultiTokens on odd B=7");
            };
            for (&id, em) in live7.iter().zip(out2) {
                positions[id] += em.len();
                last_toks[id] = *em.last().unwrap();
                total_emitted[id].extend(em);
            }
            assert!(r.prefetched_multi.is_some());
            for &id in &[5usize, 6, 7, 8] {
                assert!(r.states.get(id).unwrap().state.pending.is_empty());
            }

            // Transition B: new prompt arrives mid-flight while `prefetched_multi` is armed.
            let prompt9 = vec![5u32, 6, 7];
            let ChunkOutcome::Done { output: out9, .. } = r
                .run_chunk(
                    ChunkRequest {
                        seq_id: 9,
                        start: 0,
                        tokens: &prompt9,
                        capacity: 256,
                        max_new_remaining: 64,
                        stop_tokens: &[],
                        speculate: true,
                    },
                    true,
                )
                .unwrap()
            else {
                panic!("expected seq 9 Done");
            };
            let StepOutput::ExchangedTokens(t9) = out9 else {
                panic!("expected ExchangedTokens");
            };
            assert!(r.prefetched_multi.is_none());
            for &id in &[1usize, 3, 4, 5, 6, 7, 8, 9] {
                assert!(r.states.get(id).unwrap().state.pending.is_empty());
            }
            positions[9] = prompt9.len();
            last_toks[9] = t9[0];
            total_emitted[9].push(t9[0]);

            // Re-arm `prefetched_multi` on mixed Greedy + TopK B=8 (live7 + seq 9).
            let live8 = [1usize, 3, 4, 5, 6, 7, 8, 9];
            let batch_stoch: Vec<StepRow> = live8
                .iter()
                .enumerate()
                .map(|(k, &id)| {
                    let mut row = decode_row(id, positions[id], last_toks[id], 64, &[]);
                    row.microbatch_sample = Some(if k % 2 == 0 {
                        RowSampleSpec::greedy()
                    } else {
                        topk_spec(id, 3)
                    });
                    row
                })
                .collect();
            let StepOutput::ExchangedMultiTokens(out3) = r.run(&batch_stoch, false).unwrap() else {
                panic!("expected stochastic ExchangedMultiTokens");
            };
            for (&id, em) in live8.iter().zip(out3) {
                positions[id] += em.len();
                last_toks[id] = *em.last().unwrap();
                total_emitted[id].extend(em);
            }
            assert!(r.prefetched_multi.is_some());

            // Transition C: mixed TopK + Categorical in the same batch (`microbatch_sample_specs == None`).
            let batch_mixed: Vec<StepRow> = live8
                .iter()
                .enumerate()
                .map(|(k, &id)| {
                    let mut row = decode_row(id, positions[id], last_toks[id], 64, &[]);
                    row.microbatch_sample = Some(if k == 0 {
                        cat_spec(4)
                    } else {
                        topk_spec(id, 4)
                    });
                    row
                })
                .collect();
            let out4 = r.run(&batch_mixed, false).unwrap();
            assert!(r.prefetched_multi.is_none());
            for &id in &live8 {
                assert!(r.states.get(id).unwrap().state.pending.is_empty());
            }
            for (k, &id) in live8.iter().enumerate() {
                let tok = match &out4 {
                    StepOutput::Logits(l) => {
                        let vals = l
                            .narrow(0, k, 1)
                            .unwrap()
                            .flatten_all()
                            .unwrap()
                            .to_vec1::<f32>()
                            .unwrap();
                        vals.iter()
                            .enumerate()
                            .max_by(|a, b| a.1.total_cmp(b.1))
                            .unwrap()
                            .0 as u32
                    }
                    StepOutput::Placeholder => ((last_toks[id] as usize + 1) % VOCAB) as u32,
                    _ => panic!("unexpected mixed fallback output variant"),
                };
                positions[id] += 1;
                last_toks[id] = tok;
                total_emitted[id].push(tok);
            }

            // Re-arm `prefetched_multi` on greedy B=4, then Transition D: drop to B=1 single-slot decode.
            r.release(&[5, 6, 7, 8]);
            let live4 = [1usize, 3, 4, 9];
            let batch4: Vec<StepRow> = live4
                .iter()
                .map(|&id| decode_row(id, positions[id], last_toks[id], 64, &[]))
                .collect();
            let StepOutput::ExchangedMultiTokens(out5) = r.run(&batch4, true).unwrap() else {
                panic!("expected ExchangedMultiTokens on B=4");
            };
            for (&id, em) in live4.iter().zip(out5) {
                positions[id] += em.len();
                last_toks[id] = *em.last().unwrap();
                total_emitted[id].extend(em);
            }
            assert!(r.prefetched_multi.is_some());

            r.release(&[3, 4, 9]);
            let StepOutput::ExchangedTokens(out6) = r
                .run(&[decode_row(1, positions[1], last_toks[1], 64, &[])], true)
                .unwrap()
            else {
                panic!("expected B=1 ExchangedTokens");
            };
            assert!(r.prefetched_multi.is_none());
            assert!(r.states.get(1).unwrap().state.pending.is_empty());
            total_emitted[1].extend(out6);

            let hist1 = r.states.get(1).unwrap().state.seen.clone();
            r.release(&[1]);
            (total_emitted, hist1)
        };

        let (s0, s1) = std::thread::scope(|s| {
            let tail = s.spawn(|| run_stage(1, l1, tel1));
            let head = run_stage(0, l0, tel0);
            (head, tail.join().unwrap())
        });
        assert_eq!(
            s0.0, s1.0,
            "emitted tokens diverged across fallback transitions"
        );
        assert_eq!(
            s0.1, s1.1,
            "KV history diverged across fallback transitions"
        );
    }

    #[test]
    fn adaptive_think_gear_stays_high_on_math_acceptance_and_hysteresis_recovers() {
        use crate::pipeline::glm5_next_hf::think_guard::{ThinkIds, ThinkPolicy};

        let mut gear = ThinkGearState::new();
        assert!(gear.is_high_gear());
        assert!((gear.ema() - THINK_GEAR_PROMOTE_EMA).abs() < 1e-6);

        gear.record_round(true, 5, 7);
        assert!(gear.is_high_gear());
        assert!(gear.ema() >= THINK_GEAR_PROMOTE_EMA);

        gear.record_round(true, 3, 7);
        assert!(gear.is_high_gear());
        assert!(gear.ema() >= THINK_GEAR_DEMOTE_EMA);

        gear.record_round(true, 0, 7);
        assert!(!gear.is_high_gear());
        assert!(gear.ema() < THINK_GEAR_DEMOTE_EMA);

        gear.record_round(true, 1, 3);
        assert!(!gear.is_high_gear());

        gear.record_round(true, 3, 3);
        assert!(gear.is_high_gear());
        assert!(gear.ema() >= THINK_GEAR_PROMOTE_EMA);

        let think_policy = ThinkPolicy {
            ids: Some(ThinkIds {
                open: 20,
                close: 999,
            }),
            max_tokens: Some(512),
            detect_loop: false,
            adaptive_spec_k: true,
        };
        let cfg = RunnerConfig {
            kv: Glm5NextKvFormat::default(),
            handoff: Glm5NextHandoff::Whole,
            pass_rows: 4096,
            shared_rows: DEFAULT_SHARED_ROWS,
            depth: NonZeroUsize::new(2).unwrap(),
            head: Glm5NextHead::Auto,
            decode: Glm5NextDecode::Graph,
            microbatches: Glm5NextMicrobatches::Auto,
            kv_tokens: usize::MAX,
            gpu_cache_mib: None,
            ram_cache_mib: 0,
            serve: Glm5NextServeTuning::BASELINE,
            spec_k: DRAFTS,
        };

        let tel0 = Arc::new(FakeTelemetry::default());
        let tel1 = Arc::new(FakeTelemetry::default());
        let (l0, l1) = LoopbackLink::pair();

        let run_stage = |idx: usize,
                         link: Arc<dyn crate::pipeline_parallel::StageLink>,
                         tel: Arc<FakeTelemetry>| {
            let cycle = vec![5, 5, 0, 0, 7, 7];
            let mut r = build_stage_runner(idx, link, cfg, true, false, cycle, tel)
                .with_think_policy(think_policy);
            let mut last_toks = vec![0u32; 8];
            let mut positions = vec![0usize; 8];
            let mut total_emitted = vec![Vec::<u32>::new(); 8];

            for i in 0..8 {
                let prompt = vec![(i as u32) + 1, 20];
                let ChunkOutcome::Done { output, .. } = r
                    .run_chunk(
                        ChunkRequest {
                            seq_id: i + 1,
                            start: 0,
                            tokens: &prompt,
                            capacity: 512,
                            max_new_remaining: 128,
                            stop_tokens: &[],
                            speculate: true,
                        },
                        true,
                    )
                    .unwrap()
                else {
                    panic!("expected prefill Done");
                };
                let StepOutput::ExchangedTokens(t) = output else {
                    panic!("expected ExchangedTokens");
                };
                positions[i] = prompt.len();
                last_toks[i] = t[0];
                total_emitted[i].push(t[0]);
            }

            let mut gears = Vec::new();
            for _step in 0..6 {
                let batch: Vec<StepRow> = (0..8)
                    .map(|i| decode_row(i + 1, positions[i], last_toks[i], 128, &[]))
                    .collect();
                let StepOutput::ExchangedMultiTokens(per_seq) = r.run(&batch, true).unwrap() else {
                    panic!("expected ExchangedMultiTokens");
                };
                for (i, em) in per_seq.into_iter().enumerate() {
                    positions[i] += em.len();
                    last_toks[i] = *em.last().unwrap();
                    total_emitted[i].extend(em);
                }
                assert!(r.states.get(1).unwrap().think.in_think());
                gears.push(r.prefetched_multi.as_ref().map(|pf| pf.prep.total_rows));
            }
            let histories: Vec<Vec<u32>> = (1..=8)
                .map(|id| r.states.get(id).unwrap().state.seen.clone())
                .collect();
            let ids: Vec<usize> = (1..=8).collect();
            r.release(&ids);
            (total_emitted, histories, gears)
        };

        let (s0, s1) = std::thread::scope(|s| {
            let tail = s.spawn(|| run_stage(1, l1, tel1));
            let head = run_stage(0, l0, tel0);
            (head, tail.join().unwrap())
        });
        assert_eq!(s0.0, s1.0);
        assert_eq!(s0.1, s1.1);
        assert_eq!(s0.2, s1.2);
        assert_eq!(s0.2[0], Some(DEFAULT_PP_MULTI_SPEC_ROWS));
        assert_eq!(s0.2[1], Some(DEFAULT_PP_MULTI_SPEC_ROWS));
        assert!(s0.2.contains(&Some(DEFAULT_PP_MULTI_THINK_ROWS)));
        assert_eq!(*s0.2.last().unwrap(), Some(DEFAULT_PP_MULTI_SPEC_ROWS));
    }

    #[test]
    fn pp2_b1_stage0_spec_ahead_hits_rolls_back_and_survives_release() {
        let cfg = RunnerConfig {
            kv: Glm5NextKvFormat::default(),
            handoff: Glm5NextHandoff::Whole,
            pass_rows: 4096,
            shared_rows: DEFAULT_SHARED_ROWS,
            depth: NonZeroUsize::new(2).unwrap(),
            head: Glm5NextHead::Auto,
            decode: Glm5NextDecode::Graph,
            microbatches: Glm5NextMicrobatches::Auto,
            kv_tokens: usize::MAX,
            gpu_cache_mib: None,
            ram_cache_mib: 0,
            serve: Glm5NextServeTuning::default(),
            spec_k: 4,
        };

        let tel0 = Arc::new(FakeTelemetry::default());
        let tel1 = Arc::new(FakeTelemetry::default());
        {
            let mut q = tel0.spec_ahead_queue.lock().unwrap();
            // Round 1 bonus is 9, Round 2 bonus is 14, Round 3 bonus is 19.
            q.push_back(Some(vec![10, 11, 12, 13]));
            q.push_back(Some(vec![30, 30, 30, 30]));
            q.push_back(Some(vec![20, 21, 22, 23]));
        }

        let (l0, l1) = LoopbackLink::pair();
        let run_stage = |idx: usize,
                         link: Arc<dyn crate::pipeline_parallel::StageLink>,
                         tel: Arc<FakeTelemetry>| {
            let mut r = build_stage_runner(idx, link, cfg, false, false, vec![99], tel);
            let prompt = vec![1u32, 2, 3];
            let ChunkOutcome::Done { output, .. } = r
                .run_chunk(
                    ChunkRequest {
                        seq_id: 1,
                        start: 0,
                        tokens: &prompt,
                        capacity: 2048,
                        max_new_remaining: 64,
                        stop_tokens: &[],
                        speculate: true,
                    },
                    true,
                )
                .unwrap()
            else {
                panic!("expected prefill Done");
            };
            let StepOutput::ExchangedTokens(first) = output else {
                panic!("expected ExchangedTokens");
            };
            let mut pos = prompt.len();
            let mut last = first[0];
            let mut all = first;
            let mut deltas = Vec::new();
            let mut armed = Vec::new();
            let mut pending_lens = Vec::new();

            for _step in 1..=3 {
                let before_v = r.model.telemetry.verify_calls.load(Ordering::Relaxed);
                let StepOutput::ExchangedTokens(em) =
                    r.run(&[decode_row(1, pos, last, 64, &[])], true).unwrap()
                else {
                    panic!("expected ExchangedTokens");
                };
                let after_v = r.model.telemetry.verify_calls.load(Ordering::Relaxed);
                deltas.push(after_v - before_v);
                armed.push(r.prefetched_single.is_some());
                pending_lens.push(r.states.get(1).unwrap().state.pending.len());
                pos += em.len();
                last = *em.last().unwrap();
                all.extend(em);
            }

            let seen = r.states.get(1).unwrap().state.seen.clone();
            r.release(&[1]);
            (all, seen, deltas, armed, pending_lens)
        };

        let tel0_bg = Arc::clone(&tel0);
        let tel1_bg = Arc::clone(&tel1);
        let (s0, s1) = std::thread::scope(|s| {
            let tail = s.spawn(|| run_stage(1, l1, tel1_bg));
            let head = run_stage(0, l0, tel0_bg);
            (head, tail.join().unwrap())
        });
        assert_eq!(s0.0, s1.0);
        assert_eq!(s0.1, s1.1);
        assert_eq!(s0.2, vec![2, 1, 2]);
        assert_eq!(s0.3, vec![true, false, true]);
        assert_eq!(s0.4[1], 0);
        assert_eq!(tel0.discard_calls.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn adaptive_multi_spec_k_caps_verify_rows_within_budget() {
        assert_eq!(MAX_MULTI_SPEC_SLOTS, 8);
        assert_eq!(MAX_MULTI_SPEC_BATCH_SLOTS, 16);
        assert_eq!(SINGLE_STAGE_GRAPH_MULTI_SPEC_MAX_SLOTS, 16);
        assert_eq!(DEFAULT_PP_MULTI_SPEC_MAX_SLOTS, 16);
        assert_eq!(adaptive_multi_spec_k(1), 7);
        assert_eq!(adaptive_multi_spec_k(2), 7);
        assert_eq!(adaptive_multi_spec_k(3), 7);
        assert_eq!(adaptive_multi_spec_k(4), 7);
        assert_eq!(adaptive_multi_spec_k(5), 7);
        assert_eq!(adaptive_multi_spec_k(6), 7);
        assert_eq!(adaptive_multi_spec_k(7), 7);
        assert_eq!(adaptive_multi_spec_k(8), 7);
        assert_eq!(adaptive_multi_spec_k(9), 3);
        assert_eq!(adaptive_multi_spec_k(16), 3);
        assert_eq!(multi_spec_chunk_ranges(8), vec![0..8]);
        assert_eq!(multi_spec_chunk_ranges(9), vec![0..5, 5..9]);
        assert_eq!(multi_spec_chunk_ranges(16), vec![0..8, 8..16]);
        for b in 1..=MAX_MULTI_SPEC_BATCH_SLOTS {
            let k = adaptive_multi_spec_k(b);
            for range in multi_spec_chunk_ranges(b) {
                let n = range.len();
                assert!(n <= MAX_MULTI_SPEC_SLOTS);
                let rows = n * (k.min(multi_chunk_hw_k_cap(n)) + 1);
                assert!(
                    rows <= MAX_MULTI_VERIFY_ROWS,
                    "B={b} chunk {range:?} exceeded MAX_MULTI_VERIFY_ROWS: {rows}"
                );
            }
        }
    }

    #[test]
    fn single_stage_multi_spec_decode_supports_b4_to_b8_greedy_and_stochastic_with_adaptive_k() {
        use crate::pipeline::glm5_next_hf::inputs::{RowSampleKind, RowSampleSpec};

        let cfg = RunnerConfig {
            kv: Glm5NextKvFormat::default(),
            handoff: Glm5NextHandoff::Whole,
            pass_rows: 8192,
            shared_rows: DEFAULT_SHARED_ROWS,
            depth: NonZeroUsize::new(1).unwrap(),
            head: Glm5NextHead::Auto,
            decode: Glm5NextDecode::Graph,
            microbatches: Glm5NextMicrobatches::Auto,
            kv_tokens: usize::MAX,
            gpu_cache_mib: None,
            ram_cache_mib: 0,
            serve: Glm5NextServeTuning::BASELINE,
            spec_k: DRAFTS,
        };

        let topk_sample = |seq_id: usize, step: usize| RowSampleSpec {
            kind: RowSampleKind::TopK {
                inv_temp_bits: (1.0f32 / 0.7).to_bits(),
                top_k: 8,
                top_p_bits: 0.95f32.to_bits(),
                min_p_bits: 0.0f32.to_bits(),
            },
            uniform_bits: ((((seq_id * 17 + step * 11) as f32 * 0.13) % 1.0).clamp(0.02, 0.97))
                .to_bits(),
            flush_uniform_bits: 0.25f32.to_bits(),
        };
        let cat_sample = |seq_id: usize, step: usize| RowSampleSpec {
            kind: RowSampleKind::Categorical {
                inv_temp_bits: (1.0f32 / 0.8).to_bits(),
            },
            uniform_bits: ((((seq_id * 19 + step * 7) as f32 * 0.17) % 1.0).clamp(0.02, 0.97))
                .to_bits(),
            flush_uniform_bits: 0.35f32.to_bits(),
        };

        for mode in [0u8, 1, 2] {
            let greedy = mode == 0;
            let run_rank = || {
                let tel = Arc::new(FakeTelemetry::default());
                let model = FakeMultiTreeModel::new(
                    true,
                    true,
                    true,
                    false,
                    vec![5, 4, 3],
                    Arc::clone(&tel),
                );
                let mut r = Glm5NextRunner::new(model, cfg, 0, 1, None);
                let mut last_toks = vec![0u32; 8];
                let mut positions = vec![0usize; 8];
                let mut total_emitted = vec![Vec::<u32>::new(); 8];

                for i in 0..8 {
                    let prompt = vec![(i as u32) * 3 + 1, (i as u32) * 3 + 2, (i as u32) * 3 + 3];
                    if mode == 1 {
                        r.set_prompt_sample(i + 1, topk_sample(i + 1, 0));
                    } else if mode == 2 {
                        r.set_prompt_sample(i + 1, cat_sample(i + 1, 0));
                    }
                    let ChunkOutcome::Done { output, .. } = r
                        .run_chunk(
                            ChunkRequest {
                                seq_id: i + 1,
                                start: 0,
                                tokens: &prompt,
                                capacity: 256,
                                max_new_remaining: 64,
                                stop_tokens: &[],
                                speculate: true,
                            },
                            greedy,
                        )
                        .unwrap()
                    else {
                        panic!("expected Done on single-stage prefill");
                    };
                    let StepOutput::ExchangedTokens(first) = output else {
                        panic!("expected ExchangedTokens on single-stage prefill");
                    };
                    positions[i] = prompt.len();
                    last_toks[i] = first[0];
                    total_emitted[i].push(first[0]);
                }

                // Step through B=8 -> B=6 -> B=4 -> B=2 to verify full spec_k=7 up to 64 verify rows.
                let schedule = [8usize, 6, 4, 4, 2, 2];
                let mut observed_draft_lens = Vec::new();
                for (step_idx, &count) in schedule.iter().enumerate() {
                    let mut batch = Vec::with_capacity(count);
                    for i in 0..count {
                        let mut row = decode_row(i + 1, positions[i], last_toks[i], 64, &[]);
                        if mode == 1 {
                            row.microbatch_sample = Some(topk_sample(i + 1, step_idx + 1));
                        } else if mode == 2 {
                            row.microbatch_sample = Some(cat_sample(i + 1, step_idx + 1));
                        }
                        batch.push(row);
                    }
                    assert!(r.can_multi_speculate_decode(&batch, greedy));
                    let StepOutput::ExchangedMultiTokens(per_seq) = r.run(&batch, greedy).unwrap()
                    else {
                        panic!("expected ExchangedMultiTokens for single-stage B={count}");
                    };
                    assert_eq!(per_seq.len(), count);
                    for (i, emitted) in per_seq.into_iter().enumerate() {
                        assert!(!emitted.is_empty());
                        positions[i] += emitted.len();
                        last_toks[i] = *emitted.last().unwrap();
                        total_emitted[i].extend(emitted);
                    }
                    observed_draft_lens.push(r.states.get(1).unwrap().spec.drafts().len());
                }

                let histories: Vec<Vec<u32>> = (1..=8)
                    .map(|id| r.states.get(id).unwrap().state.seen.clone())
                    .collect();
                let ids: Vec<usize> = (1..=8).collect();
                r.release(&ids);
                (total_emitted, histories, observed_draft_lens, tel)
            };

            let (em_a, hist_a, lens_a, tel_a) = run_rank();
            let (em_b, hist_b, lens_b, _) = run_rank();
            assert_eq!(
                em_a, em_b,
                "HTP8 rank lockstep tokens diverged (mode={mode})"
            );
            assert_eq!(
                hist_a, hist_b,
                "HTP8 rank lockstep KV history diverged (mode={mode})"
            );
            assert_eq!(lens_a, lens_b);
            assert_eq!(lens_a, vec![7, 7, 7, 7, 7, 7]);
            assert_eq!(tel_a.multi_verify_calls.load(Ordering::Relaxed), 6);
            assert_eq!(tel_a.multi_verify_max_slots.load(Ordering::Relaxed), 8);
            assert_eq!(
                tel_a.multi_verify_max_rows.load(Ordering::Relaxed),
                MAX_MULTI_VERIFY_ROWS
            );
            assert!(
                em_a[0].len() > 10,
                "expected multi-token speculative speedup (mode={mode}): len={}",
                em_a[0].len()
            );
        }
    }

    #[test]
    fn pp2_b8_two_microbatch_interleaved_spec_decode_keeps_warm_prefetch_and_allows_mixed_prefill()
    {
        let cfg = RunnerConfig {
            kv: Glm5NextKvFormat::default(),
            handoff: Glm5NextHandoff::Whole,
            pass_rows: 4096,
            shared_rows: DEFAULT_SHARED_ROWS,
            depth: NonZeroUsize::new(2).unwrap(),
            head: Glm5NextHead::Auto,
            decode: Glm5NextDecode::Graph,
            microbatches: Glm5NextMicrobatches::Auto,
            kv_tokens: usize::MAX,
            gpu_cache_mib: None,
            ram_cache_mib: 0,
            serve: Glm5NextServeTuning::BASELINE,
            spec_k: DRAFTS,
        };
        let (l0, l1) = LoopbackLink::pair();
        let tel0 = Arc::new(FakeTelemetry::default());
        let tel1 = Arc::new(FakeTelemetry::default());

        let run_stage = |idx: usize,
                         link: Arc<dyn crate::pipeline_parallel::StageLink>,
                         tel: Arc<FakeTelemetry>| {
            let mut r = build_stage_runner(idx, link, cfg, true, true, vec![7, 6, 5], tel);
            let mut positions = vec![0usize; 8];
            let mut last_toks = vec![0u32; 8];
            let mut total_emitted = vec![Vec::<u32>::new(); 8];

            for i in 0..8 {
                let prompt = vec![(i as u32) * 3 + 1, (i as u32) * 3 + 2, (i as u32) * 3 + 3];
                let ChunkOutcome::Done { output, .. } = r
                    .run_chunk(
                        ChunkRequest {
                            seq_id: i + 1,
                            start: 0,
                            tokens: &prompt,
                            capacity: 256,
                            max_new_remaining: 64,
                            stop_tokens: &[],
                            speculate: true,
                        },
                        true,
                    )
                    .unwrap()
                else {
                    panic!("expected Done on prefill");
                };
                let StepOutput::ExchangedTokens(first) = output else {
                    panic!("expected ExchangedTokens");
                };
                positions[i] = prompt.len();
                last_toks[i] = first[0];
                total_emitted[i].push(first[0]);
            }

            // Steady-state B=8 (4+4): step 0 arms prefetched_multi, steps 1..4 hit warm overlap with 0 flushes.
            let mut warm_hits = 0usize;
            for step in 0..4 {
                let batch: Vec<StepRow> = (0..8)
                    .map(|i| decode_row(i + 1, positions[i], last_toks[i], 64, &[]))
                    .collect();
                assert!(r.can_two_microbatch_multi_spec(&batch, true));
                if step > 0 {
                    assert!(r.matches_warm_two_microbatch_multi_spec(&batch, true));
                    warm_hits += 1;
                }
                let StepOutput::ExchangedMultiTokens(per_seq) = r.run(&batch, true).unwrap() else {
                    panic!("expected ExchangedMultiTokens on B=8 PP2 decode");
                };
                assert_eq!(per_seq.len(), 8);
                assert!(r.prefetched_multi.is_some());
                for (i, emitted) in per_seq.into_iter().enumerate() {
                    positions[i] += emitted.len();
                    last_toks[i] = *emitted.last().unwrap();
                    total_emitted[i].extend(emitted);
                }
            }

            // Start an in-progress prompt (seq 9); B=8 decode must stay speculative without arming prefetch.
            let long_prompt: Vec<u32> = (0..5000).map(|k| ((k % VOCAB) + 1) as u32).collect();
            let ChunkOutcome::Pending { .. } = r
                .run_chunk(
                    ChunkRequest {
                        seq_id: 9,
                        start: 0,
                        tokens: &long_prompt,
                        capacity: 8192,
                        max_new_remaining: 64,
                        stop_tokens: &[],
                        speculate: true,
                    },
                    true,
                )
                .unwrap()
            else {
                panic!("expected Pending on mixed prompt chunk 0");
            };
            assert!(r.prefetched_multi.is_none());
            let mixed_batch: Vec<StepRow> = (0..8)
                .map(|i| decode_row(i + 1, positions[i], last_toks[i], 64, &[]))
                .collect();
            assert!(r.can_two_microbatch_multi_spec(&mixed_batch, true));
            let StepOutput::ExchangedMultiTokens(per_seq) = r.run(&mixed_batch, true).unwrap()
            else {
                panic!("expected ExchangedMultiTokens during mixed prefill");
            };
            assert_eq!(per_seq.len(), 8);
            assert!(r.prefetched_multi.is_none());
            for (i, emitted) in per_seq.into_iter().enumerate() {
                positions[i] += emitted.len();
                last_toks[i] = *emitted.last().unwrap();
                total_emitted[i].extend(emitted);
            }

            let histories: Vec<Vec<u32>> = (1..=8)
                .map(|id| r.states.get(id).unwrap().state.seen.clone())
                .collect();
            let ids: Vec<usize> = (1..=9).collect();
            r.release(&ids);
            (total_emitted, histories, warm_hits)
        };

        let tel0_bg = Arc::clone(&tel0);
        let tel1_bg = Arc::clone(&tel1);
        let (s0, s1) = std::thread::scope(|s| {
            let tail = s.spawn(|| run_stage(1, l1, tel1_bg));
            let head = run_stage(0, l0, tel0_bg);
            (head, tail.join().unwrap())
        });
        assert_eq!(s0.0, s1.0, "PP2 Stage 0/1 emitted tokens diverged");
        assert_eq!(s0.1, s1.1, "PP2 Stage 0/1 KV histories diverged");
        assert_eq!(s0.2, 3);
        assert_eq!(s1.2, 3);
        assert_eq!(
            tel0.multi_verify_max_rows.load(Ordering::Relaxed),
            DEFAULT_PP_MULTI_SPEC_ROWS
        );
        assert_eq!(
            tel1.multi_verify_max_rows.load(Ordering::Relaxed),
            DEFAULT_PP_MULTI_SPEC_ROWS
        );
    }

    #[test]
    fn b16_eight_plus_eight_multi_spec_decode_schedules_htp8_and_pp2_within_row_budget() {
        const BATCH: usize = 16;

        // 1. Single-stage (HTP8) B=16 schedules two 8-slot multi-verify chunks (<= 32 rows each).
        let htp8_cfg = RunnerConfig {
            kv: Glm5NextKvFormat::default(),
            handoff: Glm5NextHandoff::Whole,
            pass_rows: 8192,
            shared_rows: DEFAULT_SHARED_ROWS,
            depth: NonZeroUsize::new(1).unwrap(),
            head: Glm5NextHead::Auto,
            decode: Glm5NextDecode::Graph,
            microbatches: Glm5NextMicrobatches::Auto,
            kv_tokens: usize::MAX,
            gpu_cache_mib: None,
            ram_cache_mib: 0,
            serve: Glm5NextServeTuning::BASELINE,
            spec_k: DRAFTS,
        };
        let tel_htp8 = Arc::new(FakeTelemetry::default());
        let model = FakeMultiTreeModel::new(
            true,
            true,
            true,
            false,
            vec![3, 2, 1],
            Arc::clone(&tel_htp8),
        );
        let mut r = Glm5NextRunner::new(model, htp8_cfg, 0, 1, None);
        let mut last_toks = vec![0u32; BATCH];
        let mut positions = vec![0usize; BATCH];
        for i in 0..BATCH {
            let prompt = vec![((i % 7) + 2) as u32, ((i % 5) + 4) as u32, 9];
            let ChunkOutcome::Done { output, .. } = r
                .run_chunk(
                    ChunkRequest {
                        seq_id: i + 1,
                        start: 0,
                        tokens: &prompt,
                        capacity: 256,
                        max_new_remaining: 64,
                        stop_tokens: &[],
                        speculate: true,
                    },
                    true,
                )
                .unwrap()
            else {
                panic!("expected Done on prefill");
            };
            let StepOutput::ExchangedTokens(first) = output else {
                panic!("expected ExchangedTokens");
            };
            positions[i] = prompt.len();
            last_toks[i] = first[0];
        }
        for _ in 0..3 {
            let batch: Vec<StepRow> = (0..BATCH)
                .map(|i| decode_row(i + 1, positions[i], last_toks[i], 64, &[]))
                .collect();
            assert!(r.can_multi_speculate_decode(&batch, true));
            let StepOutput::ExchangedMultiTokens(per_seq) = r.run(&batch, true).unwrap() else {
                panic!("expected ExchangedMultiTokens on B=16 HTP8 decode");
            };
            assert_eq!(per_seq.len(), BATCH);
            for (i, emitted) in per_seq.into_iter().enumerate() {
                assert!(!emitted.is_empty());
                positions[i] += emitted.len();
                last_toks[i] = *emitted.last().unwrap();
            }
        }
        assert!(tel_htp8.multi_verify_max_rows.load(Ordering::Relaxed) <= MAX_MULTI_VERIFY_ROWS);
        assert_eq!(
            tel_htp8.multi_verify_max_rows.load(Ordering::Relaxed),
            MAX_MULTI_SPEC_SLOTS * (adaptive_multi_spec_k(BATCH) + 1)
        );
        let ids: Vec<usize> = (1..=BATCH).collect();
        r.release(&ids);

        // 2. Two-stage (PP2) B=16 schedules 8+8 two-microbatch interleaved multi-spec within 32 rows/mb.
        let pp_cfg = RunnerConfig {
            kv: Glm5NextKvFormat::default(),
            handoff: Glm5NextHandoff::Whole,
            pass_rows: 8192,
            shared_rows: DEFAULT_SHARED_ROWS,
            depth: NonZeroUsize::new(2).unwrap(),
            head: Glm5NextHead::Auto,
            decode: Glm5NextDecode::Graph,
            microbatches: Glm5NextMicrobatches::Auto,
            kv_tokens: usize::MAX,
            gpu_cache_mib: None,
            ram_cache_mib: 0,
            serve: Glm5NextServeTuning::BASELINE,
            spec_k: DRAFTS,
        };
        let (l0, l1) = LoopbackLink::pair();
        let tel0 = Arc::new(FakeTelemetry::default());
        let tel1 = Arc::new(FakeTelemetry::default());
        let run_stage = |idx: usize,
                         link: Arc<dyn crate::pipeline_parallel::StageLink>,
                         tel: Arc<FakeTelemetry>| {
            let mut r = build_stage_runner(idx, link, pp_cfg, true, true, vec![3, 2, 1], tel);
            let mut last_toks = vec![0u32; BATCH];
            let mut positions = vec![0usize; BATCH];
            let mut total_emitted = vec![Vec::<u32>::new(); BATCH];
            for i in 0..BATCH {
                let prompt = vec![((i % 7) + 2) as u32, ((i % 5) + 4) as u32, 9];
                let ChunkOutcome::Done { output, .. } = r
                    .run_chunk(
                        ChunkRequest {
                            seq_id: i + 1,
                            start: 0,
                            tokens: &prompt,
                            capacity: 256,
                            max_new_remaining: 64,
                            stop_tokens: &[],
                            speculate: true,
                        },
                        true,
                    )
                    .unwrap()
                else {
                    panic!("expected Done on prefill");
                };
                let StepOutput::ExchangedTokens(first) = output else {
                    panic!("expected ExchangedTokens");
                };
                positions[i] = prompt.len();
                last_toks[i] = first[0];
                total_emitted[i].push(first[0]);
            }
            let mut warm_hits = 0usize;
            for step in 0..3 {
                let batch: Vec<StepRow> = (0..BATCH)
                    .map(|i| decode_row(i + 1, positions[i], last_toks[i], 64, &[]))
                    .collect();
                assert!(r.can_two_microbatch_multi_spec(&batch, true));
                if step > 0 {
                    assert!(r.matches_warm_two_microbatch_multi_spec(&batch, true));
                    warm_hits += 1;
                }
                let StepOutput::ExchangedMultiTokens(per_seq) = r.run(&batch, true).unwrap() else {
                    panic!("expected ExchangedMultiTokens on B=16 PP2 decode");
                };
                assert_eq!(per_seq.len(), BATCH);
                for (i, emitted) in per_seq.into_iter().enumerate() {
                    positions[i] += emitted.len();
                    last_toks[i] = *emitted.last().unwrap();
                    total_emitted[i].extend(emitted);
                }
            }
            let ids: Vec<usize> = (1..=BATCH).collect();
            r.release(&ids);
            (total_emitted, warm_hits)
        };
        let tel0_bg = Arc::clone(&tel0);
        let tel1_bg = Arc::clone(&tel1);
        let (s0, s1) = std::thread::scope(|s| {
            let tail = s.spawn(|| run_stage(1, l1, tel1_bg));
            let head = run_stage(0, l0, tel0_bg);
            (head, tail.join().unwrap())
        });
        assert_eq!(s0.0, s1.0);
        assert_eq!(s0.1, 2);
        assert_eq!(s1.1, 2);
        assert!(tel0.multi_verify_max_rows.load(Ordering::Relaxed) <= MAX_MULTI_VERIFY_ROWS);
        assert_eq!(
            tel0.multi_verify_max_rows.load(Ordering::Relaxed),
            DEFAULT_PP_MULTI_SPEC_ROWS
        );
        assert_eq!(
            tel1.multi_verify_max_rows.load(Ordering::Relaxed),
            DEFAULT_PP_MULTI_SPEC_ROWS
        );
    }

    #[test]
    fn pp2_asymmetric_cold_eviction_cannot_deadlock_multi_spec_or_tree_spec() {
        let cfg = RunnerConfig {
            kv: Glm5NextKvFormat::default(),
            handoff: Glm5NextHandoff::Whole,
            pass_rows: 8192,
            shared_rows: DEFAULT_SHARED_ROWS,
            depth: NonZeroUsize::new(2).unwrap(),
            head: Glm5NextHead::Auto,
            decode: Glm5NextDecode::Graph,
            microbatches: Glm5NextMicrobatches::Auto,
            kv_tokens: usize::MAX,
            gpu_cache_mib: None,
            ram_cache_mib: 0,
            serve: Glm5NextServeTuning::BASELINE,
            spec_k: DRAFTS,
        };
        for (s0_evicted, s1_evicted) in [(true, false), (false, true)] {
            let (l0, l1) = LoopbackLink::pair();
            let tel0 = Arc::new(FakeTelemetry::default());
            let tel1 = Arc::new(FakeTelemetry::default());
            let run_stage = |idx: usize,
                             link: Arc<dyn crate::pipeline_parallel::StageLink>,
                             evicted: bool,
                             tel: Arc<FakeTelemetry>| {
                let model =
                    FakeMultiTreeModel::new(idx == 0, idx == 1, true, true, vec![3, 2, 1], tel)
                        .with_cold_tier(true, evicted);
                let mut r = Glm5NextRunner::new(model, cfg, 0, 1, None);
                let handoff = HandoffSpec::new(vec![HandoffField {
                    name: "streams_taps",
                    dtype: DType::F32,
                    row_elems: FakeMultiTreeModel::row_elems(),
                }])
                .unwrap();
                let runtime = StageRuntime::new(
                    format!("{idx}/2:2@cold_asym").parse().unwrap(),
                    LAYERS,
                    handoff,
                    PipelineSchedule::Lockstep,
                    link,
                    Device::Cpu,
                    0,
                )
                .unwrap();
                r.attach_stage(runtime).unwrap();

                let mut positions = vec![0usize; 4];
                let mut last_toks = vec![0u32; 4];
                let mut emitted_all = vec![Vec::<u32>::new(); 4];
                for i in 0..4 {
                    let prompt = vec![(i as u32) * 3 + 1, (i as u32) * 3 + 2, (i as u32) * 3 + 3];
                    let ChunkOutcome::Done { output, .. } = r
                        .run_chunk(
                            ChunkRequest {
                                seq_id: i + 1,
                                start: 0,
                                tokens: &prompt,
                                capacity: 256,
                                max_new_remaining: 64,
                                stop_tokens: &[],
                                speculate: true,
                            },
                            true,
                        )
                        .unwrap()
                    else {
                        panic!("expected Done on prefill");
                    };
                    let StepOutput::ExchangedTokens(first) = output else {
                        panic!("expected ExchangedTokens");
                    };
                    positions[i] = prompt.len();
                    last_toks[i] = first[0];
                    emitted_all[i].push(first[0]);
                }

                // B=1 decode must agree on linear (not tree) on both stages despite asymmetric eviction.
                let single = [decode_row(1, positions[0], last_toks[0], 64, &[])];
                let StepOutput::ExchangedTokens(single_out) = r.run(&single, true).unwrap() else {
                    panic!("expected ExchangedTokens on B=1 speculative decode");
                };
                assert!(!single_out.is_empty());
                positions[0] += single_out.len();
                last_toks[0] = *single_out.last().unwrap();
                emitted_all[0].extend_from_slice(&single_out);

                // B=4 two-microbatch multi-spec followed by a new prompt chunk (calls flush_prefetched).
                for _ in 0..3 {
                    let batch: Vec<StepRow> = (0..4)
                        .map(|i| decode_row(i + 1, positions[i], last_toks[i], 64, &[]))
                        .collect();
                    assert!(r.can_two_microbatch_multi_spec(&batch, true));
                    let StepOutput::ExchangedMultiTokens(per_seq) = r.run(&batch, true).unwrap()
                    else {
                        panic!("expected ExchangedMultiTokens on B=4 PP2 decode");
                    };
                    assert!(
                        r.prefetched_multi.is_none(),
                        "cold-tier PP2 must not arm unvoted prefetched_multi"
                    );
                    for (i, emitted) in per_seq.into_iter().enumerate() {
                        positions[i] += emitted.len();
                        last_toks[i] = *emitted.last().unwrap();
                        emitted_all[i].extend(emitted);
                    }
                }
                let next_prompt = vec![10u32, 11, 12];
                let ChunkOutcome::Done { .. } = r
                    .run_chunk(
                        ChunkRequest {
                            seq_id: 5,
                            start: 0,
                            tokens: &next_prompt,
                            capacity: 256,
                            max_new_remaining: 64,
                            stop_tokens: &[],
                            speculate: true,
                        },
                        true,
                    )
                    .unwrap()
                else {
                    panic!("expected Done on post-multi-spec prefill chunk");
                };
                let histories: Vec<Vec<u32>> = (1..=4)
                    .map(|id| r.states.get(id).unwrap().state.seen.clone())
                    .collect();
                r.release(&[1, 2, 3, 4, 5]);
                (emitted_all, histories)
            };

            let (s0, s1) = std::thread::scope(|s| {
                let tail = s.spawn(|| run_stage(1, l1, s1_evicted, Arc::clone(&tel1)));
                let head = run_stage(0, l0, s0_evicted, Arc::clone(&tel0));
                (head, tail.join().unwrap())
            });
            assert_eq!(s0.0, s1.0);
            assert_eq!(s0.1, s1.1);
            assert_eq!(tel0.tree_verify_calls.load(Ordering::Relaxed), 0);
            assert_eq!(tel1.tree_verify_calls.load(Ordering::Relaxed), 0);
        }
    }
}
