//! Verify rounds of a pipeline stage: several consecutive tokens of one sequence in one pass.
//!
//! Every row-wise block (mHC boundaries, dense MLP, MoE, all-reduces, the head) runs on the pass's `rows` rows exactly
//! as a decode step of `rows` sequences does; only the attention takes the rows as one sequence. The pass leaves
//! `cache.seqlen` at its start until [`Glm5NextCache::commit_verified`] keeps the accepted rows.

use candle_core::{
    cuda_backend::cudarc::driver::{
        result::memcpy_dtod_async,
        sys::{CUevent_flags, CUstreamCaptureMode},
        CudaEvent,
    },
    DType, Device, Result, Tensor,
};

use super::{token_rows, Glm5NextCache, Glm5NextModel};
use crate::{
    cuda::qwen4_exp::dev_ptr,
    models::glm5_next::{
        drafter::{HeadCandidates, TAP_LAYERS},
        mla::{latent_kernels_fit, verify_graph_bucket},
        spec::{
            Glm5NextVerifyGraphs, PinnedPastRing, TapHeadOut, TapPath, VerifyGraph, VerifyHead,
            VerifyKey, MAX_VERIFY_ROWS,
        },
        stage::{Glm5NextStageIn, Glm5NextStageOut, STREAM_DTYPE},
    },
    pipeline::cuda_graph::{
        disable_event_tracking_for_capture, end_cuda_capture_discard,
        prepare_cuda_graph_memory_pool, restore_event_tracking_after_capture, CudaGraphHandle,
    },
    v100::{glm5_drafter::topk16_rows, glm5_drafter_select, glm5_kda_verify::KdaVerifyMode},
};

/// GPU milliseconds of the three steps of one [`Glm5NextModel::head_candidates_timed`] call on this rank.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HeadTimes {
    pub lm_head_ms: f64,
    pub gather_ms: f64,
    pub topk_ms: f64,
}

/// Stream events around the steps of one timed head call; read them once the stream has passed them.
pub struct HeadMarks {
    begin: CudaEvent,
    lm_head: CudaEvent,
    gather: CudaEvent,
    topk: CudaEvent,
}

impl HeadMarks {
    /// Waits for the call's last event (not the whole stream) and returns the step times.
    pub fn times(&self) -> Result<HeadTimes> {
        self.topk.synchronize().map_err(candle_core::Error::wrap)?;
        let ms = |a: &CudaEvent, b: &CudaEvent| -> Result<f64> {
            Ok(f64::from(
                a.elapsed_ms(b).map_err(candle_core::Error::wrap)?,
            ))
        };
        Ok(HeadTimes {
            lm_head_ms: ms(&self.begin, &self.lm_head)?,
            gather_ms: ms(&self.lm_head, &self.gather)?,
            topk_ms: ms(&self.gather, &self.topk)?,
        })
    }
}

fn mark(device: &Device) -> Result<CudaEvent> {
    device
        .as_cuda_device()?
        .cuda_stream()
        .record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))
        .map_err(candle_core::Error::wrap)
}

pub(in crate::models::glm5_next) fn overwrite(dst: &Tensor, src: &Tensor) -> Result<()> {
    if dst.dims() != src.dims()
        || dst.dtype() != src.dtype()
        || !dst.is_contiguous()
        || !src.is_contiguous()
    {
        candle_core::bail!(
            "GLM5 verify graph input {:?} {:?} does not match its buffer {:?} {:?}",
            src.dtype(),
            src.dims(),
            dst.dtype(),
            dst.dims()
        );
    }
    let stream = dst.device().as_cuda_device()?.cuda_stream();
    // Safety: both contiguous buffers stay alive until this stream-ordered copy has run.
    unsafe {
        memcpy_dtod_async(
            dev_ptr(dst)?,
            dev_ptr(src)?,
            dst.elem_count() * dst.dtype().size_in_bytes(),
            stream.cu_stream(),
        )
    }
    .map_err(candle_core::Error::wrap)
}

// Copies only the logical elements so a narrow view of a large PP buffer does not clone the full storage.
pub(in crate::models::glm5_next) fn compact_copy(src: &Tensor) -> Result<Tensor> {
    let src = src.contiguous()?;
    if src.device().is_cuda() {
        let dst = unsafe { Tensor::empty(src.dims(), src.dtype(), src.device())? };
        if src.elem_count() > 0 {
            overwrite(&dst, &src)?;
        }
        return Ok(dst);
    }
    if src.rank() == 0 {
        return src.copy();
    }
    Tensor::cat(&[&src], 0)
}

#[cfg(feature = "v100")]
pub(crate) fn commit_verified_caches_v100(
    caches: &mut [&mut Glm5NextCache],
    accepted_rows: &[usize],
    device: &candle_core::Device,
) -> Result<()> {
    use super::super::layer::Glm5NextLayerCache;
    use crate::v100::{
        glm5_kda_leapquant::{commit_conv_batch, flush_batch},
        glm5_kda_verify::commit_log_batch,
        glm5_mla::commit_verified_batch,
    };

    let mut lq_commits = Vec::new();
    let mut lq_flushes = Vec::new();
    let mut log_commits = Vec::new();
    let mut mla_commits = Vec::new();
    let mut lq_heads = 0usize;
    let mut log_heads = 0usize;

    for (cache, &acc) in caches.iter_mut().zip(accepted_rows.iter()) {
        for lc in &mut cache.layers {
            match lc {
                Glm5NextLayerCache::Kda(c) => {
                    if let (Some(bufs), Some(state)) = (c.verify.as_ref(), c.live_state()) {
                        if state.recurrent.device().same_device(device) {
                            if let Some(win) = bufs.leapquant_window().filter(|w| {
                                acc <= bufs.rows() && (lq_heads == 0 || w.heads() == lq_heads)
                            }) {
                                lq_heads = win.heads();
                                let (ci, fi) = win.prepare_batch_commit(&state, acc)?;
                                lq_commits.push(ci);
                                if let Some(f) = fi {
                                    lq_flushes.push(f);
                                }
                                continue;
                            }
                            if bufs.can_batch_log_commit(acc)
                                && (log_heads == 0 || bufs.heads() == log_heads)
                            {
                                log_heads = bufs.heads();
                                log_commits.push(bufs.prepare_log_batch_commit(&state, acc)?);
                                continue;
                            }
                        }
                    }
                    c.commit_verified(acc)?;
                }
                Glm5NextLayerCache::Mla(c) => {
                    if c.can_batch_commit(acc) {
                        if let Some(item) = c.take_batch_commit_item(acc)? {
                            mla_commits.push(item);
                            continue;
                        }
                    }
                    c.commit_verified(acc)?;
                }
            }
        }
        cache.seqlen += acc;
    }

    if !lq_commits.is_empty() {
        commit_conv_batch(&lq_commits, lq_heads, device)?;
    }
    if !lq_flushes.is_empty() {
        flush_batch(&lq_flushes, lq_heads, device)?;
    }
    if !log_commits.is_empty() {
        commit_log_batch(&log_commits, log_heads, device)?;
    }
    if !mla_commits.is_empty() {
        commit_verified_batch(&mla_commits, device)?;
    }
    Ok(())
}

impl Glm5NextCache {
    /// Keeps the first `accepted_rows` rows of the last verify pass in every layer and advances by them.
    pub fn commit_verified(&mut self, accepted_rows: usize) -> Result<()> {
        if !(1..=MAX_VERIFY_ROWS).contains(&accepted_rows) {
            candle_core::bail!(
                "a verify pass keeps 1..={MAX_VERIFY_ROWS} rows, not {accepted_rows}"
            );
        }
        #[cfg(feature = "v100")]
        if let Some(device) = self.layers.iter().find_map(|lc| match lc {
            super::super::layer::Glm5NextLayerCache::Kda(c) => c
                .live_state()
                .map(|s| s.recurrent.device().clone())
                .filter(|d| d.is_cuda()),
            super::super::layer::Glm5NextLayerCache::Mla(_) => None,
        }) {
            return commit_verified_caches_v100(&mut [self], &[accepted_rows], &device);
        }
        for layer in &mut self.layers {
            layer.commit_verified(accepted_rows)?;
        }
        self.seqlen += accepted_rows;
        Ok(())
    }

    /// The layers' KDA verify mode; applies to the next verify pass of every KDA layer.
    pub fn set_kda_verify_mode(&mut self, mode: KdaVerifyMode) {
        for layer in &mut self.layers {
            layer.set_kda_verify_mode(mode);
        }
    }

    pub(crate) fn snapshot_kda_verify(
        &self,
    ) -> Vec<Option<crate::v100::glm5_kda_verify::KdaVerifyBuffers>> {
        self.layers
            .iter()
            .map(super::super::layer::Glm5NextLayerCache::snapshot_kda_verify)
            .collect()
    }

    pub(crate) fn restore_replayed_verify(
        &mut self,
        rows: usize,
        saved: &[Option<crate::v100::glm5_kda_verify::KdaVerifyBuffers>],
    ) {
        for (idx, layer) in self.layers.iter_mut().enumerate() {
            layer.restore_replayed_verify(rows, saved.get(idx).and_then(Option::as_ref));
        }
    }
}

impl Glm5NextModel {
    // The rows of one sequence as the contiguous buffer a verify graph reads: u32 ids `[1, rows]` or `[1, rows, 4,
    // hidden]` streams.
    fn verify_input(&self, input: Glm5NextStageIn<'_>) -> Result<Tensor> {
        let t = match (input, self.spec.embed) {
            (Glm5NextStageIn::Ids(ids), true) => token_rows(ids)?.contiguous()?,
            (Glm5NextStageIn::Streams(streams), false) => {
                streams.to_dtype(STREAM_DTYPE)?.contiguous()?
            }
            _ => return Err(self.input_mismatch()),
        };
        let (batch, rows) = (t.dim(0)?, t.dim(1)?);
        if batch != 1 || !(1..=MAX_VERIFY_ROWS).contains(&rows) {
            candle_core::bail!(
                "a verify pass takes 1..={MAX_VERIFY_ROWS} rows of one sequence, not {:?}",
                t.dims()
            );
        }
        Ok(t)
    }

    fn verify_in<'a>(&self, input: &'a Tensor) -> Glm5NextStageIn<'a> {
        if self.spec.embed {
            Glm5NextStageIn::Ids(input)
        } else {
            Glm5NextStageIn::Streams(input)
        }
    }

    /// The head on every row of `streams` `[1, rows, 4, hidden]`: `[1, rows, vocab]` logits, as a verify pass ends.
    pub fn head_rows(&self, streams: &Tensor) -> Result<Tensor> {
        self.project_logits(streams)
    }

    fn stage_out(&self, streams: Tensor, head: VerifyHead) -> Result<Glm5NextStageOut> {
        if self.head.is_none() {
            return Ok(Glm5NextStageOut::Streams(streams));
        }
        Ok(match head {
            VerifyHead::Logits => Glm5NextStageOut::Logits(self.project_logits(&streams)?),
            VerifyHead::Greedy => Glm5NextStageOut::Tokens(self.greedy_tokens(&streams, true)?),
        })
    }

    pub fn advance_stage_prefill(
        &self,
        input: Glm5NextStageIn<'_>,
        cache: &mut Glm5NextCache,
    ) -> Result<()> {
        cache.sync_past()?;
        let _streams = self.run_stage_keep(input, cache, super::KeepStreams::None)?;
        Ok(())
    }

    pub fn forward_stage_last_greedy(
        &self,
        input: Glm5NextStageIn<'_>,
        cache: &mut Glm5NextCache,
    ) -> Result<Glm5NextStageOut> {
        cache.sync_past()?;
        let streams = self.run_stage_keep(input, cache, super::KeepStreams::Last)?;
        if self.head.is_none() {
            return Ok(Glm5NextStageOut::Streams(streams));
        }
        let s = streams.dim(1)?;
        Ok(Glm5NextStageOut::Tokens(
            self.greedy_tokens(&streams.narrow(1, s - 1, 1)?, true)?,
        ))
    }

    // The layers of a verify pass; the bound device past, if any, already holds the pass's start.
    fn run_verify(&self, input: Glm5NextStageIn<'_>, cache: &mut Glm5NextCache) -> Result<Tensor> {
        Ok(self.run_tapped(input, cache, &[], TapPath::Verify)?.0)
    }

    // This stage's layers along `path` with the taps of `taps_of`; leaves `cache.seqlen` to the caller.
    fn run_tapped(
        &self,
        input: Glm5NextStageIn<'_>,
        cache: &mut Glm5NextCache,
        taps_of: &[usize],
        path: TapPath,
    ) -> Result<(Tensor, Vec<Tensor>)> {
        let (streams, taps, _) =
            self.run_tapped_keep(input, cache, super::KeepStreams::All, taps_of, path)?;
        Ok((streams, taps))
    }

    fn run_tapped_keep(
        &self,
        input: Glm5NextStageIn<'_>,
        cache: &mut Glm5NextCache,
        keep: super::KeepStreams,
        taps_of: &[usize],
        path: TapPath,
    ) -> Result<(Tensor, Vec<Tensor>, usize)> {
        if cache.layers.len() != self.layers.len() {
            candle_core::bail!(
                "Glm5NextCache layer count {} does not match model layer count {}",
                cache.layers.len(),
                self.layers.len()
            );
        }
        if let Some(l) = taps_of.iter().find(|l| !self.spec.layers.contains(l)) {
            candle_core::bail!(
                "tap layer {l} is outside this stage's layers {:?}",
                self.spec.layers
            );
        }
        #[cfg(feature = "v100")]
        if path == TapPath::Prefill {
            if let Some(res) = self.run_stage_sharded_taps(input, cache, keep, taps_of)? {
                return Ok(res);
            }
        }
        #[cfg(not(feature = "v100"))]
        let _ = keep;
        let mut streams = self.stage_streams(input)?;
        let mut taps = vec![None; taps_of.len()];
        let mut entry = self.layers[0].enter(&streams, self.act_dtype)?;
        for (i, (layer, layer_cache)) in self.layers.iter().zip(cache.layers.iter_mut()).enumerate()
        {
            let next = self.layers.get(i + 1);
            let (out, next_entry) = match path {
                TapPath::Verify => layer.forward_entered_verify(
                    &streams,
                    entry,
                    layer_cache,
                    self.act_dtype,
                    next,
                )?,
                TapPath::Prefill | TapPath::Decode => {
                    layer.forward_entered(&streams, entry, layer_cache, self.act_dtype, next)?
                }
            };
            let global = self.spec.layers.start + i;
            for (slot, &l) in taps.iter_mut().zip(taps_of) {
                if l == global {
                    *slot = Some(tap_mean(&out)?);
                }
            }
            streams = out;
            match next_entry {
                Some(e) => entry = e,
                None => break,
            }
        }
        let taps = taps
            .into_iter()
            .map(|t| t.ok_or_else(|| candle_core::Error::Msg("a tap layer did not run".into())))
            .collect::<Result<Vec<_>>>()?;
        let s = streams.dim(1)?;
        Ok((streams, taps, s))
    }

    /// The drafter tap layers this stage owns, ascending.
    pub fn tap_layers(&self) -> Vec<usize> {
        TAP_LAYERS
            .iter()
            .copied()
            .filter(|l| self.spec.layers.contains(l))
            .collect()
    }

    pub fn ensure_latent_capacity(&self, cache: &mut Glm5NextCache, capacity: usize) -> Result<()> {
        if !self.device.is_cuda() {
            return Ok(());
        }
        if capacity > cache.mla_capacity() {
            cache.recycle()?;
            cache.grow(capacity)?;
        }
        let fit_mla = latent_kernels_fit(&self.cfg, self.tp.local_attention_heads);
        for (layer_def, layer_cache) in self.layers.iter().zip(cache.layers.iter_mut()) {
            layer_def.ensure_slot_buffers(layer_cache, &self.device)?;
            if fit_mla {
                if let super::Glm5NextLayerCache::Mla(mla) = layer_cache {
                    mla.set_capacity(capacity);
                    if !mla.uses_latent_store() && mla.seqlen() == 0 {
                        #[cfg(feature = "v100")]
                        mla.ensure_latent_store(&self.device)?;
                        #[cfg(not(feature = "v100"))]
                        let _ = mla.ragged_row(&self.device)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// One eager pass along `path` with the drafter taps of the global layers `taps_of`, each f16 `[rows, hidden]` in
    /// pass order. Prefill and decode advance the cache and end in the last row's logits on the head stage; a verify
    /// pass (one sequence, 1..=8 rows) ends in every row's logits and is not committed. A verify pass of a cache whose
    /// verify graphs bound a device past needs [`Self::sync_verify_past`] first.
    pub fn forward_stage_taps(
        &self,
        input: Glm5NextStageIn<'_>,
        cache: &mut Glm5NextCache,
        taps_of: &[usize],
        path: TapPath,
    ) -> Result<(Glm5NextStageOut, Vec<Tensor>)> {
        self.forward_stage_taps_opts(input, cache, taps_of, path, TapHeadOut::Logits)
    }

    pub fn forward_stage_taps_opts(
        &self,
        input: Glm5NextStageIn<'_>,
        cache: &mut Glm5NextCache,
        taps_of: &[usize],
        path: TapPath,
        head_out: TapHeadOut,
    ) -> Result<(Glm5NextStageOut, Vec<Tensor>)> {
        cache.sync_past()?;
        if path == TapPath::Verify {
            let input = self.verify_input(input)?;
            let (streams, taps) = self.run_tapped(self.verify_in(&input), cache, taps_of, path)?;
            let verify_head = match head_out {
                TapHeadOut::Greedy => VerifyHead::Greedy,
                TapHeadOut::None | TapHeadOut::Logits => VerifyHead::Logits,
            };
            return Ok((self.stage_out(streams, verify_head)?, taps));
        }
        let keep = if self.head.is_some() && path == TapPath::Prefill {
            super::KeepStreams::Last
        } else {
            super::KeepStreams::All
        };
        let (streams, taps, s) = self.run_tapped_keep(input, cache, keep, taps_of, path)?;
        cache.seqlen += s;
        let out = if self.head.is_some() {
            match head_out {
                TapHeadOut::None => Glm5NextStageOut::Streams(streams),
                TapHeadOut::Logits => Glm5NextStageOut::Logits(self.last_logits(&streams)?),
                TapHeadOut::Greedy => {
                    let last = streams.dim(1)? - 1;
                    Glm5NextStageOut::Tokens(
                        self.greedy_tokens(&streams.narrow(1, last, 1)?, true)?,
                    )
                }
            }
        } else {
            Glm5NextStageOut::Streams(streams)
        };
        Ok((out, taps))
    }

    /// The target head's top candidates of drafter rows `hidden` f16 `[rows, hidden]` (drafter-normed, no target norm):
    /// lm_head shard, all-gather, top 16 per row. Every rank of the head stage must call it.
    pub fn head_candidates(&self, hidden: &Tensor) -> Result<HeadCandidates> {
        Ok(self.head_steps(hidden, false)?.0)
    }

    /// [`Self::head_candidates`] with stream events around the lm_head shard, the all-gather and the top 16; it adds
    /// no synchronization, [`HeadMarks::times`] reads the events later.
    pub fn head_candidates_timed(&self, hidden: &Tensor) -> Result<(HeadCandidates, HeadMarks)> {
        let (cands, marks) = self.head_steps(hidden, true)?;
        let marks = marks.ok_or_else(|| candle_core::Error::Msg("no head marks".into()))?;
        Ok((cands, marks))
    }

    fn head_steps(
        &self,
        hidden: &Tensor,
        timed: bool,
    ) -> Result<(HeadCandidates, Option<HeadMarks>)> {
        let head = match &self.island_draft_head {
            Some(h) => h,
            None => self.head()?,
        };
        let stamp = || timed.then(|| mark(&self.device)).transpose();
        let begin = stamp()?;
        let local = head.lm_head.forward(&hidden.contiguous()?)?;
        let lm_head = stamp()?;
        let (vals, ids, gather, topk) = if let Some(reduce) =
            head.topk_reduce.as_ref().filter(|_| crate::v100::enabled())
        {
            let local = local.contiguous()?;
            let rows = local.dim(0)?;
            let packed = glm5_drafter_select::shard_topk16_pack(
                &local,
                head.vocab_base,
                head.rank,
                head.world,
            )?;
            let summed = reduce.sum_all_reduce(&packed)?.contiguous()?;
            let gather = stamp()?;
            let (vals, ids) = glm5_drafter_select::shard_topk16_merge(&summed, head.world, rows)?;
            let topk = stamp()?;
            (vals, ids, gather, topk)
        } else {
            let logits = match &head.gather {
                Some(gather) => gather.all_gather(&local.contiguous()?)?,
                None => local,
            };
            let logits = logits.contiguous()?;
            let gather = stamp()?;
            let (vals, ids) = topk16_rows(&logits)?;
            let topk = stamp()?;
            (vals, ids, gather, topk)
        };
        let marks = match (begin, lm_head, gather, topk) {
            (Some(begin), Some(lm_head), Some(gather), Some(topk)) => Some(HeadMarks {
                begin,
                lm_head,
                gather,
                topk,
            }),
            _ => None,
        };
        Ok((HeadCandidates { vals, ids }, marks))
    }

    /// One verify pass of `rows` (1..=8) consecutive tokens of the cache's single sequence from `cache.seqlen`: the
    /// streams `[1, rows, 4, hidden]`, or the logits of every row `[1, rows, vocab]` on the stage that owns the head.
    /// Not committed until [`Glm5NextCache::commit_verified`].
    pub fn forward_stage_verify(
        &self,
        input: Glm5NextStageIn<'_>,
        cache: &mut Glm5NextCache,
    ) -> Result<Glm5NextStageOut> {
        self.forward_stage_verify_head(input, cache, VerifyHead::Logits)
    }

    /// [`Self::forward_stage_verify`] with the head stage's output chosen by `head`: every row's logits, or every
    /// row's greedy id `[rows]` from the kernels of the single-token greedy head.
    pub fn forward_stage_verify_head(
        &self,
        input: Glm5NextStageIn<'_>,
        cache: &mut Glm5NextCache,
        head: VerifyHead,
    ) -> Result<Glm5NextStageOut> {
        let input = self.verify_input(input)?;
        let streams = self.run_verify(self.verify_in(&input), cache)?;
        self.stage_out(streams, head)
    }

    /// The same rows through the existing multi-token path, every row's logits on the head stage; advances the cache
    /// by all rows, with no rollback.
    pub fn forward_stage_rows(
        &self,
        input: Glm5NextStageIn<'_>,
        cache: &mut Glm5NextCache,
    ) -> Result<Glm5NextStageOut> {
        cache.sync_past()?;
        let streams = self.run_stage(input, cache)?;
        self.stage_out(streams, VerifyHead::Logits)
    }

    /// Writes the cache's position into the verify graphs' device past once bound; an eager verify pass of a cache
    /// whose graphs bound one needs it current.
    pub fn sync_verify_past(
        &self,
        cache: &Glm5NextCache,
        graphs: &Glm5NextVerifyGraphs,
    ) -> Result<()> {
        let Some(past) = &graphs.past else {
            return Ok(());
        };
        let start = i32::try_from(cache.seqlen).map_err(candle_core::Error::wrap)?;
        if let Some(ring) = &graphs.past_ring {
            return ring.upload(start, past);
        }
        overwrite(past, &Tensor::new(&[start], past.device())?)
    }

    pub(in crate::models::glm5_next) fn bind_verify_past(
        &self,
        cache: &mut Glm5NextCache,
        graphs: &mut Glm5NextVerifyGraphs,
    ) -> Result<()> {
        let bound = self.bind_device_past(cache)?;
        if graphs.past.as_ref().is_none_or(|p| p.id() != bound.id()) {
            graphs.past = Some(bound);
            graphs.clear();
        }
        if graphs.past_ring.is_none() && self.device().is_cuda() {
            graphs.past_ring = Some(PinnedPastRing::new(self.device())?);
        }
        Ok(())
    }

    /// [`Self::forward_stage_verify`] replayed from a CUDA graph keyed by (rows, MLA bucket): the first pass of a key
    /// runs eagerly, the second is captured, later ones replay. The output is the graph's buffer, which the next pass
    /// overwrites. `graphs` belongs to `cache` and must be cleared when the cache is reset.
    pub fn forward_stage_verify_graph(
        &self,
        input: Glm5NextStageIn<'_>,
        cache: &mut Glm5NextCache,
        graphs: &mut Glm5NextVerifyGraphs,
    ) -> Result<Glm5NextStageOut> {
        let input = self.verify_input(input)?;
        let rows = input.dim(1)?;
        cache.wait_pending_restore_events(self.device())?;
        #[cfg(feature = "v100")]
        let fit_mla =
            self.device().is_cuda() && latent_kernels_fit(&self.cfg, self.tp.local_attention_heads);
        for (layer, layer_cache) in self.layers.iter().zip(cache.layers.iter_mut()) {
            layer.prepare_verify_graph_cache(layer_cache, self.device())?;
            #[cfg(feature = "v100")]
            if fit_mla {
                if let super::Glm5NextLayerCache::Mla(mla) = layer_cache {
                    let _ = mla.latent_store(1, rows, self.device())?;
                }
            }
        }
        if cache.has_evicted_cold_blocks() {
            self.sync_verify_past(cache, graphs)?;
            let (streams, taps) = self.run_tapped(
                self.verify_in(&input),
                cache,
                &graphs.tap_layers,
                TapPath::Verify,
            )?;
            graphs.taps = taps;
            return self.stage_out(streams, graphs.head);
        }
        self.bind_verify_past(cache, graphs)?;
        self.sync_verify_past(cache, graphs)?;
        let key = VerifyKey {
            rows,
            mla: verify_graph_bucket(rows, cache.seqlen),
        };
        if let Some(graph) = graphs.graphs[rows].as_ref().filter(|g| g.key == key) {
            overwrite(&graph.input, &input)?;
            if graphs.head == VerifyHead::Greedy {
                self.arm_token_cell();
            }
            graph.handle.launch()?;
            cache.restore_replayed_verify(rows, &graph.kda_verify);
            graphs.taps = graph.taps.clone();
            return Ok(graph.output.clone());
        }
        graphs.graphs[rows] = None;
        graphs.sparse_graphs[rows] = None;
        graphs.tree = None;
        if graphs.cooldown.tick() {
            let (streams, taps) = self.run_tapped(
                self.verify_in(&input),
                cache,
                &graphs.tap_layers,
                TapPath::Verify,
            )?;
            graphs.taps = taps;
            return self.stage_out(streams, graphs.head);
        }
        if graphs.warm[rows] != Some(key) {
            graphs.warm[rows] = Some(key);
            // The eager pass fills the host-upload cache the capture then reads from.
            let _htod = self
                .device()
                .as_cuda_device()?
                .enable_cuda_graph_htod_cache();
            let (streams, taps) = self.run_tapped(
                self.verify_in(&input),
                cache,
                &graphs.tap_layers,
                TapPath::Verify,
            )?;
            graphs.taps = taps;
            return self.stage_out(streams, graphs.head);
        }
        super::super::spec_multi::evict_all_tree_verify_graphs(self.device());
        super::super::spec_multi::evict_all_batched_drafter_graphs(self.device());
        self.clear_ragged_decode_graphs();
        self.clear_multi_verify_graphs();
        cache.graphs.clear();
        match self.capture_verify(
            key,
            compact_copy(&input)?,
            cache,
            &graphs.tap_layers,
            graphs.head,
        ) {
            Ok(graph) => {
                let output = graph.output.clone();
                graphs.taps = graph.taps.clone();
                graphs.graphs[rows] = Some(graph);
                graphs.cooldown.reset();
                Ok(output)
            }
            Err(err)
                if !crate::utils::cuda_oom_ctx::is_sticky_device_rendered(&format!("{err:?}")) =>
            {
                if let Ok(cuda) = self.device().as_cuda_device() {
                    let _ = cuda.cuda_stream().context().check_err();
                }
                graphs.clear();
                graphs.cooldown.note_oom();
                crate::utils::cuda_oom_ctx::trim_cuda_mempool(self.device(), 0);
                self.sync_verify_past(cache, graphs)?;
                cache.sync_past()?;
                tracing::warn!(
                    "GLM5 verify CUDA graph capture skipped under memory pressure ({err}); running eagerly"
                );
                let (streams, taps) = self.run_tapped(
                    self.verify_in(&input),
                    cache,
                    &graphs.tap_layers,
                    TapPath::Verify,
                )?;
                graphs.taps = taps;
                self.stage_out(streams, graphs.head)
            }
            Err(err) => Err(err),
        }
    }

    // Captures one verify pass from `input` with the taps of `taps_of` and runs it once.
    fn capture_verify(
        &self,
        key: VerifyKey,
        input: Tensor,
        cache: &mut Glm5NextCache,
        taps_of: &[usize],
        head: VerifyHead,
    ) -> Result<VerifyGraph> {
        let device: &Device = self.device();
        let cuda = device.as_cuda_device()?;
        device.synchronize()?;
        crate::utils::cuda_oom_ctx::trim_cuda_mempool(device, 0);
        let stream = cuda.cuda_stream();
        let _pool = prepare_cuda_graph_memory_pool(&stream)?;
        let scope = mistralrs_quant::V100GgufCaptureScope::new(&stream)?;
        let restore = disable_event_tracking_for_capture(&stream);
        let _htod = cuda.enable_cuda_graph_htod_cache();
        if let Err(err) = stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
        {
            restore_event_tracking_after_capture(&stream, restore);
            return Err(candle_core::Error::wrap(err));
        }
        let output = self
            .run_tapped(self.verify_in(&input), cache, taps_of, TapPath::Verify)
            .and_then(|(streams, taps)| Ok((self.stage_out(streams, head)?, taps)));
        let handle = if output.is_ok() {
            CudaGraphHandle::end_capture(&stream)
        } else {
            end_cuda_capture_discard(&stream);
            Ok(None)
        };
        restore_event_tracking_after_capture(&stream, restore);
        let (output, taps) = output?;
        let kda_verify = cache.snapshot_kda_verify();
        let handle = handle?.ok_or_else(|| {
            candle_core::Error::Msg("the GLM5 verify capture produced no graph".into())
        })?;
        drop(scope);
        handle.upload()?;
        if head == VerifyHead::Greedy {
            self.arm_token_cell();
        }
        handle.launch()?;
        Ok(VerifyGraph {
            key,
            handle,
            input,
            output,
            taps,
            kda_verify,
        })
    }
}

// Mean of the mHC streams `[b, s, n, hidden]` in f32, as f16 `[b * s, hidden]`.
fn tap_mean(streams: &Tensor) -> Result<Tensor> {
    let (b, s, _n, d) = streams.dims4()?;
    if crate::v100::enabled() && streams.device().is_cuda() && streams.dtype() == DType::F16 {
        return crate::v100::glm5_next_mhc::hc_mean(streams)?.reshape((b * s, d));
    }
    streams
        .to_dtype(DType::F32)?
        .mean(2)?
        .to_dtype(DType::F16)?
        .reshape((b * s, d))
}

impl Glm5NextVerifyGraphs {
    /// The global layers whose taps the verify passes of these graphs output; a new set drops the graph.
    pub fn set_taps(&mut self, layers: &[usize]) {
        if self.tap_layers != layers {
            self.tap_layers = layers.to_vec();
            self.taps.clear();
            self.clear();
        }
    }

    /// The taps of the last verify pass, one f16 `[rows, hidden]` per [`Self::set_taps`] layer; a replayed graph's
    /// buffers, which the next pass overwrites.
    pub fn tap_outputs(&self) -> &[Tensor] {
        &self.taps
    }
}

#[cfg(test)]
impl Glm5NextModel {
    /// This stage's layers on `input` along `path`, with the streams after every layer. A decode pass advances the
    /// cache as `forward_stage` does, a verify pass leaves it uncommitted.
    pub(crate) fn forward_stage_layer_streams(
        &self,
        input: Glm5NextStageIn<'_>,
        cache: &mut Glm5NextCache,
        path: TapPath,
    ) -> Result<Vec<Tensor>> {
        if cache.layers.len() != self.layers.len() {
            candle_core::bail!(
                "Glm5NextCache layer count {} does not match model layer count {}",
                cache.layers.len(),
                self.layers.len()
            );
        }
        cache.sync_past()?;
        let mut streams = self.stage_streams(input)?;
        let s = streams.dim(1)?;
        if path == TapPath::Verify && !(1..=MAX_VERIFY_ROWS).contains(&s) {
            candle_core::bail!("a verify pass takes 1..={MAX_VERIFY_ROWS} rows, not {s}");
        }
        let mut taps = Vec::with_capacity(self.layers.len());
        let mut entry = self.layers[0].enter(&streams, self.act_dtype)?;
        for (i, (layer, layer_cache)) in self.layers.iter().zip(cache.layers.iter_mut()).enumerate()
        {
            let next = self.layers.get(i + 1);
            let (out, next_entry) = match path {
                TapPath::Prefill | TapPath::Decode => {
                    layer.forward_entered(&streams, entry, layer_cache, self.act_dtype, next)?
                }
                TapPath::Verify => layer.forward_entered_verify(
                    &streams,
                    entry,
                    layer_cache,
                    self.act_dtype,
                    next,
                )?,
            };
            taps.push(out.clone());
            streams = out;
            match next_entry {
                Some(e) => entry = e,
                None => break,
            }
        }
        if path != TapPath::Verify {
            cache.seqlen += s;
        }
        Ok(taps)
    }
}
