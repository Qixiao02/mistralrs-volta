use std::ops::Range;

use anyhow::{bail, ensure, Context, Result};
use candle_core::Tensor;
use mistralrs_quant::{V100Dsv41ColdRing, V100Dsv41ColdRingStats};

use super::{
    attn::{AttnEngine, ConeFrame, ConeSourceCtx},
    config::{AttnMode, LayerPlan},
    fast::Observe,
    hc::hc_pre,
    hc_fast::{ConeChainCtx, PreparedAttention, Residual},
    model::{Deepseek41Model, LogitRows},
    model_fast::{staged_feed, FastBlockOutput, FastStep, PrefetchedEngram},
    state::{Frame, SeqState},
};

const CED_ENV: &str = "MISTRALRS_V100_DSV41_CED";
const DECODER_START: usize = 20;
const CONE_START: usize = DECODER_START + 1;
const MODEL_LAYERS: usize = 40;
const WINDOW: usize = 128;
const HALO: usize = WINDOW - 1;
pub(crate) const CED_MIN_TAIL_TOKENS: usize = 1 + (MODEL_LAYERS - CONE_START) * HALO;

#[derive(Debug)]
pub(crate) struct ConeSpan {
    pub layer: usize,
    pub input: Range<usize>,
    pub queries: Range<usize>,
}

#[derive(Debug)]
pub(crate) struct CedDiagnostics {
    pub encoder_chunks: Vec<Range<usize>>,
    pub encoder_tail_rows: usize,
    pub source20_rows: usize,
    pub source20_query_rows: usize,
    pub decoder: Vec<ConeSpan>,
    pub cold_ring: Option<V100Dsv41ColdRingStats>,
}

pub(crate) struct HeadOnlyPrefill {
    pub logits: Tensor,
    pub positions: Range<usize>,
    pub diagnostics: CedDiagnostics,
}

pub(crate) struct CedPrefillCursor {
    encoder: CedEncoderCursor,
    tail_rows: usize,
    decoder: Vec<ConeSpan>,
}

impl CedPrefillCursor {
    pub(crate) fn chunk_size(&self) -> usize {
        self.encoder.chunk_size
    }
}

pub(crate) enum CedPrefillStep {
    Pending(CedPrefillCursor),
    Complete(HeadOnlyPrefill),
}

enum CedPrefillStepInternal {
    Pending {
        cursor: CedPrefillCursor,
        prefetched: Option<PrefetchedEngram>,
    },
    Complete(HeadOnlyPrefill),
}

fn decoder_span(total: usize, tail_rows: usize, layer: usize) -> ConeSpan {
    let rows = tail_rows.saturating_add(HALO * (MODEL_LAYERS - 1 - layer));
    let query_start = total.saturating_sub(rows);
    ConeSpan {
        layer,
        input: query_start.saturating_sub(HALO)..total,
        queries: query_start..total,
    }
}

struct EncodedCone {
    prepared: PreparedAttention,
    window_kv: Tensor,
    index: ConeFrame,
    chunks: Vec<Range<usize>>,
    source_queries: usize,
}

struct CedEncoderCursor {
    total: usize,
    chunk_size: usize,
    retain_start: usize,
    next: usize,
    retained_h: Vec<Tensor>,
    retained_x: Vec<Tensor>,
    retained_state: Vec<Tensor>,
    retained_kv: Vec<Tensor>,
    selected: Vec<Tensor>,
    candidates: Vec<Tensor>,
    source_queries: usize,
    chunks: Vec<Range<usize>>,
}

impl CedEncoderCursor {
    fn new(total: usize, chunk_size: usize, retain_start: usize) -> Self {
        Self::new_from(0, total, chunk_size, retain_start)
    }

    fn new_from(start: usize, total: usize, chunk_size: usize, retain_start: usize) -> Self {
        Self {
            total,
            chunk_size,
            retain_start,
            next: start,
            retained_h: Vec::new(),
            retained_x: Vec::new(),
            retained_state: Vec::new(),
            retained_kv: Vec::new(),
            selected: Vec::new(),
            candidates: Vec::new(),
            source_queries: 0,
            chunks: Vec::new(),
        }
    }

    fn next_chunk(&self, start: usize, rows: usize) -> Result<Range<usize>> {
        let expected = self.chunk_size.min(self.total - self.next);
        ensure!(
            start == self.next && rows != 0 && rows == expected,
            "CED encoder expected {} rows at {}, got {} at {}",
            expected,
            self.next,
            rows,
            start
        );
        Ok(self.next..self.next + rows)
    }

    fn commit_chunk(&mut self, chunk: Range<usize>) {
        self.next = chunk.end;
        self.chunks.push(chunk);
    }

    fn is_complete(&self) -> bool {
        self.next == self.total
    }

    fn ensure_complete(&self) -> Result<()> {
        ensure!(
            self.is_complete(),
            "CED encoder reached {} of {} prompt rows",
            self.next,
            self.total
        );
        Ok(())
    }

    fn finish(self) -> Result<EncodedCone> {
        self.ensure_complete()?;
        Ok(EncodedCone {
            prepared: PreparedAttention {
                h: cat_retained(self.retained_h)?,
                x: cat_retained(self.retained_x)?,
                state: cat_retained(self.retained_state)?,
            },
            window_kv: cat_retained(self.retained_kv)?,
            index: ConeFrame::from_source(
                DECODER_START,
                self.retain_start,
                ConeFrame::cat_index_rows(&self.selected)?,
                ConeFrame::cat_index_rows(&self.candidates)?,
            )?,
            chunks: self.chunks,
            source_queries: self.source_queries,
        })
    }
}

fn cat_retained(mut parts: Vec<Tensor>) -> candle_core::Result<Tensor> {
    if parts.len() == 1 {
        return parts.pop().unwrap().contiguous();
    }
    Tensor::cat(&parts, 0)
}

fn parse_ced_enabled(value: std::result::Result<String, std::env::VarError>) -> Result<bool> {
    match value {
        Err(std::env::VarError::NotPresent) => Ok(false),
        Ok(value) if value == "0" => Ok(false),
        Ok(value) if value == "1" => Ok(true),
        Ok(value) => bail!("{CED_ENV} must be 0 or 1, got {value:?}"),
        Err(error) => bail!("{CED_ENV}: {error}"),
    }
}

fn ced_runtime_supported(observe: Option<Observe>, has_route_sink: bool, dcp_size: usize) -> bool {
    observe == Some(Observe::Off) && !has_route_sink && dcp_size == 1
}

fn decoder_layer_moe_supported(has_balanced: bool, has_mxfp4_fast: bool) -> bool {
    has_balanced || has_mxfp4_fast
}

fn decoder_uses_cold_ring(cold_ring_depth: usize, all_balanced: bool) -> bool {
    cold_ring_depth > 0 && all_balanced
}

fn decoder_layer_plan_supported(plan: &LayerPlan, layer: usize, topk_owner: &mut usize) -> bool {
    if plan.kv_source != Some(DECODER_START)
        || plan.compress_ratio != 1
        || plan.engram_slot.is_some()
        || plan.is_candidate_source != (layer == DECODER_START)
    {
        return false;
    }
    match plan.mode {
        AttnMode::Full if layer == DECODER_START => {
            plan.index_k_source == Some(DECODER_START)
                && plan.topk_source == Some(layer)
                && !plan.uses_candidates
        }
        AttnMode::Reindex if layer > DECODER_START => {
            *topk_owner = layer;
            plan.index_k_source == Some(DECODER_START)
                && plan.topk_source == Some(layer)
                && plan.uses_candidates
        }
        AttnMode::Reuse if layer > DECODER_START => {
            plan.index_k_source.is_none()
                && plan.topk_source == Some(*topk_owner)
                && !plan.uses_candidates
        }
        _ => false,
    }
}

fn validate_ced_prefill_span(
    prefix_tokens: usize,
    total: usize,
    chunk_size: usize,
    tail_rows: usize,
) -> Result<Vec<ConeSpan>> {
    let tail_len = total
        .checked_sub(prefix_tokens)
        .context("CED prompt length is smaller than prefix")?;
    ensure!(
        tail_rows > 0 && tail_rows <= tail_len && chunk_size > 0,
        "CED requires a nonempty prompt, chunk size, and valid logit suffix"
    );
    if prefix_tokens > 0 {
        ensure!(
            prefix_tokens.is_multiple_of(2),
            "CED prefix {prefix_tokens} must align on even token positions"
        );
        ensure!(
            tail_len >= CED_MIN_TAIL_TOKENS,
            "CED prefix resume requires at least {CED_MIN_TAIL_TOKENS} tail tokens, got {tail_len}"
        );
    }
    let decoder: Vec<_> = (CONE_START..MODEL_LAYERS)
        .map(|layer| decoder_span(total, tail_rows, layer))
        .collect();
    ensure!(
        decoder[0].input.start >= prefix_tokens,
        "CED decoder span starts at {} before prefix {}",
        decoder[0].input.start,
        prefix_tokens
    );
    Ok(decoder)
}

fn validate_ced_prefill_state(
    prefix_tokens: usize,
    state: &SeqState,
    expects_engram_history: bool,
) -> Result<()> {
    let history_ok = if prefix_tokens == 0 {
        state.ngram_history.is_empty()
    } else if expects_engram_history {
        state.ngram_history.len() == prefix_tokens
    } else {
        state.ngram_history.is_empty() || state.ngram_history.len() == prefix_tokens
    };
    ensure!(
        state.position == prefix_tokens
            && history_ok
            && state.windows.len() == MODEL_LAYERS
            && state
                .windows
                .values()
                .all(|ring| ring.seen() == prefix_tokens)
            && state.sources.values().all(|source| source.ratio > 0
                && prefix_tokens.is_multiple_of(source.ratio)
                && source.pushed == prefix_tokens
                && source.kv.len() == prefix_tokens / source.ratio
                && source.index_k.len() == prefix_tokens / source.ratio),
        "CED requires a fresh sequence or a prefix-aligned state"
    );
    Ok(())
}

impl Deepseek41Model {
    pub(crate) fn ced_enabled(&self) -> Result<bool> {
        parse_ced_enabled(std::env::var(CED_ENV))
    }

    pub(crate) fn ced_supported(&self) -> bool {
        if self.spec.layers() != (0..MODEL_LAYERS)
            || self.config.num_hidden_layers != MODEL_LAYERS
            || self.config.window_size != WINDOW
            || self.config.candidate_source_layer != Some(DECODER_START)
            || self.embed.is_none()
            || self.head.is_none()
            || self.next_attn_norm.is_some()
            || self.plans.len() != MODEL_LAYERS
            || self.blocks.len() != MODEL_LAYERS
            || !ced_runtime_supported(
                self.fast.as_ref().map(|fast| fast.observe),
                self.route_sink().is_some(),
                self.tp.dcp_size,
            )
        {
            return false;
        }

        let mut topk_owner = DECODER_START;
        self.blocks
            .iter()
            .zip(&self.plans)
            .enumerate()
            .all(|(layer, (block, plan))| {
                if plan.index != layer
                    || block.plan != *plan
                    || block.attn.plan != *plan
                    || !matches!(&block.attn.engine, AttnEngine::Fast(_))
                {
                    return false;
                }
                if layer < DECODER_START {
                    return true;
                }
                if !decoder_layer_plan_supported(plan, layer, &mut topk_owner)
                    || block.engram.is_some()
                    || !decoder_layer_moe_supported(
                        block.moe.balanced_experts().is_some(),
                        block.moe.has_mxfp4_fast(),
                    )
                    || block.moe.route_replay.is_some()
                {
                    return false;
                }
                true
            })
    }

    pub(crate) fn prefill_head_only(
        &self,
        tokens: &[u32],
        chunk_size: usize,
        tail_rows: usize,
        state: &mut SeqState,
    ) -> Result<HeadOnlyPrefill> {
        self.prefill_head_only_from(0, tokens, chunk_size, tail_rows, state)
    }

    pub(crate) fn prefill_head_only_from(
        &self,
        prefix_tokens: usize,
        tail_tokens: &[u32],
        chunk_size: usize,
        tail_rows: usize,
        state: &mut SeqState,
    ) -> Result<HeadOnlyPrefill> {
        let total = prefix_tokens
            .checked_add(tail_tokens.len())
            .context("CED prompt length overflow")?;
        let mut cursor =
            self.begin_ced_prefill_from(prefix_tokens, total, chunk_size, tail_rows, state)?;
        let mut chunks = tail_tokens.chunks(chunk_size).enumerate().peekable();
        let mut prefetched = None;
        while let Some((index, ids)) = chunks.next() {
            let next_chunk = chunks.peek().map(|&(_, next_ids)| next_ids);
            cursor = match self.advance_ced_prefill_inner(
                cursor,
                prefix_tokens + index * chunk_size,
                ids,
                state,
                prefetched.take(),
                next_chunk,
            )? {
                CedPrefillStepInternal::Pending {
                    cursor,
                    prefetched: next_prefetched,
                } => {
                    prefetched = next_prefetched;
                    cursor
                }
                CedPrefillStepInternal::Complete(prefill) => return Ok(prefill),
            };
        }
        unreachable!("CED cursor finishes on the last prompt chunk")
    }

    pub(crate) fn begin_ced_prefill(
        &self,
        total: usize,
        chunk_size: usize,
        tail_rows: usize,
        state: &SeqState,
    ) -> Result<CedPrefillCursor> {
        self.begin_ced_prefill_from(0, total, chunk_size, tail_rows, state)
    }

    pub(crate) fn begin_ced_prefill_from(
        &self,
        prefix_tokens: usize,
        total: usize,
        chunk_size: usize,
        tail_rows: usize,
        state: &SeqState,
    ) -> Result<CedPrefillCursor> {
        ensure!(
            self.ced_supported(),
            "CED requires a complete supported fast segment"
        );
        let decoder = validate_ced_prefill_span(prefix_tokens, total, chunk_size, tail_rows)?;
        let has_engram = self.blocks.iter().any(|block| block.engram.is_some());
        validate_ced_prefill_state(prefix_tokens, state, self.engram.is_some() && has_engram)?;
        let stream = self.device.as_cuda_device()?.cuda_stream();
        ensure!(
            stream.capture_status().map_err(candle_core::Error::wrap)?
                == candle_core::cuda_backend::cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE,
            "CED prefill requires eager execution"
        );
        Ok(CedPrefillCursor {
            encoder: CedEncoderCursor::new_from(
                prefix_tokens,
                total,
                chunk_size,
                decoder[0].input.start,
            ),
            tail_rows,
            decoder,
        })
    }

    // Resume with the same sequence state and outside CUDA graph capture.
    pub(crate) fn advance_ced_prefill(
        &self,
        cursor: CedPrefillCursor,
        start: usize,
        ids: &[u32],
        state: &mut SeqState,
    ) -> Result<CedPrefillStep> {
        match self.advance_ced_prefill_inner(cursor, start, ids, state, None, None)? {
            CedPrefillStepInternal::Pending { cursor, prefetched } => {
                debug_assert!(prefetched.is_none());
                Ok(CedPrefillStep::Pending(cursor))
            }
            CedPrefillStepInternal::Complete(prefill) => Ok(CedPrefillStep::Complete(prefill)),
        }
    }

    fn advance_ced_prefill_inner(
        &self,
        mut cursor: CedPrefillCursor,
        start: usize,
        ids: &[u32],
        state: &mut SeqState,
        prefetched: Option<PrefetchedEngram>,
        next_chunk: Option<&[u32]>,
    ) -> Result<CedPrefillStepInternal> {
        let result = (|| {
            let next_prefetched = self.ced_encode_next(
                start,
                ids,
                &mut cursor.encoder,
                state,
                prefetched,
                next_chunk,
            )?;
            if cursor.encoder.is_complete() {
                debug_assert!(next_prefetched.is_none());
                self.ced_decode(cursor, state)
                    .map(CedPrefillStepInternal::Complete)
            } else {
                Ok(CedPrefillStepInternal::Pending {
                    cursor,
                    prefetched: next_prefetched,
                })
            }
        })();
        if result.is_err() {
            state.reset();
        }
        result
    }

    fn ced_decode(
        &self,
        cursor: CedPrefillCursor,
        state: &mut SeqState,
    ) -> Result<HeadOnlyPrefill> {
        let CedPrefillCursor {
            encoder,
            tail_rows,
            decoder,
        } = cursor;
        let total = encoder.total;
        let retain_start = encoder.retain_start;
        let EncodedCone {
            prepared,
            window_kv,
            index,
            chunks: encoder_chunks,
            source_queries,
        } = encoder.finish()?;
        let source20_rows = state.sources[&DECODER_START].pushed;
        ensure!(
            source20_rows == total,
            "CED source 20 must cover the full prompt"
        );

        let depth = self.fast.as_ref().unwrap().cold_ring_depth;
        let all_balanced = decoder
            .iter()
            .all(|span| self.blocks[span.layer].moe.balanced_experts().is_some());
        let mut ring = if !decoder_uses_cold_ring(depth, all_balanced) {
            None
        } else {
            let layers = decoder.iter().map(|span| {
                let experts = self.blocks[span.layer].moe.balanced_experts().unwrap();
                (span.layer, experts, span.queries.len())
            });
            Some(V100Dsv41ColdRing::new_for_prefill(layers, depth)?)
        };
        let mut source_input = Some(prepared);
        let mut pending = None;
        let mut frame = Frame::default();
        let mut cone = index;
        for span in &decoder {
            // Resumed prefixes leave decoder windows at prefix_tokens; skip ahead to span.input.start.
            let window = state
                .windows
                .get_mut(&span.layer)
                .context("CED decoder window missing")?;
            if window.seen() < span.input.start {
                window.skip_to(span.input.start);
            }
            let block = &self.blocks[span.layer];
            let prepared = match source_input.take() {
                Some(prepared) => prepared,
                None => block.prepare_fast_attention(
                    Residual::Pending(pending.take().context("CED decoder input missing")?),
                    None,
                )?,
            };
            ensure!(
                prepared.x.dim(0)? == span.input.len(),
                "CED layer {} received the wrong input span",
                span.layer
            );
            if let Some(taps) = state.dspark_taps.as_mut() {
                taps.record(
                    span.layer,
                    span.input.start,
                    &prepared.h,
                    None,
                    &self.reduce,
                )?;
            }
            let cold_layer = ring
                .as_mut()
                .map(|ring| ring.take(span.layer))
                .transpose()?
                .flatten();
            let output = block.forward_cone(
                prepared,
                span.queries.start,
                ConeChainCtx {
                    input_start: span.input.start,
                    prepared_kv: (span.layer == CONE_START).then_some(&window_kv),
                    seq: &mut *state,
                    frame: &mut frame,
                    cone: &mut cone,
                    probe: &mut |_name, _tensor| {
                        #[cfg(test)]
                        if let Some(operator) = match _name {
                            super::moe_fast::ROUTE_IDS_PROBE => Some("cone_route_ids"),
                            "route_weights" => Some("cone_route_weights"),
                            _ => None,
                        } {
                            super::prefill_probe::record(
                                span.layer,
                                operator,
                                super::prefill_probe::Scope::Replicated,
                                span.queries.start,
                                _tensor,
                            )?;
                        }
                        Ok(())
                    },
                    cold_layer,
                    level: Observe::Off,
                },
            )?;
            pending = Some(output.pending);
            if let Some(ring) = &mut ring {
                ring.advance()?;
            }
        }
        let cold_ring = ring
            .map(|mut ring| {
                ring.finish()?;
                Ok::<_, candle_core::Error>(ring.stats())
            })
            .transpose()?;

        let pending = pending.context("CED decoder did not produce a tail")?;
        let stream = self.blocks[MODEL_LAYERS - 1].settle(&pending)?;
        let logits = self
            .head
            .as_ref()
            .unwrap()
            .forward(&hc_pre(&stream.h, &stream.pre_mix)?)?;
        ensure!(
            logits.dim(0)? == tail_rows,
            "CED head returned the wrong tail"
        );
        let has_engram = self.blocks.iter().any(|block| block.engram.is_some());
        ensure!(
            state
                .windows
                .values()
                .all(|ring| ring.seen() == total && ring.valid() == total.min(WINDOW))
                && state.sources.values().all(|source| source.pushed == total
                    && source.kv.len() == total / source.ratio
                    && source.index_k.len() == total / source.ratio)
                && (!has_engram || self.engram.is_none() || state.ngram_history.len() == total),
            "CED cache positions must match the true prompt end"
        );
        state.position = total;
        tracing::info!(
            rank = self.tp.rank,
            tokens = total,
            tail_rows,
            encoder_chunks = encoder_chunks.len(),
            encoder_tail_rows = total - retain_start,
            source20_rows,
            source20_query_rows = source_queries,
            decoder_query_rows = decoder.iter().map(|span| span.queries.len()).sum::<usize>(),
            decoder_input_rows = decoder.iter().map(|span| span.input.len()).sum::<usize>(),
            cold_ring = ?cold_ring,
            "DeepSeek-V4.1 head-only CED prefill completed"
        );
        Ok(HeadOnlyPrefill {
            logits,
            positions: total - tail_rows..total,
            diagnostics: CedDiagnostics {
                encoder_chunks,
                encoder_tail_rows: total - retain_start,
                source20_rows,
                source20_query_rows: source_queries,
                decoder,
                cold_ring,
            },
        })
    }

    fn ced_encode_next(
        &self,
        start: usize,
        ids: &[u32],
        cursor: &mut CedEncoderCursor,
        state: &mut SeqState,
        prefetched: Option<PrefetchedEngram>,
        next_chunk: Option<&[u32]>,
    ) -> Result<Option<PrefetchedEngram>> {
        let chunk = cursor.next_chunk(start, ids.len())?;
        let end = chunk.end;
        let retain_start = cursor.retain_start;
        let row_plan = self.prefill_row_plan(start, ids.len())?;
        let engram = match prefetched {
            Some(prefetched) => {
                self.consume_prefetched_engram(start, ids.len(), state, prefetched)?
            }
            None => self.engram_feeds(Some(ids), start, state, None, None)?,
        };
        let embed = self.embed.as_ref().unwrap();
        let x = match &row_plan {
            Some(plan) => embed.forward_rows(ids, &self.device, plan)?,
            None => embed.forward(ids, &self.device)?,
        };
        #[cfg(test)]
        if let Some(plan) = &row_plan {
            super::prefill_probe::record(
                0,
                "embedding",
                super::prefill_probe::Scope::Local,
                plan.local_start,
                &x,
            )?;
        }
        let h = x
            .unsqueeze(1)?
            .broadcast_as((x.dim(0)?, self.config.hc_mult, x.dim(1)?))?
            .contiguous()?;
        let next_prefetched = match next_chunk {
            Some(next_ids) => {
                self.prefetch_engram_after(end, next_ids, state, staged_feed(&engram))?
            }
            None => None,
        };
        let mut frame = Frame::default();
        let FastBlockOutput { residual, .. } = self.run_fast_blocks(
            FastStep {
                residual: Residual::Fresh { h },
                engram: &engram,
                start,
                rows: LogitRows::None,
                state: &mut *state,
                frame: &mut frame,
                prefill: true,
                row_plan,
            },
            0..DECODER_START,
            &mut |_, _| Ok(()),
            &mut |_, _, _| Ok(()),
        )?;
        let source = &self.blocks[DECODER_START];
        let rows = row_plan.as_ref().map(|plan| (plan, self.reduce.as_ref()));
        if end <= retain_start {
            let prepared = source.prepare_fast_attention(residual, row_plan.as_ref())?;
            let window_start = start.max(end.saturating_sub(WINDOW));
            let kv = source
                .attn
                .prepare_cone_source(
                    &prepared.x,
                    ConeSourceCtx {
                        start,
                        retained_start: window_start,
                        rows,
                        state,
                    },
                )?
                .context("CED source window tail missing")?;
            let window = state
                .windows
                .get_mut(&DECODER_START)
                .context("CED source window missing")?;
            if window_start > start {
                window.skip_to(window_start);
            }
            window.append(&kv)?;
        } else {
            let FastBlockOutput { residual, .. } = self.run_fast_blocks(
                FastStep {
                    residual,
                    engram: &engram,
                    start,
                    rows: LogitRows::None,
                    state: &mut *state,
                    frame: &mut frame,
                    prefill: true,
                    row_plan,
                },
                DECODER_START..CONE_START,
                &mut |_, _| Ok(()),
                &mut |_, _, _| Ok(()),
            )?;
            cursor.source_queries += ids.len();
            let offset = retain_start.saturating_sub(start);
            let count = ids.len() - offset;
            let (topk, blocks) = source.attn.cone_index_chunk(&frame, rows, ids.len())?;
            cursor.selected.push(topk.narrow(0, offset, count)?);
            cursor.candidates.push(blocks.narrow(0, offset, count)?);
            let next = &self.blocks[CONE_START];
            let prepared = next.prepare_fast_attention(residual, row_plan.as_ref())?;
            let kv = next
                .attn
                .prepare_cone_source(
                    &prepared.x,
                    ConeSourceCtx {
                        start,
                        retained_start: retain_start,
                        rows,
                        state,
                    },
                )?
                .context("CED entry window rows missing")?;
            let retain = |tensor: &Tensor| -> candle_core::Result<Tensor> {
                let full = match &row_plan {
                    Some(plan) => self.reduce.gather_rows(tensor, plan)?,
                    None => tensor.clone(),
                };
                full.narrow(0, offset, count)?.force_contiguous()
            };
            cursor.retained_h.push(retain(&prepared.h)?);
            cursor.retained_x.push(retain(&prepared.x)?);
            cursor.retained_state.push(retain(&prepared.state)?);
            cursor.retained_kv.push(kv);
        }
        cursor.commit_chunk(chunk);
        Ok(next_prefetched)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ced_enabled_parses_env_values() {
        assert!(!parse_ced_enabled(Err(std::env::VarError::NotPresent)).unwrap());
        assert!(!parse_ced_enabled(Ok("0".to_string())).unwrap());
        assert!(parse_ced_enabled(Ok("1".to_string())).unwrap());
        for invalid in ["", "true", "2", " 1", "false"] {
            let err = parse_ced_enabled(Ok(invalid.to_string())).unwrap_err();
            assert!(err.to_string().contains(CED_ENV));
        }
        let err = parse_ced_enabled(Err(std::env::VarError::NotUnicode("x".into()))).unwrap_err();
        assert!(err.to_string().contains(CED_ENV));
    }

    #[test]
    fn hf_mxfp4_compatibility_unlocks_decoder_and_skips_cold_ring() {
        assert!(decoder_layer_moe_supported(true, false));
        assert!(decoder_layer_moe_supported(false, true));
        assert!(decoder_layer_moe_supported(true, true));
        assert!(!decoder_layer_moe_supported(false, false));

        assert!(decoder_uses_cold_ring(4, true));
        assert!(!decoder_uses_cold_ring(0, true));
        assert!(!decoder_uses_cold_ring(4, false));
        assert!(!decoder_uses_cold_ring(0, false));

        assert!(ced_runtime_supported(Some(Observe::Off), false, 1));
        assert!(!ced_runtime_supported(None, false, 1));
        assert!(!ced_runtime_supported(Some(Observe::Layers), false, 1));
        assert!(!ced_runtime_supported(Some(Observe::Off), true, 1));
        assert!(!ced_runtime_supported(Some(Observe::Off), false, 2));
    }

    #[test]
    fn decoder_layer_plans_accept_reap256_flash_schedule_and_reject_mismatches() -> Result<()> {
        let plans = crate::models::deepseek41::config::tests::flash_config().layer_plans()?;
        let mut topk_owner = DECODER_START;
        for layer in DECODER_START..MODEL_LAYERS {
            assert!(
                decoder_layer_plan_supported(&plans[layer], layer, &mut topk_owner),
                "layer {layer} rejected"
            );
        }
        assert_eq!(topk_owner, 36);

        let mut bad_kv = plans[21].clone();
        bad_kv.kv_source = Some(14);
        assert!(!decoder_layer_plan_supported(&bad_kv, 21, &mut 20));

        let mut bad_ratio = plans[21].clone();
        bad_ratio.compress_ratio = 2;
        assert!(!decoder_layer_plan_supported(&bad_ratio, 21, &mut 20));

        let mut bad_cand_l21 = plans[21].clone();
        bad_cand_l21.is_candidate_source = true;
        assert!(!decoder_layer_plan_supported(&bad_cand_l21, 21, &mut 20));

        let mut bad_cand_l20 = plans[20].clone();
        bad_cand_l20.is_candidate_source = false;
        assert!(!decoder_layer_plan_supported(&bad_cand_l20, 20, &mut 20));

        let mut bad_reindex_src = plans[24].clone();
        bad_reindex_src.index_k_source = Some(24);
        assert!(!decoder_layer_plan_supported(&bad_reindex_src, 24, &mut 20));

        let mut bad_reuse_topk = plans[25].clone();
        bad_reuse_topk.topk_source = Some(20);
        assert!(!decoder_layer_plan_supported(&bad_reuse_topk, 25, &mut 24));
        Ok(())
    }

    #[test]
    fn decoder_spans_and_cursor_cover_short_medium_and_24k_prompts() -> Result<()> {
        let cases = [
            (16, 2048, 0, 16, 0, 1, None),
            (WINDOW, 2048, 0, 128, 0, 1, None),
            (1000, 2048, 0, 1000, 0, 1, None),
            (24_576, 2048, 22_162, 2414, 22_289, 12, Some(10)),
            (24_576, 512, 22_162, 2414, 22_289, 48, Some(43)),
        ];
        for (total, chunk_size, retain_start, first_in_len, first_q_start, chunks, straddle) in
            cases
        {
            let spans: Vec<_> = (CONE_START..MODEL_LAYERS)
                .map(|layer| decoder_span(total, 1, layer))
                .collect();
            assert_eq!(spans.len(), MODEL_LAYERS - CONE_START);
            assert_eq!(spans[0].input, retain_start..total);
            assert_eq!(spans[0].input.len(), first_in_len);
            assert_eq!(spans[0].queries, first_q_start..total);
            for pair in spans.windows(2) {
                assert_eq!(pair[0].queries, pair[1].input);
            }
            let last = spans.last().unwrap();
            assert_eq!(last.queries, total - 1..total);
            assert_eq!(last.input, total.saturating_sub(WINDOW)..total);

            let mut cursor = CedEncoderCursor::new(total, chunk_size, spans[0].input.start);
            for start in (0..total).step_by(chunk_size) {
                let end = (start + chunk_size).min(total);
                let chunk = cursor.next_chunk(start, end - start)?;
                assert_eq!(chunk, start..end);
                cursor.commit_chunk(chunk);
                assert_eq!(cursor.is_complete(), end == total);
            }
            cursor.ensure_complete()?;
            assert_eq!(cursor.chunks.len(), chunks);
            if let Some(idx) = straddle {
                assert!(cursor.chunks[idx].contains(&retain_start));
            }
        }
        Ok(())
    }

    #[test]
    fn encoder_cursor_preserves_whole_chunks_and_the_final_remainder() -> Result<()> {
        let total = 131_073;
        let chunk_size = 4096;
        let retain_start = decoder_span(total, 1, CONE_START).input.start;
        let mut cursor = CedEncoderCursor::new(total, chunk_size, retain_start);
        for start in (0..total).step_by(chunk_size) {
            let end = (start + chunk_size).min(total);
            let chunk = cursor.next_chunk(start, end - start)?;
            assert_eq!(chunk, start..end);
            cursor.commit_chunk(chunk);
            assert_eq!(cursor.is_complete(), end == total);
        }
        assert_eq!(cursor.chunks.len(), 33);
        assert_eq!(cursor.chunks[31], 126_976..131_072);
        assert_eq!(cursor.chunks[32], 131_072..total);
        assert!(cursor.chunks[31].contains(&retain_start));
        cursor.ensure_complete()?;
        assert!(cursor.next_chunk(total, 1).is_err());
        Ok(())
    }

    #[test]
    fn encoder_cursor_rejects_a_split_or_premature_finish_without_advancing() -> Result<()> {
        let mut cursor = CedEncoderCursor::new(10, 4, 7);
        assert!(cursor.next_chunk(0, 0).is_err());
        assert!(cursor.next_chunk(0, 3).is_err());
        assert!(cursor.next_chunk(0, 5).is_err());
        assert!(cursor.next_chunk(4, 4).is_err());
        assert!(cursor.ensure_complete().is_err());
        let first = cursor.next_chunk(0, 4)?;
        assert_eq!(first, 0..4);
        cursor.commit_chunk(first);
        assert!(cursor.next_chunk(0, 4).is_err());
        let second = cursor.next_chunk(4, 4)?;
        cursor.commit_chunk(second);
        assert!(cursor.next_chunk(8, 4).is_err());
        assert!(cursor.ensure_complete().is_err());
        let tail = cursor.next_chunk(8, 2)?;
        assert_eq!(tail, 8..10);
        cursor.commit_chunk(tail);
        cursor.ensure_complete()?;
        Ok(())
    }

    #[test]
    fn cone_covers_the_next_layers_halo_and_final_window() {
        let long_prompt = 8576;
        for (tail_rows, first_input_rows, total_query_rows) in
            [(1, 2541, 24150), (WINDOW, 2668, 26690)]
        {
            let spans: Vec<_> = (DECODER_START..MODEL_LAYERS)
                .map(|layer| decoder_span(long_prompt, tail_rows, layer))
                .collect();
            assert_eq!(spans[0].input.len(), first_input_rows);
            assert_eq!(
                spans.iter().map(|span| span.queries.len()).sum::<usize>(),
                total_query_rows
            );
            for pair in spans.windows(2) {
                assert_eq!(pair[0].queries, pair[1].input);
            }
            let last = spans.last().unwrap();
            assert_eq!(last.queries, long_prompt - tail_rows..long_prompt);
            assert!(last.input.len() >= WINDOW);
        }
        let short = decoder_span(12, 1, MODEL_LAYERS - 1);
        assert_eq!(short.input, 0..12);
        assert_eq!(short.queries, 11..12);
    }

    #[test]
    fn ced_min_tail_tokens_matches_cone_halo_depth() -> Result<()> {
        assert_eq!(CED_MIN_TAIL_TOKENS, 2414);
        assert_eq!(CED_MIN_TAIL_TOKENS, 1 + (MODEL_LAYERS - CONE_START) * HALO);

        let prefix = 1024;
        let min_spans = validate_ced_prefill_span(prefix, prefix + CED_MIN_TAIL_TOKENS, 512, 1)?;
        assert_eq!(min_spans[0].input.start, prefix);
        assert!(min_spans.iter().all(|span| span.input.len() >= WINDOW));

        assert!(
            validate_ced_prefill_span(prefix, prefix + CED_MIN_TAIL_TOKENS - 1, 512, 1).is_err()
        );
        assert!(validate_ced_prefill_span(1023, 1023 + CED_MIN_TAIL_TOKENS, 512, 1).is_err());
        assert!(validate_ced_prefill_span(prefix, prefix + CED_MIN_TAIL_TOKENS, 512, 2).is_err());
        let two_row_spans =
            validate_ced_prefill_span(prefix, prefix + CED_MIN_TAIL_TOKENS + 1, 512, 2)?;
        assert_eq!(two_row_spans[0].input.start, prefix);
        Ok(())
    }

    #[test]
    fn prefix_encoder_cursor_aligns_chunks_from_prefix_and_straddles_cone_start() -> Result<()> {
        for (prefix, tail_len, chunk_size) in [
            (1024, CED_MIN_TAIL_TOKENS, 512),
            (2048, 3072, 512),
            (4096, 5000, 1024),
        ] {
            let total = prefix + tail_len;
            let spans = validate_ced_prefill_span(prefix, total, chunk_size, 1)?;
            let retain_start = spans[0].input.start;
            assert!(retain_start >= prefix);

            let mut cursor = CedEncoderCursor::new_from(prefix, total, chunk_size, retain_start);
            assert!(cursor.next_chunk(0, chunk_size.min(tail_len)).is_err());
            assert!(cursor.ensure_complete().is_err());

            let mut pos = prefix;
            while pos < total {
                let len = chunk_size.min(total - pos);
                let chunk = cursor.next_chunk(pos, len)?;
                assert_eq!(chunk, pos..pos + len);
                cursor.commit_chunk(chunk);
                pos += len;
                assert_eq!(cursor.is_complete(), pos == total);
            }
            cursor.ensure_complete()?;
            assert!(cursor.next_chunk(total, 1).is_err());
            assert_eq!(
                cursor.chunks.iter().map(Range::len).sum::<usize>(),
                tail_len
            );
            assert_eq!(cursor.chunks.first().unwrap().start, prefix);
            assert_eq!(cursor.chunks.last().unwrap().end, total);
            assert!(cursor
                .chunks
                .iter()
                .any(|chunk| chunk.contains(&retain_start)));
        }
        Ok(())
    }

    #[test]
    fn validate_ced_prefill_state_checks_prefix_alignment_and_engram_history() -> Result<()> {
        let cfg = crate::models::deepseek41::config::tests::flash_config();
        let plans = cfg.layer_plans()?;
        let mut state = SeqState::new(
            &cfg,
            &plans,
            0..cfg.num_hidden_layers,
            16,
            &candle_core::Device::Cpu,
        )?;
        validate_ced_prefill_state(0, &state, true)?;
        validate_ced_prefill_state(0, &state, false)?;

        let prefix = 4;
        state.skip_to(prefix);
        for source in state.sources.values_mut() {
            let entries = prefix / source.ratio;
            source.kv.advance(entries)?;
            source.index_k.advance(entries)?;
            source.pushed = prefix;
        }
        validate_ced_prefill_state(prefix, &state, false)?;
        assert!(validate_ced_prefill_state(prefix, &state, true).is_err());

        state.ngram_history = vec![7; prefix];
        validate_ced_prefill_state(prefix, &state, true)?;

        state.windows.get_mut(&0).unwrap().advance(1);
        assert!(validate_ced_prefill_state(prefix, &state, true).is_err());
        Ok(())
    }
}
