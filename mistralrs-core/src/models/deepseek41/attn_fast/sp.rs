#[cfg(test)]
use super::super::prefill_probe::{enabled, record, record_strided, Scope};
use super::*;
use crate::models::deepseek41::{attn::SpAttnCtx, sequence_parallel::RowPlan, state::SpCandidates};

const EMPTY_BACKING_ROWS: usize = 1;
const STABLE_PROJECTION_ROWS: usize = 256;

#[derive(Clone, Copy)]
struct SpCall<'a> {
    attn: &'a Attention,
    x16: &'a Tensor,
    qr: &'a Tensor,
    step: &'a StepMeta,
    local_step: Option<&'a StepMeta>,
    plan: &'a RowPlan,
    reduce: &'a super::super::layer::Reducer,
}

fn empty_rows(width: usize, dtype: DType, device: &Device) -> Result<Tensor> {
    unsafe { Tensor::empty((EMPTY_BACKING_ROWS, width), dtype, device)? }.narrow(0, 0, 0)
}

pub(super) fn project_stable(x: &Tensor, weight: &Tensor) -> Result<Tensor> {
    let (rows, width) = x.dims2()?;
    let weight = weight.t()?;
    let parts = (0..rows)
        .step_by(STABLE_PROJECTION_ROWS)
        .map(|start| {
            let count = (rows - start).min(STABLE_PROJECTION_ROWS);
            let x = x.narrow(0, start, count)?;
            if count == STABLE_PROJECTION_ROWS {
                return x.matmul(&weight);
            }
            let tail = Tensor::zeros(
                (STABLE_PROJECTION_ROWS - count, width),
                x.dtype(),
                x.device(),
            )?;
            Tensor::cat(&[x, tail], 0)?
                .matmul(&weight)?
                .narrow(0, 0, count)
        })
        .collect::<Result<Vec<_>>>()?;
    Tensor::cat(&parts, 0)
}

impl FastAttn {
    fn local_project_f32(&self, x: &Tensor, weight: &Tensor, width: usize) -> Result<Tensor> {
        if x.dim(0)? == 0 {
            return empty_rows(width, DType::F32, x.device());
        }
        let x = x.to_dtype(DType::F32)?;
        if self.shared.stable_sp_index {
            project_stable(&x, weight)
        } else {
            linear_f32(&x, weight)
        }
    }

    pub(in super::super) fn forward_sp(
        &self,
        attn: &Attention,
        x: &Tensor,
        ctx: SpAttnCtx<'_>,
    ) -> Result<Tensor> {
        let SpAttnCtx {
            plan,
            reduce,
            frame,
            state,
        } = ctx;
        let layer = attn.plan.index;
        let device = x.device();
        if x.dim(0)? != plan.local_rows || plan.rows <= DECODE_ROWS {
            candle_core::bail!("SP attention expects the row plan's true local prefill rows");
        }
        self.check_range(plan.start, plan.rows)?;
        let ring_valid = state
            .windows
            .get(&layer)
            .ok_or_else(|| missing("no window state", layer))?
            .valid();
        let step = self.step(frame, plan.start, plan.rows, ring_valid, device)?;
        let local_step = (plan.local_rows > 0)
            .then(|| self.step(frame, plan.local_start, plan.local_rows, ring_valid, device))
            .transpose()?;
        let w = &attn.weights;
        let x16 = if plan.local_rows == 0 {
            empty_rows(x.dim(1)?, DType::F16, device)?
        } else {
            x.to_dtype(DType::F16)?.contiguous()?
        };
        let (qr_local, kv_local) = if let Some(local_step) = &local_step {
            let qa = project16(&w.wq_a, &x16)?;
            #[cfg(test)]
            record(layer, "query_a", Scope::Local, plan.local_start, &qa)?;
            let qr = rms_norm_f16(&qa, &w.q_norm, self.eps)?;
            let kv = self.project_window(attn, &x16, local_step)?;
            (qr, kv)
        } else {
            (
                empty_rows(w.q_norm.dim(0)?, DType::F16, device)?,
                empty_rows(KV_DIM, DType::F16, device)?,
            )
        };
        #[cfg(test)]
        {
            record(
                layer,
                "query_norm",
                Scope::Local,
                plan.local_start,
                &qr_local,
            )?;
            record(
                layer,
                "window_projection",
                Scope::Local,
                plan.local_start,
                &kv_local,
            )?;
        }
        let (qr, kv_new) = reduce.gather_rows_pair(&qr_local, &kv_local, plan)?;

        #[cfg(test)]
        record(
            layer,
            "window_gather",
            Scope::Replicated,
            plan.start,
            &kv_new,
        )?;
        let heads = attn.settings.local_heads;
        let q = project16(&w.wq_b, &qr)?.reshape((plan.rows, heads, KV_DIM))?;
        #[cfg(test)]
        record(layer, "query_b", Scope::TpPartial, plan.start, &q)?;
        idx::head_finish(&q, &self.rope.index, &step.pos, HeadMode::QueryRope)?;
        #[cfg(test)]
        record(layer, "query_rope", Scope::TpPartial, plan.start, &q)?;
        let selection = if attn.plan.mode == AttnMode::Swa {
            None
        } else {
            Some(self.compressed_sp(
                &SpCall {
                    attn,
                    x16: &x16,
                    qr: &qr_local,
                    step: &step,
                    local_step: local_step.as_ref(),
                    plan,
                    reduce,
                },
                frame,
                state,
            )?)
        };
        #[cfg(test)]
        if let Some((_, selected)) = &selection {
            record(
                layer,
                "index_selection",
                Scope::Replicated,
                plan.start,
                selected,
            )?;
        }
        let ring = state
            .windows
            .get(&layer)
            .ok_or_else(|| missing("no window state", layer))?
            .buffer();
        let out = self.attend(attn, &q, &kv_new, ring, selection.as_ref(), &step)?;
        #[cfg(test)]
        record(layer, "attention_heads", Scope::TpPartial, plan.start, &out)?;
        state.windows.get_mut(&layer).unwrap().advance(plan.rows);
        let o = out.reshape((plan.rows, heads * KV_DIM))?;
        idx::fp8_roundtrip(&o, &o)?;
        #[cfg(test)]
        record(layer, "attention_fp8", Scope::TpPartial, plan.start, &o)?;
        let groups = w.wo_a.len();
        let grouped = self
            .grouped_output
            .as_ref()
            .map(|weight| {
                weight.forward(&o.reshape((plan.rows, groups, heads * KV_DIM / groups))?)
            })
            .transpose()?
            .flatten();
        let projected = match grouped {
            Some(output) => output.reshape((plan.rows, output.dim(1)? * output.dim(2)?))?,
            None => project_groups(attn, &o)?,
        };
        #[cfg(test)]
        record(
            layer,
            "attention_output_a",
            Scope::TpPartial,
            plan.start,
            &projected,
        )?;
        let partial = project_partial(&w.wo_b, &projected)?;
        #[cfg(test)]
        record(
            layer,
            "attention_output_b",
            Scope::TpPartial,
            plan.start,
            &partial,
        )?;
        Ok(partial)
    }

    pub(super) fn prepare_cone_source_sp(
        &self,
        attn: &Attention,
        x: &Tensor,
        rows: (&RowPlan, &super::super::layer::Reducer),
        retained_start: usize,
        state: &mut SeqState,
    ) -> Result<Option<Tensor>> {
        let (plan, reduce) = rows;
        let device = x.device();
        if x.dim(0)? != plan.local_rows || plan.rows <= DECODE_ROWS {
            candle_core::bail!("SP CED source expects the row plan's true local prefill rows");
        }
        self.check_range(plan.start, plan.rows)?;
        let offset = retained_start.saturating_sub(plan.start);
        if offset >= plan.rows && !attn.plan.owns_compressor() {
            return Ok(None);
        }
        let x16 = if plan.local_rows == 0 {
            empty_rows(x.dim(1)?, DType::F16, device)?
        } else {
            x.to_dtype(DType::F16)?.contiguous()?
        };
        if attn.plan.owns_compressor() {
            let step = upload_step(plan.start, plan.rows, 0, device)?;
            self.compress_sp(
                &Call {
                    attn,
                    x16: &x16,
                    start: plan.start,
                    step: &step,
                },
                rows,
                state,
            )?;
        }
        if offset >= plan.rows {
            return Ok(None);
        }
        let kv_local = if plan.local_rows == 0 {
            empty_rows(KV_DIM, DType::F16, device)?
        } else {
            let local_step = upload_step(plan.local_start, plan.local_rows, 0, device)?;
            self.project_window(attn, &x16, &local_step)?
        };

        Ok(Some(reduce.gather_rows(&kv_local, plan)?.narrow(
            0,
            offset,
            plan.rows - offset,
        )?))
    }

    pub(super) fn cone_candidates_sp(
        &self,
        attn: &Attention,
        frame: &Frame,
        rows: (&RowPlan, &super::super::layer::Reducer),
        selected: &Tensor,
    ) -> Result<Tensor> {
        let (plan, reduce) = rows;
        let saved = frame
            .fast
            .sp_candidates
            .as_ref()
            .filter(|saved| {
                (
                    saved.start,
                    saved.rows,
                    saved.local_offset,
                    saved.local_rows,
                ) == (plan.start, plan.rows, plan.local_offset, plan.local_rows)
            })
            .ok_or_else(|| missing("no FULL SP candidate rows for CED", attn.plan.index))?;
        if selected.dim(0)? != plan.rows || !saved.ready {
            candle_core::bail!("FULL SP candidate span differs from the CED chunk");
        }
        let local = if plan.local_rows == 0 {
            empty_rows(CAND_BLOCKS, DType::I32, selected.device())?
        } else {
            self.cone_candidates(
                attn,
                saved.candidates.as_ref(),
                saved.ready,
                plan.local_rows,
            )?
        };
        reduce.gather_rows(&local, plan)
    }

    fn compress_sp(
        &self,
        call: &Call<'_>,
        rows: (&RowPlan, &super::super::layer::Reducer),
        state: &mut SeqState,
    ) -> Result<()> {
        let Call {
            attn, x16, step, ..
        } = *call;
        let (plan, reduce) = rows;
        let layer = attn.plan.index;
        let comp = attn
            .weights
            .compressor
            .as_ref()
            .ok_or_else(|| missing("no compressor", layer))?;
        let indexer = attn
            .weights
            .indexer
            .as_ref()
            .ok_or_else(|| missing("no indexer", layer))?;
        let (wk, k_norm) = indexer
            .wk
            .as_ref()
            .zip(indexer.k_norm.as_ref())
            .ok_or_else(|| missing("no index key projection", layer))?;
        let kv_local = self.local_project_f32(x16, &comp.wkv, KV_DIM)?;
        #[cfg(test)]
        record(
            layer,
            "compress_projection",
            Scope::Local,
            plan.local_start,
            &kv_local,
        )?;

        let score_local = comp
            .wgate
            .as_ref()
            .map(|gate| {
                let local = self.local_project_f32(x16, gate, KV_DIM)?;
                #[cfg(test)]
                record(
                    layer,
                    "compress_gate",
                    Scope::Local,
                    plan.local_start,
                    &local,
                )?;
                Ok::<_, candle_core::Error>(local)
            })
            .transpose()?;
        let (kv, score) = match &score_local {
            Some(local) => {
                let (kv, score) = reduce.gather_rows_pair(&kv_local, local, plan)?;
                (kv, Some(score))
            }
            None => (reduce.gather_rows(&kv_local, plan)?, None),
        };
        let source = state
            .sources
            .get_mut(&layer)
            .ok_or_else(|| missing("no source state", layer))?;
        if source.pushed != plan.start {
            candle_core::bail!(
                "layer {layer}: compressor position differs from the SP real-token start"
            );
        }
        let ratio = Ratio::try_from(attn.plan.compress_ratio)?;
        let groups = (plan.start + plan.rows) / attn.plan.compress_ratio
            - plan.start / attn.plan.compress_ratio;
        source.kv.reserve(groups)?;
        source.index_k.reserve(groups)?;
        let latent = Tensor::zeros((plan.rows, KV_DIM), DType::F16, x16.device())?;
        let meta = TokenMeta {
            pos: &step.pos,
            slot: &step.slot,
        };
        let (kv_state, score_state) = source.carry_pool();
        idx::compress_finish(&CompressFinish {
            kv: &kv,
            score: score.as_ref(),
            norm_w: &comp.norm,
            rope: &self.rope.index,
            meta,
            state: (ratio == Ratio::Two).then_some((kv_state, score_state)),
            cache: source.kv.pool(),
            latent: Some(&latent),
            ratio,
            eps: self.eps,
        })?;
        #[cfg(test)]
        record(
            layer,
            "compress_latent",
            Scope::Replicated,
            plan.start,
            &latent,
        )?;
        let local_latent = plan.local(&latent)?.contiguous()?;
        let keys_local = self.local_project_f32(&local_latent, wk, INDEX_DIM)?;
        #[cfg(test)]
        record(
            layer,
            "index_key_projection",
            Scope::Local,
            plan.local_start,
            &keys_local,
        )?;
        let keys = reduce.gather_rows(&keys_local, plan)?;
        idx::index_k_finish(
            &keys,
            k_norm,
            &self.rope.index,
            meta,
            source.index_k.pool(),
            ratio,
            self.eps,
        )?;
        source.pushed += plan.rows;
        source.kv.advance(groups)?;
        source.index_k.advance(groups)?;
        #[cfg(test)]
        if enabled(layer) && groups > 0 {
            let ratio = attn.plan.compress_ratio;
            let first_group = source.kv.len() - groups;
            let first_row = first_group * ratio + ratio - 1;
            for (operator, cache) in [
                ("compress_cache", &source.kv),
                ("index_key_cache", &source.index_k),
            ] {
                let new = cache.view()?.narrow(0, first_group, groups)?;
                record_strided(layer, operator, Scope::Replicated, first_row, ratio, &new)?;
            }
        }
        Ok(())
    }

    fn compressed_sp(
        &self,
        call: &SpCall<'_>,
        frame: &mut Frame,
        state: &mut SeqState,
    ) -> Result<(Tensor, Tensor)> {
        let SpCall {
            attn,
            x16,
            qr,
            step,
            local_step,
            plan,
            reduce,
        } = *call;
        let layer = attn.plan.index;
        if attn.plan.owns_compressor() {
            self.compress_sp(
                &Call {
                    attn,
                    x16,
                    start: plan.start,
                    step,
                },
                (plan, reduce),
                state,
            )?;
        }
        let source = attn
            .plan
            .kv_source
            .and_then(|owner| state.sources.get(&owner))
            .ok_or_else(|| missing("no SP KV source", layer))?;
        if source.kv.len() != (plan.start + plan.rows) / attn.plan.compress_ratio {
            candle_core::bail!("SP compressed cache length does not match true token end");
        }
        let comp = source.kv.pool().clone();
        if !attn.plan.has_indexer() {
            let owner = attn
                .plan
                .topk_source
                .ok_or_else(|| missing("no SP selection source", layer))?;
            return match &frame.fast.selected {
                Some((actual, selected)) if *actual == owner && selected.dim(0)? == plan.rows => {
                    Ok((comp, selected.clone()))
                }
                _ => Err(missing("SP selection source span is unavailable", layer)),
            };
        }
        let keys = attn
            .plan
            .index_k_source
            .and_then(|owner| state.sources.get(&owner))
            .ok_or_else(|| missing("no SP index source", layer))?
            .index_k
            .pool();
        let previous = frame.fast.sp_candidates.take();
        let mut local_frame = Frame::default();
        if let Some(previous) = previous {
            if (
                previous.start,
                previous.rows,
                previous.local_offset,
                previous.local_rows,
            ) == (plan.start, plan.rows, plan.local_offset, plan.local_rows)
            {
                local_frame.fast.candidates = previous.candidates;
                local_frame.fast.candidates_ready = previous.ready;
            } else if attn.plan.uses_candidates {
                return Err(missing("SP candidate source span changed", layer));
            }
        }
        let selected = if let Some(local_step) = local_step {
            self.select_sp(
                &Call {
                    attn,
                    x16,
                    start: plan.local_start,
                    step: local_step,
                },
                qr,
                keys,
                &mut local_frame,
            )?
        } else {
            if attn.plan.is_candidate_source {
                local_frame.fast.candidates_ready = true;
            }
            if attn.plan.uses_candidates && !local_frame.fast.candidates_ready {
                return Err(missing("no SP candidates for empty local packet", layer));
            }
            empty_rows(TOPK, DType::I32, x16.device())?
        };
        frame.fast.sp_candidates = Some(SpCandidates {
            start: plan.start,
            rows: plan.rows,
            local_offset: plan.local_offset,
            local_rows: plan.local_rows,
            candidates: local_frame.fast.candidates,
            ready: local_frame.fast.candidates_ready,
        });
        let selected = reduce.gather_rows(&selected, plan)?;
        if self.shared.options.observe_selection {
            frame.topk.insert(
                layer,
                TopkRows {
                    width: TOPK,
                    idx: selected
                        .to_device(&Device::Cpu)?
                        .flatten_all()?
                        .to_vec1::<i32>()?,
                },
            );
        }
        frame.fast.selected = Some((layer, selected.clone()));
        Ok((comp, selected))
    }

    fn select_sp(
        &self,
        call: &Call<'_>,
        qr: &Tensor,
        kcache: &Tensor,
        frame: &mut Frame,
    ) -> Result<Tensor> {
        let mode = if self.shared.stable_sp_index {
            IndexProjection::StableSpPrefill
        } else {
            IndexProjection::Auto
        };
        self.select_with_mode(call, qr, kcache, frame, mode)
    }
}
