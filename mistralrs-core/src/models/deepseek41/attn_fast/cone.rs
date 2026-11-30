use super::*;
use crate::models::deepseek41::attn::{ConeAttnCtx, ConeSourceCtx};

const PREFILL_PROJECTION_ROWS: usize = mistralrs_quant::GGUF_DENSE_GEMV_MAX_TOKENS + 1;

#[derive(Default)]
pub(crate) struct ConeFrame {
    selected: Option<ConeRows>,
    candidates: Option<ConeRows>,
}

impl ConeFrame {
    pub(crate) fn from_source(
        owner: usize,
        start: usize,
        selected: Tensor,
        candidates: Tensor,
    ) -> Result<Self> {
        let count = selected.dim(0)?;
        if count == 0
            || selected.dims() != [count, TOPK]
            || candidates.dims() != [count, CAND_BLOCKS]
            || selected.dtype() != DType::I32
            || candidates.dtype() != DType::I32
        {
            candle_core::bail!("CED source index tensors have incompatible shapes or dtypes");
        }
        Ok(Self {
            selected: Some(ConeRows {
                owner,
                start,
                rows: selected,
            }),
            candidates: Some(ConeRows {
                owner,
                start,
                rows: candidates,
            }),
        })
    }

    pub(crate) fn cat_index_rows(parts: &[Tensor]) -> Result<Tensor> {
        let first = parts
            .first()
            .ok_or_else(|| candle_core::Error::msg("no CED index chunks"))?;
        if parts.len() == 1 {
            return Ok(first.clone());
        }
        let width = first.dim(1)?;
        let count = parts
            .iter()
            .try_fold(0, |n, part| Ok::<_, candle_core::Error>(n + part.dim(0)?))?;
        let out = unsafe { Tensor::empty((count, width), DType::I32, first.device())? };
        let mut offset = 0;
        for part in parts {
            let rows = part.dim(0)?;
            if rows != 0 {
                copy_rows_i32(part, 0, &out, offset, rows)?;
                offset += rows;
            }
        }
        Ok(out)
    }
}

struct ConeRows {
    owner: usize,
    start: usize,
    rows: Tensor,
}

impl ConeRows {
    fn suffix(&self, owner: usize, start: usize, end: usize) -> Result<Tensor> {
        if self.owner != owner || start < self.start || self.start + self.rows.dim(0)? != end {
            candle_core::bail!("CED index span does not cover the requested suffix");
        }
        self.rows.narrow(0, start - self.start, end - start)
    }
}

pub(super) fn project_prefill(
    x: &Tensor,
    project: impl FnOnce(&Tensor) -> Result<Tensor>,
) -> Result<Tensor> {
    let (rows, width) = x.dims2()?;
    if rows >= PREFILL_PROJECTION_ROWS {
        return project(x);
    }
    // Padding selects the dense prefill kernel and is removed before any positional operation.
    let pad = Tensor::zeros(
        (PREFILL_PROJECTION_ROWS - rows, width),
        x.dtype(),
        x.device(),
    )?;
    project(&Tensor::cat(&[x, &pad], 0)?)?.narrow(0, 0, rows)
}

impl FastAttn {
    pub(in super::super) fn prepare_cone_source(
        &self,
        attn: &Attention,
        x: &Tensor,
        ctx: ConeSourceCtx<'_>,
    ) -> Result<Option<Tensor>> {
        let ConeSourceCtx {
            start,
            retained_start,
            rows,
            state,
        } = ctx;
        if let Some(rows) = rows {
            if rows.0.start != start {
                candle_core::bail!("CED source start differs from the SP row plan");
            }
            return self.prepare_cone_source_sp(attn, x, rows, retained_start, state);
        }
        let tokens = x.dim(0)?;
        self.check_range(start, tokens)?;
        let offset = retained_start.saturating_sub(start);
        if offset >= tokens && !attn.plan.owns_compressor() {
            return Ok(None);
        }
        let step = upload_step(start, tokens, 0, x.device())?;
        let x16 = x.to_dtype(DType::F16)?.contiguous()?;
        if attn.plan.owns_compressor() {
            self.compress(
                &Call {
                    attn,
                    x16: &x16,
                    start,
                    step: &step,
                },
                state,
            )?;
        }
        if offset >= tokens {
            return Ok(None);
        }
        Ok(Some(self.project_window(attn, &x16, &step)?.narrow(
            0,
            offset,
            tokens - offset,
        )?))
    }

    pub(in super::super) fn cone_index_chunk(
        &self,
        attn: &Attention,
        frame: &Frame,
        rows: Option<(
            &super::super::sequence_parallel::RowPlan,
            &super::super::layer::Reducer,
        )>,
        count: usize,
    ) -> Result<(Tensor, Tensor)> {
        let layer = attn.plan.index;
        let selected = match &frame.fast.selected {
            Some((owner, selected)) if *owner == layer && selected.dim(0)? == count => {
                selected.clone()
            }
            _ => return Err(missing("no FULL selected rows for CED", layer)),
        };
        if !attn.plan.is_candidate_source || count == 0 {
            candle_core::bail!("CED index extraction requires a nonempty candidate source chunk");
        }
        let candidates = if let Some(rows) = rows {
            self.cone_candidates_sp(attn, frame, rows, &selected)?
        } else {
            self.cone_candidates(
                attn,
                frame.fast.candidates.as_ref(),
                frame.fast.candidates_ready,
                count,
            )?
        };
        Ok((selected, candidates))
    }

    pub(in super::super) fn forward_cone(
        &self,
        attn: &Attention,
        x: &Tensor,
        ctx: ConeAttnCtx<'_>,
    ) -> Result<Tensor> {
        let ConeAttnCtx {
            input_start,
            query_start,
            prepared_kv,
            frame,
            cone,
            state,
        } = ctx;
        let layer = attn.plan.index;
        let tokens = x.dim(0)?;
        self.check_range(input_start, tokens)?;
        let end = input_start + tokens;
        if query_start < input_start || query_start >= end || query_start - input_start >= WINDOW {
            candle_core::bail!("CED attention has an invalid query or window halo span");
        }
        let halo = query_start - input_start;
        let queries = end - query_start;
        let device = x.device();
        let w = &attn.weights;
        let x16 = x.to_dtype(DType::F16)?.contiguous()?;
        let kv = match prepared_kv {
            Some(kv) => {
                if kv.dims() != [tokens, KV_DIM] || kv.dtype() != DType::F16 {
                    candle_core::bail!("prepared CED window rows differ from the input span");
                }
                kv.clone()
            }
            None => project_prefill(&x16, |x| project16(&w.wkv, x))?,
        };

        let window = state
            .windows
            .get_mut(&layer)
            .ok_or_else(|| missing("no window state", layer))?;
        if window.seen() == 0 && input_start != 0 {
            window.skip_to(input_start);
        }
        if window.seen() != input_start {
            candle_core::bail!("CED window cursor differs from the input span");
        }
        if halo != 0 && prepared_kv.is_some() {
            window.append(&kv.narrow(0, 0, halo)?)?;
        } else if halo != 0 {
            let step = upload_step(input_start, halo, window.valid(), device)?;
            idx::window_finish(
                &kv.narrow(0, 0, halo)?,
                &w.kv_norm,
                &self.rope.index,
                TokenMeta {
                    pos: &step.pos,
                    slot: &step.slot,
                },
                window.buffer(),
                None,
                self.eps,
            )?;
            window.advance(halo);
        }
        let step = self.step(frame, query_start, queries, window.valid(), device)?;
        let x16 = x16.narrow(0, halo, queries)?;
        let qa = project_prefill(&x16, |x| project16(&w.wq_a, x))?;
        let qr = rms_norm_f16(&qa, &w.q_norm, self.eps)?;
        let heads = attn.settings.local_heads;
        let q =
            project_prefill(&qr, |x| project16(&w.wq_b, x))?.reshape((queries, heads, KV_DIM))?;
        idx::head_finish(&q, &self.rope.index, &step.pos, HeadMode::QueryRope)?;
        let kv_new = if prepared_kv.is_some() {
            kv.narrow(0, halo, queries)?
        } else {
            let kv_new = unsafe { Tensor::empty((queries, KV_DIM), DType::F16, device)? };
            idx::window_finish(
                &kv.narrow(0, halo, queries)?,
                &w.kv_norm,
                &self.rope.index,
                TokenMeta {
                    pos: &step.pos,
                    slot: &step.slot,
                },
                &self.shared.sink_ring,
                Some(&kv_new),
                self.eps,
            )?;
            kv_new
        };
        let ring = window.buffer().clone();
        let call = Call {
            attn,
            x16: &x16,
            start: query_start,
            step: &step,
        };
        let selection = self.select_cone(&call, &qr, frame, cone, state)?;
        let out = self.attend_with_mode(
            attn,
            AttendCall {
                q: &q,
                kv_new: &kv_new,
                ring: &ring,
                selection: Some(&selection),
                step: &step,
            },
            true,
        )?;
        state.windows.get_mut(&layer).unwrap().advance(queries);
        let out = out.reshape((queries, heads * KV_DIM))?;
        idx::fp8_roundtrip(&out, &out)?;
        project_prefill(&out, |x| self.project_output(attn, x))
    }

    fn select_cone(
        &self,
        call: &Call<'_>,
        qr: &Tensor,
        frame: &mut Frame,
        cone: &mut ConeFrame,
        state: &SeqState,
    ) -> Result<(Tensor, Tensor)> {
        let plan = &call.attn.plan;
        let layer = plan.index;
        let start = call.start;
        let end = start + call.x16.dim(0)?;
        let owner = plan
            .kv_source
            .ok_or_else(|| missing("no CED KV owner", layer))?;
        let source = state
            .sources
            .get(&owner)
            .ok_or_else(|| missing("no CED KV source", layer))?;
        if plan.compress_ratio != 1 || source.pushed != end || source.kv.len() != end {
            candle_core::bail!("CED requires a complete prebuilt ratio-one source");
        }
        let comp = source.kv.pool().clone();
        if !plan.has_indexer() {
            let owner = plan
                .topk_source
                .ok_or_else(|| missing("no CED top-k owner", layer))?;
            let rows = cone
                .selected
                .as_ref()
                .ok_or_else(|| missing("no CED top-k rows", layer))?;
            return Ok((comp, rows.suffix(owner, start, end)?));
        }
        let key_source = plan
            .index_k_source
            .and_then(|owner| state.sources.get(&owner))
            .ok_or_else(|| missing("no CED index source", layer))?;
        if key_source.index_k.len() != end {
            candle_core::bail!("CED index source is incomplete");
        }
        let mut local = Frame::default();
        if plan.uses_candidates {
            let candidates = cone
                .candidates
                .as_ref()
                .ok_or_else(|| missing("no CED candidate rows", layer))?;
            local.fast.candidates = Some(candidates.suffix(owner, start, end)?);
            local.fast.candidates_ready = true;
        }
        let selected = self.select_with_mode(
            call,
            qr,
            key_source.index_k.pool(),
            &mut local,
            IndexProjection::ConePrefill,
        )?;
        if plan.is_candidate_source {
            let rows = local
                .fast
                .candidates
                .take()
                .ok_or_else(|| missing("no saved CED candidate rows", layer))?;
            cone.candidates = Some(ConeRows {
                owner: layer,
                start,
                rows,
            });
        }
        if self.shared.options.observe_selection {
            let idx = selected
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<i32>()?;
            frame.topk.insert(layer, TopkRows { width: TOPK, idx });
        }
        cone.selected = Some(ConeRows {
            owner: layer,
            start,
            rows: selected.clone(),
        });
        Ok((comp, selected))
    }
}
