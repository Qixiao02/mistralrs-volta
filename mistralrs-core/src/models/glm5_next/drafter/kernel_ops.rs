use candle_core::{DType, Device, Result, Tensor};

use crate::v100::{
    glm5_drafter::{self as kernels, BlockAttnInputs, ConvSide, SelectorInputs, LINEAR_MAX_ROWS},
    glm5_drafter_select::{
        selector_walk_device, selector_walk_with_lattice_device, DeviceSelectorInputs,
    },
};

use super::{
    config::HEAD_DIM,
    fast_tp::{block_rows_v100, context_rows_v100, tc_linear, FastBlockArgs, FastContextArgs},
    forward::{record, DrafterOps, Side, Trace},
    kv::{DrafterState, LayerRing, RING_ROWS},
    weights::{DrafterLinear, DrafterTp, DrafterWeights, DynConv},
    HeadCandidates, DRAFTS,
};

/// The forward on the V100 drafter kernels (fp16/w8 weights, fp32 math and residual stream).
pub(in crate::models::glm5_next) struct KernelOps {
    eps: f32,
    tp: DrafterTp,
    device: Device,
}

pub(in crate::models::glm5_next) struct KernelPos {
    /// i32 `[1]`, position of the first row
    pub first: Tensor,
    /// i32 `[1]`, context rows held (block calls only)
    pub ctx_len: Option<Tensor>,
}

impl KernelOps {
    pub fn new(eps: f64, tp: DrafterTp, device: &Device) -> Self {
        Self {
            eps: eps as f32,
            tp,
            device: device.clone(),
        }
    }

    pub(in crate::models::glm5_next) fn eps(&self) -> f32 {
        self.eps
    }

    fn scalar(&self, v: usize) -> Result<Tensor> {
        Tensor::new(
            &[i32::try_from(v).map_err(candle_core::Error::wrap)?],
            &self.device,
        )
    }

    pub fn select_device(
        &self,
        w: &DrafterWeights,
        hidden_drafts: &Tensor,
        cands: &HeadCandidates,
        anchor: &Tensor,
        steps: usize,
    ) -> Result<Tensor> {
        let h = if matches!(hidden_drafts.dtype(), DType::F16 | DType::F32) {
            hidden_drafts.contiguous()?
        } else {
            f16(hidden_drafts)?
        };
        let g = tc_linear(&w.hidden_projection, &h, None, DType::F32)?;
        let vals = if cands.vals.dtype() == DType::F32 {
            cands.vals.contiguous()?
        } else {
            cands.vals.to_dtype(DType::F32)?.contiguous()?
        };
        let ids = cands.ids.contiguous()?;
        selector_walk_device(
            &DeviceSelectorInputs {
                vals: &vals,
                ids: &ids,
                g: &g,
                pred: &w.pred_codebook,
                succ: &w.succ_codebook,
                anchor,
            },
            steps,
        )
    }

    pub fn select_n(
        &self,
        w: &DrafterWeights,
        hidden: &Tensor,
        cands: &HeadCandidates,
        anchor: u32,
        count: usize,
    ) -> Result<Vec<u32>> {
        let anchor = Tensor::new(&[anchor], &self.device)?;
        let h = hidden.narrow(0, 1, count)?;
        self.select_device(w, &h, cands, &anchor, count)?
            .to_vec1::<u32>()
    }

    pub(in crate::models::glm5_next) fn select_with_lattice(
        &self,
        w: &DrafterWeights,
        hidden: &Tensor,
        cands: &HeadCandidates,
        anchor: u32,
        count: usize,
    ) -> Result<(Vec<u32>, Vec<Vec<Vec<f32>>>)> {
        let anchor = Tensor::new(&[anchor], &self.device)?;
        let h = hidden.narrow(0, 1, count)?;
        let h = if matches!(h.dtype(), DType::F16 | DType::F32) {
            h.contiguous()?
        } else {
            f16(&h)?
        };
        let g = tc_linear(&w.hidden_projection, &h, None, DType::F32)?;
        let vals = cands.vals.to_dtype(DType::F32)?.contiguous()?;
        let ids = cands.ids.contiguous()?;
        let (drafts, lattice) = selector_walk_with_lattice_device(
            &DeviceSelectorInputs {
                vals: &vals,
                ids: &ids,
                g: &g,
                pred: &w.pred_codebook,
                succ: &w.succ_codebook,
                anchor: &anchor,
            },
            count,
        )?;
        Ok((drafts.to_vec1::<u32>()?, lattice.to_vec3::<f32>()?))
    }

    pub(in crate::models::glm5_next) fn select_lattice_only(
        &self,
        w: &DrafterWeights,
        hidden: &Tensor,
        cands: &HeadCandidates,
        anchor: u32,
        count: usize,
    ) -> Result<Vec<Vec<Vec<f32>>>> {
        let anchor = Tensor::new(&[anchor], &self.device)?;
        let h = hidden.narrow(0, 1, count)?;
        let h = if matches!(h.dtype(), DType::F16 | DType::F32) {
            h.contiguous()?
        } else {
            f16(&h)?
        };
        let g = tc_linear(&w.hidden_projection, &h, None, DType::F32)?;
        let vals = if cands.vals.dtype() == DType::F32 {
            cands.vals.contiguous()?
        } else {
            cands.vals.to_dtype(DType::F32)?.contiguous()?
        };
        let ids = cands.ids.contiguous()?;
        let (_drafts, lattice) = selector_walk_with_lattice_device(
            &DeviceSelectorInputs {
                vals: &vals,
                ids: &ids,
                g: &g,
                pred: &w.pred_codebook,
                succ: &w.succ_codebook,
                anchor: &anchor,
            },
            count,
        )?;
        lattice.to_vec3::<f32>()
    }

    pub(in crate::models::glm5_next) fn select_multi_greedy(
        &self,
        w: &DrafterWeights,
        cat_draft: &Tensor,
        all_cands: &HeadCandidates,
        slots: &[(u32, usize)],
    ) -> Result<Vec<Vec<u32>>> {
        if slots.is_empty() {
            return Ok(Vec::new());
        }
        let h = if matches!(cat_draft.dtype(), DType::F16 | DType::F32) {
            cat_draft.contiguous()?
        } else {
            f16(cat_draft)?
        };
        let all_g = tc_linear(&w.hidden_projection, &h, None, DType::F32)?;
        let all_vals = if all_cands.vals.dtype() == DType::F32 {
            all_cands.vals.contiguous()?
        } else {
            all_cands.vals.to_dtype(DType::F32)?.contiguous()?
        };
        let all_ids = all_cands.ids.contiguous()?;
        let anchors: Vec<u32> = slots.iter().map(|&(a, _)| a).collect();
        let anchors_dev = Tensor::from_vec(anchors, slots.len(), &self.device)?;
        let mut row_off = 0usize;
        let mut dev_drafts = Vec::with_capacity(slots.len());
        for (idx, &(_, count)) in slots.iter().enumerate() {
            let vals = all_vals.narrow(0, row_off, count)?;
            let ids = all_ids.narrow(0, row_off, count)?;
            let g = all_g.narrow(0, row_off, count)?;
            let anchor = anchors_dev.narrow(0, idx, 1)?;
            row_off += count;
            dev_drafts.push(selector_walk_device(
                &DeviceSelectorInputs {
                    vals: &vals,
                    ids: &ids,
                    g: &g,
                    pred: &w.pred_codebook,
                    succ: &w.succ_codebook,
                    anchor: &anchor,
                },
                count,
            )?);
        }
        let cat_out = if dev_drafts.len() == 1 {
            dev_drafts.pop().expect("checked len")
        } else {
            Tensor::cat(&dev_drafts, 0)?
        };
        let flat = cat_out.to_vec1::<u32>()?;
        let mut out = Vec::with_capacity(slots.len());
        let mut off = 0usize;
        for &(_, count) in slots {
            out.push(flat[off..off + count].to_vec());
            off += count;
        }
        Ok(out)
    }

    pub(in crate::models::glm5_next) fn select_multi_lattices(
        &self,
        w: &DrafterWeights,
        cat_draft: &Tensor,
        all_cands: &HeadCandidates,
        slots: &[(u32, usize)],
    ) -> Result<Vec<Vec<Vec<Vec<f32>>>>> {
        if slots.is_empty() {
            return Ok(Vec::new());
        }
        let h = if matches!(cat_draft.dtype(), DType::F16 | DType::F32) {
            cat_draft.contiguous()?
        } else {
            f16(cat_draft)?
        };
        let all_g = tc_linear(&w.hidden_projection, &h, None, DType::F32)?;
        let all_vals = if all_cands.vals.dtype() == DType::F32 {
            all_cands.vals.contiguous()?
        } else {
            all_cands.vals.to_dtype(DType::F32)?.contiguous()?
        };
        let all_ids = all_cands.ids.contiguous()?;
        let anchors: Vec<u32> = slots.iter().map(|&(a, _)| a).collect();
        let anchors_dev = Tensor::from_vec(anchors, slots.len(), &self.device)?;
        let mut row_off = 0usize;
        let mut dev_lattices = Vec::with_capacity(slots.len());
        for (idx, &(_, count)) in slots.iter().enumerate() {
            let vals = all_vals.narrow(0, row_off, count)?;
            let ids = all_ids.narrow(0, row_off, count)?;
            let g = all_g.narrow(0, row_off, count)?;
            let anchor = anchors_dev.narrow(0, idx, 1)?;
            row_off += count;
            let (_drafts, lattice) = selector_walk_with_lattice_device(
                &DeviceSelectorInputs {
                    vals: &vals,
                    ids: &ids,
                    g: &g,
                    pred: &w.pred_codebook,
                    succ: &w.succ_codebook,
                    anchor: &anchor,
                },
                count,
            )?;
            dev_lattices.push(lattice);
        }
        let cat_lat = if dev_lattices.len() == 1 {
            dev_lattices.pop().expect("checked len")
        } else {
            Tensor::cat(&dev_lattices, 0)?
        };
        let mut flat = cat_lat.to_vec3::<f32>()?;
        let mut out = Vec::with_capacity(slots.len());
        let mut rest = flat.as_mut_slice();
        for &(_, count) in slots {
            let (head, tail) = rest.split_at_mut(count);
            out.push(head.to_vec());
            rest = tail;
        }
        Ok(out)
    }
}

fn conv_side(side: Side) -> ConvSide {
    match side {
        Side::Pre => ConvSide::Pre,
        Side::Post => ConvSide::Post,
    }
}

fn f16(x: &Tensor) -> Result<Tensor> {
    x.to_dtype(DType::F16)?.contiguous()
}

impl DrafterOps for KernelOps {
    type Pos = KernelPos;

    fn context_pos(&self, first: usize, _rows: usize) -> Result<KernelPos> {
        Ok(KernelPos {
            first: self.scalar(first)?,
            ctx_len: None,
        })
    }

    fn block_pos(&self, state: &DrafterState, first: usize) -> Result<KernelPos> {
        let int = |v: usize| i32::try_from(v).map_err(candle_core::Error::wrap);
        let both = Tensor::new(&[int(first)?, int(state.filled())?], &self.device)?;
        Ok(KernelPos {
            first: both.narrow(0, 0, 1)?,
            ctx_len: Some(both.narrow(0, 1, 1)?),
        })
    }

    fn rms_norm(&self, x: &Tensor, w: &Tensor) -> Result<Tensor> {
        kernels::rms_norm(&x.contiguous()?, w, self.eps)
    }

    fn final_norm(&self, x: &Tensor, w: &Tensor) -> Result<Tensor> {
        self.rms_norm(x, w)
    }

    fn linear(&self, x: &Tensor, w: &DrafterLinear) -> Result<Tensor> {
        tc_linear(w, x, None, DType::F32)
    }

    fn linear_context(&self, x: &Tensor, w: &DrafterLinear, f16_bulk: bool) -> Result<Tensor> {
        if f16_bulk && x.dim(0)? > LINEAR_MAX_ROWS {
            let x = if x.dtype() == DType::F16 {
                x.contiguous()?
            } else {
                f16(x)?
            };
            return w.forward_dense_f16(&x);
        }
        self.linear(x, w)
    }

    fn conv(&self, x: &Tensor, coeff: &Tensor, conv: &DynConv, side: Side) -> Result<Tensor> {
        kernels::dyn_conv(
            &x.contiguous()?,
            &coeff.contiguous()?,
            &conv.base,
            conv_side(side),
            DType::F16,
        )
    }

    fn conv_add(
        &self,
        x: &Tensor,
        coeff: &Tensor,
        conv: &DynConv,
        residual: &Tensor,
    ) -> Result<Tensor> {
        kernels::dyn_conv_add(
            &x.contiguous()?,
            &coeff.contiguous()?,
            &conv.base,
            ConvSide::Post,
            1.0,
            residual,
        )?;
        Ok(residual.clone())
    }

    fn qk_norm_rope(&self, x: &Tensor, w: &Tensor, pos: &KernelPos) -> Result<Tensor> {
        kernels::qk_norm_rope(&x.contiguous()?, w, &pos.first, self.eps)
    }

    fn qkv_split(
        &self,
        qkv: &Tensor,
        q_norm: &Tensor,
        k_norm: &Tensor,
        pos: &KernelPos,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        kernels::qkv_norm_rope_split(
            &qkv.contiguous()?,
            q_norm,
            k_norm,
            &pos.first,
            self.tp.q_heads,
            self.tp.kv_heads,
            self.eps,
        )
    }

    fn attention(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        ring: &LayerRing,
        pos: &KernelPos,
    ) -> Result<Tensor> {
        let Some(ctx_len) = &pos.ctx_len else {
            candle_core::bail!("drafter attention needs block positions");
        };
        let q_rows = q.dim(0)?;
        let kv_heads = self.tp.kv_heads;
        let v = if v.dtype() == DType::F16
            && v.dims() == [q_rows, kv_heads, HEAD_DIM]
            && v.is_contiguous()
        {
            v.clone()
        } else {
            f16(v)?.reshape((q_rows, kv_heads, HEAD_DIM))?
        };
        let ring_k = ring.k.reshape((RING_ROWS, kv_heads, HEAD_DIM))?;
        let ring_v = ring.v.reshape((RING_ROWS, kv_heads, HEAD_DIM))?;
        let o = kernels::block_attention(&BlockAttnInputs {
            q,
            k_blk: k,
            v_blk: &v,
            ring_k: &ring_k,
            ring_v: &ring_v,
            ctx_len,
            block_pos: &pos.first,
        })?;
        o.reshape((q_rows, self.tp.q_width))
    }

    fn mlp_down(&self, gu: &Tensor, down: &DrafterLinear) -> Result<Tensor> {
        let (a, scale) = kernels::swiglu_scaled(&gu.contiguous()?)?;
        tc_linear(down, &a, Some(&scale), DType::F32)
    }

    fn kv_store(
        &self,
        kv: &Tensor,
        k_norm: &Tensor,
        ring: &LayerRing,
        _first: usize,
        pos: &KernelPos,
    ) -> Result<()> {
        let ring_k = ring.k.reshape((RING_ROWS, self.tp.kv_heads, HEAD_DIM))?;
        let ring_v = ring.v.reshape((RING_ROWS, self.tp.kv_heads, HEAD_DIM))?;
        kernels::kv_store_packed(
            &kv.contiguous()?,
            k_norm,
            &ring_k,
            &ring_v,
            &pos.first,
            self.eps,
        )
    }

    fn select(
        &self,
        w: &DrafterWeights,
        hidden: &Tensor,
        cands: &HeadCandidates,
        anchor: u32,
        trace: &mut Option<&mut Trace>,
    ) -> Result<Vec<u32>> {
        if trace.is_none() {
            return self.select_n(w, hidden, cands, anchor, DRAFTS);
        }
        let h = hidden.narrow(0, 1, DRAFTS)?;
        let h = if matches!(h.dtype(), DType::F16 | DType::F32) {
            h.contiguous()?
        } else {
            f16(&h)?
        };
        let g = tc_linear(&w.hidden_projection, &h, None, DType::F32)?;
        record(trace, || "hidden_proj".into(), &g)?;
        let anchor = Tensor::new(&[anchor], &self.device)?;
        let vals = cands.vals.to_dtype(DType::F32)?.contiguous()?;
        let ids = cands.ids.contiguous()?;
        record(
            trace,
            || "lattice".into(),
            &kernels::selector_lattice(&SelectorInputs {
                vals: &vals,
                ids: &ids,
                g: &g,
                pred: &w.pred_codebook,
                succ: &w.succ_codebook,
                anchor: &anchor,
            })?,
        )?;
        selector_walk_device(
            &DeviceSelectorInputs {
                vals: &vals,
                ids: &ids,
                g: &g,
                pred: &w.pred_codebook,
                succ: &w.succ_codebook,
                anchor: &anchor,
            },
            DRAFTS,
        )?
        .to_vec1::<u32>()
    }

    fn try_context_rows_fast(
        &self,
        w: &DrafterWeights,
        rings: &[LayerRing],
        taps: &Tensor,
        pos: &KernelPos,
    ) -> Result<bool> {
        context_rows_v100(FastContextArgs {
            eps: self.eps,
            w,
            rings,
            taps,
            pos_first: &pos.first,
        })?;
        Ok(true)
    }

    fn try_block_rows_fast(
        &self,
        w: &DrafterWeights,
        rings: &[LayerRing],
        r: &Tensor,
        pos: &KernelPos,
    ) -> Result<Option<Tensor>> {
        let Some(ctx_len) = &pos.ctx_len else {
            candle_core::bail!("drafter block_rows needs block positions");
        };
        block_rows_v100(FastBlockArgs {
            eps: self.eps,
            w,
            rings,
            r,
            pos_first: &pos.first,
            ctx_len,
        })
    }
}
