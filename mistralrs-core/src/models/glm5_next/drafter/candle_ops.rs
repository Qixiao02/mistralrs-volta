use candle_core::{DType, Device, Result, Tensor, D};

use super::{
    config::{CONV_GROUP, CONV_TAPS, HEAD_DIM, SELECTOR_RANK},
    forward::{record, DrafterOps, Side, Trace, GQA_GROUP},
    gemm::GemmIn,
    kv::{ring_mask, DrafterState, LayerRing, RING_ROWS},
    weights::{DrafterLinear, DrafterTp, DrafterWeights, DynConv},
    DrafterPrecision, HeadCandidates, BLOCK_ROWS, CANDIDATES, DRAFTS, HIDDEN, MAX_CONTEXT_ROWS,
    WINDOW,
};

// Added to the scores of invisible keys; finite so a masked row never turns into NaN.
const MASKED_SCORE: f64 = 1e30;
const CONV_GROUPS: usize = HIDDEN / CONV_GROUP;

/// Device constants the candle forward derives its per-call tensors from with affine ops.
struct Aux {
    /// f32 `[1, HEAD_DIM / 2]`
    inv_freq: Tensor,
    /// f32 `[MAX_CONTEXT_ROWS, 1]` = 0, 1, ...
    row_index: Tensor,
    /// f32 `[1, RING_ROWS]` = 0, 1, ...
    slots: Tensor,
    /// f32 `[BLOCK_ROWS, 1]` = 1, 2, ...
    rows_plus_one: Tensor,
    /// f32 `[BLOCK_ROWS, BLOCK_ROWS]`, the block keys' mask
    block_keys_mask: Tensor,
    /// f32 `[1, HIDDEN]`, the missing predecessor of block row 0
    zero_row: Tensor,
}

/// The forward on candle ops: fp32 everywhere except the GEMM inputs and weights in the precision's dtype.
pub(in crate::models::glm5_next) struct CandleOps {
    precision: DrafterPrecision,
    eps: f32,
    scale: f64,
    tp: DrafterTp,
    aux: Aux,
}

pub(in crate::models::glm5_next) struct CandlePos {
    /// f32 `[rows, 1, HEAD_DIM / 2]`
    cos: Tensor,
    sin: Tensor,
    /// f32 `[BLOCK_ROWS * GQA_GROUP, RING_ROWS + BLOCK_ROWS]` in the (row, group) order of the score rows
    mask: Option<Tensor>,
}

impl CandleOps {
    pub(in crate::models::glm5_next) fn select_with_lattice(
        &self,
        w: &DrafterWeights,
        hidden: &Tensor,
        cands: &HeadCandidates,
        anchor: u32,
    ) -> Result<(Vec<u32>, Vec<Vec<Vec<f32>>>)> {
        let h = hidden.narrow(0, 1, DRAFTS)?;
        let g = self.linear(&h, &w.hidden_projection)?;
        let ids = cands.ids.contiguous()?;
        let rows = |cb: &Tensor, ids: &Tensor, n: usize| -> Result<Tensor> {
            cb.index_select(&ids.flatten_all()?, 0)?
                .to_dtype(DType::F32)?
                .reshape((n, CANDIDATES, SELECTOR_RANK))
        };
        let succ = rows(&w.succ_codebook, &ids, DRAFTS)?;
        let anchor_row = w
            .pred_codebook
            .narrow(0, anchor as usize, 1)?
            .to_dtype(DType::F32)?
            .reshape((1, 1, SELECTOR_RANK))?
            .broadcast_as((1, CANDIDATES, SELECTOR_RANK))?;
        let earlier = rows(&w.pred_codebook, &ids.narrow(0, 0, DRAFTS - 1)?, DRAFTS - 1)?;
        let pred = Tensor::cat(&[&anchor_row, &earlier], 0)?;
        let gated = pred.broadcast_mul(&g.unsqueeze(1)?)?;
        let bilinear = gated.matmul(&succ.transpose(1, 2)?.contiguous()?)?;
        let lattice = bilinear
            .broadcast_add(&cands.vals.to_dtype(DType::F32)?.unsqueeze(1)?)?
            .to_vec3::<f32>()?;
        let (_path, drafts) = super::forward::walk(&lattice, &ids.to_vec2::<u32>()?);
        Ok((drafts, lattice))
    }

    pub fn new(
        precision: DrafterPrecision,
        eps: f64,
        rope_theta: f64,
        tp: DrafterTp,
        device: &Device,
    ) -> Result<Self> {
        let inv_freq: Vec<f32> = (0..HEAD_DIM / 2)
            .map(|i| (1.0 / rope_theta.powf((2 * i) as f64 / HEAD_DIM as f64)) as f32)
            .collect();
        let index = |n: usize, from: f32| Tensor::arange(from, from + n as f32, device);
        Ok(Self {
            precision,
            eps: eps as f32,
            scale: 1.0 / (HEAD_DIM as f64).sqrt(),
            tp,
            aux: Aux {
                inv_freq: Tensor::from_vec(inv_freq, (1, HEAD_DIM / 2), device)?,
                row_index: index(MAX_CONTEXT_ROWS, 0.0)?.reshape((MAX_CONTEXT_ROWS, 1))?,
                slots: index(RING_ROWS, 0.0)?.reshape((1, RING_ROWS))?,
                rows_plus_one: index(BLOCK_ROWS, 1.0)?.reshape((BLOCK_ROWS, 1))?,
                block_keys_mask: Tensor::zeros((BLOCK_ROWS, BLOCK_ROWS), DType::F32, device)?,
                zero_row: Tensor::zeros((1, HIDDEN), DType::F32, device)?,
            },
        })
    }

    fn rope_tables(&self, first: usize, rows: usize) -> Result<(Tensor, Tensor)> {
        // f32 angles as the reference rounds them, cos/sin in f64 so the device's fast f32 intrinsics stay out
        let pos = self
            .aux
            .row_index
            .narrow(0, 0, rows)?
            .affine(1.0, first as f64)?;
        let angles = pos
            .broadcast_mul(&self.aux.inv_freq)?
            .to_dtype(DType::F64)?;
        let cos = angles.cos()?.to_dtype(DType::F32)?.unsqueeze(1)?;
        let sin = angles.sin()?.to_dtype(DType::F32)?.unsqueeze(1)?;
        Ok((cos, sin))
    }

    fn rope(x: &Tensor, pos: &CandlePos) -> Result<Tensor> {
        let half = HEAD_DIM / 2;
        let x1 = x.narrow(D::Minus1, 0, half)?;
        let x2 = x.narrow(D::Minus1, half, half)?;
        let o1 = (x1.broadcast_mul(&pos.cos)? - x2.broadcast_mul(&pos.sin)?)?;
        let o2 = (x2.broadcast_mul(&pos.cos)? + x1.broadcast_mul(&pos.sin)?)?;
        Tensor::cat(&[o1, o2], D::Minus1)
    }

    fn gemm_in(&self, x: &Tensor, w: &DrafterLinear) -> Result<GemmIn> {
        if x.dtype() == w.dense()?.weight().dtype() {
            return self.precision.gemm_in(x);
        }
        self.precision.gemm_in_scaled(&x.to_dtype(DType::F32)?)
    }
}

impl DrafterOps for CandleOps {
    type Pos = CandlePos;

    fn context_pos(&self, first: usize, rows: usize) -> Result<CandlePos> {
        let (cos, sin) = self.rope_tables(first, rows)?;
        Ok(CandlePos {
            cos,
            sin,
            mask: None,
        })
    }

    fn block_pos(&self, state: &DrafterState, first: usize) -> Result<CandlePos> {
        let (cos, sin) = self.rope_tables(first, BLOCK_ROWS)?;
        let ring = ring_mask(
            &self.aux.slots,
            &self.aux.rows_plus_one,
            RING_ROWS,
            WINDOW,
            state.filled(),
            state.head_slot(),
            MASKED_SCORE,
        )?;
        let width = RING_ROWS + BLOCK_ROWS;
        let mask = Tensor::cat(&[&ring, &self.aux.block_keys_mask], 1)?
            .unsqueeze(1)?
            .broadcast_as((BLOCK_ROWS, GQA_GROUP, width))?
            .reshape((BLOCK_ROWS * GQA_GROUP, width))?;
        Ok(CandlePos {
            cos,
            sin,
            mask: Some(mask),
        })
    }

    fn rms_norm(&self, x: &Tensor, w: &Tensor) -> Result<Tensor> {
        candle_nn::ops::rms_norm(&x.to_dtype(DType::F32)?.contiguous()?, w, self.eps)
    }

    fn final_norm(&self, x: &Tensor, w: &Tensor) -> Result<Tensor> {
        self.rms_norm(x, w)?.to_dtype(self.precision.weight_dtype())
    }

    fn linear(&self, x: &Tensor, w: &DrafterLinear) -> Result<Tensor> {
        w.forward_dense(&self.gemm_in(x, w)?)
    }

    fn conv(&self, x: &Tensor, coeff: &Tensor, conv: &DynConv, side: Side) -> Result<Tensor> {
        let rows = x.dim(0)?;
        if rows != BLOCK_ROWS {
            candle_core::bail!("drafter conv runs on one block of {BLOCK_ROWS} rows, got {rows}");
        }
        let s = side.index();
        let delta = coeff
            .narrow(1, s * CONV_TAPS * CONV_GROUPS, CONV_TAPS * CONV_GROUPS)?
            .reshape((rows, CONV_TAPS, CONV_GROUPS, 1))?;
        let base = conv
            .base
            .get(s)?
            .reshape((1, CONV_TAPS, CONV_GROUPS, CONV_GROUP))?;
        let c = base.broadcast_add(&delta)?;
        let c0 = c.get_on_dim(1, 0)?.reshape((rows, HIDDEN))?;
        let c1 = c.get_on_dim(1, 1)?.reshape((rows, HIDDEN))?;
        let x = x.to_dtype(DType::F32)?;
        let prev = Tensor::cat(&[&self.aux.zero_row, &x.narrow(0, 0, rows - 1)?], 0)?;
        (c0 * &x)? + (c1 * prev)?
    }

    fn conv_add(
        &self,
        x: &Tensor,
        coeff: &Tensor,
        conv: &DynConv,
        residual: &Tensor,
    ) -> Result<Tensor> {
        residual + self.conv(x, coeff, conv, Side::Post)?
    }

    fn qk_norm_rope(&self, x: &Tensor, w: &Tensor, pos: &CandlePos) -> Result<Tensor> {
        let rows = x.dim(0)?;
        let heads = x.dim(1)? / HEAD_DIM;
        let x = x
            .to_dtype(DType::F32)?
            .contiguous()?
            .reshape((rows, heads, HEAD_DIM))?;
        Self::rope(&candle_nn::ops::rms_norm(&x, w, self.eps)?, pos)
    }

    fn qkv_split(
        &self,
        qkv: &Tensor,
        q_norm: &Tensor,
        k_norm: &Tensor,
        pos: &CandlePos,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let qw = self.tp.q_width;
        let kvw = self.tp.kv_width;
        let q = self.qk_norm_rope(&qkv.narrow(1, 0, qw)?, q_norm, pos)?;
        let k = self.qk_norm_rope(&qkv.narrow(1, qw, kvw)?, k_norm, pos)?;
        let v = qkv.narrow(1, qw + kvw, kvw)?;
        Ok((q, k, v))
    }

    fn attention(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        ring: &LayerRing,
        pos: &CandlePos,
    ) -> Result<Tensor> {
        let Some(mask) = &pos.mask else {
            candle_core::bail!("drafter attention needs block positions");
        };
        let kv_heads = self.tp.kv_heads;
        let width = RING_ROWS + BLOCK_ROWS;
        let ring_k = ring
            .k
            .to_dtype(DType::F32)?
            .reshape((RING_ROWS, kv_heads, HEAD_DIM))?;
        let ring_v = ring
            .v
            .to_dtype(DType::F32)?
            .reshape((RING_ROWS, kv_heads, HEAD_DIM))?;
        let v = v
            .to_dtype(DType::F32)?
            .reshape((BLOCK_ROWS, kv_heads, HEAD_DIM))?;
        let keys = Tensor::cat(&[&ring_k, k], 0)?
            .transpose(0, 1)?
            .contiguous()?;
        let vals = Tensor::cat(&[&ring_v, &v], 0)?
            .transpose(0, 1)?
            .contiguous()?;
        // score row index = block row * GQA_GROUP + group, so query head kv * GQA_GROUP + group meets kv head kv
        let q = q
            .reshape((BLOCK_ROWS, kv_heads, GQA_GROUP, HEAD_DIM))?
            .permute((1, 0, 2, 3))?
            .contiguous()?
            .reshape((kv_heads, BLOCK_ROWS * GQA_GROUP, HEAD_DIM))?;
        let scores = (q.matmul(&keys.t()?)? * self.scale)?.broadcast_add(&mask.unsqueeze(0)?)?;
        debug_assert_eq!(scores.dims(), &[kv_heads, BLOCK_ROWS * GQA_GROUP, width]);
        let p = candle_nn::ops::softmax_last_dim(&scores)?;
        p.matmul(&vals)?
            .reshape((kv_heads, BLOCK_ROWS, GQA_GROUP, HEAD_DIM))?
            .permute((1, 0, 2, 3))?
            .contiguous()?
            .reshape((BLOCK_ROWS, self.tp.q_width))
    }

    fn mlp_down(&self, gu: &Tensor, down: &DrafterLinear) -> Result<Tensor> {
        let inter = gu.dim(1)? / 2;
        let a = (gu.narrow(1, 0, inter)?.silu()? * gu.narrow(1, inter, inter)?)?;
        down.forward_dense(&self.precision.gemm_in_scaled(&a)?)
    }

    fn kv_store(
        &self,
        kv: &Tensor,
        k_norm: &Tensor,
        ring: &LayerRing,
        first: usize,
        pos: &CandlePos,
    ) -> Result<()> {
        let rows = kv.dim(0)?;
        let kvw = self.tp.kv_width;
        let dtype = ring.k.dtype();
        let k = self
            .qk_norm_rope(&kv.narrow(1, 0, kvw)?, k_norm, pos)?
            .reshape((rows, kvw))?
            .to_dtype(dtype)?;
        let v = kv.narrow(1, kvw, kvw)?.to_dtype(dtype)?;
        ring.write(&k.contiguous()?, &v.contiguous()?, first)
    }

    fn select(
        &self,
        w: &DrafterWeights,
        hidden: &Tensor,
        cands: &HeadCandidates,
        anchor: u32,
        trace: &mut Option<&mut Trace>,
    ) -> Result<Vec<u32>> {
        let h = hidden.narrow(0, 1, DRAFTS)?;
        let g = self.linear(&h, &w.hidden_projection)?;
        record(trace, || "hidden_proj".into(), &g)?;
        let ids = cands.ids.contiguous()?;
        let rows = |cb: &Tensor, ids: &Tensor, n: usize| -> Result<Tensor> {
            cb.index_select(&ids.flatten_all()?, 0)?
                .to_dtype(DType::F32)?
                .reshape((n, CANDIDATES, SELECTOR_RANK))
        };
        let succ = rows(&w.succ_codebook, &ids, DRAFTS)?;
        let anchor_row = w
            .pred_codebook
            .narrow(0, anchor as usize, 1)?
            .to_dtype(DType::F32)?
            .reshape((1, 1, SELECTOR_RANK))?
            .broadcast_as((1, CANDIDATES, SELECTOR_RANK))?;
        let earlier = rows(&w.pred_codebook, &ids.narrow(0, 0, DRAFTS - 1)?, DRAFTS - 1)?;
        let pred = Tensor::cat(&[&anchor_row, &earlier], 0)?;
        let gated = pred.broadcast_mul(&g.unsqueeze(1)?)?;
        let bilinear = gated.matmul(&succ.transpose(1, 2)?.contiguous()?)?;
        let lattice = bilinear.broadcast_add(&cands.vals.to_dtype(DType::F32)?.unsqueeze(1)?)?;
        record(trace, || "lattice".into(), &lattice)?;
        let (path, drafts) =
            super::forward::walk(&lattice.to_vec3::<f32>()?, &ids.to_vec2::<u32>()?);
        if let Some(t) = trace.as_deref_mut() {
            let path: Vec<u32> = path.iter().map(|&p| p as u32).collect();
            t.entries.push((
                "path_idx".into(),
                Tensor::new(path, &candle_core::Device::Cpu)?,
            ));
        }
        Ok(drafts)
    }
}
