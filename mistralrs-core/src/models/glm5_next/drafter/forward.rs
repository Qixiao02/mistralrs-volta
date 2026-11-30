use candle_core::{DType, Result, Tensor};

use super::{
    config::{HEADS, KV_HEADS},
    kv::{DrafterState, LayerRing},
    weights::{DrafterLinear, DrafterWeights, DynConv},
    HeadCandidates, BLOCK_ROWS, DRAFTS, HIDDEN,
};

pub(super) const GQA_GROUP: usize = HEADS / KV_HEADS;

/// Which half of a conv's coefficients applies: before the sublayer (side 0) or on its output (side 1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::models::glm5_next) enum Side {
    Pre,
    Post,
}

impl Side {
    pub fn index(self) -> usize {
        match self {
            Self::Pre => 0,
            Self::Post => 1,
        }
    }
}

/// Named f32 copies of the forward's intermediates, under the names of the golden vectors of `dflash2_ref.py`.
#[derive(Default)]
pub(in crate::models::glm5_next) struct Trace {
    pub entries: Vec<(String, Tensor)>,
}

impl Trace {
    pub fn get(&self, name: &str) -> Option<&Tensor> {
        self.entries
            .iter()
            .rev()
            .find(|(n, _)| n == name)
            .map(|(_, t)| t)
    }
}

pub(super) fn record(
    trace: &mut Option<&mut Trace>,
    name: impl FnOnce() -> String,
    t: &Tensor,
) -> Result<()> {
    if let Some(trace) = trace.as_deref_mut() {
        // a deep copy: the kernel path adds into the residual in place
        trace
            .entries
            .push((name(), t.to_dtype(DType::F32)?.copy()?.contiguous()?));
    }
    Ok(())
}

/// The arithmetic the forward is written in; one implementation on candle ops, one on the V100 drafter kernels.
pub(in crate::models::glm5_next) trait DrafterOps {
    /// Per-call position data (rope tables / device scalars) of `rows` rows from `first`.
    type Pos;

    fn context_pos(&self, first: usize, rows: usize) -> Result<Self::Pos>;
    fn block_pos(&self, state: &DrafterState, first: usize) -> Result<Self::Pos>;
    /// A GEMM input: x f32 or f16 `[rows, n]` normalized over the last dim.
    fn rms_norm(&self, x: &Tensor, w: &Tensor) -> Result<Tensor>;
    /// The final norm in the output dtype.
    fn final_norm(&self, x: &Tensor, w: &Tensor) -> Result<Tensor>;
    /// f32 `[rows, out]`.
    fn linear(&self, x: &Tensor, w: &DrafterLinear) -> Result<Tensor>;
    /// Context projection for bulk warmup rows; TP kernels emit f16 when untraced to halve GEMM writes and AllReduce.
    fn linear_context(&self, x: &Tensor, w: &DrafterLinear, f16_bulk: bool) -> Result<Tensor> {
        let _ = f16_bulk;
        self.linear(x, w)
    }
    /// A GEMM input: the conv of `x` with the `side` half of `coeff`.
    fn conv(&self, x: &Tensor, coeff: &Tensor, conv: &DynConv, side: Side) -> Result<Tensor>;
    /// The residual plus the post conv of `x`; the kernel path adds in place and returns the same tensor.
    fn conv_add(
        &self,
        x: &Tensor,
        coeff: &Tensor,
        conv: &DynConv,
        residual: &Tensor,
    ) -> Result<Tensor>;
    /// `[rows, heads, HEAD_DIM]` after the per-head norm and the neox rope; x f32 `[rows, heads * HEAD_DIM]`.
    fn qk_norm_rope(&self, x: &Tensor, w: &Tensor, pos: &Self::Pos) -> Result<Tensor>;
    /// Splits packed `qkv` (`[BLOCK_ROWS, q_width + 2 * kv_width]`) into normed+roped `(q, k)` and `v`.
    fn qkv_split(
        &self,
        qkv: &Tensor,
        q_norm: &Tensor,
        k_norm: &Tensor,
        pos: &Self::Pos,
    ) -> Result<(Tensor, Tensor, Tensor)>;
    /// A GEMM input `[BLOCK_ROWS, q_width]`: the block's queries over the context ring and the block's own keys.
    fn attention(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        ring: &LayerRing,
        pos: &Self::Pos,
    ) -> Result<Tensor>;
    /// f32 down projection of silu(gate) * up of f32 `gu = [gate | up]`.
    fn mlp_down(&self, gu: &Tensor, down: &DrafterLinear) -> Result<Tensor>;
    /// Context k/v (f32 `[rows, 2 * kv_width]`) into the ring at the positions of `pos`.
    fn kv_store(
        &self,
        kv: &Tensor,
        k_norm: &Tensor,
        ring: &LayerRing,
        first: usize,
        pos: &Self::Pos,
    ) -> Result<()>;
    fn select(
        &self,
        w: &DrafterWeights,
        hidden: &Tensor,
        cands: &HeadCandidates,
        anchor: u32,
        trace: &mut Option<&mut Trace>,
    ) -> Result<Vec<u32>>;
    fn try_context_rows_fast(
        &self,
        _w: &DrafterWeights,
        _rings: &[LayerRing],
        _taps: &Tensor,
        _pos: &Self::Pos,
    ) -> Result<bool> {
        Ok(false)
    }
    fn try_block_rows_fast(
        &self,
        _w: &DrafterWeights,
        _rings: &[LayerRing],
        _r: &Tensor,
        _pos: &Self::Pos,
    ) -> Result<Option<Tensor>> {
        Ok(None)
    }
}

/// Context K/V of `taps` (f16 `[rows, TAP_WIDTH]`) at `first..first + rows` into the state's rings.
pub(super) fn append_context<O: DrafterOps>(
    ops: &O,
    w: &DrafterWeights,
    state: &mut DrafterState,
    taps: &Tensor,
    first: usize,
    trace: Option<&mut Trace>,
) -> Result<()> {
    let rows = state.check_append(taps, first)?;
    let pos = ops.context_pos(first, rows)?;
    context_rows(ops, w, state.rings(), taps, first, &pos, trace)?;
    state.commit_append(first, rows);
    Ok(())
}

/// The context K/V of every row of `taps` into `rings`, at the positions of `pos` (starting at `first`).
pub(super) fn context_rows<O: DrafterOps>(
    ops: &O,
    w: &DrafterWeights,
    rings: &[LayerRing],
    taps: &Tensor,
    first: usize,
    pos: &O::Pos,
    mut trace: Option<&mut Trace>,
) -> Result<()> {
    if trace.is_none() && ops.try_context_rows_fast(w, rings, taps, pos)? {
        return Ok(());
    }
    let rows = taps.dim(0)?;
    let f16_bulk = w.has_nccl_all_reduce() && trace.is_none();
    let local_taps = if w.tp.world > 1 {
        taps.narrow(1, w.tp.rank * w.tp.tap_width, w.tp.tap_width)?
            .contiguous()?
    } else {
        taps.clone()
    };
    let ctx =
        super::fast_tp::push_reduce_hidden(w, &ops.linear_context(&local_taps, &w.fc, f16_bulk)?)?;
    record(&mut trace, || "ctx_fc_out".into(), &ctx)?;
    let cn = ops.rms_norm(&ctx, &w.hidden_norm)?;
    record(&mut trace, || "ctx_hidden_norm".into(), &cn)?;
    let kvw = w.tp.kv_width;
    for (l, (layer, ring)) in w.layers.iter().zip(rings).enumerate() {
        let kv = ops.linear_context(&cn, &layer.kv, f16_bulk)?;
        ops.kv_store(&kv, &layer.k_norm, ring, first, pos)?;
        if trace.is_some() {
            let k = ops.qk_norm_rope(&kv.narrow(1, 0, kvw)?, &layer.k_norm, pos)?;
            record(
                &mut trace,
                || format!("L{l}.ctx_k_rope"),
                &k.reshape((rows, kvw))?,
            )?;
            record(
                &mut trace,
                || format!("L{l}.ctx_v"),
                &kv.narrow(1, kvw, kvw)?,
            )?;
        }
    }
    Ok(())
}

/// The final-normed hidden rows of the block `[anchor, mask x 7]` at `last_pos + 1..`.
pub(super) fn block_hidden<O: DrafterOps>(
    ops: &O,
    w: &DrafterWeights,
    state: &DrafterState,
    anchor_embed: &Tensor,
    mask_embed: &Tensor,
    last_pos: usize,
    trace: Option<&mut Trace>,
) -> Result<Tensor> {
    state.check_block(last_pos)?;
    let pos = ops.block_pos(state, last_pos + 1)?;
    let r = block_embeds(anchor_embed, mask_embed)?;
    block_rows(ops, w, state.rings(), r, &pos, trace)
}

/// f32 `[BLOCK_ROWS, HIDDEN]` = `[anchor, mask x 7]` from f16 or f32 `[1, HIDDEN]` rows.
pub(in crate::models::glm5_next) fn block_embeds(
    anchor_embed: &Tensor,
    mask_embed: &Tensor,
) -> Result<Tensor> {
    let anchor = anchor_embed.to_dtype(DType::F32)?.reshape((1, HIDDEN))?;
    let mask = mask_embed
        .to_dtype(DType::F32)?
        .reshape((1, HIDDEN))?
        .broadcast_as((BLOCK_ROWS - 1, HIDDEN))?;
    Tensor::cat(&[&anchor, &mask], 0)?.contiguous()
}

/// The block forward from the f32 embeddings `r` (consumed: the kernel path adds into it in place).
pub(super) fn block_rows<O: DrafterOps>(
    ops: &O,
    w: &DrafterWeights,
    rings: &[LayerRing],
    mut r: Tensor,
    pos: &O::Pos,
    mut trace: Option<&mut Trace>,
) -> Result<Tensor> {
    if trace.is_none() {
        if let Some(hidden) = ops.try_block_rows_fast(w, rings, &r, pos)? {
            return Ok(hidden);
        }
    }
    record(&mut trace, || "block_embeds".into(), &r)?;
    let qw = w.tp.q_width;
    let kvw = w.tp.kv_width;
    for (l, (layer, ring)) in w.layers.iter().zip(rings).enumerate() {
        let x = ops.rms_norm(&r, &layer.input_norm)?;
        record(&mut trace, || format!("L{l}.attn_norm_out"), &x)?;
        let coeff = ops.linear(&x, &layer.attn_conv.proj)?;
        record(&mut trace, || format!("L{l}.attn_conv_coeff"), &coeff)?;
        let x = ops.conv(&x, &coeff, &layer.attn_conv, Side::Pre)?;
        record(&mut trace, || format!("L{l}.attn_conv_pre_out"), &x)?;
        let qkv = ops.linear(&x, &layer.qkv)?;
        let (q, k, v) = ops.qkv_split(&qkv, &layer.q_norm, &layer.k_norm, pos)?;
        if trace.is_some() {
            record(
                &mut trace,
                || format!("L{l}.q_rope"),
                &q.reshape((BLOCK_ROWS, qw))?,
            )?;
            record(
                &mut trace,
                || format!("L{l}.k_block_rope"),
                &k.reshape((BLOCK_ROWS, kvw))?,
            )?;
            record(
                &mut trace,
                || format!("L{l}.v_block"),
                &v.reshape((BLOCK_ROWS, kvw))?,
            )?;
        }
        let o = ops.attention(&q, &k, &v, ring, pos)?;
        record(&mut trace, || format!("L{l}.attn_out"), &o)?;
        let o = super::fast_tp::push_reduce_hidden(w, &ops.linear(&o, &layer.o)?)?;
        if trace.is_some() {
            let post = ops.conv_add(&o, &coeff, &layer.attn_conv, &r.zeros_like()?)?;
            record(&mut trace, || format!("L{l}.attn_conv_post_out"), &post)?;
        }
        r = ops.conv_add(&o, &coeff, &layer.attn_conv, &r)?;
        record(&mut trace, || format!("L{l}.resid_mid"), &r)?;

        let x = ops.rms_norm(&r, &layer.post_norm)?;
        record(&mut trace, || format!("L{l}.mlp_norm_out"), &x)?;
        let coeff = ops.linear(&x, &layer.mlp_conv.proj)?;
        record(&mut trace, || format!("L{l}.mlp_conv_coeff"), &coeff)?;
        let x = ops.conv(&x, &coeff, &layer.mlp_conv, Side::Pre)?;
        record(&mut trace, || format!("L{l}.mlp_conv_pre_out"), &x)?;
        let gu = ops.linear(&x, &layer.gate_up)?;
        let y = super::fast_tp::push_reduce_hidden(w, &ops.mlp_down(&gu, &layer.down)?)?;
        if trace.is_some() {
            let post = ops.conv_add(&y, &coeff, &layer.mlp_conv, &r.zeros_like()?)?;
            record(&mut trace, || format!("L{l}.mlp_conv_post_out"), &post)?;
        }
        r = ops.conv_add(&y, &coeff, &layer.mlp_conv, &r)?;
    }
    record(&mut trace, || "resid_final".into(), &r)?;
    let hidden = ops.final_norm(&r, &w.norm)?;
    record(&mut trace, || "final_hidden".into(), &hidden)?;
    Ok(hidden)
}

/// Greedy walk over the fp32 lattice `[DRAFTS][p][c]` from the anchor: ties to the lowest index, NaN never wins.
pub(in crate::models::glm5_next) fn walk(
    lattice: &[Vec<Vec<f32>>],
    ids: &[Vec<u32>],
) -> (Vec<usize>, Vec<u32>) {
    let mut prev = 0;
    let mut path = Vec::with_capacity(DRAFTS);
    let mut drafts = Vec::with_capacity(DRAFTS);
    for (scores, ids) in lattice.iter().zip(ids) {
        let row = &scores[prev];
        let mut best: Option<(f32, usize)> = None;
        for (c, &v) in row.iter().enumerate() {
            if !v.is_nan() && best.is_none_or(|(b, _)| v > b) {
                best = Some((v, c));
            }
        }
        let idx = best.map_or(0, |(_, c)| c);
        path.push(idx);
        drafts.push(ids[idx]);
        prev = idx;
    }
    (path, drafts)
}
