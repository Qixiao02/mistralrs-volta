//! Single-pass mHC on the fused boundary kernels. Between two sublayers one launch applies the previous sublayer's residual
//! update, mixes the next one's coefficients and writes its normalized f16 input; a block therefore hands its successor the
//! residual *before* the last update (`Pending`) instead of the updated streams.

use candle_core::{Result, Tensor};

use super::layer::Stream;
#[cfg(all(test, feature = "v100"))]
use super::prefill_probe::{record, Scope};
#[cfg(feature = "v100")]
use super::{
    decode_probe,
    dspark_taps::DsparkTaps,
    engram_fast::EngramFeed,
    fast::{for_row_chunks, Observe},
    layer::{Block, EngramLayer, Probe},
    sequence_parallel::RowPlan,
    state::{Frame, SeqState},
};
#[cfg(feature = "v100")]
use crate::v100::dsv41_mhc::{
    hc_boundary, hc_boundary_island_gather, hc_state_split, hc_update, BoundaryArgs, BoundaryKind,
    HcMixWeights, HcNumerics, HcOut, HcTail, HcWorkspace, PreSource, HC_STATE_FLOATS, HC_STREAMS,
};
#[cfg(feature = "v100")]
use candle_core::{DType, Device, Shape};
#[cfg(feature = "v100")]
use std::sync::Arc;

/// Rows of one boundary launch; longer chunks are cut, and the workspace is sized for this many.
#[cfg(feature = "v100")]
pub const HC_CHUNK_TOKENS: usize = 4096;
#[cfg(feature = "v100")]
const POST_OFFSET: usize = HC_STREAMS;
#[cfg(feature = "v100")]
const COMB_OFFSET: usize = 2 * HC_STREAMS;
#[cfg(feature = "v100")]
const COMB_WIDTH: usize = HC_STREAMS * HC_STREAMS;
#[cfg(feature = "v100")]
const MAX_ISLAND_GATHER_CTAS: usize = 160;
#[cfg(feature = "v100")]
const ISLAND_REDUCE_SPLIT_D: usize = 256;
#[cfg(feature = "v100")]
const F16_PREFILL_ATTN_MIN_ROWS: usize = 9;

#[cfg(feature = "v100")]
fn select_island_gather_peers(
    reduce: &super::layer::Reducer,
    rows: usize,
    hidden: usize,
) -> Option<mistralrs_quant::V100GatherPeers> {
    if rows == 0 || rows > 8 || !hidden.is_multiple_of(ISLAND_REDUCE_SPLIT_D) {
        return None;
    }
    let ctas = rows * (hidden / ISLAND_REDUCE_SPLIT_D);
    if ctas > MAX_ISLAND_GATHER_CTAS {
        return None;
    }
    reduce
        .island_gather_peers()
        .filter(|p| rows * hidden <= p.wide_elems as usize && ctas <= p.max_ctas as usize)
}

/// The residual between two sublayers of the fused chain.
pub struct Pending {
    /// `[T, 4, hidden]` f32: the streams before the last sublayer's update.
    pub h: Tensor,
    /// `[T, hidden]` f32 or f16: that sublayer's output after the all-reduce.
    pub out: Tensor,
    /// `[T, 24]` f32: the mixing state the update and the next input mix read; the next boundary overwrites it in place.
    pub state: Tensor,
}

/// What enters a block of the fused chain.
pub enum Residual {
    /// Embedded tokens: every stream is the embedding and the first sublayer reads stream 0 only.
    Fresh {
        h: Tensor,
    },
    /// Streams that are up to date with their activated input mix: a handover or a golden input.
    Settled(Stream),
    Pending(Pending),
}

impl Residual {
    pub fn rows(&self) -> Result<usize> {
        match self {
            Self::Fresh { h } => h.dim(0),
            Self::Settled(stream) => stream.h.dim(0),
            Self::Pending(pending) => pending.h.dim(0),
        }
    }
}

pub struct FastOutput {
    pub pending: Pending,
    /// The streams after the block, when the observe level asked for them.
    pub settled: Option<Stream>,
}

/// What one block call needs besides the residual.
#[cfg(feature = "v100")]
pub struct ChainCtx<'a, 'p, 'model> {
    pub start: usize,
    pub engram: Option<&'a EngramFeed>,
    pub level: Observe,
    pub frame: &'a mut Frame,
    pub seq: &'a mut SeqState,
    pub probe: Probe<'p>,
    pub cold_layer: Option<mistralrs_quant::V100Dsv41ColdLayer<'model>>,
    pub row_plan: Option<&'a RowPlan>,
}

#[cfg(feature = "v100")]
pub(super) struct PreparedAttention {
    pub h: Tensor,
    pub x: Tensor,
    pub state: Tensor,
}

#[cfg(feature = "v100")]
pub(super) struct ConeChainCtx<'a, 'p, 'model> {
    pub input_start: usize,
    pub prepared_kv: Option<&'a Tensor>,
    pub seq: &'a mut SeqState,
    pub frame: &'a mut Frame,
    pub cone: &'a mut super::attn::ConeFrame,
    pub probe: Probe<'p>,
    pub cold_layer: Option<mistralrs_quant::V100Dsv41ColdLayer<'model>>,
    pub level: Observe,
}

#[cfg(feature = "v100")]
struct GateInput<'a> {
    feed: Option<&'a EngramFeed>,
    rows: Option<&'a RowPlan>,
}

/// Per-block state of the fast path: the mixers' scales on the device and the shared kernel scratch.
#[cfg(feature = "v100")]
pub struct BlockFast {
    attn_scale: Tensor,
    ffn_scale: Tensor,
    workspace: Arc<HcWorkspace>,
    numerics: HcNumerics,
}

#[cfg(not(feature = "v100"))]
pub enum BlockFast {}

#[cfg(feature = "v100")]
fn scratch(shape: impl Into<Shape>, dtype: DType, device: &Device) -> Result<Tensor> {
    // Safety: every caller hands the tensor to a kernel that writes all of it before anything reads it.
    unsafe { Tensor::empty(shape, dtype, device) }
}

/// The tensors of a boundary launch that do not depend on its kind.
#[cfg(feature = "v100")]
struct Boundary<'a> {
    state: &'a Tensor,
    x: &'a Tensor,
    mix: HcMixWeights<'a>,
    norm: &'a Tensor,
}

#[cfg(feature = "v100")]
impl BlockFast {
    fn new(
        scales: [&[f32]; 2],
        workspace: Arc<HcWorkspace>,
        numerics: HcNumerics,
        device: &Device,
    ) -> Result<Self> {
        Ok(Self {
            attn_scale: Tensor::from_slice(scales[0], scales[0].len(), device)?,
            ffn_scale: Tensor::from_slice(scales[1], scales[1].len(), device)?,
            workspace,
            numerics,
        })
    }

    /// Residual update, mixes and input: `h_new = update(h_prev, out)`, `x` from `h_new`.
    fn full(&self, b: &Boundary<'_>, h_prev: &Tensor, out: &Tensor, h_new: &Tensor) -> Result<()> {
        for_row_chunks(h_prev.dim(0)?, HC_CHUNK_TOKENS, |start, n| -> Result<()> {
            let out = out.narrow(0, start, n)?;
            let (h_prev, h_new) = (h_prev.narrow(0, start, n)?, h_new.narrow(0, start, n)?);
            let (state, x) = (b.state.narrow(0, start, n)?, b.x.narrow(0, start, n)?);
            hc_boundary(
                &BoundaryArgs {
                    kind: BoundaryKind::Full {
                        out: HcOut::from_tensor(&out)?,
                        mix: b.mix,
                    },
                    h_prev: &h_prev,
                    h_new: Some(&h_new),
                    state: &state,
                    x: &x,
                    norm_weight: b.norm,
                    numerics: self.numerics,
                    tail: HcTail::Auto,
                },
                &self.workspace,
            )
        })
    }

    fn full_island_gather(
        &self,
        b: &Boundary<'_>,
        h_prev: &Tensor,
        partial_out: &Tensor,
        h_new: &Tensor,
        peers: &mistralrs_quant::V100GatherPeers,
    ) -> Result<()> {
        hc_boundary_island_gather(
            &BoundaryArgs {
                kind: BoundaryKind::Full {
                    out: HcOut::F32(partial_out),
                    mix: b.mix,
                },
                h_prev,
                h_new: Some(h_new),
                state: b.state,
                x: b.x,
                norm_weight: b.norm,
                numerics: self.numerics,
                tail: HcTail::Barrier,
            },
            &self.workspace,
            peers,
        )
    }

    /// Mixes and input of residual streams that are already up to date.
    fn mix_only(&self, b: &Boundary<'_>, pre: PreSource<'_>, h: &Tensor) -> Result<()> {
        for_row_chunks(h.dim(0)?, HC_CHUNK_TOKENS, |start, n| -> Result<()> {
            let h = h.narrow(0, start, n)?;
            let (state, x) = (b.state.narrow(0, start, n)?, b.x.narrow(0, start, n)?);
            let activated = match pre {
                PreSource::Activated(t) => Some(t.narrow(0, start, n)?.contiguous()?),
                _ => None,
            };
            let pre = activated.as_ref().map_or(pre, PreSource::Activated);
            hc_boundary(
                &BoundaryArgs {
                    kind: BoundaryKind::MixOnly { pre, mix: b.mix },
                    h_prev: &h,
                    h_new: None,
                    state: &state,
                    x: &x,
                    norm_weight: b.norm,
                    numerics: self.numerics,
                    tail: HcTail::Auto,
                },
                &self.workspace,
            )
        })
    }

    fn update(&self, h_prev: &Tensor, h_new: &Tensor, out: &Tensor, state: &Tensor) -> Result<()> {
        for_row_chunks(h_prev.dim(0)?, HC_CHUNK_TOKENS, |start, n| -> Result<()> {
            hc_update(
                &h_prev.narrow(0, start, n)?,
                &h_new.narrow(0, start, n)?,
                HcOut::from_tensor(&out.narrow(0, start, n)?)?,
                &state.narrow(0, start, n)?,
                self.numerics,
            )
        })
    }

    /// `[T, 24]` f32 `pre | post | comb` of a mixing state.
    fn expand(&self, state: &Tensor) -> Result<Tensor> {
        let coef = scratch(state.shape(), DType::F32, state.device())?;
        for_row_chunks(state.dim(0)?, HC_CHUNK_TOKENS, |start, n| -> Result<()> {
            hc_state_split(
                &state.narrow(0, start, n)?,
                &coef.narrow(0, start, n)?,
                self.numerics,
            )
        })?;
        Ok(coef)
    }

    /// The streams after the pending update and the activated input mix of the same boundary, leaving `pending` as it is.
    pub fn settle(&self, pending: &Pending) -> Result<Stream> {
        let h = scratch(pending.h.shape(), DType::F32, pending.h.device())?;
        self.update(&pending.h, &h, &pending.out, &pending.state)?;
        let coef = self.expand(&pending.state)?;
        Ok(Stream {
            h,
            pre_mix: coef.narrow(1, 0, HC_STREAMS)?.contiguous()?,
        })
    }
}

#[cfg(feature = "v100")]
impl Block {
    pub fn into_fast(mut self, workspace: Arc<HcWorkspace>, rank: usize) -> Result<Self> {
        let device = self.attn_norm.device().clone();
        let numerics = HcNumerics {
            norm_eps: self.hc.norm_eps as f32,
            hc_eps: self.hc.eps as f32,
            sinkhorn_iters: self.hc.sinkhorn_iters as i32,
        };
        self.hc_attn.fn_ = self.hc_attn.fn_.contiguous()?;
        self.hc_ffn.fn_ = self.hc_ffn.fn_.contiguous()?;
        let scales = [&self.hc_attn.scale[..], &self.hc_ffn.scale[..]];
        let fast = BlockFast::new(scales, workspace, numerics, &device)?;
        self.moe = self.moe.into_fast(rank, self.plan.index)?;
        self.fast = Some(fast);
        Ok(self)
    }

    /// See [`BlockFast::settle`]; for a block of a fast model.
    pub fn settle(&self, pending: &Pending) -> Result<Stream> {
        self.fast_state()?.settle(pending)
    }

    fn fast_state(&self) -> Result<&BlockFast> {
        self.fast.as_ref().ok_or_else(|| {
            candle_core::Error::msg("this block was not converted to the fast backend")
        })
    }

    fn probe_coefficients(
        &self,
        fast: &BlockFast,
        state: &Tensor,
        prefix: &str,
        probe: Probe,
    ) -> Result<()> {
        let tokens = state.dim(0)?;
        let coef = fast.expand(state)?;
        probe(
            &format!("{prefix}_pre"),
            &coef.narrow(1, 0, HC_STREAMS)?.contiguous()?,
        )?;
        probe(
            &format!("{prefix}_post"),
            &coef.narrow(1, POST_OFFSET, HC_STREAMS)?.contiguous()?,
        )?;
        probe(
            &format!("{prefix}_comb"),
            &coef
                .narrow(1, COMB_OFFSET, COMB_WIDTH)?
                .contiguous()?
                .reshape((tokens, HC_STREAMS, HC_STREAMS))?,
        )
    }

    fn attn_boundary<'a>(
        &'a self,
        fast: &'a BlockFast,
        state: &'a Tensor,
        x: &'a Tensor,
    ) -> Boundary<'a> {
        Boundary {
            state,
            x,
            mix: HcMixWeights {
                hc_fn: &self.hc_attn.fn_,
                scale: &fast.attn_scale,
                base: &self.hc_attn.base,
            },
            norm: &self.attn_norm,
        }
    }

    /// The attention boundary: the streams the attention sublayer's mixes were computed from, its f16 input and the state.
    fn enter(
        &self,
        fast: &BlockFast,
        residual: Residual,
        engram: GateInput<'_>,
        level: Observe,
        probe: Probe,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let gate = self.engram.as_ref().zip(engram.feed);
        let row_plan = engram.rows;
        let rows = residual.rows()?;
        let hidden = self.attn_norm.dim(0)?;
        let device = self.attn_norm.device();
        let input = || scratch((rows, hidden), DType::F16, device);
        let fresh_state = || scratch((rows, HC_STATE_FLOATS), DType::F32, device);
        match residual {
            Residual::Pending(pending) if gate.is_none() => {
                let (h, x) = (scratch(pending.h.shape(), DType::F32, device)?, input()?);
                let out = pending.out.contiguous()?;
                fast.full(
                    &self.attn_boundary(fast, &pending.state, &x),
                    &pending.h,
                    &out,
                    &h,
                )?;
                self.finish_enter(fast, h, x, pending.state, level, probe)
            }
            Residual::Pending(pending) => {
                let settled = scratch(pending.h.shape(), DType::F32, device)?;
                let out = pending.out.contiguous()?;
                fast.update(&pending.h, &settled, &out, &pending.state)?;
                let (h, x) = (
                    self.gated(gate, &settled, row_plan, true, level, probe)?,
                    input()?,
                );
                fast.mix_only(
                    &self.attn_boundary(fast, &pending.state, &x),
                    PreSource::State,
                    &h,
                )?;
                self.finish_enter(fast, h, x, pending.state, level, probe)
            }
            Residual::Fresh { h } => {
                let h = self.gated(gate, &h.contiguous()?, row_plan, false, level, probe)?;
                let (state, x) = (fresh_state()?, input()?);
                fast.mix_only(
                    &self.attn_boundary(fast, &state, &x),
                    PreSource::Identity,
                    &h,
                )?;
                self.finish_enter(fast, h, x, state, level, probe)
            }
            Residual::Settled(stream) => {
                let h = self.gated(gate, &stream.h.contiguous()?, row_plan, false, level, probe)?;
                let (state, x) = (fresh_state()?, input()?);
                fast.mix_only(
                    &self.attn_boundary(fast, &state, &x),
                    PreSource::Activated(&stream.pre_mix),
                    &h,
                )?;
                self.finish_enter(fast, h, x, state, level, probe)
            }
        }
    }

    fn finish_enter(
        &self,
        fast: &BlockFast,
        h: Tensor,
        x: Tensor,
        state: Tensor,
        level: Observe,
        probe: Probe,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        if level == Observe::Full {
            self.probe_coefficients(fast, &state, "attn", probe)?;
        }
        let x = x.contiguous()?;
        decode_probe::record(Some(self.plan.index), "attn_input", &x)?;
        Ok((h, x, state))
    }

    /// The Engram gate applied to settled streams, when this layer has one.
    fn gated(
        &self,
        gate: Option<(&EngramLayer, &EngramFeed)>,
        h: &Tensor,
        row_plan: Option<&RowPlan>,
        owned: bool,
        level: Observe,
        probe: Probe,
    ) -> Result<Tensor> {
        let Some((layer, feed)) = gate else {
            return Ok(h.clone());
        };
        let h = match feed {
            EngramFeed::Rows(input) => match row_plan {
                Some(plan) => layer.forward_rows(h, input, plan)?,
                None => layer.forward(h, input)?,
            },
            EngramFeed::Staged(staged) => {
                let slot = self.plan.engram_slot.ok_or_else(|| {
                    candle_core::Error::msg("an Engram feed reached a layer without an Engram slot")
                })?;
                match (row_plan, owned) {
                    (Some(plan), true) => {
                        layer.forward_staged_rows_in_place(h, staged, slot, plan)?
                    }
                    (Some(plan), false) => layer.forward_staged_rows(h, staged, slot, plan)?,
                    (None, true) => layer.forward_staged_in_place(h, staged, slot)?,
                    (None, false) => layer.forward_staged(h, staged, slot)?,
                }
            }
        };
        if level != Observe::Off {
            probe("h_engram", &h)?;
        }
        Ok(h)
    }

    pub(super) fn prepare_fast_attention(
        &self,
        residual: Residual,
        row_plan: Option<&RowPlan>,
    ) -> Result<PreparedAttention> {
        let (h, x, state) = self.enter(
            self.fast_state()?,
            residual,
            GateInput {
                feed: None,
                rows: row_plan,
            },
            Observe::Off,
            &mut |_, _| Ok(()),
        )?;
        Ok(PreparedAttention { h, x, state })
    }

    pub(super) fn forward_cone<'model>(
        &'model self,
        prepared: PreparedAttention,
        query_start: usize,
        ctx: ConeChainCtx<'_, '_, 'model>,
    ) -> Result<FastOutput> {
        let ConeChainCtx {
            input_start,
            prepared_kv,
            seq,
            frame,
            cone,
            probe,
            cold_layer,
            level,
        } = ctx;
        let PreparedAttention { h, x, state } = prepared;
        #[cfg(test)]
        {
            record(
                self.plan.index,
                "cone_attn_input",
                Scope::Replicated,
                input_start,
                &x,
            )?;
            if let Some(kv) = prepared_kv {
                record(
                    self.plan.index,
                    "cone_window_input",
                    Scope::Replicated,
                    input_start,
                    kv,
                )?;
            }
        }
        let use_f16_attn = level == Observe::Off
            && !decode_probe::is_active()
            && x.dim(0)? >= F16_PREFILL_ATTN_MIN_ROWS
            && self.reduce.has_comm_overlap()
            && matches!(self.attn.engine, super::attn::AttnEngine::Fast(_));
        let mut run_cone = || {
            self.attn.forward_cone(
                &x,
                super::attn::ConeAttnCtx {
                    input_start,
                    prepared_kv,
                    query_start,
                    frame,
                    cone,
                    state: seq,
                },
            )
        };
        let partial = if use_f16_attn {
            super::attn_fast::with_f16_partial(run_cone)?
        } else {
            run_cone()?
        };
        #[cfg(test)]
        record(
            self.plan.index,
            "cone_attn_partial",
            Scope::TpPartial,
            query_start,
            &partial,
        )?;
        let out = if use_f16_attn {
            self.reduce.sum_island_f16_prefill(&partial)?
        } else {
            self.reduce.sum_island(&partial)?
        };
        #[cfg(test)]
        record(
            self.plan.index,
            "cone_attn_output",
            Scope::Replicated,
            query_start,
            &out,
        )?;
        let count = out.dim(0)?;
        let offset = query_start - input_start;
        self.finish_fast_ffn(
            PreparedAttention {
                h: h.narrow(0, offset, count)?,
                x: out,
                state: state.narrow(0, offset, count)?,
            },
            level,
            super::moe_fast::MoeFastCtx {
                start: query_start,
                #[cfg(test)]
                layer: Some(self.plan.index),
                probe,
                cold_layer,
                row_plan: None,
                explicit_prefill: true,
                verifying: false,
            },
        )
    }

    /// One block on the fused chain: `residual` in, the residual before this block's last update out.
    pub fn forward_fast<'model>(
        &'model self,
        residual: Residual,
        ctx: ChainCtx<'_, '_, 'model>,
    ) -> Result<FastOutput> {
        let ChainCtx {
            start,
            engram,
            level,
            frame,
            seq,
            probe,
            cold_layer,
            row_plan,
        } = ctx;
        let mut row_probe = |name: &str, tensor: &Tensor| match row_plan {
            Some(plan) if tensor.dims().first() == Some(&plan.local_rows) => {
                probe(name, &self.reduce.gather_rows(tensor, plan)?)
            }
            _ => probe(name, tensor),
        };
        let probe: Probe<'_> = &mut row_probe;
        let fast = self.fast_state()?;
        let verbose = level != Observe::Off;
        let (h, attn_out, state, fused_peers) = {
            let (h, x, state) = self.enter(
                fast,
                residual,
                GateInput {
                    feed: engram,
                    rows: row_plan,
                },
                level,
                probe,
            )?;
            if let Some(taps) = seq.dspark_taps.as_mut() {
                taps.record(self.plan.index, start, &h, row_plan, &self.reduce)?;
            }
            let x = match &self.attn.engine {
                super::attn::AttnEngine::Fast(_) => x,
                super::attn::AttnEngine::Reference => x.to_dtype(DType::F32)?,
            };
            #[cfg(test)]
            if let Some(plan) = row_plan {
                record(
                    self.plan.index,
                    "attn_input",
                    Scope::Local,
                    plan.local_start,
                    &x,
                )?;
            }
            if verbose {
                probe("attn_in", &x.to_dtype(DType::F32)?)?;
            }
            let use_f16_attn = row_plan.is_none()
                && !verbose
                && !decode_probe::is_active()
                && x.dim(0)? >= F16_PREFILL_ATTN_MIN_ROWS
                && self.reduce.has_comm_overlap();
            let out = match row_plan {
                Some(plan) => self.attn.forward_sp(
                    &x,
                    super::attn::SpAttnCtx {
                        plan,
                        reduce: &self.reduce,
                        frame: &mut *frame,
                        state: &mut *seq,
                    },
                )?,
                None => match &self.attn.engine {
                    super::attn::AttnEngine::Fast(fast_attn) if use_f16_attn => {
                        fast_attn.forward_f16_partial(&self.attn, &x, start, frame, seq)?
                    }
                    _ => self.attn.forward(&x, start, frame, seq)?,
                },
            };
            if verbose {
                if let Some(topk) = self
                    .plan
                    .topk_source
                    .and_then(|layer| frame.topk.get(&layer))
                    .filter(|topk| topk.width > 0)
                {
                    probe("topk", &topk.to_tensor()?)?;
                }
            }
            let mut fused_peers: Option<mistralrs_quant::V100GatherPeers> = None;
            let attn_out = match row_plan {
                Some(plan) => self.reduce.scatter_attention_rows(&out, plan)?,
                None => {
                    let (rows, hidden) = out.dims2()?;
                    let peers = if !verbose && !decode_probe::is_active() {
                        select_island_gather_peers(&self.reduce, rows, hidden)
                    } else {
                        None
                    };
                    if let Some(peers) = peers {
                        fused_peers = Some(peers);
                        out
                    } else if use_f16_attn {
                        self.reduce.sum_island_f16_prefill(&out)?
                    } else {
                        self.reduce.sum_island(&out)?
                    }
                }
            };
            if fused_peers.is_none() {
                decode_probe::record(Some(self.plan.index), "attn_after_tp", &attn_out)?;
            }
            #[cfg(test)]
            if let Some(plan) = row_plan {
                record(
                    self.plan.index,
                    "attn_output",
                    Scope::Local,
                    plan.local_start,
                    &attn_out,
                )?;
            }
            if verbose {
                probe("attn_out", &attn_out)?;
            }
            (h, attn_out, state, fused_peers)
        };

        self.finish_fast_ffn_with_peers(
            PreparedAttention {
                h,
                x: attn_out,
                state,
            },
            fused_peers,
            level,
            super::moe_fast::MoeFastCtx {
                start,
                #[cfg(test)]
                layer: Some(self.plan.index),
                probe,
                cold_layer,
                row_plan: row_plan.map(|plan| (plan, self.reduce.as_ref())),
                explicit_prefill: false,
                verifying: seq.verifying(),
            },
        )
    }

    pub(super) fn forward_fast_batch(
        &self,
        residual: Residual,
        engram: Option<&EngramFeed>,
        states: &mut [&mut SeqState],
        frames: &mut [Frame],
    ) -> Result<Pending> {
        let (h, x, state) = self.enter(
            self.fast_state()?,
            residual,
            GateInput {
                feed: engram,
                rows: None,
            },
            Observe::Off,
            &mut |_, _| Ok(()),
        )?;
        DsparkTaps::record_decode_batch(self.plan.index, &h, states)?;
        let x = match &self.attn.engine {
            super::attn::AttnEngine::Fast(_) => x,
            super::attn::AttnEngine::Reference => x.to_dtype(DType::F32)?,
        };
        let partial = self.attn.forward_batch(&x, states, frames)?;
        let (rows, hidden) = partial.dims2()?;
        let fused_peers = if !decode_probe::is_active() {
            select_island_gather_peers(&self.reduce, rows, hidden)
        } else {
            None
        };
        let x = if fused_peers.is_some() {
            partial
        } else {
            let reduced = self.reduce.sum_island(&partial)?;
            decode_probe::record(Some(self.plan.index), "attn_after_tp", &reduced)?;
            reduced
        };
        Ok(self
            .finish_fast_ffn_with_peers(
                PreparedAttention { h, x, state },
                fused_peers,
                Observe::Off,
                super::moe_fast::MoeFastCtx {
                    start: 0,
                    #[cfg(test)]
                    layer: None,
                    probe: &mut |_, _| Ok(()),
                    cold_layer: None,
                    row_plan: None,
                    explicit_prefill: false,
                    verifying: false,
                },
            )?
            .pending)
    }

    fn finish_fast_ffn<'model>(
        &'model self,
        input: PreparedAttention,
        level: Observe,
        ctx: super::moe_fast::MoeFastCtx<'_, '_, 'model>,
    ) -> Result<FastOutput> {
        self.finish_fast_ffn_with_peers(input, None, level, ctx)
    }

    fn finish_fast_ffn_with_peers<'model>(
        &'model self,
        input: PreparedAttention,
        fused_peers: Option<mistralrs_quant::V100GatherPeers>,
        level: Observe,
        ctx: super::moe_fast::MoeFastCtx<'_, '_, 'model>,
    ) -> Result<FastOutput> {
        let PreparedAttention {
            h,
            x: attn_out,
            state,
        } = input;
        let fast = self.fast_state()?;
        let verbose = level != Observe::Off;
        let super::moe_fast::MoeFastCtx {
            start,
            #[cfg(test)]
            layer,
            probe,
            cold_layer,
            row_plan,
            explicit_prefill,
            verifying,
        } = ctx;
        let (rows, hidden) = attn_out.dims2()?;
        let device = attn_out.device();
        let h_mid = scratch(h.shape(), DType::F32, device)?;
        let x = scratch((rows, hidden), DType::F16, device)?;
        let ffn = Boundary {
            state: &state,
            x: &x,
            mix: HcMixWeights {
                hc_fn: &self.hc_ffn.fn_,
                scale: &fast.ffn_scale,
                base: &self.hc_ffn.base,
            },
            norm: &self.ffn_norm,
        };
        if let Some(peers) = fused_peers {
            fast.full_island_gather(&ffn, &h, &attn_out.contiguous()?, &h_mid, &peers)?;
        } else {
            fast.full(&ffn, &h, &attn_out.contiguous()?, &h_mid)?;
        }
        let probe_layer = Some(self.plan.index);
        decode_probe::record(probe_layer, "ffn_input", &x)?;
        #[cfg(test)]
        if let Some((plan, _)) = row_plan {
            record(
                self.plan.index,
                "ffn_input",
                Scope::Local,
                plan.local_start,
                &x,
            )?;
        } else if explicit_prefill {
            record(
                self.plan.index,
                "cone_ffn_input",
                Scope::Replicated,
                start,
                &x,
            )?;
        }
        drop(h);
        drop(attn_out);
        if verbose {
            probe("h_mid", &h_mid)?;
        }
        if level == Observe::Full {
            self.probe_coefficients(fast, &state, "ffn", probe)?;
        }
        if verbose {
            probe("ffn_in", &x)?;
        }
        let mut moe_probe = |name: &str, tensor: &Tensor| {
            match name {
                super::moe_fast::ROUTE_IDS_PROBE => {
                    decode_probe::record(probe_layer, "route_ids", tensor)?
                }
                "route_weights" => decode_probe::record(probe_layer, "route_weights", tensor)?,
                _ => {}
            }
            probe(name, tensor)
        };
        let overlapped = if !decode_probe::is_active() && cold_layer.is_none() {
            self.moe.forward_fast_with_overlap(
                &x,
                start,
                &mut moe_probe,
                row_plan.map(|(plan, _)| plan),
                &self.reduce,
            )?
        } else {
            None
        };
        let out = match overlapped {
            Some(out) => out,
            None => {
                let out = self.moe.forward_fast_with_cold(
                    &x,
                    super::moe_fast::MoeFastCtx {
                        start,
                        #[cfg(test)]
                        layer,
                        probe: &mut moe_probe,
                        cold_layer,
                        row_plan,
                        explicit_prefill,
                        verifying,
                    },
                )?;
                self.moe
                    .finish_tp(out, row_plan, &self.reduce, probe_layer)?
            }
        };
        #[cfg(test)]
        if let Some((plan, _)) = row_plan {
            record(
                self.plan.index,
                "moe_output",
                Scope::Local,
                plan.local_start,
                &out,
            )?;
        } else if explicit_prefill {
            record(
                self.plan.index,
                "cone_moe_output",
                Scope::Replicated,
                start,
                &out,
            )?;
        }
        if verbose {
            probe("moe_out", &out.to_dtype(DType::F32)?)?;
        }
        let pending = Pending {
            h: h_mid,
            out,
            state,
        };
        let settled = if verbose {
            let settled = fast.settle(&pending)?;
            probe("h_out", &settled.h)?;
            probe("pre_out", &settled.pre_mix)?;
            Some(settled)
        } else {
            None
        };
        Ok(FastOutput { pending, settled })
    }
}

#[cfg(all(test, feature = "v100"))]
mod tests;
