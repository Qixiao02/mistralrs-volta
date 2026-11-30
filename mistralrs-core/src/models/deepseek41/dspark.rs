use std::{path::Path, sync::Arc};

use anyhow::{ensure, Context, Result};
use candle_core::{DType, Tensor, D};
use mistralrs_quant::{distributed::AllGather, Comm, QuantMethod};

use super::{
    hc::{hc_mixes, hc_post, hc_pre, identity_pre_mix, HcParams, HcSettings},
    layer::{Reducer, Stream},
    model::Deepseek41Model,
    ops::{clamped_swiglu, linear_f32, rms_norm},
    rope::RopeSpec,
};
use crate::ops::{
    moe_router_topk, MoeRouterScoreFunction, MoeRouterSelectedWeight, MoeRouterTopKConfig,
};

#[cfg(all(feature = "v100", feature = "nccl"))]
mod device_proposal;
#[cfg(feature = "v100")]
mod fast;
#[allow(dead_code)]
pub(crate) mod state_snapshot;
mod weights;

pub const BLOCK_SIZE: usize = 5;
pub const TARGET_LAYERS: [usize; 3] = [37, 38, 39];
pub const WINDOW: usize = 128;
const STAGES: usize = 3;
const NOISE_TOKEN: u32 = 128799;
const MARKOV_RANK: usize = 256;
pub(crate) const PROPOSAL_STATUS_BASE: u32 = 1 << 20;
const MAIN_INPUT_SCALE: f64 = 1.0 / 64.0;
const SOFTPLUS_LINEAR_FROM: f64 = 20.0;
const ROUTE_EPS: f64 = 1e-20;

#[derive(Clone, Default)]
pub struct DsparkState {
    first: usize,
    end: Option<usize>,
    windows: Vec<Tensor>,
}

impl DsparkState {
    pub fn end(&self) -> Option<usize> {
        self.end
    }
}

pub struct DsparkProposal {
    pub tokens: Vec<u32>,
    pub confidence: Vec<f32>,
    pub(crate) device_error: Option<&'static str>,
}

#[derive(Clone, Copy)]
pub struct DsparkProposalOptions {
    pub anchor: u32,
    pub position: usize,
    pub max_tokens: usize,
    pub collect_confidence: bool,
}

struct DraftAttention {
    wq_a: Arc<dyn QuantMethod>,
    q_norm: Tensor,
    wq_b: Arc<dyn QuantMethod>,
    wkv: Arc<dyn QuantMethod>,
    kv_norm: Tensor,
    wo_a: Vec<Arc<dyn QuantMethod>>,
    wo_b: Arc<dyn QuantMethod>,
    sinks: Tensor,
    heads: usize,
    head_dim: usize,
    output_rank: usize,
}

struct DraftExperts {
    gate: Arc<dyn QuantMethod>,
    up: Arc<dyn QuantMethod>,
    down: Arc<dyn QuantMethod>,
}

struct DraftMoe {
    router: Tensor,
    bias: Tensor,
    routed: DraftExperts,
    shared: DraftExperts,
    topk: usize,
    scale: f64,
    routed_limit: f32,
    shared_limit: f32,
}

struct DraftBlock {
    attn: DraftAttention,
    moe: DraftMoe,
    attn_norm: Tensor,
    ffn_norm: Tensor,
    attn_hc: HcParams,
    ffn_hc: HcParams,
}

pub struct DsparkModel {
    blocks: Vec<DraftBlock>,
    main_proj: Arc<dyn QuantMethod>,
    main_gather: Option<AllGather>,
    main_norm: Tensor,
    output_norm: Tensor,
    markov_embed: Tensor,
    markov_head: Tensor,
    confidence_head: Tensor,
    vocab_start: usize,
    vocab_end: usize,
    hidden: usize,
    eps: f64,
    hc: HcSettings,
    rope: RopeSpec,
    reduce: Arc<Reducer>,
    #[cfg(feature = "v100")]
    fast: fast::DraftFast,
}

fn activation(x: &Tensor) -> candle_core::Result<Tensor> {
    #[cfg(feature = "v100")]
    if x.device().is_cuda() {
        let x = match x.dtype() {
            DType::F16 | DType::F32 => x.contiguous()?,
            _ => x.to_dtype(DType::F32)?.contiguous()?,
        };
        let shape = x.dims().to_vec();
        let width = x.dim(D::Minus1)?;
        let flat = x.reshape((x.elem_count() / width, width))?;
        // The round-trip kernel writes the complete output.
        let out = unsafe { Tensor::empty(flat.shape(), DType::F16, x.device())? };
        crate::v100::dsv41_idx::fp8_roundtrip(&flat, &out)?;
        return out.reshape(shape);
    }
    let x = x.to_dtype(DType::F32)?.contiguous()?;
    super::quant::fp8_roundtrip(&x)
}

fn project_act(layer: &Arc<dyn QuantMethod>, input: &Tensor) -> candle_core::Result<Tensor> {
    #[cfg(feature = "v100")]
    if input.device().is_cuda() {
        if let Some(partial) = layer.v100_gguf_forward_partial(input)? {
            return partial.to_dtype(DType::F32);
        }
    }
    layer.forward(input)?.to_dtype(DType::F32)
}

fn project(layer: &Arc<dyn QuantMethod>, x: &Tensor) -> candle_core::Result<Tensor> {
    project_act(layer, &activation(x)?)
}

impl DsparkModel {
    pub fn load(path: &Path, target: &Deepseek41Model, comm: &Arc<Comm>) -> Result<Self> {
        weights::load(path, target, comm)
    }

    pub fn seed(&self, state: &mut DsparkState, taps: &Tensor, start: usize) -> Result<()> {
        let (rows, width) = taps.dims2()?;
        ensure!(
            rows > 0 && width == self.hidden * TARGET_LAYERS.len(),
            "invalid DSpark tap shape"
        );
        let end = start
            .checked_add(rows)
            .context("DSpark position overflow")?;
        let retained = rows.min(WINDOW);
        let start = end - retained;
        if let Some(previous) = state.end {
            ensure!(
                start <= previous,
                "DSpark committed taps contain a position gap"
            );
            ensure!(end >= previous, "DSpark committed taps move backwards");
        }
        let taps = taps.narrow(0, rows - retained, retained)?;
        // Attention-sink taps can exceed f16 before the main normalization.
        let main = project(&self.main_proj, &taps.affine(MAIN_INPUT_SCALE, 0.0)?)?;
        let main = match &self.main_gather {
            Some(gather) => gather.all_gather(&main.force_contiguous()?)?,
            None => main,
        };
        let main = main.affine(MAIN_INPUT_SCALE.recip(), 0.0)?;
        let main = rms_norm(&main, &self.main_norm, self.eps)?;
        let positions = (start..end).collect::<Vec<_>>();
        let rope = self.rope.frame(&positions, taps.device())?;
        let main_act = activation(&main)?;
        let windows = self
            .blocks
            .iter()
            .enumerate()
            .map(|(stage, block)| -> candle_core::Result<Tensor> {
                let kv = rms_norm(
                    &project_act(&block.attn.wkv, &main_act)?,
                    &block.attn.kv_norm,
                    self.eps,
                )?;
                let kv = activation(&rope.rotate_tail(&kv, false)?)?;
                if state.end.is_some() && start > state.first {
                    let old = &state.windows[stage];
                    let prefix_len = (start - state.first).min(old.dim(0)?);
                    let keep = prefix_len.min(WINDOW - retained);
                    if keep > 0 {
                        let prefix = old.narrow(0, prefix_len - keep, keep)?;
                        return Tensor::cat(&[prefix, kv], 0);
                    }
                }
                kv.contiguous()
            })
            .collect::<candle_core::Result<Vec<_>>>()?;
        let count = windows[0].dim(0)?;
        ensure!(
            count == end.min(WINDOW),
            "DSpark taps do not cover the committed window"
        );
        state.windows = windows;
        state.first = end - count;
        state.end = Some(end);
        Ok(())
    }

    pub fn propose(
        &self,
        state: &DsparkState,
        options: DsparkProposalOptions,
        target: &Deepseek41Model,
    ) -> Result<DsparkProposal> {
        self.propose_with_continuation(state, options, target, false)
    }

    pub(crate) fn propose_with_continuation(
        &self,
        state: &DsparkState,
        options: DsparkProposalOptions,
        target: &Deepseek41Model,
        device_continuation: bool,
    ) -> Result<DsparkProposal> {
        let DsparkProposalOptions {
            anchor,
            position,
            max_tokens,
            collect_confidence,
        } = options;
        ensure!(
            (1..=BLOCK_SIZE).contains(&max_tokens),
            "DSpark draft length must be 1..=5"
        );
        ensure!(
            state.end == Some(position),
            "DSpark window is not at the anchor position"
        );
        ensure!(
            state.windows.len() == STAGES,
            "DSpark window has not been seeded"
        );
        let embed = target
            .embed
            .as_ref()
            .context("DSpark needs the target embedding")?;
        let head = target
            .head
            .as_ref()
            .context("DSpark needs the target output head")?;
        let mut ids = [NOISE_TOKEN; BLOCK_SIZE];
        ids[0] = anchor;
        let embedded = embed.forward(&ids, &target.device)?;
        let h = embedded.unsqueeze(1)?.repeat((1, self.hc.streams, 1))?;
        let positions = (position..position + BLOCK_SIZE).collect::<Vec<_>>();
        let rope = self.rope.frame(&positions, &target.device)?;
        let (collapsed, normed) = self.hidden(&h, state, &rope, max_tokens)?;
        let local_logits = head.proj.forward(&normed)?.to_dtype(DType::F32)?;
        #[cfg(all(feature = "v100", feature = "nccl"))]
        if device_continuation {
            let continuation = device_proposal::Continuation::new(
                &self.markov_embed,
                self.vocab_start,
                self.vocab_end - self.vocab_start,
                max_tokens,
            )?;
            let initial = self.local_markov(anchor, target)?;
            let mut scores = Vec::new();
            for row in 0..max_tokens {
                let local_markov = if row == 0 {
                    &initial
                } else {
                    continuation.markov()
                };
                let markov = self.reduce.sum(local_markov)?;
                let bias = markov_logits(&markov, &self.markov_head)?;
                let local = (local_logits.narrow(0, row, 1)? + bias)?;
                let candidates = draft_candidates(&local, self.vocab_start, head.gather.as_ref())?;
                if collect_confidence {
                    let features = Tensor::cat(&[collapsed.narrow(0, row, 1)?, markov], 1)?;
                    scores.push(linear_f32(&features, &self.confidence_head)?.reshape(1)?);
                }
                continuation.select(&candidates, row)?;
            }
            return continuation.finish(scores);
        }
        #[cfg(not(all(feature = "v100", feature = "nccl")))]
        ensure!(
            !device_continuation,
            "DSpark device continuation requires V100 NCCL"
        );
        let mut tokens = Vec::with_capacity(max_tokens);
        let mut scores = if collect_confidence {
            Vec::with_capacity(max_tokens)
        } else {
            Vec::new()
        };
        let mut confidence = Vec::new();
        let mut previous = anchor;
        for row in 0..max_tokens {
            let markov = self.local_markov(previous, target)?;
            let markov = self.reduce.sum(&markov)?;
            let bias = markov_logits(&markov, &self.markov_head)?;
            let local = (local_logits.narrow(0, row, 1)? + bias)?;
            let candidates = draft_candidates(&local, self.vocab_start, head.gather.as_ref())?;
            if collect_confidence {
                let features = Tensor::cat(&[collapsed.narrow(0, row, 1)?, markov], 1)?;
                scores.push(linear_f32(&features, &self.confidence_head)?.reshape(1)?);
            }
            // Confidence is only needed after the last candidate, which already requires a readback.
            let scores = if row + 1 == max_tokens {
                &scores[..]
            } else {
                &[]
            };
            (previous, confidence) =
                read_draft_candidates(candidates, self.reduce.world(), scores)?;
            tokens.push(previous);
        }
        Ok(DsparkProposal {
            tokens,
            confidence,
            device_error: None,
        })
    }

    fn local_markov(&self, token: u32, target: &Deepseek41Model) -> candle_core::Result<Tensor> {
        let token = token as usize;
        if (self.vocab_start..self.vocab_end).contains(&token) {
            self.markov_embed
                .narrow(0, token - self.vocab_start, 1)?
                .to_dtype(DType::F32)
        } else {
            Tensor::zeros((1, MARKOV_RANK), DType::F32, &target.device)
        }
    }

    fn hidden(
        &self,
        h: &Tensor,
        state: &DsparkState,
        rope: &super::rope::RopeFrame,
        max_tokens: usize,
    ) -> candle_core::Result<(Tensor, Tensor)> {
        #[cfg(feature = "v100")]
        let _metadata = if self.fast.metadata_cache && h.device().is_cuda() {
            Some(h.device().as_cuda_device()?.enable_cuda_graph_htod_cache())
        } else {
            None
        };
        #[cfg(feature = "v100")]
        let collapsed = match &self.fast.hc {
            Some(fast) => fast.collapse(self, h, &state.windows, rope)?,
            None => self.reference_hidden(h, state, rope)?,
        };
        #[cfg(not(feature = "v100"))]
        let collapsed = self.reference_hidden(h, state, rope)?;
        let collapsed = collapsed.narrow(0, 0, max_tokens)?;
        let normed = rms_norm(&collapsed, &self.output_norm, self.eps)?;
        Ok((collapsed, normed))
    }

    fn reference_hidden(
        &self,
        h: &Tensor,
        state: &DsparkState,
        rope: &super::rope::RopeFrame,
    ) -> candle_core::Result<Tensor> {
        let mut stream = Stream {
            h: h.clone(),
            pre_mix: identity_pre_mix(BLOCK_SIZE, self.hc.streams, h.device())?,
        };
        for (block, window) in self.blocks.iter().zip(&state.windows) {
            let coefficients = hc_mixes(&stream.h, &block.attn_hc, self.hc)?;
            let x = rms_norm(
                &hc_pre(&stream.h, &stream.pre_mix)?,
                &block.attn_norm,
                self.eps,
            )?;
            let partial = block.attn.forward(&x, window, rope, self.eps)?;
            let attention = self.reduce.sum(&partial)?;
            stream.h = hc_post(
                &attention,
                &stream.h,
                &coefficients.post,
                &coefficients.comb,
            )?;
            let ffn_coefficients = hc_mixes(&stream.h, &block.ffn_hc, self.hc)?;
            let x = rms_norm(
                &hc_pre(&stream.h, &coefficients.pre)?,
                &block.ffn_norm,
                self.eps,
            )?;
            let ffn = self.reduce.sum(&block.moe.forward(&x)?)?;
            stream.h = hc_post(
                &ffn,
                &stream.h,
                &ffn_coefficients.post,
                &ffn_coefficients.comb,
            )?;
            stream.pre_mix = ffn_coefficients.pre;
        }
        hc_pre(&stream.h, &stream.pre_mix)
    }
}

fn draft_candidates(
    local: &Tensor,
    vocab_start: usize,
    gather: Option<&AllGather>,
) -> candle_core::Result<Tensor> {
    let local_id = local
        .argmax(D::Minus1)?
        .unsqueeze(1)?
        .to_dtype(DType::F32)?
        .affine(1.0, vocab_start as f64)?;
    let candidate = Tensor::cat(&[local.max_keepdim(D::Minus1)?, local_id], 1)?;
    match gather {
        Some(gather) => gather.all_gather(&candidate),
        None => Ok(candidate),
    }
}

fn markov_logits(x: &Tensor, weight: &Tensor) -> candle_core::Result<Tensor> {
    #[cfg(feature = "v100")]
    if x.device().is_cuda() {
        if let Some(out) = mistralrs_quant::v100_dsv41_gemv(&x.to_dtype(DType::F16)?, weight, true)?
        {
            return Ok(out);
        }
    }
    linear_f32(x, &weight.to_dtype(DType::F32)?)
}

impl DraftAttention {
    fn forward(
        &self,
        x: &Tensor,
        window: &Tensor,
        rope: &super::rope::RopeFrame,
        eps: f64,
    ) -> candle_core::Result<Tensor> {
        let rows = x.dim(0)?;
        let x_act = activation(x)?;
        let qr = rms_norm(&project_act(&self.wq_a, &x_act)?, &self.q_norm, eps)?;
        let q = project(&self.wq_b, &qr)?.reshape((rows, self.heads, self.head_dim))?;
        let q = rope.rotate_tail(&q, false)?;
        let kv = rms_norm(&project_act(&self.wkv, &x_act)?, &self.kv_norm, eps)?;
        let kv = activation(&rope.rotate_tail(&kv, false)?)?;
        let keys = Tensor::cat(&[window, &kv], 0)?.to_dtype(DType::F32)?;
        let columns = keys.dim(0)?;
        let scores = q
            .reshape((rows * self.heads, self.head_dim))?
            .matmul(&keys.t()?)?
            .reshape((rows, self.heads, columns))?
            .affine((self.head_dim as f64).sqrt().recip(), 0.0)?;
        let sink = self.sinks.reshape((1, self.heads, 1))?;
        let max = scores.max_keepdim(D::Minus1)?.broadcast_maximum(&sink)?;
        let weights = scores.broadcast_sub(&max)?.exp()?;
        let denominator = (weights.sum_keepdim(D::Minus1)? + sink.broadcast_sub(&max)?.exp()?)?;
        let output = weights
            .reshape((rows * self.heads, columns))?
            .matmul(&keys)?
            .reshape((rows, self.heads, self.head_dim))?
            .broadcast_div(&denominator)?;
        let output = rope
            .rotate_tail(&output, true)?
            .reshape((rows, self.heads * self.head_dim))?;
        let output_act = activation(&output)?;
        let group_width = self.heads * self.head_dim / self.wo_a.len();
        let groups = self
            .wo_a
            .iter()
            .enumerate()
            .map(|(group, weight)| {
                project_act(
                    weight,
                    &output_act
                        .narrow(1, group * group_width, group_width)?
                        .contiguous()?,
                )
            })
            .collect::<candle_core::Result<Vec<_>>>()?;
        let joined = Tensor::cat(&groups, 1)?;
        debug_assert_eq!(joined.dim(1)?, self.wo_a.len() * self.output_rank);
        project(&self.wo_b, &joined)
    }
}

impl DraftMoe {
    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let logits = linear_f32(x, &self.router)?;
        let bounded = logits.clamp(f64::NEG_INFINITY, SOFTPLUS_LINEAR_FROM)?;
        let softplus = (bounded.exp()? + 1.0)?.log()?;
        let scores = logits
            .gt(SOFTPLUS_LINEAR_FROM)?
            .where_cond(&logits, &softplus)?
            .sqrt()?;
        let (weights, indices) = expert_routes(&scores, &self.bias, self.topk, self.scale)?;
        let routed_input = activation(x)?;
        let gate = self
            .routed
            .gate
            .gather_forward(&routed_input, &indices)?
            .to_dtype(DType::F32)?;
        let up = self
            .routed
            .up
            .gather_forward(&routed_input, &indices)?
            .to_dtype(DType::F32)?;
        let act =
            clamped_swiglu(&gate, &up, self.routed_limit)?.broadcast_mul(&weights.unsqueeze(2)?)?;
        let routed = self
            .routed
            .down
            .gather_forward(&activation(&act)?, &indices)?
            .to_dtype(DType::F32)?
            .sum(1)?;
        let gate = project_act(&self.shared.gate, &routed_input)?;
        let up = project_act(&self.shared.up, &routed_input)?;
        let shared = project(
            &self.shared.down,
            &clamped_swiglu(&gate, &up, self.shared_limit)?,
        )?;
        routed + shared
    }
}

fn read_draft_candidates(
    candidates: Tensor,
    world: usize,
    scores: &[Tensor],
) -> Result<(u32, Vec<f32>)> {
    let candidate_len = world * 2;
    let candidates = candidates.reshape(candidate_len)?;
    let packet = if scores.is_empty() {
        candidates
    } else {
        let mut parts = Vec::with_capacity(scores.len() + 1);
        parts.push(&candidates);
        parts.extend(scores);
        Tensor::cat(&parts, 0)?
    };
    let packet = packet.to_vec1::<f32>()?;
    let (candidates, confidence) = packet.split_at(candidate_len);
    let mut best = (f32::NEG_INFINITY, u32::MAX);
    for candidate in candidates.chunks_exact(2) {
        let score = candidate[0];
        ensure!(
            score.is_finite(),
            "DSpark logits contain a non-finite value"
        );
        let id = candidate[1] as u32;
        if score > best.0 || (score == best.0 && id < best.1) {
            best = (score, id);
        }
    }
    ensure!(
        confidence.iter().all(|score| score.is_finite()),
        "DSpark confidence contains a non-finite value"
    );
    Ok((best.1, confidence.to_vec()))
}

fn expert_routes(
    scores: &Tensor,
    bias: &Tensor,
    topk: usize,
    scale: f64,
) -> candle_core::Result<(Tensor, Tensor)> {
    let selected = moe_router_topk(
        scores,
        MoeRouterTopKConfig {
            top_k: topk,
            score_function: MoeRouterScoreFunction::Raw,
            selected_weight: MoeRouterSelectedWeight::Score,
            renormalize: false,
            norm_min: 0.0,
            output_scale: 1.0,
            logit_clip: None,
        },
        Some(bias),
        None,
    )?;
    let weights = selected
        .values
        .broadcast_div(&(selected.values.sum_keepdim(1)? + ROUTE_EPS)?)?
        .affine(scale, 0.0)?;
    Ok((weights, selected.indices))
}

#[cfg(test)]
mod tests;
