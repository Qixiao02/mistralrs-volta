//! The DFlash2 drafter of GLM-5.3-Flash: five Qwen3-style layers on the mean of the four mHC streams after target layers
//! 5, 14, 24, 33 and 42, an 8-row query block (anchor + 7 masks) and a top-16 bilinear selector over the target head.

pub(super) mod candle_ops;
mod config;
#[cfg(feature = "v100")]
mod embed;
mod fast_tp;
pub(super) mod forward;
mod gemm;
#[cfg(feature = "v100")]
pub(super) mod graph;
#[cfg(test)]
pub(crate) mod host_tests;
#[cfg(feature = "v100")]
pub(super) mod kernel_ops;
pub(super) mod kv;
#[cfg(all(test, feature = "v100"))]
mod tests;
pub(super) mod weights;

use std::{path::Path, str::FromStr, sync::Arc};

use candle_core::{DType, Device, Result, Tensor};
use mistralrs_quant::Comm;

use candle_ops::CandleOps;
use config::DrafterConfig;
use forward::{DrafterOps, Trace};
pub use kv::DrafterState;
use weights::DrafterWeights;

pub const BLOCK_ROWS: usize = 8;
pub const DRAFTS: usize = BLOCK_ROWS - 1;
pub const TAP_LAYERS: [usize; 5] = [5, 14, 24, 33, 42];
pub const HIDDEN: usize = 4096;
pub const TAP_WIDTH: usize = TAP_LAYERS.len() * HIDDEN;
pub const WINDOW: usize = 2048;
pub const MASK_TOKEN: u32 = 154_856;
pub const CANDIDATES: usize = 16;
pub const MAX_CONTEXT_ROWS: usize = WINDOW;

pub fn first_stage_taps_for_split(split_layer: usize) -> usize {
    TAP_LAYERS
        .iter()
        .filter(|&&layer| layer < split_layer)
        .count()
}

pub(super) fn check_candidates_for_select(cands: &HeadCandidates, count: usize) -> Result<()> {
    if !(1..=DRAFTS).contains(&count) {
        candle_core::bail!("drafter select_n takes 1..={DRAFTS} drafts, got {count}");
    }
    let (rows, width) = cands.ids.dims2()?;
    if rows < count
        || rows > DRAFTS
        || width != CANDIDATES
        || cands.vals.dims() != [rows, CANDIDATES]
    {
        candle_core::bail!(
            "drafter selector takes candidates [{count}..={DRAFTS}, {CANDIDATES}], got {:?} and {:?}",
            cands.ids.dims(),
            cands.vals.dims()
        );
    }
    Ok(())
}

pub(crate) fn pad_candidates_for_select(
    cands: &HeadCandidates,
    count: usize,
) -> Result<HeadCandidates> {
    check_candidates_for_select(cands, count)?;
    let vals = cands.vals.narrow(0, 0, count)?;
    let ids = cands.ids.narrow(0, 0, count)?;
    if count == DRAFTS {
        return Ok(HeadCandidates { vals, ids });
    }
    let pad = DRAFTS - count;
    let vals_pad = Tensor::zeros((pad, CANDIDATES), vals.dtype(), vals.device())?;
    let ids_pad = Tensor::zeros((pad, CANDIDATES), ids.dtype(), ids.device())?;
    Ok(HeadCandidates {
        vals: Tensor::cat(&[&vals, &vals_pad], 0)?,
        ids: Tensor::cat(&[&ids, &ids_pad], 0)?,
    })
}

pub(super) fn pack_taps_candle(
    taps: &[&Tensor; TAP_LAYERS.len()],
    row_offset: usize,
    rows: usize,
) -> Result<Tensor> {
    if rows == 0 {
        candle_core::bail!("drafter pack_taps takes at least 1 row");
    }
    let parts = taps
        .iter()
        .map(|t| {
            let total = t.elem_count() / HIDDEN;
            t.reshape((total, HIDDEN))?
                .narrow(0, row_offset, rows)?
                .to_dtype(DType::F16)
        })
        .collect::<Result<Vec<_>>>()?;
    Tensor::cat(&parts, 1)?.contiguous()
}

/// How the drafter's BF16 weights and activations run on the V100.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum DrafterPrecision {
    /// fp16 weights and GEMMs with fp32 accumulation, fp32 residual stream, scales applied in the fp32 epilogue.
    #[default]
    F16Scaled,
    /// fp32 everywhere (reference, slow).
    F32Reference,
}

impl FromStr for DrafterPrecision {
    type Err = String;

    fn from_str(raw: &str) -> std::result::Result<Self, Self::Err> {
        match raw.trim() {
            "f16" | "f16scaled" => Ok(Self::F16Scaled),
            "f32" => Ok(Self::F32Reference),
            other => Err(format!("drafter precision {other:?} must be f16 or f32")),
        }
    }
}

/// How a drafter state runs its rounds ([`Drafter::round_hidden`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum DrafterExec {
    /// Every kernel launched from the host (the validated path).
    #[default]
    Eager,
    /// The append + block of a round replayed from a captured CUDA graph (F16Scaled on the V100 kernels only).
    Graph,
}

impl FromStr for DrafterExec {
    type Err = String;

    fn from_str(raw: &str) -> std::result::Result<Self, Self::Err> {
        match raw.trim() {
            "eager" => Ok(Self::Eager),
            "graph" => Ok(Self::Graph),
            other => Err(format!("drafter exec {other:?} must be eager or graph")),
        }
    }
}

/// The target head's best `CANDIDATES` logits per row, descending (ties to the lowest id).
#[derive(Clone, Debug)]
pub struct HeadCandidates {
    /// f32 `[rows, CANDIDATES]`
    pub vals: Tensor,
    /// u32 `[rows, CANDIDATES]`
    pub ids: Tensor,
}

#[derive(Clone, Copy, Debug)]
pub struct SampleDraftSpec {
    pub inverse_temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
}

#[derive(Clone, Debug)]
pub struct SampledDrafts {
    pub drafts: Vec<u32>,
    pub cand_ids: Vec<u32>,
    pub cand_probs: Vec<f32>,
    pub width: usize,
}

pub struct SelectSampledArgs<'a> {
    pub hidden: &'a Tensor,
    pub cands: &'a HeadCandidates,
    pub anchor: u32,
    pub count: usize,
    pub spec: SampleDraftSpec,
    pub uniforms: &'a [f32],
}

pub struct SampledProposeArgs<'a> {
    pub tap_tensors: &'a [&'a Tensor; TAP_LAYERS.len()],
    pub tap_offset: usize,
    pub tap_len: usize,
    pub first_pos: usize,
    pub anchor: u32,
    pub anchor_embed: &'a Tensor,
    pub mask_embed: &'a Tensor,
    pub count: usize,
    pub spec: SampleDraftSpec,
    pub uniforms: &'a [f32],
}

const MAX_UNIT_UNIFORM: f32 = 0.999_999_94;

pub fn sample_lattice_walk(
    lattice: &[Vec<Vec<f32>>],
    ids: &[Vec<u32>],
    count: usize,
    spec: SampleDraftSpec,
    uniforms: &[f32],
) -> Result<SampledDrafts> {
    if !(1..=DRAFTS).contains(&count) {
        candle_core::bail!("drafter sample_lattice_walk takes 1..={DRAFTS} drafts, got {count}");
    }
    if lattice.len() < count || ids.len() < count || uniforms.len() < count {
        candle_core::bail!(
            "drafter sample_lattice_walk got {} lattice steps, {} id rows and {} uniforms for {count} drafts",
            lattice.len(),
            ids.len(),
            uniforms.len(),
        );
    }
    let inv_t = f64::from(spec.inverse_temperature);
    if !(inv_t > 0.0) || !inv_t.is_finite() {
        candle_core::bail!(
            "drafter sample_lattice_walk invalid inverse_temperature {}",
            spec.inverse_temperature
        );
    }
    let keep_k = if spec.top_k > 0 {
        spec.top_k.min(CANDIDATES)
    } else {
        CANDIDATES
    }
    .max(1);
    let use_top_p = spec.top_p > 0.0 && spec.top_p < 1.0;
    let use_min_p = spec.min_p > 0.0 && spec.min_p < 1.0;

    let mut drafts = Vec::with_capacity(count);
    let mut cand_ids = Vec::with_capacity(count * CANDIDATES);
    let mut cand_probs = Vec::with_capacity(count * CANDIDATES);
    let mut prev_choice = 0usize;

    for step in 0..count {
        let scores = &lattice[step][prev_choice];
        let step_ids = &ids[step];
        if scores.len() != CANDIDATES || step_ids.len() != CANDIDATES {
            candle_core::bail!("drafter lattice step {step} width mismatch");
        }
        let mut order: [usize; CANDIDATES] = std::array::from_fn(|idx| idx);
        order.sort_by(|&a, &b| {
            let sa = if scores[a].is_nan() {
                f32::NEG_INFINITY
            } else {
                scores[a]
            };
            let sb = if scores[b].is_nan() {
                f32::NEG_INFINITY
            } else {
                scores[b]
            };
            sb.total_cmp(&sa)
                .then_with(|| step_ids[a].cmp(&step_ids[b]))
        });

        let max_val = scores[order[0]];
        let mut slot_probs = [0.0f32; CANDIDATES];
        let chosen_slot = if !max_val.is_finite() {
            slot_probs[order[0]] = 1.0;
            order[0]
        } else {
            let max_scaled = f64::from(max_val) * inv_t;
            let mut weights = [0.0f64; CANDIDATES];
            let mut topk_sum = 0.0f64;
            for &slot in &order[..keep_k] {
                let sv = scores[slot];
                if sv.is_finite() {
                    let w = (f64::from(sv) * inv_t - max_scaled).exp();
                    if w.is_finite() && w > 0.0 {
                        weights[slot] = w;
                        topk_sum += w;
                    }
                }
            }
            if !(topk_sum > 0.0) || !topk_sum.is_finite() {
                slot_probs[order[0]] = 1.0;
                order[0]
            } else {
                if use_top_p {
                    let cutoff = f64::from(spec.top_p) * topk_sum;
                    let mut cum = 0.0f64;
                    for (rank, &slot) in order[..keep_k].iter().enumerate() {
                        if rank > 0 && cum >= cutoff {
                            weights[slot] = 0.0;
                        } else {
                            cum += weights[slot];
                        }
                    }
                }
                if use_min_p {
                    let floor = weights[order[0]] * f64::from(spec.min_p);
                    for &slot in &order[1..keep_k] {
                        if weights[slot] <= floor {
                            weights[slot] = 0.0;
                        }
                    }
                }
                let filtered_sum: f64 = order[..keep_k].iter().map(|&slot| weights[slot]).sum();
                if !(filtered_sum > 0.0) || !filtered_sum.is_finite() {
                    slot_probs[order[0]] = 1.0;
                    order[0]
                } else {
                    let mut f32_sum = 0.0f32;
                    for &slot in &order[..keep_k] {
                        let p = (weights[slot] / filtered_sum) as f32;
                        if p > 0.0 && p.is_finite() {
                            slot_probs[slot] = p;
                            f32_sum += p;
                        }
                    }
                    if !(f32_sum > 0.0) || !f32_sum.is_finite() {
                        slot_probs = [0.0f32; CANDIDATES];
                        slot_probs[order[0]] = 1.0;
                        order[0]
                    } else {
                        for p in &mut slot_probs {
                            if *p > 0.0 {
                                *p /= f32_sum;
                            }
                        }
                        let norm_sum: f32 = slot_probs.iter().sum();
                        let u = uniforms[step].clamp(0.0, MAX_UNIT_UNIFORM);
                        let target = u * norm_sum;
                        let mut cum = 0.0f32;
                        let mut picked = order[0];
                        for &slot in &order[..keep_k] {
                            let p = slot_probs[slot];
                            if p <= 0.0 {
                                continue;
                            }
                            picked = slot;
                            cum += p;
                            if cum > target {
                                break;
                            }
                        }
                        picked
                    }
                }
            }
        };

        prev_choice = chosen_slot;
        drafts.push(step_ids[chosen_slot]);
        cand_ids.extend_from_slice(step_ids);
        cand_probs.extend_from_slice(&slot_probs);
    }

    Ok(SampledDrafts {
        drafts,
        cand_ids,
        cand_probs,
        width: CANDIDATES,
    })
}

/// Target embedding rows, held in pinned host memory next to the drafter (the last stage owns no embedding).
pub struct DrafterEmbedding {
    #[cfg(feature = "v100")]
    table: embed::PinnedTable,
}

impl DrafterEmbedding {
    /// Reads `embed_tokens` from the target checkpoint directory `checkpoint` (via its safetensors index).
    #[cfg(feature = "v100")]
    pub fn load(checkpoint: &Path, device: &Device) -> Result<Self> {
        Ok(Self {
            table: embed::PinnedTable::load(checkpoint, device)?,
        })
    }

    #[cfg(not(feature = "v100"))]
    pub fn load(checkpoint: &Path, device: &Device) -> Result<Self> {
        let _ = (checkpoint, device);
        candle_core::bail!("the GLM5 drafter embedding needs the v100 feature")
    }

    /// f16 `[ids.len(), HIDDEN]` on the device.
    #[cfg(feature = "v100")]
    pub fn rows(&self, ids: &[u32]) -> Result<Tensor> {
        self.table.rows(ids)
    }

    #[cfg(not(feature = "v100"))]
    pub fn rows(&self, ids: &[u32]) -> Result<Tensor> {
        let _ = ids;
        candle_core::bail!("the GLM5 drafter embedding needs the v100 feature")
    }

    /// The `MASK_TOKEN` row as f32 `[1, HIDDEN]` on the device: its values are fp16 subnormals, pass this one (not the
    /// f16 row) as the block's mask embedding.
    #[cfg(feature = "v100")]
    pub fn mask_embed(&self) -> &Tensor {
        self.table.mask()
    }
}

pub(super) enum Backend {
    Candle(CandleOps),
    #[cfg(feature = "v100")]
    Kernels(kernel_ops::KernelOps),
}

macro_rules! with_ops {
    ($backend:expr, $ops:ident => $body:expr) => {
        match $backend {
            Backend::Candle($ops) => $body,
            #[cfg(feature = "v100")]
            Backend::Kernels($ops) => $body,
        }
    };
}

/// Drafter weights and execution backend of one rank (replicated or TP-sharded across the stage).
pub struct Drafter {
    cfg: DrafterConfig,
    pub(super) weights: DrafterWeights,
    pub(super) precision: DrafterPrecision,
    pub(super) backend: Backend,
    pub(super) device: Device,
    #[cfg(feature = "v100")]
    pub(super) multi_graphs: std::sync::Mutex<graph::MultiDrafterGraphs>,
}

impl Drafter {
    /// Loads the drafter checkpoint directory (`config.json`, `model.safetensors`) to `device`.
    pub fn load(dir: &Path, device: &Device, precision: DrafterPrecision) -> Result<Self> {
        Self::load_with_comm(dir, device, precision, None)
    }

    pub fn load_with_comm(
        dir: &Path,
        device: &Device,
        precision: DrafterPrecision,
        comm: Option<&Arc<Comm>>,
    ) -> Result<Self> {
        Self::load_with_options(dir, device, precision, comm, None)
    }

    pub(super) fn load_with_options(
        dir: &Path,
        device: &Device,
        precision: DrafterPrecision,
        comm: Option<&Arc<Comm>>,
        w8_override: Option<bool>,
    ) -> Result<Self> {
        let cfg = DrafterConfig::read(dir)?;
        let weights = DrafterWeights::load_with_comm(dir, device, precision, comm, w8_override)?;
        let tp = weights.tp;
        let backend = match precision {
            DrafterPrecision::F32Reference => Backend::Candle(CandleOps::new(
                precision,
                cfg.eps,
                cfg.rope_theta,
                tp,
                device,
            )?),
            #[cfg(feature = "v100")]
            DrafterPrecision::F16Scaled => {
                Backend::Kernels(kernel_ops::KernelOps::new(cfg.eps, tp, device))
            }
            #[cfg(not(feature = "v100"))]
            DrafterPrecision::F16Scaled => Backend::Candle(CandleOps::new(
                precision,
                cfg.eps,
                cfg.rope_theta,
                tp,
                device,
            )?),
        };
        Ok(Self {
            cfg,
            weights,
            precision,
            backend,
            device: device.clone(),
            #[cfg(feature = "v100")]
            multi_graphs: std::sync::Mutex::new(graph::MultiDrafterGraphs::default()),
        })
    }

    pub fn clear_multi_graphs(&self) {
        #[cfg(feature = "v100")]
        if let Ok(mut guard) = self.multi_graphs.lock() {
            let dropped = guard.take_all();
            drop(guard);
            if !dropped.is_empty() {
                drop(dropped);
                crate::utils::cuda_oom_ctx::trim_cuda_mempool(&self.device, 0);
            }
        }
    }

    pub fn precision(&self) -> DrafterPrecision {
        self.precision
    }

    pub fn tp_world_size(&self) -> usize {
        self.weights.tp.world
    }

    pub fn is_w8(&self) -> bool {
        self.weights.is_w8()
    }

    pub fn new_state(&self) -> Result<DrafterState> {
        self.new_state_exec(DrafterExec::Eager)
    }

    pub fn new_state_exec(&self, exec: DrafterExec) -> Result<DrafterState> {
        #[cfg(feature = "v100")]
        let graph_ready = matches!(self.backend, Backend::Kernels(_));
        #[cfg(not(feature = "v100"))]
        let graph_ready = false;
        if exec == DrafterExec::Graph && !graph_ready {
            candle_core::bail!("the drafter graph mode runs on the V100 kernels (F16Scaled) only");
        }
        DrafterState::new(
            self.precision.weight_dtype(),
            self.weights.tp.kv_width,
            &self.device,
            exec,
        )
    }

    /// Appends `taps` (`1..=BLOCK_ROWS`) at `first_pos` and returns [`Self::block_hidden`] after them.
    pub fn round_hidden(
        &self,
        state: &mut DrafterState,
        taps: &Tensor,
        first_pos: usize,
        anchor_embed: &Tensor,
        mask_embed: &Tensor,
    ) -> Result<Tensor> {
        match (state.exec(), &self.backend) {
            #[cfg(feature = "v100")]
            (DrafterExec::Graph, Backend::Kernels(ops)) => graph::round(
                ops,
                &self.weights,
                state,
                taps,
                first_pos,
                anchor_embed,
                mask_embed,
            ),
            _ => {
                self.append_context(state, taps, first_pos)?;
                let last = state.next_pos() - 1;
                self.block_hidden(state, anchor_embed, mask_embed, last)
            }
        }
    }

    #[allow(clippy::too_many_arguments, unused_mut)]
    pub fn propose_round_with<F>(
        &self,
        state: &mut DrafterState,
        tap_tensors: &[&Tensor; TAP_LAYERS.len()],
        tap_offset: usize,
        tap_len: usize,
        first_pos: usize,
        anchor: u32,
        anchor_embed: &Tensor,
        mask_embed: &Tensor,
        count: usize,
        mut head_cands: F,
    ) -> Result<Vec<u32>>
    where
        F: FnMut(&Tensor) -> Result<HeadCandidates>,
    {
        if !(1..=DRAFTS).contains(&count) {
            candle_core::bail!("drafter propose_round_with takes 1..={DRAFTS} drafts, got {count}");
        }
        match (state.exec(), &self.backend) {
            #[cfg(feature = "v100")]
            (DrafterExec::Graph, Backend::Kernels(ops)) if tap_len <= BLOCK_ROWS => {
                graph::propose_round(
                    ops,
                    &self.weights,
                    state,
                    graph::ProposeArgs {
                        tap_tensors,
                        tap_offset,
                        tap_len,
                        first_pos,
                        anchor,
                        anchor_embed,
                        mask_embed,
                        count,
                    },
                    head_cands,
                )
            }
            _ => {
                #[cfg(feature = "v100")]
                let taps = if self.device.is_cuda() {
                    crate::v100::glm5_drafter::pack_taps_rows(
                        tap_tensors,
                        tap_offset,
                        tap_len,
                        None,
                    )?
                } else {
                    pack_taps_candle(tap_tensors, tap_offset, tap_len)?
                };
                #[cfg(not(feature = "v100"))]
                let taps = pack_taps_candle(tap_tensors, tap_offset, tap_len)?;
                for start in (0..tap_len).step_by(MAX_CONTEXT_ROWS) {
                    let len = MAX_CONTEXT_ROWS.min(tap_len - start);
                    let part = if start == 0 && len == tap_len {
                        taps.clone()
                    } else {
                        taps.narrow(0, start, len)?.contiguous()?
                    };
                    self.append_context(state, &part, first_pos + start)?;
                }
                let last = state.next_pos() - 1;
                let hidden = self.block_hidden(state, anchor_embed, mask_embed, last)?;
                let draft_hidden = hidden
                    .narrow(0, 1, count)?
                    .to_dtype(DType::F16)?
                    .contiguous()?;
                let cands = head_cands(&draft_hidden)?;
                self.select_n(&hidden, &cands, anchor, count)
            }
        }
    }

    /// Appends context K/V of `taps` (`f16 [rows, TAP_WIDTH]`, `rows <= MAX_CONTEXT_ROWS`) at `first_pos..`.
    pub fn append_context(
        &self,
        state: &mut DrafterState,
        taps: &Tensor,
        first_pos: usize,
    ) -> Result<()> {
        self.append_context_traced(state, taps, first_pos, None)
    }

    fn append_context_traced(
        &self,
        state: &mut DrafterState,
        taps: &Tensor,
        first_pos: usize,
        trace: Option<&mut Trace>,
    ) -> Result<()> {
        with_ops!(&self.backend, ops => forward::append_context(ops, &self.weights, state, taps, first_pos, trace))
    }

    /// Runs the block `[anchor, MASK x 7]` at `last_pos + 1..=last_pos + BLOCK_ROWS` and returns `[BLOCK_ROWS, HIDDEN]`.
    pub fn block_hidden(
        &self,
        state: &mut DrafterState,
        anchor_embed: &Tensor,
        mask_embed: &Tensor,
        last_pos: usize,
    ) -> Result<Tensor> {
        self.block_hidden_traced(state, anchor_embed, mask_embed, last_pos, None)
    }

    fn block_hidden_traced(
        &self,
        state: &DrafterState,
        anchor_embed: &Tensor,
        mask_embed: &Tensor,
        last_pos: usize,
        trace: Option<&mut Trace>,
    ) -> Result<Tensor> {
        with_ops!(&self.backend, ops => forward::block_hidden(
            ops,
            &self.weights,
            state,
            anchor_embed,
            mask_embed,
            last_pos,
            trace
        ))
    }

    /// Selects `DRAFTS` draft ids from `hidden` (`[BLOCK_ROWS, HIDDEN]`) and `cands` (`[DRAFTS, CANDIDATES]`).
    pub fn select(&self, hidden: &Tensor, cands: &HeadCandidates, anchor: u32) -> Result<Vec<u32>> {
        self.select_traced(hidden, cands, anchor, None)
    }

    pub fn select_n(
        &self,
        hidden: &Tensor,
        cands: &HeadCandidates,
        anchor: u32,
        count: usize,
    ) -> Result<Vec<u32>> {
        match &self.backend {
            #[cfg(feature = "v100")]
            Backend::Kernels(ops) => {
                check_candidates_for_select(cands, count)?;
                ops.select_n(&self.weights, hidden, cands, anchor, count)
            }
            Backend::Candle(_) => {
                let padded = pad_candidates_for_select(cands, count)?;
                let mut drafts = self.select_traced(hidden, &padded, anchor, None)?;
                drafts.truncate(count);
                Ok(drafts)
            }
        }
    }

    pub fn select_sampled_n(&self, args: SelectSampledArgs<'_>) -> Result<SampledDrafts> {
        self.select_sampled_with_ids(args, None)
    }

    #[cfg_attr(not(feature = "v100"), allow(unused_variables))]
    pub fn select_sampled_with_ids(
        &self,
        args: SelectSampledArgs<'_>,
        pre_ids: Option<&[Vec<u32>]>,
    ) -> Result<SampledDrafts> {
        match &self.backend {
            #[cfg(feature = "v100")]
            Backend::Kernels(ops) => {
                check_candidates_for_select(args.cands, args.count)?;
                let lattice = ops.select_lattice_only(
                    &self.weights,
                    args.hidden,
                    args.cands,
                    args.anchor,
                    args.count,
                )?;
                let owned_ids;
                let ids: &[Vec<u32>] = match pre_ids {
                    Some(slice) => slice,
                    None => {
                        owned_ids = args.cands.ids.narrow(0, 0, args.count)?.to_vec2::<u32>()?;
                        &owned_ids
                    }
                };
                sample_lattice_walk(&lattice, ids, args.count, args.spec, args.uniforms)
            }
            Backend::Candle(_) => {
                let padded = pad_candidates_for_select(args.cands, args.count)?;
                let mut trace = Trace::default();
                let _ = self.select_traced(args.hidden, &padded, args.anchor, Some(&mut trace))?;
                let lattice = trace
                    .get("lattice")
                    .ok_or_else(|| candle_core::Error::msg("drafter trace missing lattice"))?
                    .to_vec3::<f32>()?;
                let ids = padded.ids.to_vec2::<u32>()?;
                sample_lattice_walk(&lattice, &ids, args.count, args.spec, args.uniforms)
            }
        }
    }

    pub fn propose_sampled_round_with<F>(
        &self,
        state: &mut DrafterState,
        args: SampledProposeArgs<'_>,
        mut head_cands: F,
    ) -> Result<SampledDrafts>
    where
        F: FnMut(&Tensor) -> Result<HeadCandidates>,
    {
        if !(1..=DRAFTS).contains(&args.count) {
            candle_core::bail!(
                "drafter propose_sampled_round_with takes 1..={DRAFTS} drafts, got {}",
                args.count
            );
        }
        #[cfg(feature = "v100")]
        if crate::v100::enabled()
            && self.device.is_cuda()
            && state.exec() == DrafterExec::Graph
            && args.tap_len <= BLOCK_ROWS
            && args.uniforms.len() == args.count
        {
            let mut uniforms = [0.0f32; DRAFTS];
            uniforms[..args.count].copy_from_slice(args.uniforms);
            let mut req = [super::spec_multi::MultiDraftReq {
                state,
                tap_offset: args.tap_offset,
                tap_len: args.tap_len,
                first_pos: args.first_pos,
                anchor: args.anchor,
                anchor_embed: args.anchor_embed.clone(),
                count: args.count,
            }];
            let sampled = [(args.spec, uniforms)];
            let mut out = self.propose_multi_sampled_rounds_with(
                &mut req,
                &sampled,
                args.tap_tensors,
                args.mask_embed,
                &mut head_cands,
            )?;
            if let Some(first) = out.pop() {
                return Ok(first);
            }
        }
        #[cfg(feature = "v100")]
        let taps = if self.device.is_cuda() {
            crate::v100::glm5_drafter::pack_taps_rows(
                args.tap_tensors,
                args.tap_offset,
                args.tap_len,
                None,
            )?
        } else {
            pack_taps_candle(args.tap_tensors, args.tap_offset, args.tap_len)?
        };
        #[cfg(not(feature = "v100"))]
        let taps = pack_taps_candle(args.tap_tensors, args.tap_offset, args.tap_len)?;

        let hidden = if args.tap_len <= BLOCK_ROWS {
            self.round_hidden(
                state,
                &taps,
                args.first_pos,
                args.anchor_embed,
                args.mask_embed,
            )?
        } else {
            for start in (0..args.tap_len).step_by(MAX_CONTEXT_ROWS) {
                let len = MAX_CONTEXT_ROWS.min(args.tap_len - start);
                let part = if start == 0 && len == args.tap_len {
                    taps.clone()
                } else {
                    taps.narrow(0, start, len)?.contiguous()?
                };
                self.append_context(state, &part, args.first_pos + start)?;
            }
            let last = state.next_pos() - 1;
            self.block_hidden(state, args.anchor_embed, args.mask_embed, last)?
        };
        let draft_hidden = hidden
            .narrow(0, 1, args.count)?
            .to_dtype(DType::F16)?
            .contiguous()?;
        let cands = head_cands(&draft_hidden)?;
        self.select_sampled_n(SelectSampledArgs {
            hidden: &hidden,
            cands: &cands,
            anchor: args.anchor,
            count: args.count,
            spec: args.spec,
            uniforms: args.uniforms,
        })
    }

    fn select_traced(
        &self,
        hidden: &Tensor,
        cands: &HeadCandidates,
        anchor: u32,
        mut trace: Option<&mut Trace>,
    ) -> Result<Vec<u32>> {
        let (rows, width) = cands.ids.dims2()?;
        if rows != DRAFTS || width != CANDIDATES || cands.vals.dims() != [DRAFTS, CANDIDATES] {
            candle_core::bail!(
                "drafter selector takes candidates [{DRAFTS}, {CANDIDATES}], got {:?} and {:?}",
                cands.ids.dims(),
                cands.vals.dims()
            );
        }
        with_ops!(&self.backend, ops => ops.select(&self.weights, hidden, cands, anchor, &mut trace))
    }

    pub fn weight_bytes(&self) -> usize {
        self.weights.bytes()
    }
}
