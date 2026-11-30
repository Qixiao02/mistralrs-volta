//! Routed and shared experts of a layer with no host round trip: router GEMV, top-6 selection on the device, the fused expert
//! kernels, and the shared expert's partial folded into the same f32 sum.

use candle_core::Result;

use super::moe::Moe;
#[cfg(any(feature = "v100", test))]
#[path = "moe/prefill_trace.rs"]
mod prefill_trace;
#[cfg(feature = "v100")]
use super::{
    config::ScoreFunc,
    layer::{Probe, Reducer},
    ops::clamped_swiglu,
    sequence_parallel::RowPlan,
};
#[cfg(feature = "v100")]
use crate::v100::dsv41_mhc::{route_top6, RouteArgs, ROUTE_EXPERTS, ROUTE_TOPK};
#[cfg(feature = "v100")]
use candle_core::{DType, Tensor};

/// Largest token count the router GEMV kernel takes; prompts use a matmul.
#[cfg(feature = "v100")]
const ROUTER_GEMV_MAX_TOKENS: usize = 8;
#[cfg(feature = "v100")]
const ROUTER_PREFILL_ROWS: usize = 256;
#[cfg(feature = "v100")]
const STABLE_ROUTER_ENV: &str = "MISTRALRS_V100_DSV41_STABLE_SP_ROUTER";
#[cfg(feature = "v100")]
const SP_LOCAL_MOE_ENV: &str = "MISTRALRS_V100_DSV41_SP_LOCAL_MOE";
#[cfg(feature = "v100")]
const SP_LOCAL_MOE_MIN_ROWS: usize = 512;
#[cfg(feature = "v100")]
const GAP_CACHE_LAYERS: std::ops::Range<usize> = 30..40;
#[cfg(feature = "v100")]
const GAP_CACHE_FULL_SLOTS: usize = 60;
const MOE_2BAND_OVERLAP_ENV: &str = "MISTRALRS_V100_DSV41_MOE_2BAND_OVERLAP";

fn parse_2band_overlap_env(value: Option<&str>) -> bool {
    value != Some("0")
}

#[cfg_attr(not(all(feature = "v100", feature = "nccl")), allow(dead_code))]
fn moe_2band_overlap_enabled() -> bool {
    parse_2band_overlap_env(std::env::var(MOE_2BAND_OVERLAP_ENV).ok().as_deref())
}

/// Probe name of the `[T, topk]` routed expert ids a layer used; the route trace picks them up by it.
pub const ROUTE_IDS_PROBE: &str = "route_indices";

#[cfg(feature = "v100")]
pub(super) fn configure_cache_quotas(
    blocks: &mut [super::layer::Block],
    rank: usize,
) -> anyhow::Result<()> {
    use super::moe::cache_policy::{LayerBytes, LayerSlots, LAYER_SLOTS_ENV};
    use anyhow::{bail, ensure, Context};

    let gap = mistralrs_quant::V100Dsv41StagedExperts::device_cache_gap_storage_bytes();
    let value = match std::env::var(LAYER_SLOTS_ENV) {
        Ok(value) => value,
        Err(std::env::VarError::NotPresent) if gap.is_none() => return Ok(()),
        Err(std::env::VarError::NotPresent) => {
            bail!("decode gap cache requires a 30=59 expert-cache quota")
        }
        Err(error) => return Err(error).context(LAYER_SLOTS_ENV),
    };
    let policy = LayerSlots::parse(&value)?;
    let mut layers = Vec::new();
    for block in blocks.iter() {
        let Some(default_slots) = block.moe.host_cache_slots else {
            continue;
        };
        let moe = &block.moe;
        ensure!(
            moe.host_cache_backend == super::fast::HostCacheBackend::Device,
            "{LAYER_SLOTS_ENV} requires the device expert cache backend"
        );
        let experts = moe.route.experts;
        let minimum = mistralrs_quant::V100Dsv41StagedExperts::device_cache_min_slots(experts);
        let default_slots = default_slots.get().min(experts);
        let layer = block.plan.index;
        let selected_slots = policy.slots(layer, default_slots, minimum..=experts)?;
        let mut gap_bytes = 0;
        if let Some((history, lut)) = gap {
            let donor = layer == GAP_CACHE_LAYERS.start;
            ensure!(
                experts == ROUTE_EXPERTS && default_slots == GAP_CACHE_FULL_SLOTS,
                "decode gap cache requires 384 experts over default C60"
            );
            gap_bytes = history + if donor { lut } else { 0 };
        }
        let [gate, up, down] = [&moe.routed.gate, &moe.routed.up, &moe.routed.down].map(|weight| {
            weight
                .v100_gguf_plane()
                .and_then(|plane| plane.host_expert_bytes(experts))
                .context("cache quotas require row-tiled host expert planes")
        });
        let plane_bytes = [gate?, up?, down?];
        layers.push(LayerBytes {
            layer,
            default_slots,
            selected_slots,
            plane_bytes,
            default_bytes: mistralrs_quant::V100Dsv41StagedExperts::device_cache_storage_bytes(
                experts,
                default_slots,
                plane_bytes,
            )?,
            selected_bytes: mistralrs_quant::V100Dsv41StagedExperts::device_cache_storage_bytes(
                experts,
                selected_slots,
                plane_bytes,
            )?
            .checked_add(gap_bytes)
            .context("decode expert cache byte count overflow")?,
        });
    }
    if gap.is_some() {
        ensure!(
            layers.iter().map(|layer| layer.layer).eq(GAP_CACHE_LAYERS),
            "decode gap cache requires the ten hosted layers 30 through 39"
        );
    }
    let (default_bytes, selected_bytes) = policy.validate(&layers)?;
    tracing::info!(
        rank,
        default_bytes,
        selected_bytes,
        "DeepSeek-V4.1 expert cache byte budget validated before allocation"
    );
    for block in blocks {
        if let Some(layer) = layers.iter().find(|layer| layer.layer == block.plan.index) {
            tracing::info!(rank, layer = layer.layer, default_slots = layer.default_slots,
                selected_slots = layer.selected_slots, expert_plane_bytes = ?layer.plane_bytes,
                default_bytes = layer.default_bytes, selected_bytes = layer.selected_bytes,
                "DeepSeek-V4.1 per-layer expert cache quota selected");
            block.moe.host_cache_slots = std::num::NonZeroUsize::new(layer.selected_slots);
        }
    }
    Ok(())
}

#[cfg(feature = "v100")]
pub(super) struct MoeFastCtx<'a, 'p, 'model> {
    pub start: usize,
    #[cfg(test)]
    pub layer: Option<usize>,
    pub probe: Probe<'p>,
    pub cold_layer: Option<mistralrs_quant::V100Dsv41ColdLayer<'model>>,
    pub row_plan: Option<(&'a RowPlan, &'a Reducer)>,
    pub explicit_prefill: bool,
    pub verifying: bool,
}

/// Device copies the fast path reads next to the layer's weights.
#[cfg(feature = "v100")]
pub struct MoeFast {
    /// `exp_probs_b.bias`, f32 `[experts]`.
    bias: Tensor,
    stable_sp_router: bool,
    staged: Option<mistralrs_quant::V100Dsv41StagedExperts>,
    balanced: Option<mistralrs_quant::V100Dsv41BalancedStagedExperts>,
    mxfp4: Option<super::moe_mxfp4_fast::Mxfp4FastRuntime>,
    prefill_trace: Option<prefill_trace::PrefillTrace>,
}

#[cfg(not(feature = "v100"))]
pub enum MoeFast {}

#[cfg(not(feature = "v100"))]
impl Moe {
    pub fn into_fast(self, _rank: usize, _layer: usize) -> Result<Self> {
        candle_core::bail!("the fast DeepSeek-V4.1 FFN path needs the v100 build")
    }
}

impl Moe {
    pub(super) fn has_mxfp4_fast(&self) -> bool {
        #[cfg(feature = "v100")]
        {
            self.fast.as_ref().is_some_and(|fast| fast.mxfp4.is_some())
        }
        #[cfg(not(feature = "v100"))]
        false
    }

    #[cfg(feature = "v100")]
    pub(super) fn balanced_experts(
        &self,
    ) -> Option<&mistralrs_quant::V100Dsv41BalancedStagedExperts> {
        self.fast.as_ref()?.balanced.as_ref()
    }

    #[cfg(feature = "v100")]
    pub(super) fn cache_graph_compatible(&self) -> bool {
        if let Some(rt) = self.fast.as_ref().and_then(|fast| fast.mxfp4.as_ref()) {
            return !rt.has_cold_experts();
        }
        if let Some(cache) = self.fast.as_ref().and_then(|fast| fast.balanced.as_ref()) {
            return cache.cache_graph_compatible();
        }
        self.fast
            .as_ref()
            .and_then(|fast| fast.staged.as_ref())
            .is_none_or(|cache| cache.is_device())
    }

    pub fn expert_cache_stats(&self) -> Result<Option<(u64, u64, u64)>> {
        #[cfg(feature = "v100")]
        {
            if let Some(rt) = self.fast.as_ref().and_then(|fast| fast.mxfp4.as_ref()) {
                let s = rt.stats();
                return Ok(Some((s.routes, s.cold_fills, s.cold_dma_bytes)));
            }
            if let Some(cache) = self.fast.as_ref().and_then(|fast| fast.balanced.as_ref()) {
                let stats = cache.stats()?;
                return Ok(Some((stats.routes, stats.fills, stats.bytes)));
            }
            let Some(cache) = self.fast.as_ref().and_then(|fast| fast.staged.as_ref()) else {
                return Ok(None);
            };
            let stats = cache.stats()?;
            Ok(Some((stats.routes, stats.fills, stats.bytes)))
        }
        #[cfg(not(feature = "v100"))]
        Ok(None)
    }

    pub fn expert_prefill_dma_stats(&self) -> Option<(u64, u64, u64, u64)> {
        #[cfg(feature = "v100")]
        {
            if let Some(cache) = self.fast.as_ref().and_then(|fast| fast.balanced.as_ref()) {
                return cache.prefill_dma_stats();
            }
            self.fast
                .as_ref()
                .and_then(|fast| fast.staged.as_ref())
                .and_then(|cache| cache.prefill_dma_stats())
        }
        #[cfg(not(feature = "v100"))]
        None
    }
}

#[cfg(feature = "v100")]
impl Moe {
    /// Keeps the router as BF16 (exact: the GGUF holds BF16) for the GEMV kernel and puts the selection bias on the device.
    pub fn into_fast(mut self, rank: usize, layer: usize) -> Result<Self> {
        let prefill_trace = prefill_trace::PrefillTrace::from_env(rank, layer)?;
        if let Some((w1, w3, w2)) = &self.mxfp4_routed {
            let device = self.router.device().clone();
            let bias = Tensor::from_slice(&self.bias, self.route.experts, &device)?;
            let rt = super::moe_mxfp4_fast::Mxfp4FastRuntime::prepare(
                &self.router,
                &self.bias,
                self.route,
                self.routed_limit,
                w1.as_ref(),
                w3.as_ref(),
                w2.as_ref(),
            )?;
            self.router = rt.router_f16().clone();
            self.fast = Some(MoeFast {
                staged: None,
                balanced: None,
                mxfp4: Some(rt),
                bias,
                stable_sp_router: std::env::var(STABLE_ROUTER_ENV).as_deref() == Ok("1"),
                prefill_trace,
            });
            return Ok(self);
        }
        let settings = self.route;
        if settings.experts != ROUTE_EXPERTS
            || settings.topk != ROUTE_TOPK
            || settings.score_func != ScoreFunc::SqrtSoftplus
            || !settings.norm_topk
        {
            candle_core::bail!(
                "the fast router takes {ROUTE_EXPERTS} experts, top-{ROUTE_TOPK}, sqrt-softplus scores and normalized weights"
            );
        }
        let device = self.router.device().clone();
        self.router = self.router.to_dtype(DType::BF16)?.contiguous()?;
        let mut balanced = self
            .balanced_tp
            .as_ref()
            .map(|_| {
                if self.host_cache_slots.is_some()
                    && self.host_cache_backend != super::fast::HostCacheBackend::Device
                {
                    candle_core::bail!("balanced staged experts require the device cache backend");
                }
                mistralrs_quant::V100Dsv41BalancedStagedExperts::prepare(
                    self.routed.gate.as_ref(),
                    self.routed.up.as_ref(),
                    self.routed.down.as_ref(),
                    self.host_cache_slots,
                )?
                .ok_or_else(|| {
                    candle_core::Error::msg(
                        "balanced experts need supported device or staged host stacks",
                    )
                })
            })
            .transpose()?;
        let mut staged = if balanced.is_some() {
            None
        } else {
            self.host_cache_slots
                .map(|slots| {
                    let prepare = match self.host_cache_backend {
                        super::fast::HostCacheBackend::Cpu => {
                            mistralrs_quant::V100Dsv41StagedExperts::prepare
                        }
                        super::fast::HostCacheBackend::Device => {
                            mistralrs_quant::V100Dsv41StagedExperts::prepare_device
                        }
                    };
                    prepare(
                        self.routed.gate.as_ref(),
                        self.routed.up.as_ref(),
                        self.routed.down.as_ref(),
                        slots,
                    )?
                    .ok_or_else(|| {
                        candle_core::Error::msg("staged experts need supported pinned host stacks")
                    })
                })
                .transpose()?
        };
        if let Some(cache) = &mut balanced {
            cache.configure_device_cache_trace(rank, layer);
        }
        if let Some(cache) = &mut staged {
            cache.configure_device_cache_trace(rank, layer);
        }
        self.fast = Some(MoeFast {
            staged,
            balanced,
            mxfp4: None,
            bias: Tensor::from_slice(&self.bias, ROUTE_EXPERTS, &device)?,
            stable_sp_router: std::env::var(STABLE_ROUTER_ENV).as_deref() == Ok("1"),
            prefill_trace,
        });
        Ok(self)
    }

    /// `[T, experts]` f32 router logits of `x` (`[T, hidden]` f16).
    fn router_logits(&self, x: &Tensor) -> Result<Tensor> {
        if x.dim(0)? <= ROUTER_GEMV_MAX_TOKENS {
            if let Some(logits) = mistralrs_quant::v100_dsv41_gemv(x, &self.router, true)? {
                return Ok(logits);
            }
        }
        x.to_dtype(DType::F32)?
            .matmul(&self.router.to_dtype(DType::F32)?.t()?)
    }

    #[cfg(test)]
    pub(super) fn fast_selection_scores(&self, x: &Tensor) -> Result<Vec<f32>> {
        let logits = self.router_logits(&x.to_dtype(DType::F16)?.contiguous()?)?;
        let scores = Tensor::zeros(logits.shape(), DType::F32, x.device())?;
        crate::v100::dsv41_mhc::route_selection_scores(
            &logits,
            &self.fast.as_ref().expect("fast MoE").bias,
            &scores,
        )?;
        scores.flatten_all()?.to_vec1::<f32>()
    }

    fn shared_gate_up(&self, x: &Tensor) -> Result<Tensor> {
        let shared = &self.shared;
        match mistralrs_quant::v100_dsv41_gate_up(
            x,
            shared.gate.as_ref(),
            shared.up.as_ref(),
            self.shared_limit,
        )? {
            Some(act) => Ok(act),
            None => {
                let gate = shared.gate.forward(x)?;
                let up = shared.up.forward(x)?;
                clamped_swiglu(&gate, &up, self.shared_limit)?.to_dtype(DType::F16)
            }
        }
    }

    fn shared_down(&self, act: &Tensor, rows: usize, explicit_prefill: bool) -> Result<Tensor> {
        let min = mistralrs_quant::GGUF_DENSE_GEMV_MAX_TOKENS + 1;
        if explicit_prefill && rows < min {
            let padding = Tensor::zeros((min - rows, act.dim(1)?), act.dtype(), act.device())?;
            let padded = Tensor::cat(&[act, &padding], 0)?;
            self.shared
                .down
                .forward(&padded)?
                .narrow(0, 0, rows)?
                .contiguous()
        } else {
            self.shared.down.forward(act)
        }
    }

    /// The shared expert's down projection, f16 `[T, hidden]`.
    fn shared_partial(&self, x: &Tensor) -> Result<Tensor> {
        let act = self.shared_gate_up(x)?;
        let act = match &self.balanced_tp {
            Some(tp) => tp.gather_activation(&act)?,
            None => act,
        };
        self.shared.down.forward(&act)
    }

    /// `x` is `[T, hidden]` f16 after the input norm; returns this rank's partial sum `[T, hidden]` f32.
    pub fn forward_fast(&self, x: &Tensor, probe: Probe) -> Result<Tensor> {
        self.forward_fast_at(x, 0, probe)
    }

    pub fn forward_fast_at(&self, x: &Tensor, start: usize, probe: Probe) -> Result<Tensor> {
        let out = self.forward_fast_with_cold(
            x,
            MoeFastCtx {
                start,
                #[cfg(test)]
                layer: None,
                probe,
                cold_layer: None,
                row_plan: None,
                explicit_prefill: false,
                verifying: false,
            },
        )?;
        match (&self.balanced_tp, self.balanced_experts()) {
            (Some(tp), Some(_)) => tp.pad_output(&out),
            _ => Ok(out),
        }
    }

    pub(super) fn finish_tp(
        &self,
        out: Tensor,
        row_plan: Option<(&RowPlan, &Reducer)>,
        reduce: &Reducer,
        probe_layer: Option<usize>,
    ) -> Result<Tensor> {
        if let (Some(tp), Some(_)) = (&self.balanced_tp, self.balanced_experts()) {
            if super::decode_probe::is_active() {
                super::decode_probe::record(probe_layer, "moe_before_tp", &tp.pad_output(&out)?)?;
            }
            let out = match row_plan {
                Some((plan, reduce)) => tp.scatter_rows(&out, plan, reduce)?,
                None => tp.gather_output(&out)?,
            };
            super::decode_probe::record(probe_layer, "moe_after_tp", &out)?;
            return Ok(out);
        }
        super::decode_probe::record(probe_layer, "moe_before_tp", &out)?;
        let out = match row_plan {
            Some((plan, reduce)) if out.dim(0)? == plan.rows && plan.local_rows < plan.rows => {
                reduce.scatter_rows(&out, plan)?
            }
            Some((_, reduce)) => reduce.sum_moe_prefill(&out)?,
            None => reduce.sum_moe_prefill(&out)?,
        };
        super::decode_probe::record(probe_layer, "moe_after_tp", &out)?;
        Ok(out)
    }

    pub(super) fn forward_fast_with_overlap(
        &self,
        x: &Tensor,
        start: usize,
        probe: Probe<'_>,
        row_plan: Option<&RowPlan>,
        reduce: &Reducer,
    ) -> Result<Option<Tensor>> {
        #[cfg(all(feature = "v100", feature = "nccl"))]
        {
            if row_plan.is_some() || !moe_2band_overlap_enabled() {
                return Ok(None);
            }
            let Some(rt) = self.fast.as_ref().and_then(|fast| fast.mxfp4.as_ref()) else {
                return Ok(None);
            };
            let Some((w1, w3, w2)) = &self.mxfp4_routed else {
                return Ok(None);
            };
            let Some(overlap) = reduce.comm_overlap() else {
                return Ok(None);
            };
            return rt.forward_moe_2band_overlap(
                self,
                x,
                start,
                probe,
                (w1.as_ref(), w3.as_ref(), w2.as_ref()),
                overlap,
            );
        }
        #[cfg(not(all(feature = "v100", feature = "nccl")))]
        {
            let _ = (x, start, probe, row_plan, reduce);
            Ok(None)
        }
    }

    pub(super) fn forward_fast_with_cold<'model>(
        &'model self,
        x: &Tensor,
        ctx: MoeFastCtx<'_, '_, 'model>,
    ) -> Result<Tensor> {
        let MoeFastCtx {
            start,
            #[cfg(test)]
            layer,
            probe,
            cold_layer,
            row_plan,
            explicit_prefill,
            verifying,
        } = ctx;
        let fast = self.fast.as_ref().ok_or_else(|| {
            candle_core::Error::msg("this MoE layer was not converted to the fast backend")
        })?;
        if let (Some(rt), Some((w1, w3, w2))) = (&fast.mxfp4, &self.mxfp4_routed) {
            if let Some((plan, reduce)) = row_plan {
                let tokens = x.dim(0)?;
                let x_local_16 = x.to_dtype(DType::F16)?.contiguous()?;
                let (ids, weights) = match &self.route_replay {
                    Some(replay) => replay.rows(plan.local_start, tokens)?,
                    None => rt.route(&x_local_16)?,
                };
                let (xg, ids_g, weights_g) = reduce.gather_rows_triple(x, &ids, &weights, plan)?;
                probe(ROUTE_IDS_PROBE, &ids_g)?;
                probe("route_weights", &weights_g)?;
                let xg_16 = xg.to_dtype(DType::F16)?.contiguous()?;
                let shared = self.shared_partial(&xg_16)?;
                let out = rt.forward_routed(
                    &xg_16,
                    &ids_g,
                    &weights_g,
                    Some(&shared),
                    Some((w1.as_ref(), w3.as_ref(), w2.as_ref())),
                )?;
                return match &self.balanced_tp {
                    Some(tp) => tp.pad_output(&out),
                    None => Ok(out),
                };
            }
            return rt.forward_moe(
                self,
                x,
                start,
                probe,
                Some((w1.as_ref(), w3.as_ref(), w2.as_ref())),
            );
        }
        let tokens = x.dim(0)?;
        let (ids, weights) = match &self.route_replay {
            Some(replay) => {
                replay.rows(row_plan.map_or(start, |(plan, _)| plan.local_start), tokens)?
            }
            None => {
                let logits = if explicit_prefill {
                    x.to_dtype(DType::F32)?
                        .matmul(&self.router.to_dtype(DType::F32)?.t()?)?
                } else if fast.stable_sp_router && row_plan.is_some() && tokens > 0 {
                    stable_router_logits(x, &self.router)?
                } else {
                    self.router_logits(x)?
                };
                #[cfg(test)]
                if let (Some(layer), Some((plan, _))) = (layer, row_plan) {
                    super::prefill_probe::record(
                        layer,
                        "router_logits",
                        super::prefill_probe::Scope::Local,
                        plan.local_start,
                        &logits,
                    )?;
                }
                // Safety: the route kernel writes every id and weight.
                let (ids, weights) = unsafe {
                    (
                        Tensor::empty((tokens, ROUTE_TOPK), DType::U32, x.device())?,
                        Tensor::empty((tokens, ROUTE_TOPK), DType::F32, x.device())?,
                    )
                };
                route_top6(&RouteArgs {
                    logits: &logits,
                    bias: &fast.bias,
                    vl: None,
                    ids: &ids,
                    weights: &weights,
                    route_scale: self.route.scale,
                })?;
                (ids, weights)
            }
        };
        let sp_local_moe = fast.balanced.is_none()
            && row_plan.is_some_and(|(plan, _)| plan.local_rows >= SP_LOCAL_MOE_MIN_ROWS)
            && std::env::var(SP_LOCAL_MOE_ENV).ok().as_deref() == Some("1");
        let (x, ids, weights) = match row_plan {
            Some((plan, reduce)) if !sp_local_moe => {
                reduce.gather_rows_triple(x, &ids, &weights, plan)?
            }
            _ => (x.clone(), ids, weights),
        };
        let x = &x;
        probe(ROUTE_IDS_PROBE, &ids)?;
        probe("route_weights", &weights)?;
        let min = mistralrs_quant::GGUF_DENSE_GEMV_MAX_TOKENS + 1;
        let gathered_rows = x.dim(0)?;
        let compute_shared_act = || -> Result<Tensor> {
            if explicit_prefill && gathered_rows < min {
                let padding =
                    Tensor::zeros((min - gathered_rows, x.dim(1)?), x.dtype(), x.device())?;
                let padded = Tensor::cat(&[x, &padding], 0)?;
                self.shared_gate_up(&padded)?
                    .narrow(0, 0, gathered_rows)?
                    .contiguous()
            } else {
                self.shared_gate_up(x)
            }
        };
        let compute_shared = || -> Result<Tensor> {
            if explicit_prefill && gathered_rows < min {
                let padding =
                    Tensor::zeros((min - gathered_rows, x.dim(1)?), x.dtype(), x.device())?;
                let padded = Tensor::cat(&[x, &padding], 0)?;
                self.shared_partial(&padded)?
                    .narrow(0, 0, gathered_rows)?
                    .contiguous()
            } else {
                self.shared_partial(x)
            }
        };
        if let Some(cache) = &fast.balanced {
            let tp = self.balanced_tp.as_ref().expect("balanced TP context");
            if let Some(trace) = &fast.prefill_trace {
                trace.record(
                    &ids,
                    prefill_trace::Call {
                        start,
                        local_start: row_plan.map_or(start, |(plan, _)| plan.local_start),
                        local_rows: tokens,
                        gathered_rows,
                        topk: self.route.topk,
                        sequence_parallel: row_plan.is_some(),
                        explicit_prefill,
                        cold_layer_prefill: cold_layer.is_some(),
                    },
                )?;
            }
            if cold_layer.is_none()
                && (!cache.has_host_cache()
                    || explicit_prefill
                    || gathered_rows > mistralrs_quant::GGUF_DENSE_GEMV_MAX_TOKENS)
            {
                let (phase, shared_act) = if explicit_prefill {
                    cache.gate_up_prefill_with_shared(x, &ids, &weights, compute_shared_act)?
                } else {
                    cache.gate_up_with_shared(x, &ids, &weights, verifying, compute_shared_act)?
                };
                let (full, shared_full) =
                    tp.gather_activation_pair(phase.activation(), &shared_act)?;
                let shared = self.shared_down(&shared_full, gathered_rows, explicit_prefill)?;
                return phase.down(&full, Some(&shared));
            }
            let (phase, shared) = match cold_layer {
                Some(layer) => {
                    let shared = compute_shared()?;
                    (layer.gate_up(x, &ids, &weights)?, shared)
                }
                None if explicit_prefill => {
                    cache.gate_up_prefill_with_shared(x, &ids, &weights, compute_shared)?
                }
                None => cache.gate_up_with_shared(x, &ids, &weights, verifying, compute_shared)?,
            };
            let full = tp.gather_activation(phase.activation())?;
            return phase.down(&full, Some(&shared));
        }
        let shared = compute_shared()?;
        if let Some(staged) = &fast.staged {
            if let Some(out) = staged.forward(x, &ids, &weights, Some(&shared))? {
                return Ok(out);
            }
        }
        mistralrs_quant::v100_dsv41_moe_forward(
            self.routed.gate.as_ref(),
            self.routed.up.as_ref(),
            self.routed.down.as_ref(),
            x,
            &ids,
            &weights,
            Some(&shared),
        )?
        .ok_or_else(|| {
            candle_core::Error::msg("the fused routed-expert kernels do not take this layer")
        })
    }
}

#[cfg(feature = "v100")]
fn stable_router_logits(x: &Tensor, router: &Tensor) -> Result<Tensor> {
    let x = x.to_dtype(DType::F32)?;
    let (rows, hidden) = x.dims2()?;
    let padded = rows.next_multiple_of(ROUTER_PREFILL_ROWS);
    let x = if padded == rows {
        x
    } else {
        let tail = Tensor::zeros((padded - rows, hidden), DType::F32, x.device())?;
        Tensor::cat(&[x, tail], 0)?
    };
    let weight = router.to_dtype(DType::F32)?.t()?;
    let logits = (0..padded)
        .step_by(ROUTER_PREFILL_ROWS)
        .map(|start| x.narrow(0, start, ROUTER_PREFILL_ROWS)?.matmul(&weight))
        .collect::<Result<Vec<_>>>()?;
    Tensor::cat(&logits, 0)?.narrow(0, 0, rows)
}

#[cfg(all(test, feature = "v100"))]
mod tests;

#[cfg(test)]
mod overlap_env_tests {
    use super::*;

    #[test]
    fn moe_2band_overlap_env_defaults_on_and_disables_on_zero() {
        assert_eq!(
            MOE_2BAND_OVERLAP_ENV,
            "MISTRALRS_V100_DSV41_MOE_2BAND_OVERLAP"
        );
        assert!(parse_2band_overlap_env(None));
        assert!(parse_2band_overlap_env(Some("")));
        assert!(parse_2band_overlap_env(Some("1")));
        assert!(parse_2band_overlap_env(Some("true")));
        assert!(!parse_2band_overlap_env(Some("0")));
        if std::env::var_os(MOE_2BAND_OVERLAP_ENV).is_none() {
            assert!(moe_2band_overlap_enabled());
        }
    }
}
