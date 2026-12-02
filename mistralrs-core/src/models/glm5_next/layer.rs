use std::sync::Arc;

use candle_core::{DType, Device, Result, Tensor, D};
use candle_nn::Linear;
use mistralrs_quant::{
    distributed::SumAllReduce, weight_source_load_device, Comm, GgufExpertResidency, QuantMethod,
    QuantMethodConfig, QuantizedConfig, Shard, ShardedVarBuilder, UnquantLinear,
};

use super::{
    config::{Glm5NextConfig, Glm5NextKvFormat, Glm5NextLayerType},
    direct_load::Glm5NextDirectLoader,
    hc::{Glm5NextBoundaryTarget, Glm5NextHc, Glm5NextHcState},
    kda::{even_shard, load_linear_with_shard, Glm5NextKda, Glm5NextKdaCache},
    mla::{Glm5NextMla, Glm5NextMlaCache},
    moe_nvfp4::{Glm5NextMoeNvfp4, Glm5NextTpRank},
};

mod probe;
#[cfg(feature = "v100")]
mod verify;

/// How a checkpoint stores the routed experts.
#[derive(Debug, Clone, Default)]
pub enum Glm5NextRoutedExperts {
    /// `experts.{gate,up,down}_exps` stacks: GGUF, or dense tensors.
    #[default]
    Stacked,
    /// Per-expert `experts.E.{gate,up,down}_proj` NVFP4 tensors of a ModelOpt checkpoint.
    ModelOptNvfp4(QuantizedConfig),
    /// The same tensors, read by the direct loader straight into this rank's device stacks.
    ModelOptNvfp4Direct {
        quant: QuantizedConfig,
        loader: Arc<Glm5NextDirectLoader>,
    },
}

const ROUTE_NORM_EPS: f32 = 1e-20;
const HOST_EXPERTS_ENV: &str = "MISTRALRS_GLM5_HOST_EXPERTS";
#[cfg(feature = "v100")]
const EXPERT_SLOTS_ENV: &str = "MISTRALRS_GLM5_EXPERT_SLOTS";
#[cfg(feature = "v100")]
const DEFAULT_EXPERT_SLOTS: usize = 64;
#[cfg(feature = "v100")]
const FUSED_ROUTER_ALIGN: usize = 8;

pub fn clamped_swiglu(gate: &Tensor, up: &Tensor, limit: f32) -> Result<Tensor> {
    #[cfg(feature = "v100")]
    if let Some(out) = crate::v100::glm5_moe_nvfp4::clamped_swiglu(gate, up, limit)? {
        return Ok(out);
    }
    let dtype = gate.dtype();
    let gate_c = gate.to_dtype(DType::F32)?.clamp(f32::NEG_INFINITY, limit)?;
    let up_c = up.to_dtype(DType::F32)?.clamp(-limit, limit)?;
    (candle_nn::ops::silu(&gate_c)? * up_c)?.to_dtype(dtype)
}

pub fn clamped_swiglu_packed(gate_up: &Tensor, limit: f32) -> Result<Tensor> {
    #[cfg(feature = "v100")]
    if let Some(out) = crate::v100::glm5_moe_nvfp4::clamped_swiglu_packed(gate_up, limit)? {
        return Ok(out);
    }
    let inter = gate_up.dim(D::Minus1)? / 2;
    let gate = gate_up.narrow(D::Minus1, 0, inter)?;
    let up = gate_up.narrow(D::Minus1, inter, inter)?;
    clamped_swiglu(&gate, &up, limit)
}

pub fn route_top_k(
    logits: &Tensor,
    bias: &Tensor,
    top_k: usize,
    route_scale: f32,
    norm_topk_prob: bool,
) -> Result<(Tensor, Tensor)> {
    #[cfg(feature = "v100")]
    if top_k == crate::v100::glm5_next_mhc::GLM5_ROUTE_TOPK && norm_topk_prob {
        return crate::v100::glm5_next_mhc::glm5_route_top8(logits, bias, route_scale);
    }

    let (rows, n_experts) = logits.dims2()?;
    let logits_vec = logits
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .to_vec2::<f32>()?;
    let bias_vec = bias
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .to_vec1::<f32>()?;

    let mut weights_out = Vec::with_capacity(rows * top_k);
    let mut indices_out = Vec::with_capacity(rows * top_k);

    for row in &logits_vec {
        let mut s = vec![0.0f32; n_experts];
        let mut sel = vec![0.0f32; n_experts];
        let mut taken = vec![false; n_experts];
        for e in 0..n_experts {
            let sv = 1.0f32 / (1.0f32 + (-row[e]).exp());
            s[e] = sv;
            sel[e] = sv + bias_vec[e];
        }
        let mut chosen_idx = vec![0u32; top_k];
        let mut chosen_w = vec![0.0f32; top_k];
        for k in 0..top_k {
            let mut best_sel = f32::NEG_INFINITY;
            let mut best_e = 0usize;
            for e in 0..n_experts {
                if !taken[e] && sel[e] > best_sel {
                    best_sel = sel[e];
                    best_e = e;
                }
            }
            taken[best_e] = true;
            chosen_idx[k] = best_e as u32;
            chosen_w[k] = s[best_e];
        }
        let scale = if norm_topk_prob {
            let sum_w: f32 = chosen_w.iter().sum::<f32>() + ROUTE_NORM_EPS;
            route_scale / sum_w
        } else {
            route_scale
        };
        for k in 0..top_k {
            weights_out.push(chosen_w[k] * scale);
            indices_out.push(chosen_idx[k]);
        }
    }

    let dev = logits.device();
    let top_weights = Tensor::from_vec(weights_out, (rows, top_k), dev)?;
    let top_indices = Tensor::from_vec(indices_out, (rows, top_k), dev)?;
    Ok((top_weights, top_indices))
}

fn load_expert_stack(
    full_shape: (usize, usize, usize),
    shard: Shard,
    vb: ShardedVarBuilder,
) -> Result<Arc<dyn QuantMethod>> {
    if let Some(source) = vb.weight_source() {
        let device = weight_source_load_device(&vb);
        let host_staged = std::env::var_os(HOST_EXPERTS_ENV).is_some_and(|v| v == "1");
        let residency = if device.is_cuda() {
            if host_staged {
                GgufExpertResidency::HostPinned
            } else {
                GgufExpertResidency::DeviceOnly
            }
        } else {
            GgufExpertResidency::Device
        };
        if let Some(layer) = source.load_linear_resident(&vb.prefix(), &device, shard, residency)? {
            return Ok(layer);
        }
    }
    let weight = vb.get_with_hints(full_shape, "weight", shard)?;
    Ok(Arc::new(UnquantLinear::new(
        QuantMethodConfig::Unquantized(Linear::new(weight, None)),
    )?))
}

enum GateUpProj {
    Merged {
        proj: Arc<dyn QuantMethod>,
        inter: usize,
        w8: Option<(Tensor, Tensor)>,
    },
    Split {
        gate: Arc<dyn QuantMethod>,
        up: Arc<dyn QuantMethod>,
        w8: Option<[(Tensor, Tensor); 2]>,
    },
}

impl GateUpProj {
    fn new(
        gate: Arc<dyn QuantMethod>,
        up: Arc<dyn QuantMethod>,
        role: super::dense::DenseRole,
    ) -> Result<Self> {
        Self::new_with_router(gate, up, role, None).map(|(proj, _)| proj)
    }

    #[cfg_attr(not(feature = "v100"), allow(unused_variables))]
    fn new_with_router(
        gate: Arc<dyn QuantMethod>,
        up: Arc<dyn QuantMethod>,
        role: super::dense::DenseRole,
        router_f16: Option<&Tensor>,
    ) -> Result<(Self, Option<Tensor>)> {
        if let (Some((wg, None)), Some((wu, None))) =
            (gate.unquant_weight_bias(), up.unquant_weight_bias())
        {
            if let (Ok((inter, k_g)), Ok((inter_u, k_u))) = (wg.dims2(), wu.dims2()) {
                if inter == inter_u && k_g == k_u && wg.dtype() == wu.dtype() {
                    #[cfg(feature = "v100")]
                    if let Some(rf16) = router_f16 {
                        if let Ok((n_experts, k_r)) = rf16.dims2() {
                            if k_r == k_g
                                && rf16.dtype() == DType::F16
                                && wg.dtype() == DType::F16
                                && rf16.device().is_cuda()
                                && rf16.device().same_device(wg.device())
                                && rf16.device().same_device(wu.device())
                                && (n_experts * k_g).is_multiple_of(FUSED_ROUTER_ALIGN)
                            {
                                let fused = Tensor::cat(&[rf16, &wg, &wu], 0)?.contiguous()?;
                                let merged = fused.narrow(0, n_experts, 2 * inter)?;
                                let proj: Arc<dyn QuantMethod> = Arc::new(UnquantLinear::new(
                                    QuantMethodConfig::Unquantized(Linear::new(merged, None)),
                                )?);
                                let (proj, w8) = super::dense::wrap_returning_w8(proj, role)?;
                                return Ok((Self::Merged { proj, inter, w8 }, Some(fused)));
                            }
                        }
                    }
                    let merged = Tensor::cat(&[&wg, &wu], 0)?;
                    let proj: Arc<dyn QuantMethod> = Arc::new(UnquantLinear::new(
                        QuantMethodConfig::Unquantized(Linear::new(merged, None)),
                    )?);
                    let (proj, w8) = super::dense::wrap_returning_w8(proj, role)?;
                    return Ok((Self::Merged { proj, inter, w8 }, None));
                }
            }
        }
        let (gate, wg_w8) = super::dense::wrap_returning_w8(gate, role)?;
        let (up, wu_w8) = super::dense::wrap_returning_w8(up, role)?;
        Ok((
            Self::Split {
                gate,
                up,
                w8: wg_w8.zip(wu_w8).map(|(g, u)| [g, u]),
            },
            None,
        ))
    }

    fn forward_swiglu(&self, x: &Tensor, limit: f32) -> Result<Tensor> {
        match self {
            Self::Merged { proj, .. } => clamped_swiglu_packed(&proj.forward(x)?, limit),
            Self::Split { gate, up, .. } => {
                clamped_swiglu(&gate.forward(x)?, &up.forward(x)?, limit)
            }
        }
    }

    fn unquant_pair(&self) -> Option<[Tensor; 2]> {
        match self {
            Self::Merged { proj, inter, .. } => {
                let (w, None) = proj.unquant_weight_bias()? else {
                    return None;
                };
                Some([
                    w.narrow(0, 0, *inter).ok()?,
                    w.narrow(0, *inter, *inter).ok()?,
                ])
            }
            Self::Split { gate, up, .. } => {
                let (wg, None) = gate.unquant_weight_bias()? else {
                    return None;
                };
                let (wu, None) = up.unquant_weight_bias()? else {
                    return None;
                };
                Some([wg, wu])
            }
        }
    }

    #[cfg(feature = "v100")]
    fn w8_pair(&self) -> Option<[(Tensor, Tensor); 2]> {
        match self {
            Self::Merged {
                inter,
                w8: Some((q, s)),
                ..
            } => Some([
                (q.narrow(0, 0, *inter).ok()?, s.narrow(0, 0, *inter).ok()?),
                (
                    q.narrow(0, *inter, *inter).ok()?,
                    s.narrow(0, *inter, *inter).ok()?,
                ),
            ]),
            Self::Split { w8: Some(pair), .. } => Some(pair.clone()),
            _ => None,
        }
    }
}

pub struct Glm5NextDenseMlp {
    gate_up: GateUpProj,
    down_proj: Arc<dyn QuantMethod>,
    all_reduce: SumAllReduce,
    #[cfg(feature = "v100")]
    comm_overlap: Option<Arc<crate::v100::comm_overlap::CommOverlapEngine>>,
    swiglu_limit: f32,
}

impl Glm5NextDenseMlp {
    pub fn load(vb: ShardedVarBuilder, cfg: &Glm5NextConfig, comm: &Arc<Comm>) -> Result<Self> {
        Self::load_rank(vb, cfg, comm, Glm5NextTpRank::of(comm))
    }

    /// The block as rank `tp` holds it; `comm` only reduces, so one rank of a wider split loads on a single device.
    pub fn load_rank(
        vb: ShardedVarBuilder,
        cfg: &Glm5NextConfig,
        comm: &Arc<Comm>,
        tp: Glm5NextTpRank,
    ) -> Result<Self> {
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let col_shard = tp.shard(0);
        let row_shard = tp.shard(1);

        let gate_proj = load_linear_with_shard(h, inter, col_shard, vb.pp("gate_proj"))?;
        let up_proj = load_linear_with_shard(h, inter, col_shard, vb.pp("up_proj"))?;
        let down_proj = load_linear_with_shard(inter, h, row_shard, vb.pp("down_proj"))?;
        let gate_up = GateUpProj::new(gate_proj, up_proj, super::dense::DenseRole::Mlp)?;
        let down_proj = super::dense::wrap(down_proj, super::dense::DenseRole::Mlp)?;
        #[cfg(feature = "v100")]
        let comm_overlap =
            crate::v100::comm_overlap::CommOverlapEngine::for_comm(comm, vb.device())?;

        Ok(Self {
            gate_up,
            down_proj,
            all_reduce: SumAllReduce::new(comm),
            #[cfg(feature = "v100")]
            comm_overlap,
            swiglu_limit: cfg.swiglu_limit,
        })
    }

    pub fn forward_partial(&self, x: &Tensor) -> Result<Tensor> {
        let act = self.gate_up.forward_swiglu(x, self.swiglu_limit)?;
        self.down_proj.forward(&act)
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "v100")]
        if let Some(ov) = &self.comm_overlap {
            let dims = x.dims();
            if (2..=3).contains(&dims.len()) {
                let hid = *dims.last().expect("checked rank");
                let rows: usize = dims[..dims.len() - 1].iter().product();
                if ov.supports_4row_band(rows, hid, x.device()) {
                    let x2d = x.reshape((rows, hid))?;
                    if let Some(out) = ov.overlap_4row_band_allreduce_profiled(
                        rows,
                        crate::v100::comm_overlap::RowBandProfile::DenseEarlyStart,
                        x.device(),
                        x.dtype(),
                        dims.len() == 3,
                        |row_start, row_len, out_ptr| {
                            let xb = x2d.narrow(0, row_start, row_len)?;
                            let act = self.gate_up.forward_swiglu(&xb, self.swiglu_limit)?;
                            unsafe {
                                crate::v100::comm_overlap::gemm_linear_f16_into_ptr(
                                    &act,
                                    &*self.down_proj,
                                    out_ptr,
                                    row_len,
                                    hid,
                                    x.device(),
                                )
                            }
                        },
                    )? {
                        return Ok(out);
                    }
                }
            }
        }
        let act = self.gate_up.forward_swiglu(x, self.swiglu_limit)?;
        #[cfg(feature = "v100")]
        if let Some(ov) = &self.comm_overlap {
            if let Some(out) = ov.overlap_linear_allreduce_2band(&act, &*self.down_proj)? {
                return Ok(out);
            }
        }
        let out = self.down_proj.forward(&act)?;
        self.all_reduce.sum_all_reduce(&out)
    }
}

pub struct Glm5NextSharedExpert {
    gate_up: GateUpProj,
    down_proj: Arc<dyn QuantMethod>,
    #[cfg_attr(not(feature = "v100"), allow(dead_code))]
    down_w8: Option<(Tensor, Tensor)>,
    swiglu_limit: f32,
}

impl Glm5NextSharedExpert {
    pub fn load(vb: ShardedVarBuilder, cfg: &Glm5NextConfig, comm: &Arc<Comm>) -> Result<Self> {
        Self::load_sharded(vb, cfg, even_shard(0, comm), even_shard(1, comm))
    }

    /// Gate/up split by `col_shard` over their output rows, down by `row_shard` over its input columns.
    pub fn load_sharded(
        vb: ShardedVarBuilder,
        cfg: &Glm5NextConfig,
        col_shard: Shard,
        row_shard: Shard,
    ) -> Result<Self> {
        Self::load_sharded_with_router(vb, cfg, col_shard, row_shard, None).map(|(s, _)| s)
    }

    pub(super) fn load_sharded_with_router(
        vb: ShardedVarBuilder,
        cfg: &Glm5NextConfig,
        col_shard: Shard,
        row_shard: Shard,
        router_f16: Option<&Tensor>,
    ) -> Result<(Self, Option<Tensor>)> {
        let h = cfg.hidden_size;
        let inter = cfg.shared_expert_intermediate_size();

        let gate_proj = load_linear_with_shard(h, inter, col_shard, vb.pp("gate_proj"))?;
        let up_proj = load_linear_with_shard(h, inter, col_shard, vb.pp("up_proj"))?;
        let down_proj = load_linear_with_shard(inter, h, row_shard, vb.pp("down_proj"))?;
        let (gate_up, fused_router) = GateUpProj::new_with_router(
            gate_proj,
            up_proj,
            super::dense::DenseRole::SharedExpert,
            router_f16,
        )?;
        let (down_proj, down_w8) =
            super::dense::wrap_returning_w8(down_proj, super::dense::DenseRole::SharedExpert)?;

        Ok((
            Self {
                gate_up,
                down_proj,
                down_w8,
                swiglu_limit: cfg.shared_swiglu_limit,
            },
            fused_router,
        ))
    }

    pub fn forward_partial(&self, x: &Tensor) -> Result<Tensor> {
        let act = self.gate_up.forward_swiglu(x, self.swiglu_limit)?;
        self.down_proj.forward(&act)
    }

    #[cfg(feature = "v100")]
    pub(super) fn down_proj(&self) -> &Arc<dyn QuantMethod> {
        &self.down_proj
    }

    #[cfg(feature = "v100")]
    pub(super) fn swiglu_limit(&self) -> f32 {
        self.swiglu_limit
    }

    /// The gate, up and down weights when all three are plain bias-free dense tensors.
    pub fn dense_weights(&self) -> Option<[Tensor; 3]> {
        let [gate, up] = self.gate_up.unquant_pair()?;
        let (down, None) = self.down_proj.unquant_weight_bias()? else {
            return None;
        };
        Some([gate, up, down])
    }

    /// The W8 (q, scales) copies of gate, up and down when all three were quantized under `dense_w8=all`.
    #[cfg(feature = "v100")]
    pub fn w8_weights(&self) -> Option<[(Tensor, Tensor); 3]> {
        let [gate, up] = self.gate_up.w8_pair()?;
        let down = self.down_w8.clone()?;
        Some([gate, up, down])
    }
}

pub struct Glm5NextMoe {
    gate_weight_t: Tensor,
    e_score_correction_bias: Tensor,
    shared_experts: Glm5NextSharedExpert,
    gate_exps: Arc<dyn QuantMethod>,
    up_exps: Arc<dyn QuantMethod>,
    down_exps: Arc<dyn QuantMethod>,
    #[cfg(feature = "v100")]
    staged_experts: Option<mistralrs_quant::V100Glm5StagedExperts>,
    all_reduce: SumAllReduce,
    num_experts_per_tok: usize,
    routed_scaling_factor: f32,
    norm_topk_prob: bool,
    swiglu_limit: f32,
}

impl Glm5NextMoe {
    pub fn load(vb: ShardedVarBuilder, cfg: &Glm5NextConfig, comm: &Arc<Comm>) -> Result<Self> {
        let h = cfg.hidden_size;
        let n_experts = cfg.n_routed_experts;
        let inter = cfg.moe_intermediate_size;

        let gate_weight = vb.pp("gate").get_with_hints_dtype(
            (n_experts, h),
            "weight",
            Shard::default(),
            DType::F32,
        )?;
        let gate_weight_t = gate_weight.t()?.contiguous()?;
        let e_score_correction_bias = vb.pp("gate").get_with_hints_dtype(
            (n_experts,),
            "e_score_correction_bias",
            Shard::default(),
            DType::F32,
        )?;

        let shared_experts = Glm5NextSharedExpert::load(vb.pp("shared_experts"), cfg, comm)?;

        let exp_col_shard = even_shard(1, comm);
        let exp_row_shard = even_shard(2, comm);
        let exps_vb = vb.pp("experts");
        let gate_exps = load_expert_stack(
            (n_experts, inter, h),
            exp_col_shard,
            exps_vb.pp("gate_exps"),
        )?;
        let up_exps =
            load_expert_stack((n_experts, inter, h), exp_col_shard, exps_vb.pp("up_exps"))?;
        let down_exps = load_expert_stack(
            (n_experts, h, inter),
            exp_row_shard,
            exps_vb.pp("down_exps"),
        )?;

        #[cfg(feature = "v100")]
        let staged_experts = if std::env::var_os(HOST_EXPERTS_ENV).is_some_and(|v| v == "1") {
            let slots = std::env::var(EXPERT_SLOTS_ENV)
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(DEFAULT_EXPERT_SLOTS);
            if let Some(slots) = std::num::NonZeroUsize::new(slots) {
                mistralrs_quant::V100Glm5StagedExperts::prepare_device(
                    &*gate_exps,
                    &*up_exps,
                    &*down_exps,
                    slots,
                )?
            } else {
                None
            }
        } else {
            None
        };

        Ok(Self {
            gate_weight_t,
            e_score_correction_bias,
            shared_experts,
            gate_exps,
            up_exps,
            down_exps,
            #[cfg(feature = "v100")]
            staged_experts,
            all_reduce: SumAllReduce::new(comm),
            num_experts_per_tok: cfg.num_experts_per_tok,
            routed_scaling_factor: cfg.routed_scaling_factor as f32,
            norm_topk_prob: cfg.norm_topk_prob,
            swiglu_limit: cfg.swiglu_limit,
        })
    }

    pub fn forward_partial(&self, x: &Tensor) -> Result<Tensor> {
        let (b, s, h) = x.dims3()?;
        let t = b * s;
        let dtype = x.dtype();
        let x_2d = x.reshape((t, h))?;

        let logits = x_2d.to_dtype(DType::F32)?.matmul(&self.gate_weight_t)?;
        let (top_weights, top_indices) = route_top_k(
            &logits,
            &self.e_score_correction_bias,
            self.num_experts_per_tok,
            self.routed_scaling_factor,
            self.norm_topk_prob,
        )?;

        let shared_partial = self.shared_experts.forward_partial(x)?.reshape((t, h))?;

        #[cfg(feature = "v100")]
        if x_2d.device().is_cuda() {
            let x_f16 = x_2d.to_dtype(DType::F16)?;
            let shared_f16 = shared_partial.to_dtype(DType::F16)?;
            let v100_out = if let Some(staged) = &self.staged_experts {
                staged.forward(
                    &x_f16,
                    &top_indices,
                    &top_weights,
                    Some(&shared_f16),
                    self.swiglu_limit,
                )?
            } else {
                mistralrs_quant::v100_glm5_moe_forward(
                    &*self.gate_exps,
                    &*self.up_exps,
                    &*self.down_exps,
                    &x_f16,
                    &top_indices,
                    &top_weights,
                    Some(&shared_f16),
                    self.swiglu_limit,
                )?
            };
            if let Some(combined) = v100_out {
                return combined.to_dtype(dtype)?.reshape((b, s, h));
            }
        }

        let input_3d = x_2d.unsqueeze(1)?;
        let gate = self.gate_exps.gather_forward(&input_3d, &top_indices)?;
        let up = self.up_exps.gather_forward(&input_3d, &top_indices)?;
        let act = clamped_swiglu(&gate, &up, self.swiglu_limit)?
            .to_dtype(DType::F32)?
            .broadcast_mul(&top_weights.unsqueeze(D::Minus1)?)?
            .to_dtype(gate.dtype())?;
        let down = self
            .down_exps
            .gather_forward(&act, &top_indices)?
            .to_dtype(DType::F32)?;
        let routed_partial = down.sum(1)?;

        (routed_partial + shared_partial.to_dtype(DType::F32)?)?
            .to_dtype(dtype)?
            .reshape((b, s, h))
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let partial = self.forward_partial(x)?;
        self.all_reduce.sum_all_reduce(&partial)
    }
}

#[derive(Debug, Clone)]
pub enum Glm5NextLayerCache {
    Kda(Glm5NextKdaCache),
    Mla(Glm5NextMlaCache),
}

impl Glm5NextLayerCache {
    /// `mla_tokens` sizes an MLA layer's cache per sequence (`None` takes its default), stored as `format`.
    pub fn new(
        layer_type: Glm5NextLayerType,
        mla_tokens: Option<usize>,
        format: Glm5NextKvFormat,
    ) -> Self {
        Self::new_with_stage(layer_type, mla_tokens, format, false)
    }

    pub(super) fn new_with_stage(
        layer_type: Glm5NextLayerType,
        mla_tokens: Option<usize>,
        format: Glm5NextKvFormat,
        staged: bool,
    ) -> Self {
        Self::new_with_stage_dcp(layer_type, mla_tokens, format, staged, 1, 0)
    }

    pub(super) fn new_with_stage_dcp(
        layer_type: Glm5NextLayerType,
        mla_tokens: Option<usize>,
        format: Glm5NextKvFormat,
        staged: bool,
        dcp_size: usize,
        dcp_rank: usize,
    ) -> Self {
        match layer_type {
            Glm5NextLayerType::LinearAttention => Self::Kda(Glm5NextKdaCache::default()),
            Glm5NextLayerType::MlaAttention => Self::Mla(
                Glm5NextMlaCache::with_stage_format(mla_tokens, format, staged)
                    .with_dcp(dcp_size, dcp_rank),
            ),
        }
    }

    pub fn reset(&mut self) {
        match self {
            Self::Kda(c) => c.reset(),
            Self::Mla(c) => c.reset(),
        }
    }

    /// See [`Glm5NextMlaCache::bind_device_past`]; KDA layers keep no position.
    pub fn bind_device_past(&mut self, past: Option<&Tensor>) {
        if let Self::Mla(c) = self {
            c.bind_device_past(past.cloned());
        }
    }

    /// Accounts for `tokens` tokens a replayed graph appended.
    pub fn advance(&mut self, tokens: usize) -> Result<()> {
        match self {
            Self::Kda(_) => Ok(()),
            Self::Mla(c) => c.advance(tokens),
        }
    }

    pub(super) fn check_advance(&self, tokens: usize) -> Result<()> {
        match self {
            Self::Kda(_) => Ok(()),
            Self::Mla(c) => c.check_advance(tokens),
        }
    }

    pub(super) fn commit_advance(&mut self, tokens: usize) {
        if let Self::Mla(c) = self {
            c.commit_advance(tokens);
        }
    }

    pub(super) fn set_seqlen(&mut self, seqlen: usize) {
        if let Self::Mla(c) = self {
            c.set_seqlen(seqlen);
        }
    }

    #[cfg(feature = "v100")]
    pub(super) fn finish_decode_graph_step(&mut self) -> Result<()> {
        match self {
            Self::Kda(c) => c.finish_decode_graph_step(),
            Self::Mla(_) => Ok(()),
        }
    }
}

pub enum Glm5NextAttnBlock {
    Kda(Glm5NextKda),
    Mla(Glm5NextMla),
}

#[cfg(feature = "v100")]
#[derive(Clone, Copy)]
pub(super) struct RaggedAttnCtx<'a> {
    pub mla_table: &'a Tensor,
    pub kda_table: &'a Tensor,
    pub byte_offset: usize,
    pub batch: usize,
    pub max_past: usize,
    pub format: Glm5NextKvFormat,
    pub graph: bool,
    pub kda_leapquant: bool,
}

impl Glm5NextAttnBlock {
    pub fn forward(&self, x: &Tensor, cache: &mut Glm5NextLayerCache) -> Result<Tensor> {
        match (self, cache) {
            (Self::Kda(kda), Glm5NextLayerCache::Kda(c)) => kda.forward(x, c),
            (Self::Mla(mla), Glm5NextLayerCache::Mla(c)) => mla.forward(x, c),
            _ => candle_core::bail!("mismatched GLM5-Next attention block and layer cache variant"),
        }
    }

    #[cfg(feature = "v100")]
    pub(super) fn supports_ragged(&self) -> bool {
        match self {
            Self::Kda(kda) => kda.supports_ragged(),
            Self::Mla(mla) => mla.supports_ragged(),
        }
    }

    #[cfg(feature = "v100")]
    pub(super) fn is_mla(&self) -> bool {
        matches!(self, Self::Mla(_))
    }

    #[cfg(feature = "v100")]
    pub(super) fn forward_ragged(&self, x: &Tensor, ctx: RaggedAttnCtx<'_>) -> Result<Tensor> {
        match self {
            Self::Kda(kda) => {
                if ctx.kda_leapquant {
                    kda.forward_ragged_leapquant(x, ctx.kda_table, ctx.byte_offset)
                } else {
                    kda.forward_ragged(x, ctx.kda_table, ctx.byte_offset)
                }
            }
            Self::Mla(mla) => mla.forward_ragged(
                x,
                crate::v100::glm5_mla::RaggedLaunch {
                    table: ctx.mla_table,
                    byte_offset: ctx.byte_offset,
                    batch: ctx.batch,
                    max_past: ctx.max_past,
                    format: ctx.format,
                    graph: ctx.graph,
                    dcp_size: mla.dcp_size,
                    dcp_rank: mla.dcp_rank,
                },
            ),
        }
    }

    #[cfg(feature = "v100")]
    pub(super) fn forward_ragged_partial(
        &self,
        x: &Tensor,
        ctx: RaggedAttnCtx<'_>,
    ) -> Result<Tensor> {
        match self {
            Self::Kda(kda) => {
                if ctx.kda_leapquant {
                    return kda.forward_ragged_leapquant_partial(x, ctx.kda_table, ctx.byte_offset);
                }
                let kernels = kda.v100.as_ref().ok_or_else(|| {
                    candle_core::Error::Msg("GLM5 KDA ragged decode needs the V100 kernels".into())
                })?;
                let (b, s, _) = x.dims3()?;
                if s != 1 || x.dtype() != DType::F16 {
                    candle_core::bail!(
                        "GLM5 KDA ragged decode takes f16 [B, 1, hidden], got {:?} {:?}",
                        x.dtype(),
                        x.dims()
                    );
                }
                let width = kernels.layout().width();
                let proj = kda.project(x)?.reshape((b, width))?.contiguous()?;
                let gated = crate::v100::glm5_kda::decode_ragged(
                    kernels,
                    &proj,
                    ctx.kda_table,
                    ctx.byte_offset,
                )?;
                kda.o_proj
                    .forward(&gated.reshape((b, 1, kda.local_conv_dim))?)
            }
            Self::Mla(mla) => {
                use crate::v100::glm5_mla as kernels;
                let (b, s, hid) = x.dims3()?;
                if b != ctx.batch || s != 1 || !mla.latent_kernels {
                    candle_core::bail!(
                        "GLM5 MLA ragged partial expects [{}, 1, hidden] on V100 kernels, got {:?}",
                        ctx.batch,
                        x.dims()
                    );
                }
                let r = kernels::RaggedLaunch {
                    table: ctx.mla_table,
                    byte_offset: ctx.byte_offset,
                    batch: ctx.batch,
                    max_past: ctx.max_past,
                    format: ctx.format,
                    graph: ctx.graph,
                    dcp_size: mla.dcp_size,
                    dcp_rank: mla.dcp_rank,
                };
                let xs = x.to_dtype(DType::F16)?.reshape((b, hid))?.contiguous()?;
                let xp = mla.x_proj.forward(&xs)?;
                let finished = kernels::finish_ragged(&xp, &mla.finish_weights(), r)?;
                let qp = mla.q_proj.forward(&finished.q_lora)?;
                let q_col = mla.local_heads * mla.qk_nope_head_dim;
                let sel = if r.step().sparse() {
                    Some(kernels::index_select_ragged(
                        &qp,
                        q_col,
                        &finished.w_idx,
                        r,
                    )?)
                } else {
                    None
                };
                let q_abs = mla.absorb(&qp, b)?;
                let v = mla.attend_ragged_and_unabsorb(&q_abs, sel.as_ref(), r)?;
                mla.o_proj
                    .forward(&v)?
                    .reshape((b, 1, hid))?
                    .to_dtype(x.dtype())
            }
        }
    }

    #[cfg(feature = "v100")]
    pub(super) fn forward_decode_partial(
        &self,
        x: &Tensor,
        cache: &mut Glm5NextLayerCache,
    ) -> Result<Option<Tensor>> {
        let (b, s, hid) = x.dims3()?;
        if s != 1 || !x.device().is_cuda() || !crate::v100::enabled() {
            return Ok(None);
        }
        match (self, cache) {
            (Self::Kda(kda), Glm5NextLayerCache::Kda(c)) => {
                use super::tuning::{KdaStateCodec, KdaStep};
                let Some(kernels) = kda.v100.as_ref() else {
                    return Ok(None);
                };
                let lc = kda.local_conv_dim;
                let state = kda.v100_state(c, b, x.device())?;
                let width = kernels.layout().width();
                let proj = kda.project(x)?.reshape((b, width))?.contiguous()?;
                let leapquant_ok = kda.leapquant_supported(b);
                let gated = if kda.state_codec == KdaStateCodec::Leapquant && leapquant_ok {
                    let win = kda.ensure_leapquant_state(c, &state)?;
                    let capturing = matches!(
                        x.device().as_cuda_device()?.cuda_stream().capture_status(),
                        Ok(status)
                            if status
                                != candle_core::cuda::cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
                    );
                    win.decode_step(kernels, &proj, &state, capturing)?
                } else {
                    kda.ensure_f32_state(c, &state)?;
                    match kda.step {
                        KdaStep::Legacy => crate::v100::glm5_kda::decode(kernels, &proj, &state)?,
                        KdaStep::Pinned => {
                            crate::v100::glm5_verify_rows::step(kernels, &proj, &state)?
                        }
                    }
                };
                Ok(Some(
                    kda.o_proj
                        .forward(&gated.reshape((b, 1, lc))?)?
                        .to_dtype(x.dtype())?,
                ))
            }
            (Self::Mla(mla), Glm5NextLayerCache::Mla(c)) => {
                use super::mla::index_plan::{IndexRoute, IndexStep};
                use crate::v100::glm5_mla as kernels;
                if !mla.latent_kernels || c.has_evicted_cold_blocks() {
                    return Ok(None);
                }
                c.wait_pending_restore_event(x.device())?;
                let past = c.seqlen();
                let store = c.latent_store(b, 1, x.device())?;
                // Re-check after latent_store because tier.prepare_step can evict on this step.
                if c.has_evicted_cold_blocks() {
                    return Ok(None);
                }
                let step = kernels::Step {
                    batch: b,
                    tokens: 1,
                    past,
                };
                let xs = x.to_dtype(DType::F16)?.reshape((b, hid))?.contiguous()?;
                let xp = mla.x_proj.forward(&xs)?;
                let finished = kernels::finish(&xp, &mla.finish_weights(), &store, step)?;
                let qp = mla.q_proj.forward(&finished.q_lora)?;
                let q_col = mla.local_heads * mla.qk_nope_head_dim;
                let route = mla.index.route(IndexStep {
                    batch: b,
                    tokens: 1,
                    past,
                    verify: false,
                });
                let (q_abs, sel) = match route {
                    IndexRoute::Dense => (mla.absorb(&qp, b)?, None),
                    IndexRoute::Replicated if b == 1 => {
                        let (qa, s_idx) = kernels::absorb_select(
                            &qp,
                            q_col,
                            &finished.w_idx,
                            &mla.attn_k_b,
                            &store,
                            step,
                        )?;
                        (qa, Some(s_idx))
                    }
                    IndexRoute::Replicated => {
                        let s_idx =
                            kernels::index_select(&qp, q_col, &finished.w_idx, &store, step)?;
                        (mla.absorb(&qp, b)?, Some(s_idx))
                    }
                    IndexRoute::RowShares(shares) => {
                        let (front, back) = shares.halves_of_rank(mla.index.rank);
                        let share = kernels::RowShare {
                            front,
                            back,
                            half: shares.half(),
                        };
                        let local = kernels::index_select_rows(
                            &qp,
                            q_col,
                            &finished.w_idx,
                            &store,
                            step,
                            share,
                        )?;
                        let gathered = mla.index_gather.all_gather(&local)?;
                        let s_idx = kernels::unfold_row_shares(
                            &gathered,
                            b,
                            shares.half(),
                            shares.world(),
                        )?;
                        (mla.absorb(&qp, b)?, Some(s_idx))
                    }
                    IndexRoute::PoolShards(shards) => {
                        let (qa, s_idx) = mla.decode_pool_shard_select(
                            &qp,
                            q_col,
                            &finished.w_idx,
                            &store,
                            step,
                            shards,
                        )?;
                        (qa, Some(s_idx))
                    }
                };
                let v = mla.attend_and_unabsorb(&q_abs, &store, None, sel.as_ref(), step)?;
                let out = mla
                    .o_proj
                    .forward(&v)?
                    .reshape((b, 1, hid))?
                    .to_dtype(x.dtype())?;
                c.advance(1)?;
                Ok(Some(out))
            }
            _ => candle_core::bail!("mismatched GLM5-Next attention block and layer cache variant"),
        }
    }
}

pub enum Glm5NextFfnBlock {
    Dense(Glm5NextDenseMlp),
    Moe(Glm5NextMoe),
    MoeNvfp4(Glm5NextMoeNvfp4),
}

impl Glm5NextFfnBlock {
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Dense(mlp) => mlp.forward(x),
            Self::Moe(moe) => moe.forward(x),
            Self::MoeNvfp4(moe) => moe.forward(x),
        }
    }

    pub fn forward_partial(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Dense(mlp) => mlp.forward_partial(x),
            Self::Moe(moe) => moe.forward_partial(x),
            Self::MoeNvfp4(moe) => moe.forward_partial(x),
        }
    }
}

#[cfg(feature = "v100")]
#[derive(Clone, Copy)]
pub(super) struct ShardedPassCtx<'a> {
    pub shard: &'a super::model::MhcIslandShard,
    pub range: super::model::MhcRowRange,
    pub batch: usize,
    pub seq_len: usize,
    pub hidden: usize,
    pub act_dtype: DType,
    pub probe: Option<&'a super::prefill_probe::PassProbe>,
}

#[cfg(feature = "v100")]
fn shard_narrow_rows(
    t: &Tensor,
    range: super::model::MhcRowRange,
    hidden: usize,
) -> Result<Tensor> {
    t.reshape((range.total_rows, hidden))?
        .narrow(0, range.start, range.len)?
        .reshape((1, range.len, hidden))?
        .contiguous()
}

#[derive(Clone, Default)]
pub(super) struct HierarchicalLayerCtx {
    pub island_comm: Option<Arc<Comm>>,
    #[cfg(feature = "v100")]
    pub dcp_comm: Option<Arc<crate::v100::glm5_mla::DcpPairComm>>,
    pub hybrid_ep2_moe: bool,
    pub attn_island_tp4: bool,
}

pub struct Glm5NextDecoderLayer {
    pub(super) hc_attn: Glm5NextHc,
    pub(super) input_layernorm: Tensor,
    pub(super) attn: Glm5NextAttnBlock,
    pub(super) hc_ffn: Glm5NextHc,
    pub(super) post_attention_layernorm: Tensor,
    pub(super) ffn: Glm5NextFfnBlock,
    #[cfg(feature = "v100")]
    pub(super) attn_mhc_ar: Option<Arc<crate::v100::glm5_next_mhc::MhcFusedComm>>,
    #[cfg(feature = "v100")]
    pub(super) ffn_mhc_ar: Option<Arc<crate::v100::glm5_next_mhc::MhcFusedComm>>,
}

impl Glm5NextDecoderLayer {
    // Hands the layer's MLA block the observer of its passes; a KDA layer has nothing to report.
    pub(super) fn set_mla_probe(&mut self, probe: Arc<dyn super::mla::probe::MlaProbe>) {
        if let Glm5NextAttnBlock::Mla(mla) = &mut self.attn {
            mla.set_probe(Some(probe));
        }
    }

    pub fn load(
        vb: ShardedVarBuilder,
        cfg: &Glm5NextConfig,
        layer_idx: usize,
        comm: &Arc<Comm>,
    ) -> Result<Self> {
        Self::load_with_experts(vb, cfg, layer_idx, comm, &Glm5NextRoutedExperts::Stacked)
    }

    pub fn load_with_experts(
        vb: ShardedVarBuilder,
        cfg: &Glm5NextConfig,
        layer_idx: usize,
        comm: &Arc<Comm>,
        experts: &Glm5NextRoutedExperts,
    ) -> Result<Self> {
        Self::load_rank_with_experts(vb, cfg, layer_idx, comm, experts, Glm5NextTpRank::of(comm))
    }

    /// The layer as rank `tp` holds it; `comm` only reduces, so one rank of a wider split loads on a single device.
    pub fn load_rank_with_experts(
        vb: ShardedVarBuilder,
        cfg: &Glm5NextConfig,
        layer_idx: usize,
        comm: &Arc<Comm>,
        experts: &Glm5NextRoutedExperts,
        tp: Glm5NextTpRank,
    ) -> Result<Self> {
        Self::load_rank_hierarchical(
            vb,
            cfg,
            layer_idx,
            comm,
            experts,
            tp,
            &HierarchicalLayerCtx::default(),
        )
    }

    pub(super) fn load_rank_hierarchical(
        vb: ShardedVarBuilder,
        cfg: &Glm5NextConfig,
        layer_idx: usize,
        comm: &Arc<Comm>,
        experts: &Glm5NextRoutedExperts,
        tp: Glm5NextTpRank,
        htp: &HierarchicalLayerCtx,
    ) -> Result<Self> {
        let h = cfg.hidden_size;
        let hc_attn = Glm5NextHc::load(vb.pp("hc_attn"), cfg)?;
        let input_layernorm = vb
            .pp("input_layernorm")
            .get_with_hints_dtype((h,), "weight", Shard::default(), DType::F32)?
            .reshape((1, 1, h))?;

        let (attn, attn_comm) = match cfg.layer_type(layer_idx) {
            Glm5NextLayerType::LinearAttention => {
                if let (true, Some(ic)) = (htp.attn_island_tp4, &htp.island_comm) {
                    (
                        Glm5NextAttnBlock::Kda(Glm5NextKda::load_rank(
                            vb.pp("linear_attn"),
                            cfg,
                            ic,
                            Glm5NextTpRank::of(ic),
                        )?),
                        ic,
                    )
                } else {
                    (
                        Glm5NextAttnBlock::Kda(Glm5NextKda::load_rank(
                            vb.pp("linear_attn"),
                            cfg,
                            comm,
                            tp,
                        )?),
                        comm,
                    )
                }
            }
            Glm5NextLayerType::MlaAttention => {
                #[cfg(feature = "v100")]
                if let (Some(ic), Some(dcp)) = (&htp.island_comm, &htp.dcp_comm) {
                    (
                        Glm5NextAttnBlock::Mla(Glm5NextMla::load_hierarchical(
                            vb.pp("self_attn"),
                            cfg,
                            ic,
                            Arc::clone(dcp),
                        )?),
                        ic,
                    )
                } else if let (true, Some(ic)) = (htp.attn_island_tp4, &htp.island_comm) {
                    (
                        Glm5NextAttnBlock::Mla(Glm5NextMla::load_rank(
                            vb.pp("self_attn"),
                            cfg,
                            ic,
                            Glm5NextTpRank::of(ic),
                        )?),
                        ic,
                    )
                } else {
                    (
                        Glm5NextAttnBlock::Mla(Glm5NextMla::load_rank(
                            vb.pp("self_attn"),
                            cfg,
                            comm,
                            tp,
                        )?),
                        comm,
                    )
                }
                #[cfg(not(feature = "v100"))]
                if let (true, Some(ic)) = (htp.attn_island_tp4, &htp.island_comm) {
                    (
                        Glm5NextAttnBlock::Mla(Glm5NextMla::load_rank(
                            vb.pp("self_attn"),
                            cfg,
                            ic,
                            Glm5NextTpRank::of(ic),
                        )?),
                        ic,
                    )
                } else {
                    (
                        Glm5NextAttnBlock::Mla(Glm5NextMla::load_rank(
                            vb.pp("self_attn"),
                            cfg,
                            comm,
                            tp,
                        )?),
                        comm,
                    )
                }
            }
        };
        #[cfg(not(feature = "v100"))]
        let _ = attn_comm;

        let hc_ffn = Glm5NextHc::load(vb.pp("hc_ffn"), cfg)?;
        let post_attention_layernorm = vb
            .pp("post_attention_layernorm")
            .get_with_hints_dtype((h,), "weight", Shard::default(), DType::F32)?
            .reshape((1, 1, h))?;

        let use_hybrid_ep2 =
            htp.hybrid_ep2_moe && tp.world_size == 8 && cfg.n_routed_experts.is_multiple_of(2);
        let ffn = match (cfg.is_moe_layer(layer_idx), experts) {
            (false, _) => {
                Glm5NextFfnBlock::Dense(Glm5NextDenseMlp::load_rank(vb.pp("mlp"), cfg, comm, tp)?)
            }
            (true, Glm5NextRoutedExperts::Stacked) => {
                Glm5NextFfnBlock::Moe(Glm5NextMoe::load(vb.pp("mlp"), cfg, comm)?)
            }
            (true, Glm5NextRoutedExperts::ModelOptNvfp4(quant)) => {
                let moe = if use_hybrid_ep2 {
                    Glm5NextMoeNvfp4::load_hybrid_ep2(vb.pp("mlp"), cfg, comm, quant, tp)?
                } else {
                    Glm5NextMoeNvfp4::load_rank(vb.pp("mlp"), cfg, comm, quant, tp)?
                };
                Glm5NextFfnBlock::MoeNvfp4(moe)
            }
            (true, Glm5NextRoutedExperts::ModelOptNvfp4Direct { quant, loader }) => {
                let moe = if use_hybrid_ep2 {
                    Glm5NextMoeNvfp4::load_hybrid_ep2_with(
                        vb.pp("mlp"),
                        cfg,
                        comm,
                        quant,
                        tp,
                        Some(loader),
                    )?
                } else {
                    Glm5NextMoeNvfp4::load_rank_with(
                        vb.pp("mlp"),
                        cfg,
                        comm,
                        quant,
                        tp,
                        Some(loader),
                    )?
                };
                Glm5NextFfnBlock::MoeNvfp4(moe)
            }
        };

        #[cfg(feature = "v100")]
        let attn_mhc_ar =
            crate::v100::glm5_next_mhc::MhcFusedComm::for_comm(attn_comm, vb.device())?;
        #[cfg(feature = "v100")]
        let ffn_mhc_ar = crate::v100::glm5_next_mhc::MhcFusedComm::for_comm(comm, vb.device())?;

        Ok(Self {
            hc_attn,
            input_layernorm,
            attn,
            hc_ffn,
            post_attention_layernorm,
            ffn,
            #[cfg(feature = "v100")]
            attn_mhc_ar,
            #[cfg(feature = "v100")]
            ffn_mhc_ar,
        })
    }

    #[cfg(feature = "v100")]
    pub(super) fn mhc_ar(&self) -> Option<&crate::v100::glm5_next_mhc::MhcFusedComm> {
        self.ffn_mhc_ar.as_deref()
    }

    #[cfg(feature = "v100")]
    pub(super) fn can_fuse_attn_mhc_ar(&self, streams: &Tensor, act_dtype: DType) -> bool {
        let Some(attn_ar) = self.attn_mhc_ar.as_deref() else {
            return false;
        };
        let Ok((b, s, n, hidden)) = streams.dims4() else {
            return false;
        };
        streams.is_contiguous()
            && n == crate::v100::glm5_next_mhc::HC_STREAMS
            && crate::v100::glm5_next_mhc::hc_fused_supported(streams)
            && attn_ar.admits(b * s, hidden, act_dtype)
    }

    #[cfg(feature = "v100")]
    pub(super) fn can_fuse_ffn_mhc_ar(&self, rows: usize, hidden: usize, act_dtype: DType) -> bool {
        self.ffn_mhc_ar
            .as_deref()
            .is_some_and(|ffn_ar| ffn_ar.admits(rows, hidden, act_dtype))
    }

    #[cfg(feature = "v100")]
    pub(super) fn can_fuse_mhc_ar(&self, streams: &Tensor, act_dtype: DType) -> bool {
        self.can_fuse_attn_mhc_ar(streams, act_dtype)
    }

    #[cfg(feature = "v100")]
    pub(super) fn finish_after_attn_partial(
        &self,
        streams: &Tensor,
        attn_partial: &Tensor,
        attn_state: &Glm5NextHcState,
        act_dtype: DType,
        next: Option<&Self>,
    ) -> Result<(Tensor, Option<Glm5NextLayerEntry>)> {
        use crate::v100::glm5_next_mhc::{
            hc_combine_in_place_ar, hc_fused_ar, hc_fused_in_place_ar, HcFusedCtx, HcFusedInPlace,
            HcStep,
        };
        let (b, s, n, hidden) = streams.dims4()?;
        let attn_ar = self.attn_mhc_ar.as_deref();
        let mid = hc_fused_ar(
            &HcFusedCtx {
                h: streams,
                step: Some(HcStep {
                    sub_out: attn_partial,
                    prev_state: &attn_state.packed_state,
                }),
                params: self.hc_ffn.params(),
                norm_w: &self.post_attention_layernorm,
                norm_eps: self.hc_ffn.norm_eps(),
                x_dtype: act_dtype,
            },
            attn_ar,
        )?;
        let streams_mid = mid.h_new.ok_or_else(|| {
            candle_core::Error::Msg("fused mHC boundary returned no streams".into())
        })?;
        let ffn_state = Glm5NextHcState::from_packed(mid.state, n)?;
        if self.can_fuse_ffn_mhc_ar(b * s, hidden, act_dtype) {
            let ffn_ar = self.ffn_mhc_ar.as_deref();
            let ffn_partial = self.ffn.forward_partial(&mid.x)?;
            let Some(next) = next else {
                let out_streams = hc_combine_in_place_ar(
                    streams_mid,
                    &ffn_partial,
                    &ffn_state.packed_state,
                    n,
                    ffn_ar,
                )?;
                return Ok((out_streams, None));
            };
            let (out_streams, next_packed, x) = hc_fused_in_place_ar(
                HcFusedInPlace {
                    h: streams_mid,
                    sub_out: &ffn_partial,
                    prev_state: ffn_state.packed_state,
                    params: next.hc_attn.params(),
                    norm_w: &next.input_layernorm,
                    norm_eps: next.hc_attn.norm_eps(),
                    x_dtype: act_dtype,
                },
                ffn_ar,
            )?;
            let state = Glm5NextHcState::from_packed(next_packed, n)?;
            return Ok((out_streams, Some(Glm5NextLayerEntry { x, state })));
        }
        // Strict-IOMMU world=8 has no FFN fused AR, so keep 4-GPU attn fusion and fall back cleanly on FFN.
        let ffn_out = self.ffn.forward(&mid.x)?;
        let Some(next) = next else {
            let out_streams = self
                .hc_ffn
                .combine_in_place(streams_mid, &ffn_out, &ffn_state)?;
            return Ok((out_streams, None));
        };
        let (out_streams, x, state) = self.hc_ffn.combine_and_pre_collapse_in_place(
            streams_mid,
            &ffn_out,
            ffn_state,
            Glm5NextBoundaryTarget {
                next_hc: &next.hc_attn,
                next_norm_weight: &next.input_layernorm,
                out_dtype: act_dtype,
            },
        )?;
        Ok((out_streams, Some(Glm5NextLayerEntry { x, state })))
    }

    pub fn forward(
        &self,
        streams: &Tensor,
        cache: &mut Glm5NextLayerCache,
        act_dtype: DType,
    ) -> Result<Tensor> {
        let entry = self.enter(streams, act_dtype)?;
        Ok(self
            .forward_entered(streams, entry, cache, act_dtype, None)?
            .0)
    }

    /// The hc_attn collapse that opens the layer; [`Self::forward_entered`] hands the next layer's entry over instead.
    pub fn enter(&self, streams: &Tensor, act_dtype: DType) -> Result<Glm5NextLayerEntry> {
        let (x, state) = self
            .hc_attn
            .pre_collapse(streams, &self.input_layernorm, act_dtype)?;
        Ok(Glm5NextLayerEntry { x, state })
    }

    /// The layer from its entry; with `next` its last combine is fused with `next`'s collapse, whose entry comes back.
    pub fn forward_entered(
        &self,
        streams: &Tensor,
        entry: Glm5NextLayerEntry,
        cache: &mut Glm5NextLayerCache,
        act_dtype: DType,
        next: Option<&Self>,
    ) -> Result<(Tensor, Option<Glm5NextLayerEntry>)> {
        #[cfg(feature = "v100")]
        if self.can_fuse_mhc_ar(streams, act_dtype) {
            if let Some(attn_partial) = self.attn.forward_decode_partial(&entry.x, cache)? {
                return self.finish_after_attn_partial(
                    streams,
                    &attn_partial,
                    &entry.state,
                    act_dtype,
                    next,
                );
            }
        }
        let attn_out = self.attn.forward(&entry.x, cache)?;
        let (streams_mid, ffn_in, ffn_state) = self.hc_attn.combine_and_pre_collapse(
            streams,
            &attn_out,
            &entry.state,
            Glm5NextBoundaryTarget {
                next_hc: &self.hc_ffn,
                next_norm_weight: &self.post_attention_layernorm,
                out_dtype: act_dtype,
            },
        )?;
        let ffn_out = self.ffn.forward(&ffn_in)?;
        let Some(next) = next else {
            let streams = self
                .hc_ffn
                .combine_in_place(streams_mid, &ffn_out, &ffn_state)?;
            return Ok((streams, None));
        };
        let (streams, x, state) = self.hc_ffn.combine_and_pre_collapse_in_place(
            streams_mid,
            &ffn_out,
            ffn_state,
            Glm5NextBoundaryTarget {
                next_hc: &next.hc_attn,
                next_norm_weight: &next.input_layernorm,
                out_dtype: act_dtype,
            },
        )?;
        Ok((streams, Some(Glm5NextLayerEntry { x, state })))
    }

    #[cfg(feature = "v100")]
    pub(super) fn enter_sharded(
        &self,
        streams_local: &Tensor,
        ctx: ShardedPassCtx<'_>,
    ) -> Result<Glm5NextLayerEntry> {
        let (x_local, state) =
            self.hc_attn
                .pre_collapse(streams_local, &self.input_layernorm, ctx.act_dtype)?;
        let x = ctx
            .shard
            .gather_transient_rows(&x_local.reshape((ctx.range.len, ctx.hidden))?, ctx.range)?
            .reshape((ctx.batch, ctx.seq_len, ctx.hidden))?;
        Ok(Glm5NextLayerEntry { x, state })
    }

    #[cfg(feature = "v100")]
    pub(super) fn forward_entered_sharded(
        &self,
        streams_local: Tensor,
        entry: Glm5NextLayerEntry,
        cache: &mut Glm5NextLayerCache,
        next: Option<&Self>,
        ctx: ShardedPassCtx<'_>,
    ) -> Result<(Tensor, Option<Glm5NextLayerEntry>)> {
        use crate::v100::comm_overlap::{CommOverlapRsGuard, RsSlice};

        let Glm5NextLayerEntry {
            x: attn_x,
            state: attn_state,
        } = entry;
        let rs_slice = RsSlice {
            total_rows: ctx.range.total_rows,
            row_start: ctx.range.start,
            row_len: ctx.range.len,
        };
        let guard = CommOverlapRsGuard::enter(rs_slice);
        let (out, kda_rs) = match (&self.attn, cache) {
            (Glm5NextAttnBlock::Kda(kda), Glm5NextLayerCache::Kda(c)) => {
                kda.forward_sharded(&attn_x, c, ctx.range)?
            }
            (_, cache) => (self.attn.forward(&attn_x, cache)?, false),
        };
        let took_rs = kda_rs || guard.took_rs();
        drop(guard);
        let attn_local = if took_rs {
            out.reshape((1, ctx.range.len, ctx.hidden))?
        } else {
            shard_narrow_rows(&out, ctx.range, ctx.hidden)?
        };
        drop(attn_x);
        if let Some(probe) = ctx.probe {
            probe.mark(match self.attn {
                Glm5NextAttnBlock::Kda(_) => super::prefill_probe::Phase::Kda,
                Glm5NextAttnBlock::Mla(_) => super::prefill_probe::Phase::Mla,
            });
        }

        let (streams_mid, ffn_in, ffn_state) = if let Some(ptr) = ctx
            .shard
            .stripe_local_ptr_for(ctx.range, ctx.hidden, ctx.act_dtype)
            .filter(|_| {
                self.hc_attn
                    .supports_in_place_into_raw(&streams_local, ctx.act_dtype)
            }) {
            let (sm, st) = unsafe {
                self.hc_attn.combine_and_pre_collapse_in_place_into_raw(
                    streams_local,
                    &attn_local,
                    attn_state,
                    Glm5NextBoundaryTarget {
                        next_hc: &self.hc_ffn,
                        next_norm_weight: &self.post_attention_layernorm,
                        out_dtype: ctx.act_dtype,
                    },
                    ptr,
                )?
            };
            let ffn_in = ctx
                .shard
                .gather_transient_from_stripe_local(ctx.range, ctx.hidden, sm.device())?
                .reshape((ctx.batch, ctx.seq_len, ctx.hidden))?;
            (sm, ffn_in, st)
        } else {
            let (sm, ffn_in_local, st) = self.hc_attn.combine_and_pre_collapse_in_place(
                streams_local,
                &attn_local,
                attn_state,
                Glm5NextBoundaryTarget {
                    next_hc: &self.hc_ffn,
                    next_norm_weight: &self.post_attention_layernorm,
                    out_dtype: ctx.act_dtype,
                },
            )?;
            let ffn_in = ctx
                .shard
                .gather_transient_rows(
                    &ffn_in_local.reshape((ctx.range.len, ctx.hidden))?,
                    ctx.range,
                )?
                .reshape((ctx.batch, ctx.seq_len, ctx.hidden))?;
            (sm, ffn_in, st)
        };
        if let Some(probe) = ctx.probe {
            probe.mark(super::prefill_probe::Phase::Mix);
        }

        let use_ffn_rs = matches!(
            self.ffn,
            Glm5NextFfnBlock::Dense(_) | Glm5NextFfnBlock::MoeNvfp4(_)
        );
        let ffn_local = if use_ffn_rs {
            let guard = CommOverlapRsGuard::enter(rs_slice);
            let out = self.ffn.forward(&ffn_in)?;
            let took_rs = guard.took_rs();
            drop(guard);
            if took_rs {
                out.reshape((1, ctx.range.len, ctx.hidden))?
            } else {
                shard_narrow_rows(&out, ctx.range, ctx.hidden)?
            }
        } else {
            let out = self.ffn.forward(&ffn_in)?;
            shard_narrow_rows(&out, ctx.range, ctx.hidden)?
        };
        drop(ffn_in);
        if let Some(probe) = ctx.probe {
            probe.mark(match self.ffn {
                Glm5NextFfnBlock::Dense(_) => super::prefill_probe::Phase::Dense,
                Glm5NextFfnBlock::Moe(_) | Glm5NextFfnBlock::MoeNvfp4(_) => {
                    super::prefill_probe::Phase::Moe
                }
            });
        }

        let Some(next) = next else {
            let streams = self
                .hc_ffn
                .combine_in_place(streams_mid, &ffn_local, &ffn_state)?;
            if let Some(probe) = ctx.probe {
                probe.mark(super::prefill_probe::Phase::Mix);
            }
            return Ok((streams, None));
        };
        let (streams, x, state) = if let Some(ptr) = ctx
            .shard
            .stripe_local_ptr_for(ctx.range, ctx.hidden, ctx.act_dtype)
            .filter(|_| {
                self.hc_ffn
                    .supports_in_place_into_raw(&streams_mid, ctx.act_dtype)
            }) {
            let (s_out, st) = unsafe {
                self.hc_ffn.combine_and_pre_collapse_in_place_into_raw(
                    streams_mid,
                    &ffn_local,
                    ffn_state,
                    Glm5NextBoundaryTarget {
                        next_hc: &next.hc_attn,
                        next_norm_weight: &next.input_layernorm,
                        out_dtype: ctx.act_dtype,
                    },
                    ptr,
                )?
            };
            let x = ctx
                .shard
                .gather_transient_from_stripe_local(ctx.range, ctx.hidden, s_out.device())?
                .reshape((ctx.batch, ctx.seq_len, ctx.hidden))?;
            (s_out, x, st)
        } else {
            let (s_out, x_local, st) = self.hc_ffn.combine_and_pre_collapse_in_place(
                streams_mid,
                &ffn_local,
                ffn_state,
                Glm5NextBoundaryTarget {
                    next_hc: &next.hc_attn,
                    next_norm_weight: &next.input_layernorm,
                    out_dtype: ctx.act_dtype,
                },
            )?;
            let x = ctx
                .shard
                .gather_transient_rows(&x_local.reshape((ctx.range.len, ctx.hidden))?, ctx.range)?
                .reshape((ctx.batch, ctx.seq_len, ctx.hidden))?;
            (s_out, x, st)
        };
        if let Some(probe) = ctx.probe {
            probe.mark(super::prefill_probe::Phase::Mix);
        }
        Ok((streams, Some(Glm5NextLayerEntry { x, state })))
    }

    #[cfg(feature = "v100")]
    pub(super) fn supports_ragged(&self) -> bool {
        self.attn.supports_ragged()
    }

    #[cfg(feature = "v100")]
    pub(super) fn is_mla(&self) -> bool {
        self.attn.is_mla()
    }

    #[cfg(feature = "v100")]
    pub(super) fn ragged_mla_row(
        &self,
        cache: &mut Glm5NextLayerCache,
        device: &Device,
    ) -> Result<crate::v100::glm5_mla::RaggedMlaRow> {
        match (&self.attn, cache) {
            (Glm5NextAttnBlock::Mla(_), Glm5NextLayerCache::Mla(c)) => c.ragged_row(device),
            _ => candle_core::bail!("expected MLA layer and cache for ragged MLA row"),
        }
    }

    #[cfg(feature = "v100")]
    pub(super) fn ragged_kda_row(
        &self,
        cache: &mut Glm5NextLayerCache,
        device: &Device,
    ) -> Result<crate::v100::glm5_kda::RaggedKdaRow> {
        match (&self.attn, cache) {
            (Glm5NextAttnBlock::Kda(kda), Glm5NextLayerCache::Kda(c)) => kda.ragged_row(c, device),
            _ => candle_core::bail!("expected KDA layer and cache for ragged KDA row"),
        }
    }

    #[cfg(feature = "v100")]
    pub(super) fn uses_leapquant_ragged(&self, batch: usize) -> bool {
        match &self.attn {
            Glm5NextAttnBlock::Kda(kda) => kda.uses_leapquant_ragged(batch),
            Glm5NextAttnBlock::Mla(_) => false,
        }
    }

    #[cfg(feature = "v100")]
    pub(super) fn ragged_kda_leapquant_row(
        &self,
        cache: &mut Glm5NextLayerCache,
        device: &Device,
    ) -> Result<crate::v100::glm5_kda_leapquant::RaggedLeapQuantKdaRow> {
        match (&self.attn, cache) {
            (Glm5NextAttnBlock::Kda(kda), Glm5NextLayerCache::Kda(c)) => {
                kda.ragged_leapquant_row(c, device)
            }
            _ => candle_core::bail!("expected KDA layer and cache for ragged leapquant KDA row"),
        }
    }

    #[cfg(feature = "v100")]
    pub(super) fn ensure_slot_buffers(
        &self,
        cache: &mut Glm5NextLayerCache,
        device: &Device,
    ) -> Result<()> {
        if let (Glm5NextAttnBlock::Kda(kda), Glm5NextLayerCache::Kda(c)) = (&self.attn, cache) {
            kda.ensure_slot_buffers(c, device)?;
        }
        Ok(())
    }

    #[cfg(feature = "v100")]
    pub(super) fn prepare_single_graph_cache(
        &self,
        cache: &mut Glm5NextLayerCache,
        batch: usize,
        device: &Device,
    ) -> Result<()> {
        if let (Glm5NextAttnBlock::Kda(kda), Glm5NextLayerCache::Kda(c)) = (&self.attn, cache) {
            kda.prepare_single_graph_cache(c, batch, device)?;
        }
        Ok(())
    }

    #[cfg(feature = "v100")]
    pub(super) fn prepare_verify_graph_cache(
        &self,
        cache: &mut Glm5NextLayerCache,
        device: &Device,
    ) -> Result<()> {
        match (&self.attn, cache) {
            (Glm5NextAttnBlock::Kda(kda), Glm5NextLayerCache::Kda(c)) => {
                kda.prepare_verify_graph_cache(c, device)?;
            }
            (Glm5NextAttnBlock::Mla(_), Glm5NextLayerCache::Mla(c)) => {
                c.wait_pending_restore_event(device)?;
            }
            _ => {}
        }
        Ok(())
    }

    #[cfg(feature = "v100")]
    pub(super) fn forward_entered_ragged(
        &self,
        streams: &Tensor,
        entry: Glm5NextLayerEntry,
        ctx: RaggedAttnCtx<'_>,
        act_dtype: DType,
        next: Option<&Self>,
    ) -> Result<(Tensor, Option<Glm5NextLayerEntry>)> {
        if self.can_fuse_mhc_ar(streams, act_dtype) {
            let attn_partial = self.attn.forward_ragged_partial(&entry.x, ctx)?;
            return self.finish_after_attn_partial(
                streams,
                &attn_partial,
                &entry.state,
                act_dtype,
                next,
            );
        }
        let attn_out = self.attn.forward_ragged(&entry.x, ctx)?;
        let (streams_mid, ffn_in, ffn_state) = self.hc_attn.combine_and_pre_collapse(
            streams,
            &attn_out,
            &entry.state,
            Glm5NextBoundaryTarget {
                next_hc: &self.hc_ffn,
                next_norm_weight: &self.post_attention_layernorm,
                out_dtype: act_dtype,
            },
        )?;
        let ffn_out = self.ffn.forward(&ffn_in)?;
        let Some(next) = next else {
            let streams = self
                .hc_ffn
                .combine_in_place(streams_mid, &ffn_out, &ffn_state)?;
            return Ok((streams, None));
        };
        let (streams, x, state) = self.hc_ffn.combine_and_pre_collapse_in_place(
            streams_mid,
            &ffn_out,
            ffn_state,
            Glm5NextBoundaryTarget {
                next_hc: &next.hc_attn,
                next_norm_weight: &next.input_layernorm,
                out_dtype: act_dtype,
            },
        )?;
        Ok((streams, Some(Glm5NextLayerEntry { x, state })))
    }
}

/// A layer's attention input, the hc_attn collapse of its streams, and that boundary's state.
pub struct Glm5NextLayerEntry {
    pub x: Tensor,
    pub state: Glm5NextHcState,
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    #[test]
    fn clamped_swiglu_clamps_gate_upper_and_up_both_sides() -> Result<()> {
        let dev = Device::Cpu;
        let gate = Tensor::from_vec(vec![-20.0f32, 0.0, 20.0], (1, 3), &dev)?;
        let up = Tensor::from_vec(vec![-25.0f32, 2.0, 25.0], (1, 3), &dev)?;
        let out = clamped_swiglu(&gate, &up, 10.0)?.to_vec2::<f32>()?;

        let expected_0 = (-20.0f32 / (1.0 + 20.0f32.exp())) * (-10.0f32);
        let expected_1 = 0.0f32;
        let expected_2 = (10.0f32 / (1.0 + (-10.0f32).exp())) * 10.0f32;

        assert!((out[0][0] - expected_0).abs() < 1e-5);
        assert!((out[0][1] - expected_1).abs() < 1e-5);
        assert!((out[0][2] - expected_2).abs() < 1e-4);
        Ok(())
    }

    #[test]
    fn moe_layer_routes_top_k_with_bias_and_adds_shared_expert() -> Result<()> {
        let dev = Device::Cpu;
        let cfg = Glm5NextConfig {
            vocab_size: 32,
            hidden_size: 8,
            intermediate_size: 16,
            moe_intermediate_size: 4,
            num_hidden_layers: 2,
            nextn_predict_layers: 0,
            num_attention_heads: 2,
            n_shared_experts: 1,
            n_routed_experts: 8,
            routed_scaling_factor: 2.5,
            num_experts_per_tok: 8,
            first_k_dense_replace: 1,
            norm_topk_prob: true,
            rms_norm_eps: 1e-5,
            layer_norm_eps: 1e-6,
            q_lora_rank: 4,
            kv_lora_rank: 4,
            qk_nope_head_dim: 4,
            qk_rope_head_dim: 0,
            v_head_dim: 4,
            index_n_heads: 2,
            index_head_dim: 4,
            index_topk: 4,
            kpool_size: 4,
            linear_num_heads: 2,
            linear_head_dim: 4,
            linear_conv_kernel_dim: 4,
            kda_gate_lower_bound: -5.0,
            mhc_expansion_rate: 4,
            mhc_sinkhorn_iters: 20,
            mhc_norm_eps: 1e-6,
            swiglu_limit: 10.0,
            shared_swiglu_limit: 10.0,
            max_position_embeddings: 64,
            tie_word_embeddings: false,
            layer_types: vec![
                Glm5NextLayerType::LinearAttention,
                Glm5NextLayerType::MlaAttention,
            ],
        };

        let mut tensors = HashMap::new();
        tensors.insert(
            "gate.weight".to_string(),
            Tensor::randn(0f32, 0.1, (8, 8), &dev)?,
        );
        tensors.insert(
            "gate.e_score_correction_bias".to_string(),
            Tensor::zeros((8,), DType::F32, &dev)?,
        );
        tensors.insert(
            "shared_experts.gate_proj.weight".to_string(),
            Tensor::randn(0f32, 0.1, (4, 8), &dev)?,
        );
        tensors.insert(
            "shared_experts.up_proj.weight".to_string(),
            Tensor::randn(0f32, 0.1, (4, 8), &dev)?,
        );
        tensors.insert(
            "shared_experts.down_proj.weight".to_string(),
            Tensor::randn(0f32, 0.1, (8, 4), &dev)?,
        );
        tensors.insert(
            "experts.gate_exps.weight".to_string(),
            Tensor::randn(0f32, 0.1, (8, 4, 8), &dev)?,
        );
        tensors.insert(
            "experts.up_exps.weight".to_string(),
            Tensor::randn(0f32, 0.1, (8, 4, 8), &dev)?,
        );
        tensors.insert(
            "experts.down_exps.weight".to_string(),
            Tensor::randn(0f32, 0.1, (8, 8, 4), &dev)?,
        );

        let vb = mistralrs_quant::ShardedSafeTensors::wrap(tensors, DType::F32, dev.clone());
        let comm = Arc::new(Comm::from_device(mistralrs_quant::Id::new(), &dev, 0, 1)?);
        let moe = Glm5NextMoe::load(vb, &cfg, &comm)?;
        let x = Tensor::randn(0f32, 0.5, (1, 2, 8), &dev)?;
        let out = moe.forward(&x)?;
        assert_eq!(out.dims(), &[1, 2, 8]);
        Ok(())
    }
}
