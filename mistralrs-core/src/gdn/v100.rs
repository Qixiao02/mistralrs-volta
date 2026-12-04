//! Head-sharded GDN weights for tensor parallelism: each rank keeps whole key/value heads with their conv
//! channels, so the recurrence and its state stay rank-local and only out_proj's row split is summed.

use std::ops::Range;
use std::sync::{atomic::AtomicUsize, Arc, OnceLock};

use candle_core::{DType, Device, Result, Tensor};
use mistralrs_quant::{
    Comm, DistributedKind, IsqPlanParams, IsqRequest, IsqType, QuantMethod, QuantMethodConfig,
    QuantizeOntoGuard, QuantizedSerde, RowParallelLayer, Shard, ShardedVarBuilder, V100W8Linear,
};

use crate::ops::MergedDenseProjection;

use super::config::{GdnDims, GdnHeadShard, GdnVHeadLayout};
use super::norm::RmsNormGated;
use super::projection::GdnInputProjection;
use super::weights::{
    load_split_input_shard, quantized_split_inputs_support_row_shards,
    split_inputs_are_unquantized, GdnInputProjectionKind, GdnWeightLoadCtx, GdnWeights,
};

const GDN_QUANT_TP_ENV: &str = "MISTRALRS_V100_GDN_QUANT_TP";
const W8_VEC_HALVES: usize = 8;

fn quant_tp_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| match std::env::var(GDN_QUANT_TP_ENV).ok().as_deref() {
        Some("0") | Some("false") | Some("off") => false,
        Some("1") | Some("true") | Some("on") => true,
        _ => crate::v100::enabled(),
    })
}

/// Thin wrapper over `RowParallelLayer` so `out_proj` exposes its rank-local `V100W8Linear` for fused AR-combine.
#[derive(Debug)]
struct V100W8RowParallel {
    inner: Arc<dyn QuantMethod>,
    w8: Arc<V100W8Linear>,
}

impl V100W8RowParallel {
    fn new(w8: Arc<V100W8Linear>, comm: &Arc<Comm>) -> Self {
        let inner = RowParallelLayer::from_rank_weight(w8.clone(), comm);
        Self { inner, w8 }
    }
}

impl QuantizedSerde for V100W8RowParallel {
    fn name(&self) -> &'static str {
        self.inner.name()
    }
}

impl QuantMethod for V100W8RowParallel {
    fn new(_method: QuantMethodConfig) -> Result<Self>
    where
        Self: Sized,
    {
        candle_core::bail!("V100W8RowParallel must be constructed via V100W8RowParallel::new")
    }

    fn dequantize_w(&self) -> Result<Tensor> {
        self.inner.dequantize_w()
    }

    fn forward_raw(&self, a: &Tensor) -> Result<Tensor> {
        self.inner.forward_raw(a)
    }

    fn forward_no_reduce(&self, a: &Tensor) -> Result<Tensor> {
        self.inner.forward_no_reduce(a)
    }

    fn v100_w8_linear(&self) -> Option<&V100W8Linear> {
        Some(&self.w8)
    }

    fn quantized_act_type(&self) -> Option<DType> {
        self.inner.quantized_act_type()
    }

    fn dtype_and_device(&self) -> (DType, Device) {
        self.inner.dtype_and_device()
    }

    fn plan_isq(&self, request: &IsqRequest) -> Result<IsqPlanParams> {
        self.inner.plan_isq(request)
    }

    fn add_delta_w(&self, delta: &Tensor) -> Result<Arc<dyn QuantMethod>> {
        self.inner.add_delta_w(delta)
    }

    fn apply_isq(
        self: Arc<Self>,
        dtype: Option<IsqType>,
        device: Device,
        n_quantized: &AtomicUsize,
        imatrix_weight: Option<Vec<f32>>,
        guard: QuantizeOntoGuard,
    ) -> Result<Arc<dyn QuantMethod>> {
        self.inner
            .clone()
            .apply_isq(dtype, device, n_quantized, imatrix_weight, guard)
    }

    fn has_bias(&self) -> bool {
        self.inner.has_bias()
    }

    fn is_distributed(&self) -> Option<DistributedKind> {
        self.inner.is_distributed()
    }
}

pub(super) fn maybe_wrap_out_proj_w8(
    layer: Arc<dyn QuantMethod>,
    comm: &Arc<Comm>,
) -> Result<Arc<dyn QuantMethod>> {
    if mistralrs_quant::get_immediate_isq().is_some()
        || !mistralrs_quant::v100_w8_enabled()
        || layer.has_bias()
        || layer.is_dynamic_lora_active()
        || layer.v100_w8_linear().is_some()
    {
        return Ok(layer);
    }
    let (_, device) = layer.dtype_and_device();
    if !mistralrs_quant::v100_sm70(&device) {
        return Ok(layer);
    }
    let w = layer.dequantize_w()?.to_dtype(DType::F16)?;
    if !w
        .dims2()
        .is_ok_and(|(n, k)| n > 0 && k > 0 && k.is_multiple_of(W8_VEC_HALVES))
    {
        return Ok(layer);
    }
    let w8 = Arc::new(V100W8Linear::from_weight(&w, None)?);
    Ok(Arc::new(V100W8RowParallel::new(w8, comm)))
}

/// How many ways a GDN layer's heads are split: the tensor-parallel world size when split projections let every
/// rank own whole key heads with their value heads, else 1.
pub(crate) fn v100_head_shards(
    num_k_heads: usize,
    num_v_heads: usize,
    kind: GdnInputProjectionKind,
    world_size: usize,
) -> usize {
    let whole_heads =
        num_k_heads.is_multiple_of(world_size) && num_v_heads.is_multiple_of(world_size);
    if crate::v100::enabled()
        && world_size > 1
        && whole_heads
        && kind == GdnInputProjectionKind::Split
    {
        world_size
    } else {
        1
    }
}

fn offset(range: &Range<usize>) -> Shard {
    Shard::Offset {
        dim: 0,
        offset: range.start,
        len: range.len(),
    }
}

/// `ranges` of a plain tensor's first axis, joined in order.
fn tensor_rows(
    vb: &ShardedVarBuilder,
    shape: &[usize],
    name: &str,
    ranges: &[Range<usize>],
) -> Result<Tensor> {
    let parts = ranges
        .iter()
        .map(|range| vb.get_with_hints(shape, name, offset(range)))
        .collect::<Result<Vec<_>>>()?;
    Tensor::cat(&parts, 0)
}

/// The conv channels, gates and norm of a head shard, which every weight format stores as plain tensors.
struct ShardTensors {
    conv1d_weight: Tensor,
    dt_bias: Tensor,
    a_log: Tensor,
    norm: RmsNormGated,
}

impl ShardTensors {
    fn load(
        vb_la: &ShardedVarBuilder,
        ctx: &GdnWeightLoadCtx<'_>,
        shard: &GdnHeadShard,
    ) -> Result<Self> {
        let dims = ctx.dims;
        // The recurrence consumes these in f32 every step; A_log is f32 in the checkpoint anyway
        let vb_f32 = vb_la.clone().set_dtype(DType::F32);
        Ok(Self {
            conv1d_weight: tensor_rows(
                vb_la,
                &[dims.conv_dim, 1, dims.conv_kernel_size],
                "conv1d.weight",
                &shard.qkv,
            )?,
            dt_bias: tensor_rows(&vb_f32, &[dims.num_v_heads], "dt_bias", &shard.heads)?,
            a_log: tensor_rows(&vb_f32, &[dims.num_v_heads], "A_log", &shard.heads)?,
            norm: RmsNormGated::new(
                dims.head_v_dim,
                ctx.cfg.rms_norm_eps(),
                ctx.cfg.output_gate_activation(),
                vb_la.pp("norm"),
                None,
            )?,
        })
    }
}

/// This rank's head shard of a supported split-projection GDN layer, with its per-rank dims; `None`
/// when the heads are not split (see [`v100_head_shards`]).
pub(super) fn load(
    vb: ShardedVarBuilder,
    ctx: &GdnWeightLoadCtx<'_>,
) -> Result<Option<(GdnWeights, GdnDims)>> {
    let dims = ctx.dims;
    let (rank, world) = (ctx.comm.rank(), ctx.comm.world_size());
    let shards = v100_head_shards(
        dims.num_k_heads,
        dims.num_v_heads,
        ctx.input_projection_kind,
        world,
    );
    let Some(shard) = (shards > 1).then(|| dims.head_shard(rank, world)).flatten() else {
        return Ok(None);
    };
    let vb_la = ctx
        .mapper
        .set_device(ctx.layer_idx, vb.pp("linear_attn"), false);
    if vb_la.lora_registry().is_some() {
        return Ok(None);
    }
    if let Some(weights) = load_packed(&vb_la, ctx, &shard)? {
        report_shard(&vb_la, rank, world, &shard.dims, "packed");
        return Ok(Some((weights, shard.dims)));
    }
    // Only a source that cuts packed rows and columns can serve tiled value heads; others stay replicated.
    if dims.v_head_layout == GdnVHeadLayout::Tiled {
        return Ok(None);
    }
    let unquantized = split_inputs_are_unquantized(&vb_la.prefix(), ctx.cfg.quantization_config())?;
    let quantized_tp = !unquantized
        && quant_tp_enabled()
        && !ctx.loading_isq
        && quantized_split_inputs_support_row_shards(&vb_la, dims, ctx.cfg.quantization_config())?;
    if !unquantized && !quantized_tp {
        if quant_tp_enabled() {
            static REPORTED: OnceLock<()> = OnceLock::new();
            REPORTED.get_or_init(|| {
                tracing::info!(
                    "[v100] GDN quantized TP declined; replicated inputs at {} cuda_graphs={}",
                    vb_la.prefix(),
                    crate::perf_flags::cuda_graphs_enabled()
                );
            });
        }
        return Ok(None);
    }
    let local = shard.dims;
    let input_weight = |name: &str, out_dim: usize, ranges: &[Range<usize>]| -> Result<Tensor> {
        let projection = vb_la.pp(name);
        let parts = ranges
            .iter()
            .map(|range| {
                if quantized_tp {
                    load_split_input_shard(
                        projection.clone(),
                        [out_dim, dims.hidden_size],
                        ctx.cfg.quantization_config(),
                        ctx.comm,
                        offset(range),
                    )
                } else {
                    projection.get_with_hints((out_dim, dims.hidden_size), "weight", offset(range))
                }
            })
            .collect::<Result<Vec<_>>>()?;
        Tensor::cat(&parts, 0)
    };
    // qkv, z, b and a all read the same input: one GEMV
    let merged = MergedDenseProjection::from_weight(
        Tensor::cat(
            &[
                input_weight("in_proj_qkv", dims.conv_dim, &shard.qkv)?,
                input_weight("in_proj_z", dims.value_dim, &shard.value)?,
                input_weight("in_proj_b", dims.num_v_heads, &shard.heads)?,
                input_weight("in_proj_a", dims.num_v_heads, &shard.heads)?,
            ],
            0,
        )?,
        vec![
            local.conv_dim,
            local.value_dim,
            local.num_v_heads,
            local.num_v_heads,
        ],
    )?;
    let tensors = ShardTensors::load(&vb_la, ctx, &shard)?;
    let out_vb = vb_la.pp("out_proj");
    let out_unquantized = match ctx.cfg.quantization_config() {
        Some(q) => q.resolve_checkpoint(&out_vb.prefix())?.is_none(),
        None => true,
    };
    let out_proj = if out_unquantized
        && !ctx.loading_isq
        && mistralrs_quant::get_immediate_isq().is_none()
        && mistralrs_quant::v100_w8_enabled()
        && out_vb.contains_tensor("weight")
    {
        let w = out_vb.get_with_hints(
            (dims.hidden_size, dims.value_dim),
            "weight",
            Shard::Simple {
                dim: 1,
                rank,
                world_size: world,
            },
        )?;
        if mistralrs_quant::v100_sm70(w.device())
            && matches!(w.dtype(), DType::F16 | DType::BF16)
            && w.dims2()
                .is_ok_and(|(n, k)| n > 0 && k > 0 && k.is_multiple_of(W8_VEC_HALVES))
        {
            let w8 = Arc::new(V100W8Linear::from_weight(&w, None)?);
            Arc::new(V100W8RowParallel::new(w8, ctx.comm)) as Arc<dyn QuantMethod>
        } else {
            let lin = Arc::new(<mistralrs_quant::UnquantLinear as QuantMethod>::new(
                QuantMethodConfig::Unquantized(candle_nn::Linear::new(w, None)),
            )?) as Arc<dyn QuantMethod>;
            RowParallelLayer::from_rank_weight(lin, ctx.comm)
        }
    } else {
        let raw = RowParallelLayer::new(
            dims.value_dim,
            dims.hidden_size,
            ctx.cfg.quantization_config(),
            false,
            ctx.comm,
            out_vb,
        )?;
        if !ctx.loading_isq {
            maybe_wrap_out_proj_w8(raw, ctx.comm)?
        } else {
            raw
        }
    };
    let weights = GdnWeights {
        input_proj: GdnInputProjection::Split {
            in_proj_qkv: merged.constituent(0),
            in_proj_z: merged.constituent(1),
            in_proj_b: merged.constituent(2),
            in_proj_a: merged.constituent(3),
            merged_qkv_z: None,
            merged_b_a: None,
            merged_qkvz_ba: Some(merged),
        },
        conv1d_weight: tensors.conv1d_weight,
        dt_bias: tensors.dt_bias,
        a_log: tensors.a_log,
        norm: tensors.norm,
        out_proj,
    };
    if quantized_tp {
        report_shard(&vb_la, rank, world, &local, "quantized F16");
    }
    Ok(Some((weights, local)))
}

/// The head shard of a layer whose qkv, z and out_proj come packed from a weight source that cuts their rows and
/// input columns losslessly, as GGUF does; `None` when the source can't. b and a are small plain tensors, merged
/// into one GEMV.
fn load_packed(
    vb_la: &ShardedVarBuilder,
    ctx: &GdnWeightLoadCtx<'_>,
    shard: &GdnHeadShard,
) -> Result<Option<GdnWeights>> {
    let Some(source) = vb_la.weight_source() else {
        return Ok(None);
    };
    let device = mistralrs_quant::weight_source_load_device(vb_la);
    let ranged = |name: &str, dim: usize, ranges: &[Range<usize>]| {
        source.load_linear_ranges(&vb_la.pp(name).prefix(), &device, dim, ranges)
    };
    let Some(in_proj_qkv) = ranged("in_proj_qkv", 0, &shard.qkv)? else {
        return Ok(None);
    };
    let Some(in_proj_z) = ranged("in_proj_z", 0, &shard.value)? else {
        return Ok(None);
    };
    let Some(out_proj) = ranged("out_proj", 1, &shard.value)? else {
        return Ok(None);
    };
    let dims = ctx.dims;
    let head_rows = |name: &str| {
        tensor_rows(
            &vb_la.pp(name),
            &[dims.num_v_heads, dims.hidden_size],
            "weight",
            &shard.heads,
        )
    };
    let local_heads = shard.dims.num_v_heads;
    let merged_b_a = MergedDenseProjection::from_weight(
        Tensor::cat(&[head_rows("in_proj_b")?, head_rows("in_proj_a")?], 0)?,
        vec![local_heads, local_heads],
    )?;
    let tensors = ShardTensors::load(vb_la, ctx, shard)?;
    Ok(Some(GdnWeights {
        input_proj: GdnInputProjection::Split {
            in_proj_qkv,
            in_proj_z,
            in_proj_b: merged_b_a.constituent(0),
            in_proj_a: merged_b_a.constituent(1),
            merged_qkv_z: None,
            merged_b_a: Some(merged_b_a),
            merged_qkvz_ba: None,
        },
        conv1d_weight: tensors.conv1d_weight,
        dt_bias: tensors.dt_bias,
        a_log: tensors.a_log,
        norm: tensors.norm,
        out_proj: RowParallelLayer::from_rank_weight(out_proj, ctx.comm),
    }))
}

fn report_shard(
    vb_la: &ShardedVarBuilder,
    rank: usize,
    world: usize,
    local: &GdnDims,
    weights: &str,
) {
    static REPORTED: OnceLock<()> = OnceLock::new();
    REPORTED.get_or_init(|| {
        tracing::info!(
            "[v100] GDN heads split across ranks: rank={rank}/{world} prefix={} local_k_heads={} local_v_heads={} local_input_rows={} layout={:?} weights={weights}",
            vb_la.prefix(),
            local.num_k_heads,
            local.num_v_heads,
            local.conv_dim + local.value_dim + 2 * local.num_v_heads,
            local.v_head_layout,
        );
    });
}

const FAST_RING_HEAD_DIM: usize = 128;
const FAST_RING_MAX_CONV_WIDTH: usize = 4;

impl super::layer::GatedDeltaNet {
    pub(crate) fn v100_fast_ring_dims(
        &self,
        pool: Option<&crate::kv_cache::RecurrentStatePool>,
        activation_dtype: DType,
    ) -> Option<(usize, usize, usize, usize)> {
        if !crate::v100::enabled()
            || !self.a_log.device().is_cuda()
            || self.is_dynamic_lora_active()
            || !matches!(activation_dtype, DType::F16 | DType::BF16)
            || self.norm.weight.dtype() != activation_dtype
            || self.norm.weight.dims() != [FAST_RING_HEAD_DIM]
        {
            return None;
        }
        let &[conv_dim, one, conv_width] = self.conv1d_weight.dims() else {
            return None;
        };
        if one != 1 || conv_width == 0 || conv_width > FAST_RING_MAX_CONV_WIDTH {
            return None;
        }
        let num_v_heads = self.a_log.dim(0).ok()?;
        if num_v_heads == 0 || self.dt_bias.dims() != [num_v_heads] {
            return None;
        }
        let value_dim = num_v_heads.checked_mul(FAST_RING_HEAD_DIM)?;
        let two_key = conv_dim.checked_sub(value_dim)?;
        let key_pair_dim = 2 * FAST_RING_HEAD_DIM;
        if two_key == 0 || !two_key.is_multiple_of(key_pair_dim) {
            return None;
        }
        let num_k_heads = two_key / key_pair_dim;
        if num_k_heads == 0 || !num_v_heads.is_multiple_of(num_k_heads) {
            return None;
        }
        if let Some(pool) = pool {
            if !pool.device().is_cuda()
                || pool.state_layout() != crate::kv_cache::RecurrentStateLayout::GdnKeyMajor
                || pool.recurrent_dtype() != DType::F32
                || pool.conv_dtype() != activation_dtype
                || pool.recurrent_state.dims().get(1..)
                    != Some(&[num_v_heads, FAST_RING_HEAD_DIM, FAST_RING_HEAD_DIM])
                || pool.conv_state.dims().get(1..) != Some(&[conv_dim, conv_width])
            {
                return None;
            }
        }
        Some((num_k_heads, num_v_heads, conv_dim, conv_width))
    }

    /// Rank-local W8 `(weight_i8, scales)` for fused 64-CTA `out_proj` + AR-combine when bias-free and non-LoRA.
    pub(crate) fn out_proj_w8_weight(&self) -> Option<(&Tensor, &Tensor)> {
        if self.is_dynamic_lora_active() {
            return None;
        }
        let w8 = self.out_proj.v100_w8_linear()?;
        let local_value_dim = self.a_log.dim(0).ok()?.checked_mul(FAST_RING_HEAD_DIM)?;
        let (_, k) = w8.weight_i8().dims2().ok()?;
        (k == local_value_dim
            && w8.bias().is_none()
            && w8.weight_i8().dtype() == DType::U8
            && w8.scales().dtype() == DType::F32
            && w8.weight_i8().is_contiguous()
            && w8.scales().is_contiguous())
        .then(|| (w8.weight_i8(), w8.scales()))
    }

    /// Runs `in_proj` + fused 64-CTA `conv+rec+norm_gate` and returns pre-`out_proj` `y` (`[batch, seq_len, value_dim]`).
    pub(crate) fn v100_fast_ring_core(
        &self,
        exec: &crate::v100::qwen4_spec::GdnFastRingExec<'_>,
        zero_snap_stash: Option<&crate::v100::qwen4_spec::GdnZeroSnapStash>,
    ) -> Result<Tensor> {
        let (batch_size, seq_len, hidden_size) = exec.x.dims3()?;
        let projected = self.project(exec.x, batch_size, seq_len, exec.batch_kind)?;
        let dims = GdnDims {
            hidden_size,
            num_k_heads: exec.num_k_heads,
            num_v_heads: exec.num_v_heads,
            head_k_dim: FAST_RING_HEAD_DIM,
            head_v_dim: FAST_RING_HEAD_DIM,
            conv_kernel_size: exec.conv_width,
            key_dim: exec.num_k_heads * FAST_RING_HEAD_DIM,
            value_dim: exec.num_v_heads * FAST_RING_HEAD_DIM,
            conv_dim: exec.conv_dim,
            v_per_group: exec.num_v_heads / exec.num_k_heads,
            v_head_layout: if self.is_tiled_v_heads() {
                GdnVHeadLayout::Tiled
            } else {
                GdnVHeadLayout::Grouped
            },
        };
        let mixed_qkv = projected.conv_input(&dims, batch_size, seq_len)?;
        let conv_weight = self.conv1d_weight.squeeze(1)?;
        let y = crate::v100::qwen4_spec::gdn_fast_ring_step(
            crate::v100::qwen4_spec::GdnFastRingStepArgs {
                mixed_qkv: &mixed_qkv,
                conv_weight: &conv_weight,
                conv_ring: exec.conv_ring,
                b_gate: &projected.b,
                a_gate: &projected.a,
                a_log: &self.a_log,
                dt_bias: &self.dt_bias,
                z_gate: &projected.z,
                norm_weight: &self.norm.weight,
                rec_ring: exec.rec_ring,
                ring_cursor: exec.ring_cursor,
                active_slots: exec.active_slots,
                num_k_heads: exec.num_k_heads,
                num_v_heads: exec.num_v_heads,
                ring_lanes: exec.ring_lanes,
                tiled_v_heads: self.is_tiled_v_heads(),
                sigmoid_gate: self.norm.activation() == super::config::GdnGateActivation::Sigmoid,
                rms_eps: self.norm.eps(),
                zero_snap_stash,
            },
        )?;
        Self::record_activation_audit(&y, 1, "gdn_norm_gate")?;
        Ok(y)
    }

    pub(crate) fn v100_fast_ring_forward_with_stash(
        &self,
        exec: &crate::v100::qwen4_spec::GdnFastRingExec<'_>,
        zero_snap_stash: Option<&crate::v100::qwen4_spec::GdnZeroSnapStash>,
    ) -> Result<Tensor> {
        let y = self.v100_fast_ring_core(exec, zero_snap_stash)?;
        if exec.defer_output_reduce {
            self.out_proj.forward_no_reduce(&y)
        } else {
            self.out_proj.forward(&y)
        }
    }

    pub(crate) fn v100_fast_ring_forward(
        &self,
        exec: &crate::v100::qwen4_spec::GdnFastRingExec<'_>,
    ) -> Result<Tensor> {
        self.v100_fast_ring_forward_with_stash(exec, None)
    }
}
