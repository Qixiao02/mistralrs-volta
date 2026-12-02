//! The GLM-5.3 MoE block over a ModelOpt NVFP4 checkpoint: per-expert NVFP4 projections stacked by mistralrs-quant
//! (lane-major on SM70), split over the intermediate dimension across tensor-parallel ranks, sigmoid routing with the
//! score correction bias, GLM's clamped SwiGLU and the FP16 shared expert.

use std::sync::Arc;

use candle_core::{DType, Result, Tensor, D};
use mistralrs_quant::{
    distributed::{AllGather, SumAllReduce},
    CheckpointLinearSpec, Comm, Nvfp4ActivationMode, Nvfp4Layer, Nvfp4LayerParts, QuantMethod,
    QuantizedConfig, ScaleConvention, Shard, ShardedVarBuilder, NVFP4_BLOCK_SIZE,
};

use rayon::prelude::*;

use super::{
    config::Glm5NextConfig,
    direct_load::{device_ptr, Glm5NextDirectLoader},
    layer::{clamped_swiglu, route_top_k, Glm5NextSharedExpert},
    load_stats::{record_digest, timed, timed_bytes, LoadStep},
    shard_reader::{Cut, Located, ShardDtype},
};

const GATE_PROJ: &str = "gate_proj";
const UP_PROJ: &str = "up_proj";
const DOWN_PROJ: &str = "down_proj";
const ROW_DIM: usize = 0;
const COL_DIM: usize = 1;
const NVFP4_VALUES_PER_BYTE: usize = 2;
const ROUTE_SHARD_MIN_ROWS: usize = 256;
const EP2_INTERLEAVE_ENV: &str = "GLM5_EP2_INTERLEAVE";
#[cfg(any(feature = "v100", test))]
const NVFP4_FAST_PACK_ENV: &str = "GLM5_NVFP4_FAST_PACK";
#[cfg(any(feature = "v100", test))]
const FUSE_ROUTER_SHARED_ENV: &str = "GLM5_MOE_FUSE_ROUTER_SHARED";
const CONTIGUOUS_STRIDE: usize = 1;
const EP2_ISLANDS: usize = 2;
const EP2_ISLAND_TP: usize = 4;
const EP2_WORLD_SIZE: usize = EP2_ISLANDS * EP2_ISLAND_TP;
#[cfg(feature = "v100")]
const ROUTER_TC_ALIGN: usize = 8;

fn parse_flag_default_on(raw: Option<&str>) -> bool {
    match raw.map(str::trim) {
        Some(v)
            if v.eq_ignore_ascii_case("0")
                || v.eq_ignore_ascii_case("false")
                || v.eq_ignore_ascii_case("off") =>
        {
            false
        }
        _ => true,
    }
}

fn parse_ep2_interleave(raw: Option<&str>) -> bool {
    parse_flag_default_on(raw)
}

fn ep2_interleave_enabled() -> bool {
    parse_ep2_interleave(std::env::var(EP2_INTERLEAVE_ENV).ok().as_deref())
}

#[cfg(feature = "v100")]
fn nvfp4_fast_pack_enabled() -> bool {
    parse_flag_default_on(std::env::var(NVFP4_FAST_PACK_ENV).ok().as_deref())
}

#[cfg(feature = "v100")]
fn fuse_router_shared_enabled() -> bool {
    parse_flag_default_on(std::env::var(FUSE_ROUTER_SHARED_ENV).ok().as_deref())
}

/// Arithmetic subset of routed experts: global IDs `base + local * stride` for `0 <= local < count`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertPartition {
    pub base: usize,
    pub stride: usize,
    pub count: usize,
}

impl ExpertPartition {
    pub const fn contiguous(base: usize, count: usize) -> Self {
        Self {
            base,
            stride: CONTIGUOUS_STRIDE,
            count,
        }
    }

    pub const fn from_range(range: std::ops::Range<usize>) -> Self {
        Self::contiguous(range.start, range.end.saturating_sub(range.start))
    }

    pub const fn strided(base: usize, stride: usize, count: usize) -> Self {
        Self {
            base,
            stride: if stride == 0 {
                CONTIGUOUS_STRIDE
            } else {
                stride
            },
            count,
        }
    }

    pub const fn ep2(island: usize, total_experts: usize, interleave: bool) -> Self {
        let per_island = total_experts / EP2_ISLANDS;
        if interleave {
            Self::strided(island, EP2_ISLANDS, per_island)
        } else {
            Self::contiguous(island * per_island, per_island)
        }
    }

    pub const fn global_id(self, local: usize) -> usize {
        let stride = if self.stride == 0 {
            CONTIGUOUS_STRIDE
        } else {
            self.stride
        };
        self.base + local * stride
    }

    pub const fn map_local(self, global_id: usize) -> Option<usize> {
        if global_id < self.base {
            return None;
        }
        let rel = global_id - self.base;
        let stride = if self.stride == 0 {
            CONTIGUOUS_STRIDE
        } else {
            self.stride
        };
        if !rel.is_multiple_of(stride) {
            return None;
        }
        let local = rel / stride;
        if local < self.count {
            Some(local)
        } else {
            None
        }
    }

    pub const fn is_full(self, total_experts: usize) -> bool {
        self.base == 0 && self.stride <= CONTIGUOUS_STRIDE && self.count == total_experts
    }

    pub fn iter(self) -> impl Iterator<Item = usize> {
        (0..self.count).map(move |local| self.global_id(local))
    }
}

pub mod prefill_plan;

use super::tuning::{glm5_next_tuning, MoePrefill};

/// The tensor-parallel position whose shards a rank loads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Glm5NextTpRank {
    pub rank: usize,
    pub world_size: usize,
}

impl Glm5NextTpRank {
    pub fn of(comm: &Comm) -> Self {
        Self {
            rank: comm.rank(),
            world_size: comm.world_size(),
        }
    }

    pub fn shard(self, dim: usize) -> Shard {
        if self.world_size <= 1 {
            Shard::default()
        } else {
            Shard::Simple {
                dim,
                rank: self.rank,
                world_size: self.world_size,
            }
        }
    }
}

/// The routed rows of one MoE call: `ids` u32 and `weights` f32, both `[tokens, topk]`.
#[derive(Clone, Copy)]
pub struct Glm5NextRoutes<'a> {
    pub ids: &'a Tensor,
    pub weights: &'a Tensor,
}

/// The routed experts' gate, up and down NVFP4 stacks of one rank: gate/up split by output rows, down by input columns.
#[derive(Clone)]
pub struct Glm5NextNvfp4Experts {
    pub gate: Arc<dyn QuantMethod>,
    pub up: Arc<dyn QuantMethod>,
    pub down: Arc<dyn QuantMethod>,
    swiglu_limit: f32,
    partition: ExpertPartition,
    total_experts: usize,
    /// How a pass of more routes than the fused decode takes runs.
    prefill: MoePrefill,
}

/// One projection of every routed expert in `partition`: `[out, in]` logically, this rank's `split_axis` slice of it.
struct StackSpec<'a> {
    host_experts: &'a ShardedVarBuilder,
    quant: &'a QuantizedConfig,
    partition: ExpertPartition,
    out_dim: usize,
    in_dim: usize,
    split_axis: usize,
    tp: Glm5NextTpRank,
}

fn scale_value(t: &Tensor, convention: ScaleConvention) -> Result<f32> {
    let v = t.flatten_all()?.to_vec1::<f32>()?[0];
    Ok(match convention {
        ScaleConvention::Dequantize => v,
        ScaleConvention::Quantize => v.recip(),
    })
}

/// Which rows or columns of one projection this rank holds: the width of its slice, where the slice starts and how many
/// rows the rank's stack has.
struct StackGeometry {
    split: usize,
    offset: usize,
    rows: usize,
}

fn stack_geometry(s: &StackSpec<'_>) -> StackGeometry {
    let split = if s.split_axis == ROW_DIM {
        s.out_dim
    } else {
        s.in_dim
    } / s.tp.world_size;
    StackGeometry {
        split,
        offset: s.tp.rank * split,
        rows: if s.split_axis == ROW_DIM {
            split
        } else {
            s.out_dim
        },
    }
}

/// The experts' tensors of projection `name`, sliced and stacked on the host, then moved to `device`; the host slicing
/// keeps the e4m3 scales off strided device copies. This is the reference the direct path must equal bit for bit.
fn nvfp4_parts_reference(
    s: &StackSpec<'_>,
    name: &str,
    device: &candle_core::Device,
    dtype: DType,
) -> Result<Nvfp4LayerParts> {
    let StackGeometry {
        split,
        offset,
        rows,
    } = stack_geometry(s);
    let num_experts = s.partition.count;
    let (mut weights, mut scales, mut globals, mut inputs) = (
        Vec::with_capacity(num_experts),
        Vec::with_capacity(num_experts),
        Vec::with_capacity(num_experts),
        Vec::with_capacity(num_experts),
    );
    let mut activation = Nvfp4ActivationMode::None;
    for expert in s.partition.iter() {
        let vb = s.host_experts.pp(expert).pp(name);
        let Some(CheckpointLinearSpec::Nvfp4(spec)) = s.quant.resolve_checkpoint(&vb.prefix())?
        else {
            candle_core::bail!("GLM-5.3 routed expert `{}` must be NVFP4", vb.prefix());
        };
        let names = spec.scale_names;
        let weight = vb.get_with_hints_dtype(
            (s.out_dim, s.in_dim / NVFP4_VALUES_PER_BYTE),
            names.weight,
            Shard::default(),
            DType::U8,
        )?;
        let block = vb.get_with_hints_dtype(
            (s.out_dim, s.in_dim / NVFP4_BLOCK_SIZE),
            names.block_scale,
            Shard::default(),
            DType::F8E4M3,
        )?;
        let (weight, block) = if s.split_axis == ROW_DIM {
            (
                weight.narrow(0, offset, split)?,
                block.narrow(0, offset, split)?,
            )
        } else {
            (
                weight.narrow(
                    1,
                    offset / NVFP4_VALUES_PER_BYTE,
                    split / NVFP4_VALUES_PER_BYTE,
                )?,
                block.narrow(1, offset / NVFP4_BLOCK_SIZE, split / NVFP4_BLOCK_SIZE)?,
            )
        };
        weights.push(weight);
        scales.push(block);
        let global = scale_value(
            &vb.get_unchecked_dtype(names.global_scale, DType::F32)?,
            spec.global_scale,
        )?;
        globals.push(Tensor::full(global, rows, &candle_core::Device::Cpu)?);
        activation = spec.activation;
        if let (Nvfp4ActivationMode::DynamicBlock, Some(input)) =
            (spec.activation, names.activation_scale)
        {
            inputs.push(scale_value(
                &vb.get_unchecked_dtype(input, DType::F32)?,
                spec.global_scale,
            )?);
        }
    }
    let input_scale = (activation == Nvfp4ActivationMode::DynamicBlock)
        .then(|| Tensor::from_vec(inputs, num_experts, device))
        .transpose()?;
    let stacked = timed(LoadStep::Stack, || -> Result<_> {
        Ok((
            Tensor::stack(&weights, 0)?,
            Tensor::stack(&scales, 0)?,
            Tensor::stack(&globals, 0)?,
        ))
    })?;
    timed_bytes(
        LoadStep::Upload,
        (stacked.0.elem_count() + stacked.1.elem_count()) as u64,
        || -> Result<_> {
            Ok(Nvfp4LayerParts {
                weight: stacked.0.to_device(device)?,
                scales: stacked.1.to_device(device)?,
                global_scales: stacked.2.to_device(device)?,
                input_scale,
                activation,
                bias: None,
                dtype,
            })
        },
    )
}

/// One expert's tensors of a projection, located in the checkpoint.
struct ExpertTensors {
    expert: usize,
    weight: Located,
    block: Located,
    global: Located,
    global_convention: ScaleConvention,
    input: Option<Located>,
}

/// What the loading threads hand back per expert: its scales as the layer holds them.
struct ExpertScales {
    expert: usize,
    global: f32,
    input: Option<f32>,
}

fn convention_value(v: f32, convention: ScaleConvention) -> f32 {
    match convention {
        ScaleConvention::Dequantize => v,
        ScaleConvention::Quantize => v.recip(),
    }
}

fn expect_shape(loc: &Located, want: [usize; 2], what: &str) -> Result<()> {
    if loc.shape != want {
        candle_core::bail!(
            "shape mismatch for {what}: expected {want:?}, got {:?}",
            loc.shape
        );
    }
    Ok(())
}

/// The same parts as [`nvfp4_parts_reference`], read by the direct loader: each expert's rows or columns of this rank
/// go from the shard file through a staging buffer to their slot of the device stack, in parallel over experts.
fn nvfp4_parts_direct(
    s: &StackSpec<'_>,
    name: &str,
    loader: &Glm5NextDirectLoader,
    dtype: DType,
) -> Result<Nvfp4LayerParts> {
    let StackGeometry {
        split,
        offset,
        rows,
    } = stack_geometry(s);
    let (weight_cols, scale_cols) = (
        s.in_dim / NVFP4_VALUES_PER_BYTE,
        s.in_dim / NVFP4_BLOCK_SIZE,
    );
    let (weight_cut, scale_cut) = if s.split_axis == ROW_DIM {
        (
            Cut {
                row0: offset,
                rows: split,
                col0: 0,
                cols: weight_cols,
            },
            Cut {
                row0: offset,
                rows: split,
                col0: 0,
                cols: scale_cols,
            },
        )
    } else {
        (
            Cut {
                row0: 0,
                rows: s.out_dim,
                col0: offset / NVFP4_VALUES_PER_BYTE,
                cols: split / NVFP4_VALUES_PER_BYTE,
            },
            Cut {
                row0: 0,
                rows: s.out_dim,
                col0: offset / NVFP4_BLOCK_SIZE,
                cols: split / NVFP4_BLOCK_SIZE,
            },
        )
    };
    let private = s.split_axis == ROW_DIM && s.tp.world_size > 1;
    let experts = s.partition.count;
    let mut activation = Nvfp4ActivationMode::None;
    let mut tasks = Vec::with_capacity(experts);
    for (local_idx, expert) in s.partition.iter().enumerate() {
        let prefix = format!("{}.{expert}.{name}", s.host_experts.prefix());
        let Some(CheckpointLinearSpec::Nvfp4(spec)) = s.quant.resolve_checkpoint(&prefix)? else {
            candle_core::bail!("GLM-5.3 routed expert `{prefix}` must be NVFP4");
        };
        let names = spec.scale_names;
        let locate = |tensor: &str| loader.locate(&format!("{prefix}.{tensor}")).cloned();
        let weight = locate(names.weight)?;
        let block = locate(names.block_scale)?;
        expect_shape(&weight, [s.out_dim, weight_cols], names.weight)?;
        expect_shape(&block, [s.out_dim, scale_cols], names.block_scale)?;
        activation = spec.activation;
        let input = match (spec.activation, names.activation_scale) {
            (Nvfp4ActivationMode::DynamicBlock, Some(input)) => Some(locate(input)?),
            _ => None,
        };
        tasks.push(ExpertTensors {
            expert: local_idx,
            weight,
            block,
            global: locate(names.global_scale)?,
            global_convention: spec.global_scale,
            input,
        });
    }
    // File order keeps each thread's reads moving forward through the shards.
    tasks.sort_by_key(|task| task.weight.order());
    let weight = loader.alloc(&[experts, rows, weight_cut.cols], ShardDtype::U8)?;
    let block = loader.alloc(&[experts, rows, scale_cut.cols], ShardDtype::F8E4M3)?;
    let (weight_base, block_base) = (device_ptr(&weight)?, device_ptr(&block)?);
    let (weight_stride, block_stride) = (rows * weight_cut.cols, rows * scale_cut.cols);
    let scales = loader.parallel(|| {
        tasks
            .par_iter()
            .map(|task| -> Result<ExpertScales> {
                loader.upload_cut(
                    &task.weight,
                    &weight_cut,
                    weight_base + (task.expert * weight_stride) as u64,
                    private,
                )?;
                loader.upload_cut(
                    &task.block,
                    &scale_cut,
                    block_base + (task.expert * block_stride) as u64,
                    private,
                )?;
                let scale = |loc: &Located| -> Result<f32> {
                    Ok(convention_value(
                        loader.read_f32(loc)?,
                        task.global_convention,
                    ))
                };
                Ok(ExpertScales {
                    expert: task.expert,
                    global: scale(&task.global)?,
                    input: task.input.as_ref().map(scale).transpose()?,
                })
            })
            .collect::<Result<Vec<_>>>()
    })??;
    let device = loader.device();
    let mut globals = vec![0f32; experts * rows];
    let mut inputs = vec![0f32; experts];
    for scale in &scales {
        globals[scale.expert * rows..][..rows].fill(scale.global);
        if let Some(input) = scale.input {
            inputs[scale.expert] = input;
        }
    }
    let input_scale = if activation == Nvfp4ActivationMode::DynamicBlock {
        if scales.iter().any(|scale| scale.input.is_none()) {
            candle_core::bail!("GLM-5.3 routed experts lack an activation scale");
        }
        Some(Tensor::from_vec(inputs, experts, device)?)
    } else {
        None
    };
    Ok(Nvfp4LayerParts {
        weight,
        scales: block,
        global_scales: Tensor::from_vec(globals, (experts, rows), device)?,
        input_scale,
        activation,
        bias: None,
        dtype,
    })
}

#[cfg(feature = "v100")]
#[derive(Debug)]
struct FastPackedNvfp4 {
    inner: Nvfp4Layer,
    fallback_lock: std::sync::Mutex<()>,
}

#[cfg(feature = "v100")]
impl FastPackedNvfp4 {
    fn wrap(inner: Nvfp4Layer) -> Result<Arc<dyn QuantMethod>> {
        let Some((weight, _, _)) = inner.v100_nvfp4_experts() else {
            return Ok(Arc::new(inner));
        };
        if !crate::v100::glm5_moe_nvfp4::fast_pack_weight_inplace(weight)? {
            return Ok(Arc::new(inner));
        }
        crate::v100::glm5_moe_nvfp4::register_fast_packed(weight);
        Ok(Arc::new(Self {
            inner,
            fallback_lock: std::sync::Mutex::new(()),
        }))
    }

    // Fallback QuantMethod calls expect standard lane-major nibbles; temporarily unpack in place.
    fn with_unpacked<T>(&self, f: impl FnOnce(&Nvfp4Layer) -> Result<T>) -> Result<T> {
        let _lock = self
            .fallback_lock
            .lock()
            .expect("fast-packed nvfp4 fallback lock poisoned");
        let weight = self.inner.v100_nvfp4_experts().map(|(w, _, _)| w.clone());
        if let Some(w) = &weight {
            crate::v100::glm5_moe_nvfp4::unregister_fast_packed(w);
            crate::v100::glm5_moe_nvfp4::fast_unpack_weight_inplace(w)?;
        }
        struct RepackOnDrop(Option<Tensor>);
        impl Drop for RepackOnDrop {
            fn drop(&mut self) {
                if let Some(w) = self.0.take() {
                    if crate::v100::glm5_moe_nvfp4::fast_pack_weight_inplace(&w).unwrap_or(false) {
                        crate::v100::glm5_moe_nvfp4::register_fast_packed(&w);
                    }
                }
            }
        }
        let _repack = RepackOnDrop(weight);
        f(&self.inner)
    }
}

#[cfg(feature = "v100")]
impl Drop for FastPackedNvfp4 {
    fn drop(&mut self) {
        if let Some((weight, _, _)) = self.inner.v100_nvfp4_experts() {
            crate::v100::glm5_moe_nvfp4::unregister_fast_packed(weight);
        }
    }
}

#[cfg(feature = "v100")]
impl QuantMethod for FastPackedNvfp4 {
    fn new(_: mistralrs_quant::QuantMethodConfig) -> Result<Self> {
        candle_core::bail!("FastPackedNvfp4 wraps a loaded Nvfp4Layer")
    }

    fn dequantize_w(&self) -> Result<Tensor> {
        self.with_unpacked(|l| l.dequantize_w())
    }

    fn forward_raw(&self, a: &Tensor) -> Result<Tensor> {
        self.with_unpacked(|l| l.forward_raw(a))
    }

    fn gather_forward_raw(&self, a: &Tensor, indices: &Tensor) -> Result<Tensor> {
        self.with_unpacked(|l| l.gather_forward_raw(a, indices))
    }

    fn v100_nvfp4_experts(&self) -> Option<(&Tensor, &Tensor, &Tensor)> {
        self.inner.v100_nvfp4_experts()
    }

    fn activation_quantization_scheme_for(
        &self,
        x: &Tensor,
    ) -> Option<mistralrs_quant::ActivationQuantizationScheme> {
        self.inner.activation_quantization_scheme_for(x)
    }

    fn nvfp4_input_calibration(&self) -> Option<mistralrs_quant::Nvfp4InputCalibration<'_>> {
        self.inner.nvfp4_input_calibration()
    }

    fn activation_quantization_global_scale(&self) -> Option<f32> {
        self.inner.activation_quantization_global_scale()
    }

    fn quantize_activation(&self, x: &Tensor) -> Result<mistralrs_quant::QuantizedActivation> {
        self.inner.quantize_activation(x)
    }

    fn forward_quantized(&self, a: &mistralrs_quant::QuantizedActivation) -> Result<Tensor> {
        self.with_unpacked(|l| l.forward_quantized(a))
    }

    fn quantized_act_type(&self) -> Option<DType> {
        self.inner.quantized_act_type()
    }

    fn dtype_and_device(&self) -> (DType, candle_core::Device) {
        self.inner.dtype_and_device()
    }

    fn has_bias(&self) -> bool {
        self.inner.has_bias()
    }

    fn plan_isq(
        &self,
        request: &mistralrs_quant::IsqRequest,
    ) -> Result<mistralrs_quant::IsqPlanParams> {
        self.inner.plan_isq(request)
    }

    fn add_delta_w(&self, delta: &Tensor) -> Result<Arc<dyn QuantMethod>> {
        self.with_unpacked(|l| l.add_delta_w(delta))
    }

    fn apply_isq(
        self: Arc<Self>,
        dtype: Option<mistralrs_quant::IsqType>,
        device: candle_core::Device,
        n_quantized: &std::sync::atomic::AtomicUsize,
        imatrix_weight: Option<Vec<f32>>,
        guard: mistralrs_quant::QuantizeOntoGuard,
    ) -> Result<Arc<dyn QuantMethod>> {
        if dtype.is_none() {
            if !self.inner.dtype_and_device().1.same_device(&device) {
                candle_core::bail!("v100 NVFP4 experts stay on the device they were built on");
            }
            return Ok(self);
        }
        Arc::new(mistralrs_quant::UnquantLinear::new(
            mistralrs_quant::QuantMethodConfig::Unquantized(candle_nn::Linear::new(
                self.dequantize_w()?,
                None,
            )),
        )?)
        .apply_isq(dtype, device, n_quantized, imatrix_weight, guard)
    }
}

#[cfg(feature = "v100")]
impl mistralrs_quant::QuantizedSerde for FastPackedNvfp4 {
    fn name(&self) -> &'static str {
        mistralrs_quant::QuantizedSerde::name(&self.inner)
    }
}

/// One NVFP4 layer of projection `name`'s expert stack, built from the direct loader's parts when there is one and from
/// the reference parts otherwise (lane-major on SM70).
fn nvfp4_stack(
    s: &StackSpec<'_>,
    name: &str,
    loader: Option<&Arc<Glm5NextDirectLoader>>,
    device: &candle_core::Device,
    dtype: DType,
) -> Result<Arc<dyn QuantMethod>> {
    let parts = match loader {
        Some(loader) => nvfp4_parts_direct(s, name, loader, dtype)?,
        None => nvfp4_parts_reference(s, name, device, dtype)?,
    };
    let prefix = format!("{}.{name} {:?}", s.host_experts.prefix(), s.tp);
    record_digest(format!("{prefix} weight"), &parts.weight)?;
    record_digest(format!("{prefix} scales"), &parts.scales)?;
    record_digest(format!("{prefix} global_scales"), &parts.global_scales)?;
    if let Some(input) = &parts.input_scale {
        record_digest(format!("{prefix} input_scale"), input)?;
    }
    let layer = timed(LoadStep::Repack, || Nvfp4Layer::from_parts(parts))?;
    #[cfg(feature = "v100")]
    if nvfp4_fast_pack_enabled() {
        return FastPackedNvfp4::wrap(layer);
    }
    Ok(Arc::new(layer))
}

impl Glm5NextNvfp4Experts {
    /// The experts under `experts_vb` (`<mlp>.experts`), as rank `tp` holds them, on the builder's device.
    pub fn load(
        experts_vb: &ShardedVarBuilder,
        cfg: &Glm5NextConfig,
        quant: &QuantizedConfig,
        tp: Glm5NextTpRank,
    ) -> Result<Self> {
        Self::load_with(experts_vb, cfg, quant, tp, None)
    }

    /// [`Self::load`] through the direct loader when given one.
    pub fn load_with(
        experts_vb: &ShardedVarBuilder,
        cfg: &Glm5NextConfig,
        quant: &QuantizedConfig,
        tp: Glm5NextTpRank,
        loader: Option<&Arc<Glm5NextDirectLoader>>,
    ) -> Result<Self> {
        Self::load_partition_with(
            experts_vb,
            cfg,
            quant,
            tp,
            ExpertPartition::contiguous(0, cfg.n_routed_experts),
            loader,
        )
    }

    pub fn load_range_with(
        experts_vb: &ShardedVarBuilder,
        cfg: &Glm5NextConfig,
        quant: &QuantizedConfig,
        tp: Glm5NextTpRank,
        expert_range: std::ops::Range<usize>,
        loader: Option<&Arc<Glm5NextDirectLoader>>,
    ) -> Result<Self> {
        Self::load_partition_with(
            experts_vb,
            cfg,
            quant,
            tp,
            ExpertPartition::from_range(expert_range),
            loader,
        )
    }

    pub fn load_partition_with(
        experts_vb: &ShardedVarBuilder,
        cfg: &Glm5NextConfig,
        quant: &QuantizedConfig,
        tp: Glm5NextTpRank,
        partition: ExpertPartition,
        loader: Option<&Arc<Glm5NextDirectLoader>>,
    ) -> Result<Self> {
        let partition = ExpertPartition::strided(partition.base, partition.stride, partition.count);
        let (h, inter) = (cfg.hidden_size, cfg.moe_intermediate_size);
        let host_experts = experts_vb.clone().set_device(candle_core::Device::Cpu);
        let spec = |out_dim, in_dim, split_axis| StackSpec {
            host_experts: &host_experts,
            quant,
            partition,
            out_dim,
            in_dim,
            split_axis,
            tp,
        };
        let (device, dtype) = (experts_vb.device(), experts_vb.dtype());
        let stack = |s: &StackSpec<'_>, name| {
            timed(LoadStep::Experts, || {
                nvfp4_stack(s, name, loader, device, dtype)
            })
        };
        Ok(Self {
            gate: stack(&spec(inter, h, ROW_DIM), GATE_PROJ)?,
            up: stack(&spec(inter, h, ROW_DIM), UP_PROJ)?,
            down: stack(&spec(h, inter, COL_DIM), DOWN_PROJ)?,
            swiglu_limit: cfg.swiglu_limit,
            partition,
            total_experts: cfg.n_routed_experts,
            prefill: glm5_next_tuning().moe_prefill,
        })
    }

    pub fn expert_base(&self) -> usize {
        self.partition.base
    }

    pub fn expert_stride(&self) -> usize {
        self.partition.stride
    }

    pub fn num_local_experts(&self) -> usize {
        self.partition.count
    }

    pub fn expert_partition(&self) -> ExpertPartition {
        self.partition
    }

    pub fn total_experts(&self) -> usize {
        self.total_experts
    }

    /// The same stacks running many-route passes as `prefill` says; a loaded value is the declared tuning's.
    pub fn with_prefill(mut self, prefill: MoePrefill) -> Self {
        self.prefill = prefill;
        self
    }

    pub fn prefill(&self) -> MoePrefill {
        self.prefill
    }

    fn filter_local_routes(&self, routes: Glm5NextRoutes<'_>) -> Result<(Tensor, Tensor)> {
        if self.partition.is_full(self.total_experts) {
            return Ok((routes.ids.clone(), routes.weights.clone()));
        }
        let (tokens, topk) = routes.ids.dims2()?;
        let raw_ids = routes.ids.flatten_all()?.to_vec1::<u32>()?;
        let raw_w = routes
            .weights
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let mut local_ids = Vec::with_capacity(raw_ids.len());
        let mut local_w = Vec::with_capacity(raw_w.len());
        for (&id, &w) in raw_ids.iter().zip(raw_w.iter()) {
            if let Some(local) = self.partition.map_local(id as usize) {
                local_ids.push(local as u32);
                local_w.push(w);
            } else {
                local_ids.push(0);
                local_w.push(0.0);
            }
        }
        let dev = routes.ids.device();
        Ok((
            Tensor::from_vec(local_ids, (tokens, topk), dev)?,
            Tensor::from_vec(local_w, (tokens, topk), dev)?.to_dtype(routes.weights.dtype())?,
        ))
    }

    /// This rank's partial `sum_k weights * down(swiglu(gate(x), up(x))) + shared` for `x: [tokens, hidden]`.
    pub fn forward(
        &self,
        x: &Tensor,
        routes: Glm5NextRoutes<'_>,
        shared: &Tensor,
    ) -> Result<Tensor> {
        #[cfg(feature = "v100")]
        if x.device().is_cuda() {
            let decoded = crate::v100::glm5_moe_nvfp4::moe_decode(
                &crate::v100::glm5_moe_nvfp4::Glm5Nvfp4Moe {
                    gate: &*self.gate,
                    up: &*self.up,
                    down: &*self.down,
                    x,
                    ids: routes.ids,
                    weights: routes.weights,
                    shared,
                    swiglu_limit: self.swiglu_limit,
                    expert_base: self.partition.base,
                    expert_stride: self.partition.stride,
                },
            )?;
            if let Some(out) = decoded {
                return out.to_dtype(x.dtype());
            }
        }
        self.forward_grouped(x, routes, shared)
    }

    /// A pass the fused decode did not take: past its route count the fused prefill kernels when `prefill` asks for
    /// them, else gate and up gathers, the clamped SwiGLU, the down gather and the weighted route sum.
    pub fn forward_grouped(
        &self,
        x: &Tensor,
        routes: Glm5NextRoutes<'_>,
        shared: &Tensor,
    ) -> Result<Tensor> {
        // Up to the decode route count the gathers run a split-K GEMV, whose f32 sums the fused kernels do not repeat.
        #[cfg(feature = "v100")]
        if self.prefill == MoePrefill::Fused
            && routes.ids.elem_count() > crate::v100::glm5_moe_nvfp4::DECODE_MAX_ROUTES
        {
            let fused = crate::v100::glm5_moe_prefill::moe_prefill(
                &crate::v100::glm5_moe_prefill::Glm5MoePrefill {
                    gate: &*self.gate,
                    up: &*self.up,
                    down: &*self.down,
                    x,
                    ids: routes.ids,
                    weights: routes.weights,
                    shared,
                    swiglu_limit: self.swiglu_limit,
                    expert_base: self.partition.base,
                    expert_stride: self.partition.stride,
                },
            )?;
            if let Some(out) = fused {
                return out.to_dtype(x.dtype());
            }
        }
        let (local_ids, local_weights) = self.filter_local_routes(routes)?;
        let x_routes = x.unsqueeze(1)?;
        let gate = self.gate.gather_forward(&x_routes, &local_ids)?;
        let up = self.up.gather_forward(&x_routes, &local_ids)?;
        let act = clamped_swiglu(&gate, &up, self.swiglu_limit)?;
        let ys = self.down.gather_forward(&act, &local_ids)?;
        #[cfg(feature = "v100")]
        if let Some(out) = crate::v100::glm5_moe_nvfp4::route_sum(&ys, &local_weights, shared)? {
            return out.to_dtype(x.dtype());
        }
        let routed = ys
            .to_dtype(DType::F32)?
            .broadcast_mul(&local_weights.to_dtype(DType::F32)?.unsqueeze(D::Minus1)?)?
            .sum(1)?;
        (routed + shared.to_dtype(DType::F32)?)?.to_dtype(x.dtype())
    }
}

struct RouterShard {
    rank: usize,
    world_size: usize,
    gather: AllGather,
}

/// A GLM-5.3 MoE block with NVFP4 routed experts and the FP16 shared expert.
pub struct Glm5NextMoeNvfp4 {
    /// `[experts, hidden]` f32, and as the checkpoint's bf16 for the fused decode block.
    router: Tensor,
    router_bf16: Option<Tensor>,
    #[cfg(feature = "v100")]
    router_f16: Option<Tensor>,
    #[cfg(feature = "v100")]
    router_shared_gate_up_f16: Option<Tensor>,
    e_score_correction_bias: Tensor,
    shared_experts: Glm5NextSharedExpert,
    /// The shared expert's contiguous f16 gate, up and down weights for the fused decode block.
    shared_dense: Option<[Tensor; 3]>,
    #[cfg(feature = "v100")]
    shared_w8: Option<[(Tensor, Tensor); 3]>,
    /// The fused decode block's router epilogue counter, one per block since blocks of different layers may overlap.
    #[cfg(feature = "v100")]
    route_counter: Option<Tensor>,
    experts: Glm5NextNvfp4Experts,
    route_shard: Option<RouterShard>,
    all_reduce: SumAllReduce,
    #[cfg(feature = "v100")]
    comm_overlap: Option<Arc<crate::v100::comm_overlap::CommOverlapEngine>>,
    num_experts_per_tok: usize,
    routed_scaling_factor: f32,
    norm_topk_prob: bool,
}

impl Glm5NextMoeNvfp4 {
    pub fn load(
        vb: ShardedVarBuilder,
        cfg: &Glm5NextConfig,
        comm: &Arc<Comm>,
        quant: &QuantizedConfig,
    ) -> Result<Self> {
        Self::load_rank(vb, cfg, comm, quant, Glm5NextTpRank::of(comm))
    }

    /// The block as rank `tp` holds it; `comm` only reduces, so one rank of a wider split loads on a single device.
    pub fn load_rank(
        vb: ShardedVarBuilder,
        cfg: &Glm5NextConfig,
        comm: &Arc<Comm>,
        quant: &QuantizedConfig,
        tp: Glm5NextTpRank,
    ) -> Result<Self> {
        Self::load_rank_with(vb, cfg, comm, quant, tp, None)
    }

    /// [`Self::load_rank`] reading the routed experts through the direct loader when given one.
    pub fn load_rank_with(
        vb: ShardedVarBuilder,
        cfg: &Glm5NextConfig,
        comm: &Arc<Comm>,
        quant: &QuantizedConfig,
        tp: Glm5NextTpRank,
        loader: Option<&Arc<Glm5NextDirectLoader>>,
    ) -> Result<Self> {
        Self::load_partitioned_with(
            vb,
            cfg,
            comm,
            quant,
            tp,
            tp,
            ExpertPartition::contiguous(0, cfg.n_routed_experts),
            true,
            loader,
        )
    }

    pub fn load_hybrid_ep2(
        vb: ShardedVarBuilder,
        cfg: &Glm5NextConfig,
        comm: &Arc<Comm>,
        quant: &QuantizedConfig,
        tp: Glm5NextTpRank,
    ) -> Result<Self> {
        Self::load_hybrid_ep2_with(vb, cfg, comm, quant, tp, None)
    }

    pub fn load_hybrid_ep2_with(
        vb: ShardedVarBuilder,
        cfg: &Glm5NextConfig,
        comm: &Arc<Comm>,
        quant: &QuantizedConfig,
        tp: Glm5NextTpRank,
        loader: Option<&Arc<Glm5NextDirectLoader>>,
    ) -> Result<Self> {
        if tp.world_size != EP2_WORLD_SIZE || !cfg.n_routed_experts.is_multiple_of(EP2_ISLANDS) {
            candle_core::bail!(
                "Hybrid EP=2 x Island-TP=4 requires TP=8 and even n_routed_experts, got {:?} / {}",
                tp,
                cfg.n_routed_experts
            );
        }
        let island = tp.rank / EP2_ISLAND_TP;
        let routed_tp = Glm5NextTpRank {
            rank: tp.rank % EP2_ISLAND_TP,
            world_size: EP2_ISLAND_TP,
        };
        let partition =
            ExpertPartition::ep2(island, cfg.n_routed_experts, ep2_interleave_enabled());
        Self::load_partitioned_with(
            vb, cfg, comm, quant, tp, routed_tp, partition, false, loader,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn load_partitioned_with(
        vb: ShardedVarBuilder,
        cfg: &Glm5NextConfig,
        comm: &Arc<Comm>,
        quant: &QuantizedConfig,
        shared_tp: Glm5NextTpRank,
        routed_tp: Glm5NextTpRank,
        partition: ExpertPartition,
        allow_route_shard: bool,
        loader: Option<&Arc<Glm5NextDirectLoader>>,
    ) -> Result<Self> {
        let (h, n_experts) = (cfg.hidden_size, cfg.n_routed_experts);
        let router = vb.pp("gate").get_with_hints_dtype(
            (n_experts, h),
            "weight",
            Shard::default(),
            DType::F32,
        )?;
        let router_bf16 = vb
            .device()
            .is_cuda()
            .then(|| {
                vb.pp("gate").get_with_hints_dtype(
                    (n_experts, h),
                    "weight",
                    Shard::default(),
                    DType::BF16,
                )
            })
            .transpose()?;
        #[cfg(feature = "v100")]
        let mut router_f16 = vb
            .device()
            .is_cuda()
            .then(|| router.to_dtype(DType::F16)?.contiguous())
            .transpose()?;
        let e_score_correction_bias = vb.pp("gate").get_with_hints_dtype(
            (n_experts,),
            "e_score_correction_bias",
            Shard::default(),
            DType::F32,
        )?;
        #[cfg(feature = "v100")]
        let fuse_router_arg = fuse_router_shared_enabled()
            .then_some(router_f16.as_ref())
            .flatten();
        #[cfg(not(feature = "v100"))]
        let fuse_router_arg: Option<&Tensor> = None;
        let (shared_experts, fused_router_shared) = Glm5NextSharedExpert::load_sharded_with_router(
            vb.pp("shared_experts"),
            cfg,
            shared_tp.shard(ROW_DIM),
            shared_tp.shard(COL_DIM),
            fuse_router_arg,
        )?;
        #[cfg(feature = "v100")]
        let router_shared_gate_up_f16 = if let Some(fused) = fused_router_shared {
            router_f16 = Some(fused.narrow(0, 0, n_experts)?);
            Some(fused)
        } else {
            None
        };
        #[cfg(not(feature = "v100"))]
        let _ = fused_router_shared;
        let shared_dense = shared_experts
            .dense_weights()
            .filter(|w| {
                w.iter()
                    .all(|t| t.dtype() == DType::F16 && t.device().is_cuda())
            })
            .map(|[g, u, d]| -> Result<[Tensor; 3]> {
                Ok([g.contiguous()?, u.contiguous()?, d.contiguous()?])
            })
            .transpose()?;
        #[cfg(feature = "v100")]
        let shared_w8 = shared_experts
            .w8_weights()
            .filter(|w| {
                w.iter().all(|(q, s)| {
                    q.dtype() == DType::U8
                        && s.dtype() == DType::F16
                        && q.device().is_cuda()
                        && s.device().is_cuda()
                })
            })
            .map(
                |[(gq, gs), (uq, us), (dq, ds)]| -> Result<[(Tensor, Tensor); 3]> {
                    Ok([
                        (gq.contiguous()?, gs.contiguous()?),
                        (uq.contiguous()?, us.contiguous()?),
                        (dq.contiguous()?, ds.contiguous()?),
                    ])
                },
            )
            .transpose()?;
        #[cfg(feature = "v100")]
        let route_counter = vb
            .device()
            .is_cuda()
            .then(|| crate::v100::glm5_moe_nvfp4::new_route_counter(vb.device()))
            .transpose()?;
        let experts = Glm5NextNvfp4Experts::load_partition_with(
            &vb.pp("experts"),
            cfg,
            quant,
            routed_tp,
            partition,
            loader,
        )?;
        let route_shard = (allow_route_shard && comm.world_size() > 1).then(|| RouterShard {
            rank: comm.rank(),
            world_size: comm.world_size(),
            gather: AllGather::new(comm, 0),
        });
        #[cfg(feature = "v100")]
        let comm_overlap =
            crate::v100::comm_overlap::CommOverlapEngine::for_comm(comm, vb.device())?;
        Ok(Self {
            router,
            router_bf16,
            #[cfg(feature = "v100")]
            router_f16,
            #[cfg(feature = "v100")]
            router_shared_gate_up_f16,
            e_score_correction_bias,
            shared_experts,
            shared_dense,
            #[cfg(feature = "v100")]
            shared_w8,
            #[cfg(feature = "v100")]
            route_counter,
            experts,
            route_shard,
            all_reduce: SumAllReduce::new(comm),
            #[cfg(feature = "v100")]
            comm_overlap,
            num_experts_per_tok: cfg.num_experts_per_tok,
            routed_scaling_factor: cfg.routed_scaling_factor as f32,
            norm_topk_prob: cfg.norm_topk_prob,
        })
    }

    pub fn experts(&self) -> &Glm5NextNvfp4Experts {
        &self.experts
    }

    /// The same block running prefill passes of its routed experts as `prefill` says.
    pub fn with_prefill(mut self, prefill: MoePrefill) -> Self {
        self.experts = self.experts.with_prefill(prefill);
        self
    }

    fn route_slice(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let logits = x.to_dtype(DType::F32)?.matmul(&self.router.t()?)?;
        route_top_k(
            &logits,
            &self.e_score_correction_bias,
            self.num_experts_per_tok,
            self.routed_scaling_factor,
            self.norm_topk_prob,
        )
    }

    /// `(weights, ids)` `[tokens, topk]` for `x: [tokens, hidden]`: sigmoid scores plus the correction bias select,
    /// the unbiased scores weigh, normalized and times the routed scaling factor.
    pub fn route(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let (rows, hidden) = x.dims2()?;
        #[cfg(feature = "v100")]
        if let Some(router_f16) = &self.router_f16 {
            let (n_experts, _) = router_f16.dims2()?;
            let decode_max_rows =
                crate::v100::glm5_moe_nvfp4::DECODE_MAX_ROUTES / self.num_experts_per_tok.max(1);
            if crate::v100::enabled()
                && rows > decode_max_rows
                && n_experts.is_multiple_of(ROUTER_TC_ALIGN)
                && hidden.is_multiple_of(ROUTER_TC_ALIGN)
            {
                let logits = router_gemm_f16_to_f32(x, router_f16)?;
                return route_top_k(
                    &logits,
                    &self.e_score_correction_bias,
                    self.num_experts_per_tok,
                    self.routed_scaling_factor,
                    self.norm_topk_prob,
                );
            }
        }
        let Some(shard) = &self.route_shard else {
            return self.route_slice(x);
        };
        if rows < ROUTE_SHARD_MIN_ROWS {
            return self.route_slice(x);
        }
        let per_rank = rows.div_ceil(shard.world_size);
        let start = (shard.rank * per_rank).min(rows);
        let len = (rows - start).min(per_rank);
        let local_x = if len == per_rank {
            x.narrow(0, start, per_rank)?
        } else if len == 0 {
            Tensor::zeros((per_rank, hidden), x.dtype(), x.device())?
        } else {
            let valid = x.narrow(0, start, len)?;
            let pad = Tensor::zeros((per_rank - len, hidden), x.dtype(), x.device())?;
            Tensor::cat(&[&valid, &pad], 0)?
        };
        let (local_weights, local_ids) = self.route_slice(&local_x)?;
        let weights = shard
            .gather
            .all_gather(&local_weights)?
            .narrow(0, 0, rows)?;
        let ids = shard.gather.all_gather(&local_ids)?.narrow(0, 0, rows)?;
        Ok((weights, ids))
    }

    #[cfg(feature = "v100")]
    fn fused_block(
        &self,
        x: &Tensor,
        plan: crate::v100::glm5_moe_nvfp4::Glm5Nvfp4BlockPlan,
    ) -> Result<Option<(Tensor, Tensor, Tensor)>> {
        let (Some([shared_gate, shared_up, shared_down]), Some(router), Some(route_counter)) =
            (&self.shared_dense, &self.router_bf16, &self.route_counter)
        else {
            return Ok(None);
        };
        if !self.norm_topk_prob {
            return Ok(None);
        }
        crate::v100::glm5_moe_nvfp4::moe_block_decode(
            &crate::v100::glm5_moe_nvfp4::Glm5Nvfp4Block {
                gate: &*self.experts.gate,
                up: &*self.experts.up,
                down: &*self.experts.down,
                dense: crate::v100::glm5_moe_nvfp4::Glm5Nvfp4Dense {
                    router,
                    bias: &self.e_score_correction_bias,
                    shared_gate,
                    shared_up,
                    shared_down,
                    shared_w8: self.shared_w8.as_ref(),
                },
                x,
                route_counter,
                plan,
                topk: self.num_experts_per_tok,
                route_scale: self.routed_scaling_factor,
                swiglu_limit: self.experts.swiglu_limit,
                expert_base: self.experts.expert_base(),
                expert_stride: self.experts.expert_stride(),
            },
        )
    }

    #[cfg(feature = "v100")]
    fn fused_route_and_shared_act(&self, x: &Tensor) -> Result<Option<(Tensor, Tensor, Tensor)>> {
        let Some(fused_w) = &self.router_shared_gate_up_f16 else {
            return Ok(None);
        };
        if !self.norm_topk_prob || !crate::v100::enabled() {
            return Ok(None);
        }
        let (rows, hidden) = x.dims2()?;
        let decode_max_rows =
            crate::v100::glm5_moe_nvfp4::DECODE_MAX_ROUTES / self.num_experts_per_tok.max(1);
        if rows <= decode_max_rows
            || !hidden.is_multiple_of(ROUTER_TC_ALIGN)
            || x.dtype() != DType::F16
            || !x.device().is_cuda()
        {
            return Ok(None);
        }
        let (n_experts, _) = self.router.dims2()?;
        let (fused_rows, wk) = fused_w.dims2()?;
        if wk != hidden
            || fused_rows <= n_experts
            || !(fused_rows - n_experts).is_multiple_of(2)
            || !fused_rows.is_multiple_of(ROUTER_TC_ALIGN)
            || self.num_experts_per_tok != crate::v100::glm5_moe_nvfp4::GLM5_ROUTE_TOPK
            || n_experts > crate::v100::glm5_moe_nvfp4::MAX_ROUTE_EXPERTS
        {
            return Ok(None);
        }
        let shared_inter = (fused_rows - n_experts) / 2;
        let fused_out = router_shared_gemm_f16(x, fused_w)?;
        crate::v100::glm5_moe_nvfp4::fused_route_swiglu_f16(
            &fused_out,
            &self.e_score_correction_bias,
            n_experts,
            shared_inter,
            self.routed_scaling_factor,
            self.shared_experts.swiglu_limit(),
        )
    }

    #[cfg(feature = "v100")]
    fn make_direct_shared_down(
        &self,
        shared_act: Tensor,
    ) -> Result<Option<crate::v100::glm5_moe_prefill::DirectSharedDown>> {
        if !fuse_router_shared_enabled() {
            return Ok(None);
        }
        if let Some([_, _, down_f16]) = &self.shared_dense {
            return crate::v100::glm5_moe_prefill::DirectSharedDown::new_f16(
                shared_act,
                down_f16.clone(),
            );
        }
        if let Some(dense) = super::dense::lookup_v100_dense(&**self.shared_experts.down_proj()) {
            return crate::v100::glm5_moe_prefill::DirectSharedDown::new_w8(shared_act, dense);
        }
        Ok(None)
    }

    /// This rank's partial output for `x: [tokens, hidden]` with the routing it used, `(out, weights, ids)`: the
    /// fused decode block for few tokens, else the router, shared expert and experts one after another.
    pub fn forward_routed(&self, x: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
        #[cfg(feature = "v100")]
        if let Some((out, weights, ids)) =
            self.fused_block(x, crate::v100::glm5_moe_nvfp4::Glm5Nvfp4BlockPlan::Fused)?
        {
            return Ok((out.to_dtype(x.dtype())?, weights, ids));
        }
        #[cfg(feature = "v100")]
        if self.experts.prefill == MoePrefill::Fused {
            if let Some((weights, ids, shared_act)) = self.fused_route_and_shared_act(x)? {
                if let Some(ds) = self.make_direct_shared_down(shared_act.clone())? {
                    let _guard = crate::v100::glm5_moe_prefill::SharedDownDirectGuard::enter(ds);
                    if let Some(out) = crate::v100::glm5_moe_prefill::moe_prefill(
                        &crate::v100::glm5_moe_prefill::Glm5MoePrefill {
                            gate: &*self.experts.gate,
                            up: &*self.experts.up,
                            down: &*self.experts.down,
                            x,
                            ids: &ids,
                            weights: &weights,
                            shared: x,
                            swiglu_limit: self.experts.swiglu_limit,
                            expert_base: self.experts.expert_base(),
                            expert_stride: self.experts.expert_stride(),
                        },
                    )? {
                        return Ok((out.to_dtype(x.dtype())?, weights, ids));
                    }
                }
                let shared = self.shared_experts.down_proj().forward(&shared_act)?;
                let out = self.experts.forward(
                    x,
                    Glm5NextRoutes {
                        ids: &ids,
                        weights: &weights,
                    },
                    &shared,
                )?;
                return Ok((out, weights, ids));
            }
        }
        let (weights, ids) = self.route(x)?;
        let shared = self.shared_experts.forward_partial(x)?;
        let out = self.experts.forward(
            x,
            Glm5NextRoutes {
                ids: &ids,
                weights: &weights,
            },
            &shared,
        )?;
        Ok((out, weights, ids))
    }

    /// This rank's partial output for `x: [b, s, hidden]`, before the tensor-parallel reduction.
    pub fn forward_partial(&self, x: &Tensor) -> Result<Tensor> {
        let (b, s, h) = x.dims3()?;
        let (out, _, _) = self.forward_routed(&x.reshape((b * s, h))?)?;
        out.reshape((b, s, h))
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "v100")]
        if let Some(ov) = self.comm_overlap.as_ref().filter(|o| {
            self.experts.prefill == MoePrefill::Fused && o.admits_moe(x, &*self.experts.gate)
        }) {
            let (b, s, h) = x.dims3()?;
            let x2d = x.reshape((b * s, h))?.contiguous()?;
            if crate::v100::comm_overlap::moe_2half_enabled()
                && b * s >= crate::v100::comm_overlap::moe_2half_min_rows()
            {
                let _direct_scope = crate::v100::glm5_moe_prefill::SharedDownDirectGuard::scoped();
                if let Some(out) = ov.overlap_moe_2half_allreduce(
                    &crate::v100::comm_overlap::Moe2HalfCtx {
                        gate: &*self.experts.gate,
                        up: &*self.experts.up,
                        down: &*self.experts.down,
                        x2d: &x2d,
                        swiglu_limit: self.experts.swiglu_limit,
                        expert_base: self.experts.expert_base(),
                        expert_stride: self.experts.expert_stride(),
                        out_shape: (b, s, h),
                    },
                    |start, len| {
                        let xh = x2d.narrow(0, start, len)?.contiguous()?;
                        if let Some((weights, ids, shared_act)) =
                            self.fused_route_and_shared_act(&xh)?
                        {
                            if let Some(ds) = self.make_direct_shared_down(shared_act.clone())? {
                                crate::v100::glm5_moe_prefill::set_direct_shared(Some(ds));
                                return Ok((weights, ids, xh));
                            }
                            crate::v100::glm5_moe_prefill::set_direct_shared(None);
                            let shared = self.shared_experts.down_proj().forward(&shared_act)?;
                            return Ok((weights, ids, shared));
                        }
                        crate::v100::glm5_moe_prefill::set_direct_shared(None);
                        let (weights, ids) = self.route(&xh)?;
                        let shared = self.shared_experts.forward_partial(&xh)?;
                        Ok((weights, ids, shared))
                    },
                )? {
                    return Ok(out);
                }
            }
            if let Some((weights, ids, shared_act)) = self.fused_route_and_shared_act(&x2d)? {
                if let Some(ds) = self.make_direct_shared_down(shared_act.clone())? {
                    let _guard = crate::v100::glm5_moe_prefill::SharedDownDirectGuard::enter(ds);
                    if let Some(out) = ov.overlap_moe_down_allreduce_2band(
                        &crate::v100::glm5_moe_prefill::Glm5MoePrefill {
                            gate: &*self.experts.gate,
                            up: &*self.experts.up,
                            down: &*self.experts.down,
                            x: &x2d,
                            ids: &ids,
                            weights: &weights,
                            shared: &x2d,
                            swiglu_limit: self.experts.swiglu_limit,
                            expert_base: self.experts.expert_base(),
                            expert_stride: self.experts.expert_stride(),
                        },
                        (b, s, h),
                    )? {
                        return Ok(out);
                    }
                } else {
                    let shared = self.shared_experts.down_proj().forward(&shared_act)?;
                    if let Some(out) = ov.overlap_moe_down_allreduce_2band(
                        &crate::v100::glm5_moe_prefill::Glm5MoePrefill {
                            gate: &*self.experts.gate,
                            up: &*self.experts.up,
                            down: &*self.experts.down,
                            x: &x2d,
                            ids: &ids,
                            weights: &weights,
                            shared: &shared,
                            swiglu_limit: self.experts.swiglu_limit,
                            expert_base: self.experts.expert_base(),
                            expert_stride: self.experts.expert_stride(),
                        },
                        (b, s, h),
                    )? {
                        return Ok(out);
                    }
                }
            } else {
                let (weights, ids) = self.route(&x2d)?;
                let shared = self.shared_experts.forward_partial(&x2d)?;
                if let Some(out) = ov.overlap_moe_down_allreduce_2band(
                    &crate::v100::glm5_moe_prefill::Glm5MoePrefill {
                        gate: &*self.experts.gate,
                        up: &*self.experts.up,
                        down: &*self.experts.down,
                        x: &x2d,
                        ids: &ids,
                        weights: &weights,
                        shared: &shared,
                        swiglu_limit: self.experts.swiglu_limit,
                        expert_base: self.experts.expert_base(),
                        expert_stride: self.experts.expert_stride(),
                    },
                    (b, s, h),
                )? {
                    return Ok(out);
                }
            }
        }
        self.all_reduce.sum_all_reduce(&self.forward_partial(x)?)
    }
}

#[cfg(feature = "v100")]
fn router_cuda_ptr(t: &Tensor) -> Result<u64> {
    use candle_core::{cuda_backend::cudarc::driver::DevicePtr, Storage};

    let (storage, layout) = t.storage_and_layout();
    let Storage::Cuda(storage) = &*storage else {
        candle_core::bail!("expected a CUDA tensor");
    };
    Ok(match t.dtype() {
        DType::F16 => {
            let slice = storage.as_cuda_slice::<half::f16>()?;
            slice
                .slice(layout.start_offset()..)
                .device_ptr(slice.stream())
                .0
        }
        DType::F32 => {
            let slice = storage.as_cuda_slice::<f32>()?;
            slice
                .slice(layout.start_offset()..)
                .device_ptr(slice.stream())
                .0
        }
        other => candle_core::bail!("unsupported router tensor dtype {other:?}"),
    })
}

/// Tensor-core `logits = x_f16 @ router_f16^T` with f32 accumulation and f32 output, deterministic across TP ranks.
#[cfg(feature = "v100")]
fn router_gemm_f16_to_f32(x: &Tensor, router_f16: &Tensor) -> Result<Tensor> {
    use std::ffi::c_void;

    use candle_core::cuda_backend::{
        cudarc::cublas::{result::gemm_ex, sys},
        WrapErr,
    };

    const ALPHA: f32 = 1.0;
    const BETA: f32 = 0.0;
    let (rows, k) = x.dims2()?;
    let (n_experts, wk) = router_f16.dims2()?;
    if wk != k {
        candle_core::bail!("router [{n_experts}, {wk}] does not match x [{rows}, {k}]");
    }
    let x_f16 = x.to_dtype(DType::F16)?.contiguous()?;
    let w_f16 = router_f16.contiguous()?;
    let c_int = |v: usize| i32::try_from(v).map_err(candle_core::Error::wrap);
    let cuda = x.device().as_cuda_device()?;
    cuda.cuda_stream()
        .context()
        .bind_to_thread()
        .map_err(candle_core::Error::wrap)?;
    let blas = cuda.cublas_handle();
    // Safety: cuBLAS writes all rows * n_experts f32 logits because BETA is 0.
    let logits = unsafe { Tensor::empty((rows, n_experts), DType::F32, x.device())? };
    mistralrs_quant::v100_retain_capture_tensors([&w_f16, &x_f16, &logits])?;
    unsafe {
        gemm_ex(
            *blas.handle(),
            sys::cublasOperation_t::CUBLAS_OP_T,
            sys::cublasOperation_t::CUBLAS_OP_N,
            c_int(n_experts)?,
            c_int(rows)?,
            c_int(k)?,
            std::ptr::from_ref(&ALPHA).cast::<c_void>(),
            router_cuda_ptr(&w_f16)? as *const c_void,
            sys::cudaDataType_t::CUDA_R_16F,
            c_int(k)?,
            router_cuda_ptr(&x_f16)? as *const c_void,
            sys::cudaDataType_t::CUDA_R_16F,
            c_int(k)?,
            std::ptr::from_ref(&BETA).cast::<c_void>(),
            router_cuda_ptr(&logits)? as *mut c_void,
            sys::cudaDataType_t::CUDA_R_32F,
            c_int(n_experts)?,
            sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
        )
    }
    .w()?;
    Ok(logits)
}

/// Tensor-core `[router; shared_gate; shared_up]` GEMM (`x_f16 @ fused_w^T`) with f32 accumulation and f16 output.
#[cfg(feature = "v100")]
fn router_shared_gemm_f16(x: &Tensor, fused_w: &Tensor) -> Result<Tensor> {
    use std::ffi::c_void;

    use candle_core::cuda_backend::{
        cudarc::cublas::{result::gemm_ex, sys},
        WrapErr,
    };

    const ALPHA: f32 = 1.0;
    const BETA: f32 = 0.0;
    let (rows, k) = x.dims2()?;
    let (out_cols, wk) = fused_w.dims2()?;
    if wk != k {
        candle_core::bail!("fused router+shared [{out_cols}, {wk}] does not match x [{rows}, {k}]");
    }
    let x_f16 = x.to_dtype(DType::F16)?.contiguous()?;
    let w_f16 = fused_w.contiguous()?;
    let c_int = |v: usize| i32::try_from(v).map_err(candle_core::Error::wrap);
    let cuda = x.device().as_cuda_device()?;
    cuda.cuda_stream()
        .context()
        .bind_to_thread()
        .map_err(candle_core::Error::wrap)?;
    let blas = cuda.cublas_handle();
    // Safety: cuBLAS writes every element of out because BETA is 0.
    let out = unsafe { Tensor::empty((rows, out_cols), DType::F16, x.device())? };
    mistralrs_quant::v100_retain_capture_tensors([&w_f16, &x_f16, &out])?;
    unsafe {
        gemm_ex(
            *blas.handle(),
            sys::cublasOperation_t::CUBLAS_OP_T,
            sys::cublasOperation_t::CUBLAS_OP_N,
            c_int(out_cols)?,
            c_int(rows)?,
            c_int(k)?,
            std::ptr::from_ref(&ALPHA).cast::<c_void>(),
            router_cuda_ptr(&w_f16)? as *const c_void,
            sys::cudaDataType_t::CUDA_R_16F,
            c_int(k)?,
            router_cuda_ptr(&x_f16)? as *const c_void,
            sys::cudaDataType_t::CUDA_R_16F,
            c_int(k)?,
            std::ptr::from_ref(&BETA).cast::<c_void>(),
            router_cuda_ptr(&out)? as *mut c_void,
            sys::cudaDataType_t::CUDA_R_16F,
            c_int(out_cols)?,
            sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
        )
    }
    .w()?;
    Ok(out)
}

#[cfg(test)]
mod htp8_moe_tests {
    use std::{collections::HashMap, sync::Arc};

    use candle_core::{DType, Device, Tensor};
    use float8::F8E4M3;
    use mistralrs_quant::{Comm, Id, QuantizedConfig, ShardedSafeTensors, ShardedVarBuilder};

    use super::{
        ep2_interleave_enabled, parse_ep2_interleave, parse_flag_default_on, ExpertPartition,
        Glm5NextMoeNvfp4, Glm5NextNvfp4Experts, Glm5NextRoutes, Glm5NextTpRank,
        FUSE_ROUTER_SHARED_ENV, NVFP4_FAST_PACK_ENV,
    };
    use crate::models::glm5_next::config::{Glm5NextConfig, Glm5NextLayerType};

    fn tiny_moe_cfg() -> Glm5NextConfig {
        Glm5NextConfig {
            vocab_size: 256,
            hidden_size: 64,
            intermediate_size: 128,
            moe_intermediate_size: 128,
            num_hidden_layers: 2,
            nextn_predict_layers: 1,
            num_attention_heads: 16,
            linear_num_heads: 16,
            linear_head_dim: 16,
            linear_conv_kernel_dim: 4,
            kda_gate_lower_bound: -5.0,
            q_lora_rank: 64,
            kv_lora_rank: 64,
            qk_nope_head_dim: 32,
            qk_rope_head_dim: 0,
            v_head_dim: 32,
            index_n_heads: 8,
            index_head_dim: 32,
            index_topk: 32,
            kpool_size: 4,
            first_k_dense_replace: 0,
            n_routed_experts: 16,
            n_shared_experts: 1,
            num_experts_per_tok: 8,
            routed_scaling_factor: 2.5,
            norm_topk_prob: true,
            swiglu_limit: 7.0,
            shared_swiglu_limit: 7.0,
            mhc_expansion_rate: 4,
            mhc_sinkhorn_iters: 4,
            mhc_norm_eps: 1e-6,
            rms_norm_eps: 1e-5,
            layer_norm_eps: 1e-5,
            max_position_embeddings: 1024,
            tie_word_embeddings: false,
            layer_types: vec![
                Glm5NextLayerType::LinearAttention,
                Glm5NextLayerType::MlaAttention,
            ],
        }
    }

    fn synth_nvfp4_moe_vb(
        cfg: &Glm5NextConfig,
        dev: &Device,
    ) -> (ShardedVarBuilder, QuantizedConfig) {
        let quant: QuantizedConfig =
            serde_json::from_str(r#"{"quant_method": "modelopt", "quant_algo": "NVFP4"}"#)
                .expect("valid modelopt nvfp4 json");
        let mut map: HashMap<String, Tensor> = HashMap::new();
        let h = cfg.hidden_size;
        let inter = cfg.moe_intermediate_size;
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next_f32 = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (((seed >> 33) as i32 % 2001) - 1000) as f32 * 0.0005
        };

        let router_vals: Vec<f32> = (0..(cfg.n_routed_experts * h))
            .map(|_| next_f32())
            .collect();
        map.insert(
            "gate.weight".to_string(),
            Tensor::from_vec(router_vals, (cfg.n_routed_experts, h), dev).unwrap(),
        );
        let bias_vals: Vec<f32> = (0..cfg.n_routed_experts)
            .map(|_| next_f32() * 0.2)
            .collect();
        map.insert(
            "gate.e_score_correction_bias".to_string(),
            Tensor::from_vec(bias_vals, (cfg.n_routed_experts,), dev).unwrap(),
        );

        for (proj, rows, cols) in [
            ("gate_proj", inter, h),
            ("up_proj", inter, h),
            ("down_proj", h, inter),
        ] {
            let vals: Vec<f32> = (0..(rows * cols)).map(|_| next_f32()).collect();
            map.insert(
                format!("shared_experts.{proj}.weight"),
                Tensor::from_vec(vals, (rows, cols), dev).unwrap(),
            );
        }

        for e in 0..cfg.n_routed_experts {
            for (proj, rows, cols) in [
                ("gate_proj", inter, h),
                ("up_proj", inter, h),
                ("down_proj", h, inter),
            ] {
                let w_bytes: Vec<u8> = (0..(rows * (cols / 2)))
                    .map(|_| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                        let lo = ((seed >> 40) as u8) & 0x07;
                        let hi = ((seed >> 48) as u8) & 0x07;
                        lo | (hi << 4)
                    })
                    .collect();
                let s_vals: Vec<F8E4M3> = (0..(rows * (cols / 16)))
                    .map(|k| F8E4M3::from_f32(0.25 + ((k + e) % 5) as f32 * 0.125))
                    .collect();
                map.insert(
                    format!("experts.{e}.{proj}.weight"),
                    Tensor::from_vec(w_bytes, (rows, cols / 2), dev).unwrap(),
                );
                map.insert(
                    format!("experts.{e}.{proj}.weight_scale"),
                    Tensor::from_vec(s_vals, (rows, cols / 16), dev).unwrap(),
                );
                map.insert(
                    format!("experts.{e}.{proj}.weight_scale_2"),
                    Tensor::new(0.05f32, dev).unwrap(),
                );
                map.insert(
                    format!("experts.{e}.{proj}.input_scale"),
                    Tensor::new(1.0f32, dev).unwrap(),
                );
            }
        }
        (
            ShardedSafeTensors::wrap(map, DType::F32, dev.clone()),
            quant,
        )
    }

    #[test]
    fn hybrid_ep2_island_tp4_matches_unsharded_and_flat_tp8() -> candle_core::Result<()> {
        let dev = Device::Cpu;
        let cfg = tiny_moe_cfg();
        let (vb, quant) = synth_nvfp4_moe_vb(&cfg, &dev);
        let comm = Arc::new(Comm::from_device(Id::new(), &dev, 0, 1)?);

        let ref_moe = Glm5NextMoeNvfp4::load_rank(
            vb.clone(),
            &cfg,
            &comm,
            &quant,
            Glm5NextTpRank {
                rank: 0,
                world_size: 1,
            },
        )?;
        let x_vals: Vec<f32> = (0..(5 * cfg.hidden_size))
            .map(|i| ((i as f32 * 0.137).sin()) * 0.8)
            .collect();
        let x = Tensor::from_vec(x_vals, (1, 5, cfg.hidden_size), &dev)?;
        let want = ref_moe.forward_partial(&x)?;

        let mut flat_sum = Tensor::zeros(want.dims(), DType::F32, &dev)?;
        for rank in 0..8 {
            let flat_r = Glm5NextMoeNvfp4::load_rank(
                vb.clone(),
                &cfg,
                &comm,
                &quant,
                Glm5NextTpRank {
                    rank,
                    world_size: 8,
                },
            )?;
            flat_sum = (&flat_sum + flat_r.forward_partial(&x)?)?;
        }

        let interleaved = ep2_interleave_enabled();
        let want_stride = if interleaved { 2 } else { 1 };
        let mut island0 = Tensor::zeros(want.dims(), DType::F32, &dev)?;
        let mut island1 = Tensor::zeros(want.dims(), DType::F32, &dev)?;
        for rank in 0..8 {
            let ep_r = Glm5NextMoeNvfp4::load_hybrid_ep2(
                vb.clone(),
                &cfg,
                &comm,
                &quant,
                Glm5NextTpRank {
                    rank,
                    world_size: 8,
                },
            )?;
            let want_base = if interleaved {
                rank / 4
            } else if rank < 4 {
                0
            } else {
                8
            };
            assert_eq!(ep_r.experts().num_local_experts(), 8);
            assert_eq!(ep_r.experts().expert_stride(), want_stride);
            assert_eq!(ep_r.experts().expert_base(), want_base);
            let part = ep_r.forward_partial(&x)?;
            if rank < 4 {
                island0 = (&island0 + part)?;
            } else {
                island1 = (&island1 + part)?;
            }
        }
        let got_htp = (&island0 + &island1)?;

        let diff_ref = (&got_htp - &want)?.abs()?.max_all()?.to_scalar::<f32>()?;
        let diff_flat = (&got_htp - &flat_sum)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(
            diff_ref <= 1e-4,
            "hybrid_ep2 vs unsharded max_abs={diff_ref}"
        );
        assert!(
            diff_flat <= 1e-4,
            "hybrid_ep2 vs flat_tp8 max_abs={diff_flat}"
        );

        for interleave in [false, true] {
            let mut sum = Tensor::zeros(want.dims(), DType::F32, &dev)?;
            for rank in 0..8 {
                let ep_r = Glm5NextMoeNvfp4::load_partitioned_with(
                    vb.clone(),
                    &cfg,
                    &comm,
                    &quant,
                    Glm5NextTpRank {
                        rank,
                        world_size: 8,
                    },
                    Glm5NextTpRank {
                        rank: rank % 4,
                        world_size: 4,
                    },
                    ExpertPartition::ep2(rank / 4, cfg.n_routed_experts, interleave),
                    false,
                    None,
                )?;
                sum = (&sum + ep_r.forward_partial(&x)?)?;
            }
            let d = (&sum - &want)?.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(
                d <= 1e-4,
                "hybrid_ep2 interleave={interleave} vs unsharded max_abs={d}"
            );
        }
        Ok(())
    }

    #[test]
    fn expert_partition_ep2_coverage_roundtrip_and_env() {
        const TOTAL_EXPERTS: usize = 288;
        const PER_ISLAND: usize = TOTAL_EXPERTS / 2;

        for (interleave, want_stride, want_bases) in [
            (false, 1usize, [0usize, PER_ISLAND]),
            (true, 2usize, [0usize, 1usize]),
        ] {
            let p0 = ExpertPartition::ep2(0, TOTAL_EXPERTS, interleave);
            let p1 = ExpertPartition::ep2(1, TOTAL_EXPERTS, interleave);
            assert_eq!(p0.base, want_bases[0]);
            assert_eq!(p1.base, want_bases[1]);
            assert_eq!(p0.stride, want_stride);
            assert_eq!(p1.stride, want_stride);
            assert_eq!(p0.count, PER_ISLAND);
            assert_eq!(p1.count, PER_ISLAND);
            assert!(!p0.is_full(TOTAL_EXPERTS));
            assert!(!p1.is_full(TOTAL_EXPERTS));

            let g0: Vec<usize> = p0.iter().collect();
            let g1: Vec<usize> = p1.iter().collect();
            assert_eq!(g0.len(), PER_ISLAND);
            assert_eq!(g1.len(), PER_ISLAND);
            if interleave {
                assert!(g0.iter().all(|&g| g.is_multiple_of(2)));
                assert!(g1.iter().all(|&g| !g.is_multiple_of(2)));
            } else {
                assert_eq!(g0, (0..PER_ISLAND).collect::<Vec<_>>());
                assert_eq!(g1, (PER_ISLAND..TOTAL_EXPERTS).collect::<Vec<_>>());
            }

            for local in 0..PER_ISLAND {
                let id0 = p0.global_id(local);
                let id1 = p1.global_id(local);
                assert_eq!(g0[local], id0);
                assert_eq!(g1[local], id1);
                assert_eq!(p0.map_local(id0), Some(local));
                assert_eq!(p1.map_local(id0), None);
                assert_eq!(p1.map_local(id1), Some(local));
                assert_eq!(p0.map_local(id1), None);
            }
            assert_eq!(p0.map_local(TOTAL_EXPERTS), None);
            assert_eq!(p1.map_local(TOTAL_EXPERTS), None);
            assert_eq!(p0.map_local(TOTAL_EXPERTS + 1), None);
            assert_eq!(p1.map_local(TOTAL_EXPERTS + 1), None);

            let mut union = Vec::with_capacity(TOTAL_EXPERTS);
            union.extend_from_slice(&g0);
            union.extend_from_slice(&g1);
            union.sort_unstable();
            assert_eq!(union, (0..TOTAL_EXPERTS).collect::<Vec<_>>());
        }

        assert!(ExpertPartition::contiguous(0, TOTAL_EXPERTS).is_full(TOTAL_EXPERTS));
        assert_eq!(
            ExpertPartition::from_range(PER_ISLAND..TOTAL_EXPERTS),
            ExpertPartition::ep2(1, TOTAL_EXPERTS, false)
        );

        assert!(parse_ep2_interleave(None));
        for val in ["", "1", "true", "TRUE", "on", "yes"] {
            assert!(parse_ep2_interleave(Some(val)), "expected true for `{val}`");
        }
        for val in ["0", " 0 ", "false", "FALSE", "off", "Off"] {
            assert!(
                !parse_ep2_interleave(Some(val)),
                "expected false for `{val}`"
            );
        }
    }

    #[test]
    fn filter_local_routes_interleaved_ep2_sums_to_full() -> candle_core::Result<()> {
        let dev = Device::Cpu;
        let cfg = tiny_moe_cfg();
        let (vb, quant) = synth_nvfp4_moe_vb(&cfg, &dev);
        let tp = Glm5NextTpRank {
            rank: 0,
            world_size: 1,
        };
        let experts_vb = vb.pp("experts");
        let full = Glm5NextNvfp4Experts::load_partition_with(
            &experts_vb,
            &cfg,
            &quant,
            tp,
            ExpertPartition::contiguous(0, cfg.n_routed_experts),
            None,
        )?;
        let island0 = Glm5NextNvfp4Experts::load_partition_with(
            &experts_vb,
            &cfg,
            &quant,
            tp,
            ExpertPartition::ep2(0, cfg.n_routed_experts, true),
            None,
        )?;
        let island1 = Glm5NextNvfp4Experts::load_partition_with(
            &experts_vb,
            &cfg,
            &quant,
            tp,
            ExpertPartition::ep2(1, cfg.n_routed_experts, true),
            None,
        )?;

        let tokens = 3usize;
        let topk = cfg.num_experts_per_tok;
        let ids_raw: Vec<u32> = vec![
            0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15, 0, 1, 4, 5, 10, 11, 14, 15,
        ];
        let w_raw: Vec<f32> = (0..ids_raw.len())
            .map(|i| 0.1 + (i % 7) as f32 * 0.05)
            .collect();
        let ids = Tensor::from_vec(ids_raw.clone(), (tokens, topk), &dev)?;
        let weights = Tensor::from_vec(w_raw.clone(), (tokens, topk), &dev)?;
        let routes = Glm5NextRoutes {
            ids: &ids,
            weights: &weights,
        };

        let (ids0_t, w0_t) = island0.filter_local_routes(routes)?;
        let (ids1_t, w1_t) = island1.filter_local_routes(routes)?;
        let ids0 = ids0_t.flatten_all()?.to_vec1::<u32>()?;
        let w0 = w0_t.flatten_all()?.to_vec1::<f32>()?;
        let ids1 = ids1_t.flatten_all()?.to_vec1::<u32>()?;
        let w1 = w1_t.flatten_all()?.to_vec1::<f32>()?;
        for (i, (&g, &w)) in ids_raw.iter().zip(&w_raw).enumerate() {
            if g.is_multiple_of(2) {
                assert_eq!(ids0[i], g / 2);
                assert_eq!(w0[i], w);
                assert_eq!(ids1[i], 0);
                assert_eq!(w1[i], 0.0);
            } else {
                assert_eq!(ids0[i], 0);
                assert_eq!(w0[i], 0.0);
                assert_eq!(ids1[i], (g - 1) / 2);
                assert_eq!(w1[i], w);
            }
            assert!(((w0[i] + w1[i]) - w).abs() <= 1e-6);
        }

        let x_vals: Vec<f32> = (0..(tokens * cfg.hidden_size))
            .map(|i| ((i as f32 * 0.193).cos()) * 0.7)
            .collect();
        let x = Tensor::from_vec(x_vals, (tokens, cfg.hidden_size), &dev)?;
        let shared_vals: Vec<f32> = (0..(tokens * cfg.hidden_size))
            .map(|i| ((i as f32 * 0.071).sin()) * 0.3)
            .collect();
        let shared = Tensor::from_vec(shared_vals, (tokens, cfg.hidden_size), &dev)?;
        let zero_shared = Tensor::zeros((tokens, cfg.hidden_size), DType::F32, &dev)?;

        let want = full.forward(&x, routes, &shared)?;
        let got0 = island0.forward(&x, routes, &shared)?;
        let got1 = island1.forward(&x, routes, &zero_shared)?;
        let got = (&got0 + &got1)?;
        let max_abs = (&got - &want)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(
            max_abs <= 1e-4,
            "interleaved EP2 filter_local_routes sum mismatch: max_abs={max_abs}"
        );
        Ok(())
    }

    #[test]
    fn nvfp4_fast_pack_decode_is_bit_exact_and_bijective() {
        const FAST_PACK_A_MASK: u32 = 0x8e8e_8e8e;
        const FAST_PACK_B_MAG_MASK: u32 = 0x0e0e_0e0e;
        const FAST_PACK_B_SIGN_MASK: u32 = 0x8080_8080;
        const REF_SIGN_MASK: u32 = 0x8000_8000;
        const REF_EXP_MANT_MASK: u32 = 0x0e00_0e00;
        const FAST_PACK_PRMT_EVEN: u32 = 0x2404;
        const FAST_PACK_PRMT_ODD: u32 = 0x3414;
        const RANDOM_WORDS: usize = 100_000;

        let byte_perm = |a: u32, b: u32, sel: u32| -> u32 {
            let bytes = [
                (a & 0xff) as u8,
                ((a >> 8) & 0xff) as u8,
                ((a >> 16) & 0xff) as u8,
                ((a >> 24) & 0xff) as u8,
                (b & 0xff) as u8,
                ((b >> 8) & 0xff) as u8,
                ((b >> 16) & 0xff) as u8,
                ((b >> 24) & 0xff) as u8,
            ];
            let mut out = 0u32;
            for i in 0..4 {
                let idx = ((sel >> (i * 4)) & 0x7) as usize;
                out |= (bytes[idx] as u32) << (i * 8);
            }
            out
        };
        let pack_byte = |a: u32, b: u32| -> u32 {
            ((a & 0x8) << 4) | ((b & 0x7) << 4) | ((a & 0x7) << 1) | ((b >> 3) & 0x1)
        };
        let unpack_byte = |byte: u32| -> (u32, u32) {
            (
                ((byte >> 4) & 0x8) | ((byte >> 1) & 0x7),
                ((byte & 0x1) << 3) | ((byte >> 4) & 0x7),
            )
        };
        let fast_pack_u32 = |w: u32| -> u32 {
            let b0 = pack_byte(w & 0xf, (w >> 8) & 0xf);
            let b1 = pack_byte((w >> 4) & 0xf, (w >> 12) & 0xf);
            let b2 = pack_byte((w >> 16) & 0xf, (w >> 24) & 0xf);
            let b3 = pack_byte((w >> 20) & 0xf, (w >> 28) & 0xf);
            b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
        };
        let fast_unpack_u32 = |p: u32| -> u32 {
            let (n0, n2) = unpack_byte(p & 0xff);
            let (n1, n3) = unpack_byte((p >> 8) & 0xff);
            let (n4, n6) = unpack_byte((p >> 16) & 0xff);
            let (n5, n7) = unpack_byte((p >> 24) & 0xff);
            n0 | (n1 << 4)
                | (n2 << 8)
                | (n3 << 12)
                | (n4 << 16)
                | (n5 << 20)
                | (n6 << 24)
                | (n7 << 28)
        };
        let decode_ref = |w: u32| -> [u32; 4] {
            [
                ((w << 12) & REF_SIGN_MASK) | ((w << 9) & REF_EXP_MANT_MASK),
                ((w << 8) & REF_SIGN_MASK) | ((w << 5) & REF_EXP_MANT_MASK),
                ((w << 4) & REF_SIGN_MASK) | ((w << 1) & REF_EXP_MANT_MASK),
                (w & REF_SIGN_MASK) | ((w >> 3) & REF_EXP_MANT_MASK),
            ]
        };
        let decode_fast = |p: u32| -> [u32; 4] {
            let a = p & FAST_PACK_A_MASK;
            let v0 = byte_perm(a, 0, FAST_PACK_PRMT_EVEN);
            let v1 = byte_perm(a, 0, FAST_PACK_PRMT_ODD);
            let bm = (p >> 3) & FAST_PACK_B_MAG_MASK;
            let bs = p << 7;
            // Mirrors PTX lop3.b32 ..., 0xf8 (A | (B & C)).
            let b = bm | (bs & FAST_PACK_B_SIGN_MASK);
            let v2 = byte_perm(b, 0, FAST_PACK_PRMT_EVEN);
            let v3 = byte_perm(b, 0, FAST_PACK_PRMT_ODD);
            [v0, v1, v2, v3]
        };

        // All 32 basis bits must permute bijectively with exact inverse and bit-exact decode.
        let mut basis_images = 0u32;
        for bit in 0..32u32 {
            let w = 1u32 << bit;
            let p = fast_pack_u32(w);
            assert_eq!(p.count_ones(), 1, "basis bit {bit} not 1-bit permutation");
            assert_eq!(basis_images & p, 0, "basis bit {bit} collided");
            basis_images |= p;
            assert_eq!(fast_unpack_u32(p), w, "roundtrip failed on basis bit {bit}");
            assert_eq!(
                decode_fast(p),
                decode_ref(w),
                "decode mismatch on basis bit {bit}"
            );
        }
        assert_eq!(basis_images, u32::MAX);

        // Exhaustive check of all 256 nibble-pair byte values at every byte lane.
        for lane in 0..4u32 {
            for val in 0..=255u32 {
                let w = val << (lane * 8);
                let p = fast_pack_u32(w);
                assert_eq!(fast_unpack_u32(p), w);
                assert_eq!(decode_fast(p), decode_ref(w));
            }
        }

        // High-coverage randomized check including corner patterns.
        let mut seed = 0x517c_c1b7_2722_0a95u64;
        for w in [
            0u32,
            u32::MAX,
            0x8888_8888,
            0x7777_7777,
            0x0123_4567,
            0x89ab_cdef,
        ] {
            let p = fast_pack_u32(w);
            assert_eq!(fast_unpack_u32(p), w);
            assert_eq!(decode_fast(p), decode_ref(w));
        }
        for _ in 0..RANDOM_WORDS {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let w = (seed >> 32) as u32;
            let p = fast_pack_u32(w);
            assert_eq!(fast_unpack_u32(p), w);
            assert_eq!(decode_fast(p), decode_ref(w));
        }

        // Verify env flag defaults and disable values.
        assert_eq!(NVFP4_FAST_PACK_ENV, "GLM5_NVFP4_FAST_PACK");
        assert_eq!(FUSE_ROUTER_SHARED_ENV, "GLM5_MOE_FUSE_ROUTER_SHARED");
        assert!(parse_flag_default_on(None));
        for val in ["", "1", "true", "on"] {
            assert!(parse_flag_default_on(Some(val)));
        }
        for val in ["0", " 0 ", "false", "FALSE", "off"] {
            assert!(!parse_flag_default_on(Some(val)));
        }
    }
}

#[cfg(all(test, feature = "v100"))]
mod v100_tests {
    use std::{collections::HashMap, path::Path, time::Instant};

    use candle_core::{cuda_backend::cudarc::driver::sys::CUstreamCaptureMode, Device, IndexOp};
    use float8::F8E4M3;
    use mistralrs_quant::{Id, ShardedSafeTensors};

    use super::*;
    use crate::models::glm5_next::{
        config::{glm53_flash_config, Glm5NextHfConfig},
        hf_weights::{Glm5NextHfCheckpoint, HF_INDEX_FILE, HF_LAYERS_PREFIX},
    };
    use crate::pipeline::cuda_graph::{
        disable_event_tracking_for_capture, end_cuda_capture_discard,
        prepare_cuda_graph_memory_pool, restore_event_tracking_after_capture, CudaGraphHandle,
        CudaGraphMemoryPoolGuard,
    };
    use crate::v100::glm5_moe_nvfp4::Glm5Nvfp4BlockPlan;

    mod prefill;

    const HF_DIR: &str = "/models/GLM-5.3-Flash-NVFP4-caca4e6a";
    const REAL_LAYER: usize = 3;
    const SOURCE_EXTENSION: &str = "source.json";
    const VERIFIED_MARKER: &str = "\"full_file_sha256_verified\": true";
    const FP4_VALUES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    const NVFP4_GROUP: usize = 16;
    const MODELOPT_NVFP4: &str = r#"{"quant_method": "modelopt", "quant_algo": "NVFP4"}"#;
    const EXPERT_TENSORS: [&str; 4] = ["weight", "weight_scale", "weight_scale_2", "input_scale"];
    const TOKEN_COUNTS: [usize; 5] = [1, 4, 32, 64, 128];
    const BENCH_WARMUP: usize = 10;
    const BENCH_ITERS: usize = 50;
    // f16 projections, activation and route outputs against an f32 reference of the same dequantized weights.
    const REL_RMS_TOL: f32 = 5e-3;
    const MAX_ABS_TOL: f32 = 2e-2;
    const ROUTE_WEIGHT_TOL: f32 = 1e-4;
    const SUBSET_EXPERTS: usize = 32;
    const SYNTH_EXPERTS: usize = 16;
    const SYNTH_HIDDEN: usize = 256;
    const SYNTH_INTER: usize = 128;
    const SYNTH_SCALE_STEPS: u32 = 16;
    const SYNTH_SCALE_STEP: f32 = 0.125;
    const SYNTH_GLOBAL_BASE: f32 = 0.05;
    const SYNTH_GLOBAL_STEP: f32 = 0.01;
    const SYNTH_SEED: u64 = 0x6c6d_3500_2026_1110;
    const SHARED_STD: f32 = 0.02;
    const ROUTER_STD: f32 = 0.05;
    const BENCH_WORLDS: [usize; 2] = [4, 8];
    const BENCH_TOKENS: [usize; 7] = [1, 2, 4, 8, 16, 32, 64];
    const PLAN_TOKENS: [usize; 9] = [1, 2, 3, 4, 8, 16, 25, 32, 64];
    const PLAN_REPEATS: usize = 4;
    const TIE_FIRST: usize = 2;
    const TIE_COUNT: usize = 10;
    const TIE_ALL_SELECTED_SHIFT: f32 = 2.0;
    const TIE_PARTLY_SELECTED_SHIFT: f32 = 0.3;
    const GRAPH_BLOCKS: usize = 21;
    const GRAPH_LAUNCHES: usize = 10;
    const GRAPH_REPEATS: usize = 3;
    const GRAPH_LEGS: usize = 3;

    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 33) as u32
        }
    }

    fn fp4(nibble: u8) -> f32 {
        let magnitude = FP4_VALUES[usize::from(nibble & 7)];
        if nibble & 8 != 0 {
            -magnitude
        } else {
            magnitude
        }
    }

    /// `[n, k]` f32 of packed `weight [n, k / 2]` (low nibble first), e4m3 `scales [n, k / 16]` and `global`.
    fn dequant(weight: &Tensor, scales: &Tensor, global: f32) -> Result<Tensor> {
        let (n, half_k) = weight.dims2()?;
        let k = half_k * 2;
        let groups = k / NVFP4_GROUP;
        let packed = weight.flatten_all()?.to_vec1::<u8>()?;
        let s = scales
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let mut out = Vec::with_capacity(n * k);
        for (i, byte) in packed.iter().enumerate() {
            let row = i / half_k;
            let col = (i % half_k) * 2;
            for (j, nibble) in [byte & 0xf, byte >> 4].into_iter().enumerate() {
                out.push(fp4(nibble) * s[row * groups + (col + j) / NVFP4_GROUP] * global);
            }
        }
        Tensor::from_vec(out, (n, k), &Device::Cpu)
    }

    fn local_range(total: usize, tp: Glm5NextTpRank) -> (usize, usize) {
        let len = total / tp.world_size;
        (tp.rank * len, len)
    }

    /// The MoE block in f32 on the host from the raw tensors under `raw` (the `mlp` level), for rank `tp`.
    struct Reference<'a> {
        raw: &'a ShardedVarBuilder,
        cfg: &'a Glm5NextConfig,
        tp: Glm5NextTpRank,
        experts: HashMap<u32, [Tensor; 3]>,
        shared: [Tensor; 3],
        clamped: usize,
        activations: usize,
    }

    impl<'a> Reference<'a> {
        fn new(
            raw: &'a ShardedVarBuilder,
            cfg: &'a Glm5NextConfig,
            tp: Glm5NextTpRank,
        ) -> Result<Self> {
            let (h, inter) = (cfg.hidden_size, cfg.shared_expert_intermediate_size());
            let (start, len) = local_range(inter, tp);
            let proj = |name: &str, rows: usize, cols: usize| {
                raw.pp("shared_experts")
                    .pp(name)
                    .get((rows, cols), "weight")?
                    .to_dtype(DType::F32)
            };
            let shared = [
                proj(GATE_PROJ, inter, h)?
                    .narrow(0, start, len)?
                    .t()?
                    .contiguous()?,
                proj(UP_PROJ, inter, h)?
                    .narrow(0, start, len)?
                    .t()?
                    .contiguous()?,
                proj(DOWN_PROJ, h, inter)?
                    .narrow(1, start, len)?
                    .t()?
                    .contiguous()?,
            ];
            Ok(Self {
                raw,
                cfg,
                tp,
                experts: HashMap::new(),
                shared,
                clamped: 0,
                activations: 0,
            })
        }

        fn expert(&mut self, e: u32) -> Result<[Tensor; 3]> {
            if let Some(w) = self.experts.get(&e) {
                return Ok(w.clone());
            }
            let (start, len) = local_range(self.cfg.moe_intermediate_size, self.tp);
            let proj = |name: &str| -> Result<Tensor> {
                let vb = self.raw.pp("experts").pp(e).pp(name);
                let global = vb
                    .get_unchecked_dtype("weight_scale_2", DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?[0];
                dequant(
                    &vb.get_unchecked_dtype("weight", DType::U8)?,
                    &vb.get_unchecked_dtype("weight_scale", DType::F8E4M3)?,
                    global,
                )
            };
            let w = [
                proj(GATE_PROJ)?.narrow(0, start, len)?.t()?.contiguous()?,
                proj(UP_PROJ)?.narrow(0, start, len)?.t()?.contiguous()?,
                proj(DOWN_PROJ)?.narrow(1, start, len)?.t()?.contiguous()?,
            ];
            self.experts.insert(e, w.clone());
            Ok(w)
        }

        fn mlp(&mut self, x: &Tensor, w: &[Tensor; 3], limit: f32) -> Result<Tensor> {
            let g = x.matmul(&w[0])?.flatten_all()?.to_vec1::<f32>()?;
            let u = x.matmul(&w[1])?.flatten_all()?.to_vec1::<f32>()?;
            let mut act = Vec::with_capacity(g.len());
            for (&g, &u) in g.iter().zip(&u) {
                if g > limit || u.abs() > limit {
                    self.clamped += 1;
                }
                let g = g.min(limit);
                act.push(g / (1.0 + (-g).exp()) * u.clamp(-limit, limit));
            }
            self.activations += act.len();
            Tensor::from_vec(act, (1, g.len()), &Device::Cpu)?.matmul(&w[2])
        }

        fn forward(
            &mut self,
            x: &Tensor,
            ids: &[Vec<u32>],
            weights: &[Vec<f32>],
        ) -> Result<Tensor> {
            let shared = self.shared.clone();
            let mut rows = Vec::with_capacity(ids.len());
            for (t, (ids, weights)) in ids.iter().zip(weights).enumerate() {
                let xt = x.i(t)?.unsqueeze(0)?;
                let mut acc = self.mlp(&xt, &shared, self.cfg.shared_swiglu_limit)?;
                for (&e, &w) in ids.iter().zip(weights) {
                    let expert = self.expert(e)?;
                    let y = self.mlp(&xt, &expert, self.cfg.swiglu_limit)?;
                    acc = (acc + (y * f64::from(w))?)?;
                }
                rows.push(acc);
            }
            Tensor::cat(&rows, 0)
        }
    }

    /// Host routing: the top-k of sigmoid + bias, weighted by the unbiased sigmoid, normalized and scaled.
    fn route_reference(
        logits: &[Vec<f32>],
        bias: &[f32],
        cfg: &Glm5NextConfig,
    ) -> (Vec<Vec<u32>>, Vec<Vec<f32>>) {
        let mut all_ids = Vec::with_capacity(logits.len());
        let mut all_weights = Vec::with_capacity(logits.len());
        for row in logits {
            let s: Vec<f32> = row.iter().map(|&l| 1.0 / (1.0 + (-l).exp())).collect();
            let mut order: Vec<usize> = (0..s.len()).collect();
            order.sort_by(|&a, &b| {
                (s[b] + bias[b])
                    .total_cmp(&(s[a] + bias[a]))
                    .then(a.cmp(&b))
            });
            let top = &order[..cfg.num_experts_per_tok];
            let sum: f32 = top.iter().map(|&e| s[e]).sum();
            all_ids.push(top.iter().map(|&e| e as u32).collect());
            all_weights.push(
                top.iter()
                    .map(|&e| s[e] / sum * cfg.routed_scaling_factor as f32)
                    .collect(),
            );
        }
        (all_ids, all_weights)
    }

    struct Diff {
        rel_rms: f32,
        max_abs: f32,
        max_ref: f32,
    }

    fn diff(got: &Tensor, want: &Tensor) -> Result<Diff> {
        let got = got.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let want = want.flatten_all()?.to_vec1::<f32>()?;
        let (mut err2, mut ref2, mut max_abs, mut max_ref) = (0f64, 0f64, 0f32, 0f32);
        for (g, w) in got.iter().zip(&want) {
            err2 += f64::from((g - w) * (g - w));
            ref2 += f64::from(w * w);
            max_abs = max_abs.max((g - w).abs());
            max_ref = max_ref.max(w.abs());
        }
        Ok(Diff {
            rel_rms: (err2 / ref2.max(f64::MIN_POSITIVE)).sqrt() as f32,
            max_abs,
            max_ref,
        })
    }

    fn time_us(dev: &Device, mut f: impl FnMut() -> Result<Tensor>) -> Result<f64> {
        for _ in 0..BENCH_WARMUP {
            f()?;
        }
        dev.synchronize()?;
        let t0 = Instant::now();
        for _ in 0..BENCH_ITERS {
            f()?;
        }
        dev.synchronize()?;
        Ok(t0.elapsed().as_secs_f64() * 1e6 / BENCH_ITERS as f64)
    }

    struct MoeCase<'a> {
        label: &'a str,
        cfg: &'a Glm5NextConfig,
        quant: &'a QuantizedConfig,
        /// The `mlp` level on the device, and the same tensors on the host for the reference.
        vb: ShardedVarBuilder,
        raw: ShardedVarBuilder,
        tp: Glm5NextTpRank,
        dev: &'a Device,
    }

    fn check_router(
        case: &MoeCase<'_>,
        x_host: &Tensor,
        ids: &[Vec<u32>],
        weights: &[Vec<f32>],
    ) -> Result<()> {
        let (cfg, m) = (case.cfg, ids.len());
        let gate = case.raw.pp("gate");
        let gate_w = gate
            .get((cfg.n_routed_experts, cfg.hidden_size), "weight")?
            .to_dtype(DType::F32)?;
        let logits = x_host.matmul(&gate_w.t()?)?.to_vec2::<f32>()?;
        let bias = gate
            .get((cfg.n_routed_experts,), "e_score_correction_bias")?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?;
        let (want_ids, want_weights) = route_reference(&logits, &bias, cfg);
        let mut mismatched = 0;
        let mut weight_err = 0f32;
        for t in 0..m {
            let mut got = ids[t].clone();
            let mut want = want_ids[t].clone();
            got.sort_unstable();
            want.sort_unstable();
            if got != want {
                mismatched += 1;
                continue;
            }
            for (k, &e) in ids[t].iter().enumerate() {
                let j = want_ids[t].iter().position(|&w| w == e).unwrap();
                weight_err = weight_err.max((weights[t][k] - want_weights[t][j]).abs());
            }
        }
        println!(
            "[glm5-nv] {} M={m}: router id sets differ on {mismatched}/{m} tokens, max weight err {weight_err:.2e}",
            case.label
        );
        assert_eq!(
            mismatched, 0,
            "router selection differs from the host reference"
        );
        assert!(
            weight_err < ROUTE_WEIGHT_TOL,
            "router weight err {weight_err}"
        );
        Ok(())
    }

    fn check_moe(case: &MoeCase<'_>) -> Result<()> {
        let (dev, cfg, h) = (case.dev, case.cfg, case.cfg.hidden_size);
        let comm = Arc::new(Comm::from_device(Id::new(), dev, 0, 1)?);
        let t_load = Instant::now();
        let moe = Glm5NextMoeNvfp4::load_rank(case.vb.clone(), cfg, &comm, case.quant, case.tp)?;
        dev.synchronize()?;
        println!(
            "[glm5-nv] {} TP{} r{}: loaded in {:.1} s",
            case.label,
            case.tp.world_size,
            case.tp.rank,
            t_load.elapsed().as_secs_f64()
        );
        let mut reference = Reference::new(&case.raw, cfg, case.tp)?;
        for &m in &TOKEN_COUNTS {
            let x = Tensor::randn(0f32, 1.0, (m, h), &Device::Cpu)?.to_dtype(DType::F16)?;
            let x_host = x.to_dtype(DType::F32)?;
            let x_2d = x.to_device(dev)?;
            let x_3d = x_2d.unsqueeze(0)?;
            let (got, weights, ids) = moe.forward_routed(&x_2d)?;
            let ids_v = ids.to_device(&Device::Cpu)?.to_vec2::<u32>()?;
            let weights_v = weights.to_device(&Device::Cpu)?.to_vec2::<f32>()?;
            check_router(case, &x_host, &ids_v, &weights_v)?;
            let (route_weights, route_ids) = moe.route(&x_2d)?;
            assert_eq!(route_ids.to_device(&Device::Cpu)?.to_vec2::<u32>()?, ids_v);
            let route_err = diff(
                &route_weights.to_device(&Device::Cpu)?,
                &weights.to_device(&Device::Cpu)?,
            )?;
            assert!(
                route_err.max_abs < ROUTE_WEIGHT_TOL,
                "route weights {}",
                route_err.max_abs
            );
            let shared = moe.shared_experts.forward_partial(&x_2d)?;
            let routes = Glm5NextRoutes {
                ids: &ids,
                weights: &weights,
            };
            let grouped = moe.experts.forward_grouped(&x_2d, routes, &shared)?;
            let want = reference.forward(&x_host, &ids_v, &weights_v)?;
            let d = diff(&got.to_device(&Device::Cpu)?, &want)?;
            let dg = diff(&grouped.to_device(&Device::Cpu)?, &want)?;
            let block_us = time_us(dev, || moe.forward_partial(&x_3d))?;
            let experts_us = time_us(dev, || moe.experts.forward(&x_2d, routes, &shared))?;
            let grouped_us = time_us(dev, || moe.experts.forward_grouped(&x_2d, routes, &shared))?;
            let route_us = time_us(dev, || Ok(moe.route(&x_2d)?.0))?;
            let shared_us = time_us(dev, || moe.shared_experts.forward_partial(&x_2d))?;
            println!(
                "[glm5-nv] {} TP{} r{} M={m}: forward rel_rms {:.2e} max_abs {:.3e} (max |ref| {:.3}), grouped rel_rms {:.2e} max_abs {:.3e}; block {block_us:.1} us = router {route_us:.1} + shared {shared_us:.1} + experts {experts_us:.1} us (grouped {grouped_us:.1} us); clamped {}/{}",
                case.label,
                case.tp.world_size,
                case.tp.rank,
                d.rel_rms,
                d.max_abs,
                d.max_ref,
                dg.rel_rms,
                dg.max_abs,
                reference.clamped,
                reference.activations
            );
            for (path, d) in [("forward", &d), ("grouped", &dg)] {
                assert!(
                    d.rel_rms < REL_RMS_TOL,
                    "{path} M={m}: rel_rms {}",
                    d.rel_rms
                );
                assert!(
                    d.max_abs < MAX_ABS_TOL * d.max_ref.max(1.0),
                    "{path} M={m}: max_abs {} vs max |ref| {}",
                    d.max_abs,
                    d.max_ref
                );
            }
        }
        Ok(())
    }

    fn sm70() -> Option<Device> {
        mistralrs_quant::v100_set_enabled(true);
        let dev = Device::new_cuda(0).ok()?;
        crate::v100::enabled().then_some(dev)
    }

    fn complete(file: &Path) -> bool {
        std::fs::read_to_string(file.with_extension(SOURCE_EXTENSION))
            .is_ok_and(|text| text.contains(VERIFIED_MARKER))
    }

    fn insert_expert(
        tensors: &mut HashMap<String, Tensor>,
        to: usize,
        from: &ShardedVarBuilder,
        cfg: &Glm5NextConfig,
    ) -> Result<()> {
        let (h, inter) = (cfg.hidden_size, cfg.moe_intermediate_size);
        for (proj, rows, cols) in [
            (GATE_PROJ, inter, h),
            (UP_PROJ, inter, h),
            (DOWN_PROJ, h, inter),
        ] {
            let vb = from.pp(proj);
            let key = |name: &str| format!("experts.{to}.{proj}.{name}");
            let weight =
                vb.get_with_hints_dtype((rows, cols / 2), "weight", Shard::default(), DType::U8)?;
            let scales = vb.get_with_hints_dtype(
                (rows, cols / NVFP4_GROUP),
                "weight_scale",
                Shard::default(),
                DType::F8E4M3,
            )?;
            tensors.insert(key("weight"), weight);
            tensors.insert(key("weight_scale"), scales);
            for scalar in ["weight_scale_2", "input_scale"] {
                tensors.insert(key(scalar), vb.get_unchecked_dtype(scalar, DType::F32)?);
            }
        }
        Ok(())
    }

    fn insert_router_and_shared(
        tensors: &mut HashMap<String, Tensor>,
        cfg: &Glm5NextConfig,
    ) -> Result<()> {
        let (h, inter, n) = (
            cfg.hidden_size,
            cfg.shared_expert_intermediate_size(),
            cfg.n_routed_experts,
        );
        tensors.insert(
            "gate.weight".to_string(),
            // bf16 values, as the checkpoint stores the router
            Tensor::randn(0f32, ROUTER_STD, (n, h), &Device::Cpu)?
                .to_dtype(DType::BF16)?
                .to_dtype(DType::F32)?,
        );
        tensors.insert(
            "gate.e_score_correction_bias".to_string(),
            Tensor::randn(0f32, ROUTER_STD, (n,), &Device::Cpu)?,
        );
        for (proj, rows, cols) in [
            (GATE_PROJ, inter, h),
            (UP_PROJ, inter, h),
            (DOWN_PROJ, h, inter),
        ] {
            tensors.insert(
                format!("shared_experts.{proj}.weight"),
                Tensor::randn(0f32, SHARED_STD, (rows, cols), &Device::Cpu)?
                    .to_dtype(DType::F16)?,
            );
        }
        Ok(())
    }

    fn synthetic_config() -> Glm5NextConfig {
        let mut cfg = glm53_flash_config();
        cfg.hidden_size = SYNTH_HIDDEN;
        cfg.moe_intermediate_size = SYNTH_INTER;
        cfg.n_routed_experts = SYNTH_EXPERTS;
        cfg
    }

    fn synthetic_tensors(cfg: &Glm5NextConfig) -> Result<HashMap<String, Tensor>> {
        let mut rng = Lcg(SYNTH_SEED);
        let mut tensors = HashMap::new();
        let (hidden, inter) = (cfg.hidden_size, cfg.moe_intermediate_size);
        for e in 0..cfg.n_routed_experts {
            for (proj, rows, cols) in [
                (GATE_PROJ, inter, hidden),
                (UP_PROJ, inter, hidden),
                (DOWN_PROJ, hidden, inter),
            ] {
                let key = |name: &str| format!("experts.{e}.{proj}.{name}");
                let packed = (0..rows * cols / 2)
                    .map(|_| rng.next() as u8)
                    .collect::<Vec<_>>();
                let scales = (0..rows * cols / NVFP4_GROUP)
                    .map(|_| {
                        F8E4M3::from_f32(
                            SYNTH_SCALE_STEP * (1 + rng.next() % SYNTH_SCALE_STEPS) as f32,
                        )
                    })
                    .collect::<Vec<_>>();
                let global = SYNTH_GLOBAL_BASE + e as f32 * SYNTH_GLOBAL_STEP;
                tensors.insert(
                    key("weight"),
                    Tensor::from_vec(packed, (rows, cols / 2), &Device::Cpu)?,
                );
                tensors.insert(
                    key("weight_scale"),
                    Tensor::from_vec(scales, (rows, cols / NVFP4_GROUP), &Device::Cpu)?,
                );
                tensors.insert(key("weight_scale_2"), Tensor::new(global, &Device::Cpu)?);
                tensors.insert(key("input_scale"), Tensor::new(1f32, &Device::Cpu)?);
            }
        }
        insert_router_and_shared(&mut tensors, cfg)?;
        Ok(tensors)
    }

    #[test]
    fn synthetic_nvfp4_moe_matches_dequant_reference() -> Result<()> {
        let Some(dev) = sm70() else {
            return Ok(());
        };
        let cfg = synthetic_config();
        let tensors = synthetic_tensors(&cfg)?;
        let quant: QuantizedConfig =
            serde_json::from_str(MODELOPT_NVFP4).map_err(candle_core::Error::wrap)?;
        for tp in [
            Glm5NextTpRank {
                rank: 0,
                world_size: 1,
            },
            Glm5NextTpRank {
                rank: 1,
                world_size: 2,
            },
        ] {
            check_moe(&MoeCase {
                label: "synthetic",
                cfg: &cfg,
                quant: &quant,
                vb: ShardedSafeTensors::wrap(tensors.clone(), DType::F16, dev.clone()),
                raw: ShardedSafeTensors::wrap(tensors.clone(), DType::F32, Device::Cpu),
                tp,
                dev: &dev,
            })?;
        }
        Ok(())
    }

    fn real_checkpoint() -> anyhow::Result<Option<(Glm5NextHfCheckpoint, Glm5NextHfConfig)>> {
        let dir = Path::new(HF_DIR);
        if !dir.join(HF_INDEX_FILE).exists() {
            eprintln!("skipping: no checkpoint at {HF_DIR}");
            return Ok(None);
        }
        let ckpt = Glm5NextHfCheckpoint::open(dir)?;
        let cfg = ckpt.config()?;
        Ok(Some((ckpt, cfg)))
    }

    // Layer-3 experts that sit whole in complete shards, renumbered from 0, with a synthetic router and shared expert.
    #[test]
    fn real_layer3_expert_subset_matches_dequant_reference() -> anyhow::Result<()> {
        let Some(dev) = sm70() else {
            return Ok(());
        };
        let Some((ckpt, hf)) = real_checkpoint()? else {
            return Ok(());
        };
        let experts_prefix = format!("{HF_LAYERS_PREFIX}{REAL_LAYER}.mlp.experts.");
        let files: Vec<_> = ckpt
            .files_with_prefixes(&[&experts_prefix])
            .into_iter()
            .filter(|f| complete(f))
            .collect();
        let raw = ckpt.var_builder_from(&files, &hf.model, DType::F32, &Device::Cpu)?;
        let experts_vb = raw.pp(format!("model.layers.{REAL_LAYER}.mlp.experts"));
        let mut cfg = hf.model.clone();
        let mut tensors = HashMap::new();
        let mut picked = Vec::new();
        for e in 0..hf.model.n_routed_experts {
            if picked.len() == SUBSET_EXPERTS {
                break;
            }
            let vb = experts_vb.pp(e);
            let whole = [GATE_PROJ, UP_PROJ, DOWN_PROJ]
                .iter()
                .all(|p| EXPERT_TENSORS.iter().all(|t| vb.pp(p).contains_tensor(t)));
            if whole {
                insert_expert(&mut tensors, picked.len(), &vb, &cfg)?;
                picked.push(e);
            }
        }
        if picked.len() < cfg.num_experts_per_tok {
            eprintln!(
                "skipping: only {} layer-{REAL_LAYER} experts sit in complete shards",
                picked.len()
            );
            return Ok(());
        }
        println!("[glm5-nv] layer {REAL_LAYER} experts {picked:?}");
        cfg.n_routed_experts = picked.len();
        insert_router_and_shared(&mut tensors, &cfg)?;
        let quant = hf
            .quantization
            .clone()
            .expect("ModelOpt quantization config");
        for tp in [
            Glm5NextTpRank {
                rank: 0,
                world_size: 1,
            },
            Glm5NextTpRank {
                rank: 0,
                world_size: 4,
            },
        ] {
            check_moe(&MoeCase {
                label: "layer3-subset",
                cfg: &cfg,
                quant: &quant,
                vb: ShardedSafeTensors::wrap(tensors.clone(), DType::F16, dev.clone()),
                raw: ShardedSafeTensors::wrap(tensors.clone(), DType::F32, Device::Cpu),
                tp,
                dev: &dev,
            })?;
        }
        Ok(())
    }

    #[test]
    fn real_layer3_nvfp4_moe_matches_dequant_reference() -> anyhow::Result<()> {
        let Some(dev) = sm70() else {
            return Ok(());
        };
        let Some((ckpt, hf)) = real_checkpoint()? else {
            return Ok(());
        };
        let files = ckpt.files_with_prefixes(&[&format!("{HF_LAYERS_PREFIX}{REAL_LAYER}.mlp.")]);
        if let Some(missing) = files.iter().find(|f| !complete(f)) {
            eprintln!("skipping: {} is not complete yet", missing.display());
            return Ok(());
        }
        let quant = hf
            .quantization
            .clone()
            .expect("ModelOpt quantization config");
        let mlp = format!("model.layers.{REAL_LAYER}.mlp");
        let vb = ckpt
            .var_builder_from(&files, &hf.model, DType::F16, &dev)?
            .pp(&mlp);
        let raw = ckpt
            .var_builder_from(&files, &hf.model, DType::F32, &Device::Cpu)?
            .pp(&mlp);
        for tp in [
            Glm5NextTpRank {
                rank: 0,
                world_size: 1,
            },
            Glm5NextTpRank {
                rank: 0,
                world_size: 4,
            },
        ] {
            check_moe(&MoeCase {
                label: "layer3",
                cfg: &hf.model,
                quant: &quant,
                vb: vb.clone(),
                raw: raw.clone(),
                tp,
                dev: &dev,
            })?;
        }
        Ok(())
    }

    // Decode block times of real layer 3 at one rank of TP4 and TP8.
    #[test]
    #[ignore]
    fn real_layer3_decode_block_bench() -> anyhow::Result<()> {
        let Some(dev) = sm70() else {
            return Ok(());
        };
        let Some((ckpt, hf)) = real_checkpoint()? else {
            return Ok(());
        };
        let files = ckpt.files_with_prefixes(&[&format!("{HF_LAYERS_PREFIX}{REAL_LAYER}.mlp.")]);
        if let Some(missing) = files.iter().find(|f| !complete(f)) {
            eprintln!("skipping: {} is not complete yet", missing.display());
            return Ok(());
        }
        let quant = hf
            .quantization
            .clone()
            .expect("ModelOpt quantization config");
        let vb = ckpt
            .var_builder_from(&files, &hf.model, DType::F16, &dev)?
            .pp(format!("model.layers.{REAL_LAYER}.mlp"));
        let comm = Arc::new(Comm::from_device(Id::new(), &dev, 0, 1)?);
        let h = hf.model.hidden_size;
        for world_size in BENCH_WORLDS {
            let tp = Glm5NextTpRank {
                rank: 0,
                world_size,
            };
            let moe = Glm5NextMoeNvfp4::load_rank(vb.clone(), &hf.model, &comm, &quant, tp)?;
            for &m in &BENCH_TOKENS {
                let x = Tensor::randn(0f32, 1.0, (m, h), &Device::Cpu)?
                    .to_dtype(DType::F16)?
                    .to_device(&dev)?;
                let block_us = time_us(&dev, || Ok(moe.forward_routed(&x)?.0))?;
                println!("[glm5-nv] layer3 TP{world_size} r0 decode block M={m}: {block_us:.1} us");
            }
        }
        Ok(())
    }

    fn bits(t: &Tensor) -> Result<Vec<u32>> {
        Ok(t.to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .map(f32::to_bits)
            .collect())
    }

    fn ids_of(t: &Tensor) -> Result<Vec<u32>> {
        t.flatten_all()?.to_vec1::<u32>()
    }

    /// The fused plan's `(out, weights, ids)` equal the chain's bit for bit; returns the ids.
    fn assert_plans_agree(moe: &Glm5NextMoeNvfp4, x: &Tensor, label: &str) -> Result<Vec<u32>> {
        let (m, _) = x.dims2()?;
        let chain = moe
            .fused_block(x, Glm5Nvfp4BlockPlan::Chain)?
            .expect("chain plan");
        let fused = moe
            .fused_block(x, Glm5Nvfp4BlockPlan::Fused)?
            .expect("fused plan");
        assert_eq!(bits(&chain.0)?, bits(&fused.0)?, "{label} M={m}: out");
        assert_eq!(bits(&chain.1)?, bits(&fused.1)?, "{label} M={m}: weights");
        assert_eq!(ids_of(&chain.2)?, ids_of(&fused.2)?, "{label} M={m}: ids");
        ids_of(&fused.2)
    }

    /// Experts `TIE_FIRST..TIE_FIRST + TIE_COUNT` get one router row and one bias, shifted by `bias_shift`, so their
    /// selection scores tie exactly for every input.
    fn force_router_ties(tensors: &mut HashMap<String, Tensor>, bias_shift: f32) -> Result<()> {
        let mut weight = tensors["gate.weight"].to_vec2::<f32>()?;
        let mut bias = tensors["gate.e_score_correction_bias"].to_vec1::<f32>()?;
        for e in TIE_FIRST + 1..TIE_FIRST + TIE_COUNT {
            weight[e] = weight[TIE_FIRST].clone();
            bias[e] = bias[TIE_FIRST];
        }
        for b in &mut bias[TIE_FIRST..TIE_FIRST + TIE_COUNT] {
            *b += bias_shift;
        }
        let (n, h) = (weight.len(), weight[0].len());
        tensors.insert(
            "gate.weight".to_string(),
            Tensor::from_vec(weight.concat(), (n, h), &Device::Cpu)?,
        );
        tensors.insert(
            "gate.e_score_correction_bias".to_string(),
            Tensor::from_vec(bias, n, &Device::Cpu)?,
        );
        Ok(())
    }

    #[test]
    fn fused_block_plan_matches_chain_bit_for_bit() -> Result<()> {
        let Some(dev) = sm70() else {
            return Ok(());
        };
        let cfg = synthetic_config();
        let quant: QuantizedConfig =
            serde_json::from_str(MODELOPT_NVFP4).map_err(candle_core::Error::wrap)?;
        let comm = Arc::new(Comm::from_device(Id::new(), &dev, 0, 1)?);
        let tp = Glm5NextTpRank {
            rank: 0,
            world_size: 1,
        };
        for (label, shift) in [
            ("plain", None),
            ("ties-all-selected", Some(TIE_ALL_SELECTED_SHIFT)),
            ("ties-partly-selected", Some(TIE_PARTLY_SELECTED_SHIFT)),
        ] {
            let mut tensors = synthetic_tensors(&cfg)?;
            if let Some(shift) = shift {
                force_router_ties(&mut tensors, shift)?;
            }
            let vb = ShardedSafeTensors::wrap(tensors, DType::F16, dev.clone());
            let moe = Glm5NextMoeNvfp4::load_rank(vb, &cfg, &comm, &quant, tp)?;
            for &m in &PLAN_TOKENS {
                for _ in 0..PLAN_REPEATS {
                    let x = Tensor::randn(0f32, 1.0, (m, SYNTH_HIDDEN), &Device::Cpu)?
                        .to_dtype(DType::F16)?
                        .to_device(&dev)?;
                    let ids = assert_plans_agree(&moe, &x, label)?;
                    if label == "ties-all-selected" {
                        let lowest: Vec<u32> = (TIE_FIRST..TIE_FIRST + cfg.num_experts_per_tok)
                            .map(|e| e as u32)
                            .collect();
                        for row in ids.chunks(cfg.num_experts_per_tok) {
                            assert_eq!(row, lowest, "tied experts must come lowest index first");
                        }
                    }
                }
            }
            println!("[glm5-nv] {label}: fused == chain for M in {PLAN_TOKENS:?}");
        }
        Ok(())
    }

    struct BlockGraph {
        handle: CudaGraphHandle,
        _pool: CudaGraphMemoryPoolGuard,
    }

    /// One CUDA graph holding a decode block per `xs` entry, each with its own routing.
    fn capture_blocks(
        dev: &Device,
        moe: &Glm5NextMoeNvfp4,
        xs: &[Tensor],
        plan: Glm5Nvfp4BlockPlan,
    ) -> Result<BlockGraph> {
        let cuda = dev.as_cuda_device()?;
        dev.synchronize()?;
        let stream = cuda.cuda_stream();
        let pool = prepare_cuda_graph_memory_pool(&stream)?;
        let scope = mistralrs_quant::V100GgufCaptureScope::new(&stream)?;
        let restore = disable_event_tracking_for_capture(&stream);
        let _htod = cuda.enable_cuda_graph_htod_cache();
        stream
            .begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
            .map_err(candle_core::Error::wrap)?;
        let run = xs.iter().try_for_each(|x| -> Result<()> {
            moe.fused_block(x, plan)?.expect("decode block");
            Ok(())
        });
        let handle = if run.is_ok() {
            CudaGraphHandle::end_capture(&stream)
        } else {
            end_cuda_capture_discard(&stream);
            Ok(None)
        };
        restore_event_tracking_after_capture(&stream, restore);
        run?;
        let handle = handle?
            .ok_or_else(|| candle_core::Error::Msg("the block capture produced no graph".into()))?;
        drop(scope);
        handle.upload()?;
        handle.launch()?;
        dev.synchronize()?;
        Ok(BlockGraph {
            handle,
            _pool: pool,
        })
    }

    fn graph_us_per_block(dev: &Device, graph: &BlockGraph, blocks: usize) -> Result<f64> {
        let mut best = f64::MAX;
        for _ in 0..GRAPH_REPEATS {
            dev.synchronize()?;
            let t0 = Instant::now();
            for _ in 0..GRAPH_LAUNCHES {
                graph.handle.launch()?;
            }
            dev.synchronize()?;
            best = best.min(t0.elapsed().as_secs_f64() * 1e6 / (GRAPH_LAUNCHES * blocks) as f64);
        }
        Ok(best)
    }

    // Real layer 3 at TP4/TP8: fused == chain bit for bit on real routing, plus cold-weight GRAPH_BLOCKS timing.
    #[test]
    #[ignore]
    fn real_layer3_fused_block_vs_chain() -> anyhow::Result<()> {
        let Some(dev) = sm70() else {
            return Ok(());
        };
        let Some((ckpt, hf)) = real_checkpoint()? else {
            return Ok(());
        };
        let files = ckpt.files_with_prefixes(&[&format!("{HF_LAYERS_PREFIX}{REAL_LAYER}.mlp.")]);
        if let Some(missing) = files.iter().find(|f| !complete(f)) {
            eprintln!("skipping: {} is not complete yet", missing.display());
            return Ok(());
        }
        let quant = hf
            .quantization
            .clone()
            .expect("ModelOpt quantization config");
        let vb = ckpt
            .var_builder_from(&files, &hf.model, DType::F16, &dev)?
            .pp(format!("model.layers.{REAL_LAYER}.mlp"));
        let comm = Arc::new(Comm::from_device(Id::new(), &dev, 0, 1)?);
        let h = hf.model.hidden_size;
        for world_size in BENCH_WORLDS {
            let tp = Glm5NextTpRank {
                rank: 0,
                world_size,
            };
            let moe = Glm5NextMoeNvfp4::load_rank(vb.clone(), &hf.model, &comm, &quant, tp)?;
            for &m in &BENCH_TOKENS {
                let xs = (0..GRAPH_BLOCKS)
                    .map(|_| {
                        Tensor::randn(0f32, 1.0, (m, h), &Device::Cpu)?
                            .to_dtype(DType::F16)?
                            .to_device(&dev)
                    })
                    .collect::<Result<Vec<_>>>()?;
                for x in &xs {
                    assert_plans_agree(&moe, x, "layer3")?;
                }
                let chain = capture_blocks(&dev, &moe, &xs, Glm5Nvfp4BlockPlan::Chain)?;
                let fused = capture_blocks(&dev, &moe, &xs, Glm5Nvfp4BlockPlan::Fused)?;
                let (mut chain_us, mut fused_us) = (f64::MAX, f64::MAX);
                for _ in 0..GRAPH_LEGS {
                    chain_us = chain_us.min(graph_us_per_block(&dev, &chain, GRAPH_BLOCKS)?);
                    fused_us = fused_us.min(graph_us_per_block(&dev, &fused, GRAPH_BLOCKS)?);
                }
                println!(
                    "[glm5-nv] layer3 TP{world_size} r0 M={m}: graph of {GRAPH_BLOCKS} blocks, chain {chain_us:.1} us, fused {fused_us:.1} us per block ({:+.1})",
                    fused_us - chain_us
                );
            }
        }
        Ok(())
    }

    // Tensor-parallel positions the direct expert loader is checked at: the first, a middle and the last rank of TP4 and TP8.
    const DIRECT_POSITIONS: [(usize, usize); 6] = [(0, 4), (2, 4), (3, 4), (0, 8), (5, 8), (7, 8)];
    const DIRECT_LAYERS: [usize; 2] = [3, 4];

    fn host_bytes(t: &Tensor) -> anyhow::Result<Vec<u8>> {
        let t = t.flatten_all()?.to_device(&Device::Cpu)?;
        Ok(match t.dtype() {
            DType::U8 => t.to_vec1::<u8>()?,
            DType::F8E4M3 => t.to_vec1::<F8E4M3>()?.iter().map(F8E4M3::to_bits).collect(),
            DType::F32 => t
                .to_vec1::<f32>()?
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
            other => anyhow::bail!("no byte view of {other:?}"),
        })
    }

    fn assert_same_tensor(a: &Tensor, b: &Tensor, what: &str) -> anyhow::Result<()> {
        assert_eq!(a.dims(), b.dims(), "{what}: dims");
        assert_eq!(a.dtype(), b.dtype(), "{what}: dtype");
        assert!(host_bytes(a)? == host_bytes(b)?, "{what}: bytes differ");
        Ok(())
    }

    // Every expert stack the direct loader builds equals the reference stack bit for bit: gate, up and down of two real
    // layers at several tensor-parallel positions.
    #[test]
    #[ignore = "needs the checkpoint and a GPU"]
    fn direct_expert_stacks_equal_the_reference_bit_for_bit() -> anyhow::Result<()> {
        let Some(dev) = sm70() else {
            return Ok(());
        };
        let Some((ckpt, hf)) = real_checkpoint()? else {
            return Ok(());
        };
        let cfg = &hf.model;
        let quant = hf.quantization.clone().expect("ModelOpt config");
        let (h, inter) = (cfg.hidden_size, cfg.moe_intermediate_size);
        for layer in DIRECT_LAYERS {
            let files = ckpt.files_with_prefixes(&[&format!("{HF_LAYERS_PREFIX}{layer}.")]);
            let (vb, loader) = ckpt.direct_var_builder_from(&files, cfg, DType::F16, &dev)?;
            let experts_vb = vb
                .pp(format!("model.layers.{layer}.mlp.experts"))
                .set_device(Device::Cpu);
            for (rank, world_size) in DIRECT_POSITIONS {
                let tp = Glm5NextTpRank { rank, world_size };
                for (name, out_dim, in_dim, split_axis) in [
                    (GATE_PROJ, inter, h, ROW_DIM),
                    (UP_PROJ, inter, h, ROW_DIM),
                    (DOWN_PROJ, h, inter, COL_DIM),
                ] {
                    let spec = StackSpec {
                        host_experts: &experts_vb,
                        quant: &quant,
                        partition: ExpertPartition::contiguous(0, cfg.n_routed_experts),
                        out_dim,
                        in_dim,
                        split_axis,
                        tp,
                    };
                    let what = format!("layer {layer} {name} rank {rank}/{world_size}");
                    let want = nvfp4_parts_reference(&spec, name, &dev, DType::F16)?;
                    let got = nvfp4_parts_direct(&spec, name, &loader, DType::F16)?;
                    dev.synchronize()?;
                    assert_same_tensor(&got.weight, &want.weight, &format!("{what} weight"))?;
                    assert_same_tensor(&got.scales, &want.scales, &format!("{what} scales"))?;
                    assert_same_tensor(
                        &got.global_scales,
                        &want.global_scales,
                        &format!("{what} global scales"),
                    )?;
                    match (&got.input_scale, &want.input_scale) {
                        (Some(a), Some(b)) => {
                            assert_same_tensor(a, b, &format!("{what} input scales"))?
                        }
                        (None, None) => {}
                        _ => panic!("{what}: input scale presence differs"),
                    }
                    assert_eq!(got.activation, want.activation, "{what}");
                    assert_eq!(got.dtype, want.dtype, "{what}");
                    assert!(got.bias.is_none() && want.bias.is_none(), "{what}");
                }
                println!(
                    "[glm5-load] layer {layer} rank {rank}/{world_size}: gate, up and down stacks equal the reference"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn atomic_free_w2_matches_legacy_and_handles_bands_and_ep2() -> Result<()> {
        use crate::v100::glm5_moe_prefill::{DownBand, Glm5MoePrefill, PrefillPass};
        use prefill_plan::{DownBlockRows, PrefillPlan};

        let Some(dev) = sm70() else {
            return Ok(());
        };
        let quant: QuantizedConfig =
            serde_json::from_str(MODELOPT_NVFP4).map_err(candle_core::Error::wrap)?;
        let comm = Arc::new(Comm::from_device(Id::new(), &dev, 0, 1)?);

        // Cover both preload (inter <= 256) and streaming (inter == 512) W2 kernels.
        for (hidden, inter) in [(256usize, 128usize), (512usize, 512usize)] {
            let mut cfg = synthetic_config();
            cfg.hidden_size = hidden;
            cfg.moe_intermediate_size = inter;
            let tensors = synthetic_tensors(&cfg)?;
            let vb = ShardedSafeTensors::wrap(tensors.clone(), DType::F16, dev.clone());
            let moe = Glm5NextMoeNvfp4::load_rank(
                vb.clone(),
                &cfg,
                &comm,
                &quant,
                Glm5NextTpRank {
                    rank: 0,
                    world_size: 1,
                },
            )?;
            let rows = 96usize;
            let x = Tensor::randn(0f32, 1.0, (rows, hidden), &Device::Cpu)?
                .to_dtype(DType::F16)?
                .to_device(&dev)?;
            let (weights, ids) = moe.route(&x)?;
            let shared = moe.shared_experts.forward_partial(&x)?;
            let call = Glm5MoePrefill {
                gate: &*moe.experts.gate,
                up: &*moe.experts.up,
                down: &*moe.experts.down,
                x: &x,
                ids: &ids,
                weights: &weights,
                shared: &shared,
                swiglu_limit: moe.experts.swiglu_limit,
                expert_base: moe.experts.expert_base(),
                expert_stride: moe.experts.expert_stride(),
            };
            for block_rows in [DownBlockRows::Small, DownBlockRows::Large] {
                let probe = PrefillPass::with_atomic_free(&call, None, true)?.expect("af pass");
                let plan = PrefillPlan::new(&probe.shape)
                    .with_gate_up_block_rows(block_rows)
                    .with_down_block_rows(block_rows);
                let af = PrefillPass::with_atomic_free(&call, Some(&plan), true)?.expect("af");
                let leg =
                    PrefillPass::with_atomic_free(&call, Some(&plan), false)?.expect("legacy");
                af.dispatch()?;
                leg.dispatch()?;
                let act_af = af.gate_up()?;
                let act_leg = leg.gate_up()?;
                let out_af = af.down(&act_af)?;
                let out_leg = leg.down(&act_leg)?;
                let d = diff(
                    &out_af.to_device(&Device::Cpu)?,
                    &out_leg.to_device(&Device::Cpu)?.to_dtype(DType::F32)?,
                )?;
                assert!(
                    d.rel_rms < REL_RMS_TOL,
                    "h={hidden} i={inter} {block_rows}: rel_rms {}",
                    d.rel_rms
                );

                // Verify both band entrypoints against full down.
                let half_cols = hidden / 2;
                let mut band_parts = Vec::with_capacity(2);
                let mut band_shared_parts = Vec::with_capacity(2);
                for b in 0..2 {
                    let col_base = b * half_cols;
                    let io = shared.narrow(1, col_base, half_cols)?.contiguous()?;
                    af.down_band_into(&DownBand {
                        act: &act_af,
                        band_io: &io,
                        col_base,
                        cols: half_cols,
                    })?;
                    band_parts.push(io);

                    let out_b = Tensor::zeros((rows, half_cols), DType::F16, &dev)?;
                    af.down_band_from_shared_into(&DownBand {
                        act: &act_af,
                        band_io: &out_b,
                        col_base,
                        cols: half_cols,
                    })?;
                    band_shared_parts.push(out_b);
                }
                let stitched = Tensor::cat(&band_parts, 1)?;
                let stitched_shared = Tensor::cat(&band_shared_parts, 1)?;
                assert_eq!(bits(&stitched)?, bits(&out_af)?, "down_band_into bit-exact");
                assert_eq!(
                    bits(&stitched_shared)?,
                    bits(&out_af)?,
                    "down_band_from_shared_into bit-exact"
                );
            }

            // Verify Hybrid EP2 contiguous and interleaved partitions with non-local routes.
            let full_af = PrefillPass::with_atomic_free(&call, None, true)?.expect("full af");
            full_af.dispatch()?;
            let full_out = full_af.down(&full_af.gate_up()?)?;
            let zero_shared = Tensor::zeros(shared.dims(), DType::F16, &dev)?;
            for interleave in [false, true] {
                let mut sum_af = Tensor::zeros(full_out.dims(), DType::F32, &dev)?;
                for island in 0..2 {
                    let ep_experts = Glm5NextNvfp4Experts::load_partition_with(
                        &vb.pp("experts"),
                        &cfg,
                        &quant,
                        Glm5NextTpRank {
                            rank: 0,
                            world_size: 1,
                        },
                        ExpertPartition::ep2(island, cfg.n_routed_experts, interleave),
                        None,
                    )?;
                    let ep_shared = if island == 0 { &shared } else { &zero_shared };
                    let ep_call = Glm5MoePrefill {
                        gate: &*ep_experts.gate,
                        up: &*ep_experts.up,
                        down: &*ep_experts.down,
                        x: &x,
                        ids: &ids,
                        weights: &weights,
                        shared: ep_shared,
                        swiglu_limit: ep_experts.swiglu_limit,
                        expert_base: ep_experts.expert_base(),
                        expert_stride: ep_experts.expert_stride(),
                    };
                    let ep_af =
                        PrefillPass::with_atomic_free(&ep_call, None, true)?.expect("ep af");
                    let ep_leg =
                        PrefillPass::with_atomic_free(&ep_call, None, false)?.expect("ep leg");
                    ep_af.dispatch()?;
                    ep_leg.dispatch()?;
                    let ep_out_af = ep_af.down(&ep_af.gate_up()?)?;
                    let ep_out_leg = ep_leg.down(&ep_leg.gate_up()?)?;
                    let ep_d = diff(
                        &ep_out_af.to_device(&Device::Cpu)?,
                        &ep_out_leg.to_device(&Device::Cpu)?.to_dtype(DType::F32)?,
                    )?;
                    assert!(
                        ep_d.rel_rms < REL_RMS_TOL,
                        "EP2 interleave={interleave} island={island} h={hidden} i={inter}: rel_rms {}",
                        ep_d.rel_rms
                    );
                    sum_af = (&sum_af + ep_out_af.to_dtype(DType::F32)?)?;
                }
                let sum_d = diff(
                    &sum_af.to_device(&Device::Cpu)?,
                    &full_out.to_device(&Device::Cpu)?.to_dtype(DType::F32)?,
                )?;
                assert!(
                    sum_d.rel_rms < REL_RMS_TOL,
                    "EP2 interleave={interleave} sum vs full h={hidden} i={inter}: rel_rms {}",
                    sum_d.rel_rms
                );
            }
        }
        Ok(())
    }

    #[test]
    fn interleaved_ep2_decode_and_block_match_full() -> Result<()> {
        let Some(dev) = sm70() else {
            return Ok(());
        };
        let cfg = synthetic_config();
        let tensors = synthetic_tensors(&cfg)?;
        let quant: QuantizedConfig =
            serde_json::from_str(MODELOPT_NVFP4).map_err(candle_core::Error::wrap)?;
        let comm = Arc::new(Comm::from_device(Id::new(), &dev, 0, 1)?);
        let vb = ShardedSafeTensors::wrap(tensors, DType::F16, dev.clone());
        let ref_moe = Glm5NextMoeNvfp4::load_rank(
            vb.clone(),
            &cfg,
            &comm,
            &quant,
            Glm5NextTpRank {
                rank: 0,
                world_size: 1,
            },
        )?;
        let mut ep_ranks = Vec::with_capacity(8);
        for rank in 0..8 {
            ep_ranks.push(Glm5NextMoeNvfp4::load_partitioned_with(
                vb.clone(),
                &cfg,
                &comm,
                &quant,
                Glm5NextTpRank {
                    rank,
                    world_size: 8,
                },
                Glm5NextTpRank {
                    rank: rank % 4,
                    world_size: 4,
                },
                ExpertPartition::ep2(rank / 4, cfg.n_routed_experts, true),
                false,
                None,
            )?);
        }

        // Cover M=1 (t1 front + ungrouped), M=4 (front + grouped), and M=16 (tc8 front + grouped).
        for m in [1usize, 4, 16] {
            let x = Tensor::randn(0f32, 1.0, (m, SYNTH_HIDDEN), &Device::Cpu)?
                .to_dtype(DType::F16)?
                .to_device(&dev)?;
            let (want_block, want_w, want_ids) = ref_moe
                .fused_block(&x, Glm5Nvfp4BlockPlan::Fused)?
                .expect("ref fused block");
            let mut got_block = Tensor::zeros(want_block.dims(), DType::F32, &dev)?;
            for ep_r in &ep_ranks {
                let (part, _, _) = ep_r
                    .fused_block(&x, Glm5Nvfp4BlockPlan::Fused)?
                    .expect("ep fused block");
                got_block = (&got_block + part.to_dtype(DType::F32)?)?;
            }
            let bd = diff(
                &got_block.to_device(&Device::Cpu)?,
                &want_block.to_device(&Device::Cpu)?.to_dtype(DType::F32)?,
            )?;
            assert!(
                bd.rel_rms < REL_RMS_TOL,
                "interleaved EP2 block M={m}: rel_rms {}",
                bd.rel_rms
            );

            assert_plans_agree(&ep_ranks[0], &x, "ep2-interleave-i0")?;
            assert_plans_agree(&ep_ranks[4], &x, "ep2-interleave-i1")?;

            let routes = Glm5NextRoutes {
                ids: &want_ids,
                weights: &want_w,
            };
            let shared_ref = ref_moe.shared_experts.forward_partial(&x)?;
            let want_dec = ref_moe.experts.forward(&x, routes, &shared_ref)?;
            let mut got_dec = Tensor::zeros(want_dec.dims(), DType::F32, &dev)?;
            for ep_r in &ep_ranks {
                let sh_r = ep_r.shared_experts.forward_partial(&x)?;
                let part = ep_r.experts.forward(&x, routes, &sh_r)?;
                got_dec = (&got_dec + part.to_dtype(DType::F32)?)?;
            }
            let dd = diff(
                &got_dec.to_device(&Device::Cpu)?,
                &want_dec.to_device(&Device::Cpu)?.to_dtype(DType::F32)?,
            )?;
            assert!(
                dd.rel_rms < REL_RMS_TOL,
                "interleaved EP2 decode M={m}: rel_rms {}",
                dd.rel_rms
            );
        }
        Ok(())
    }

    #[test]
    fn nvfp4_fast_pack_gpu_decode_is_bit_exact() -> Result<()> {
        const COUNT: usize = 65_536;
        let Some(dev) = sm70() else {
            return Ok(());
        };
        let mut rng = Lcg(0x7061_636b_2026_0001);
        let mut host_words = Vec::with_capacity(COUNT);
        let mut host_scales = Vec::with_capacity(COUNT);
        for &edge in &[
            0u32,
            u32::MAX,
            0x8888_8888,
            0x7777_7777,
            0x0123_4567,
            0x89ab_cdef,
        ] {
            host_words.push(edge);
            host_scales.push(F8E4M3::from_f32(1.5).to_bits());
        }
        for b in 0..=255u32 {
            host_words.push(b | (b << 8) | (b << 16) | (b << 24));
            host_scales.push(b as u8);
        }
        while host_words.len() < COUNT {
            host_words.push((rng.next() << 1) ^ rng.next());
            host_scales.push((rng.next() & 0xff) as u8);
        }
        let words = Tensor::from_vec(host_words.clone(), COUNT, &dev)?;
        let scales = Tensor::from_vec(host_scales, COUNT, &dev)?;
        let (ref_out, fast_out) =
            crate::v100::glm5_moe_nvfp4::fast_decode_parity_gpu(&words, &scales)?;
        let ref_vec = ref_out.flatten_all()?.to_vec1::<u32>()?;
        let fast_vec = fast_out.flatten_all()?.to_vec1::<u32>()?;
        assert_eq!(ref_vec, fast_vec, "SM70 fast-pack decode must be bit-exact");

        // Verify in-place pack + unpack roundtrip on u8 expert weight storage.
        let raw_bytes: Vec<u8> = host_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let weight = Tensor::from_vec(raw_bytes.clone(), (1, 1024, 256), &dev)?;
        assert!(crate::v100::glm5_moe_nvfp4::fast_pack_weight_inplace(
            &weight
        )?);
        crate::v100::glm5_moe_nvfp4::fast_unpack_weight_inplace(&weight)?;
        let roundtrip = weight.flatten_all()?.to_vec1::<u8>()?;
        assert_eq!(
            roundtrip, raw_bytes,
            "SM70 fast-pack/unpack roundtrip must be bit-exact"
        );
        Ok(())
    }

    #[test]
    fn fused_router_shared_and_direct_down_match_unfused_prefill() -> Result<()> {
        const ROWS: usize = 96;
        let Some(dev) = sm70() else {
            return Ok(());
        };
        let cfg = synthetic_config();
        let tensors = synthetic_tensors(&cfg)?;
        let quant: QuantizedConfig =
            serde_json::from_str(MODELOPT_NVFP4).map_err(candle_core::Error::wrap)?;
        let comm = Arc::new(Comm::from_device(Id::new(), &dev, 0, 1)?);
        let vb = ShardedSafeTensors::wrap(tensors, DType::F16, dev.clone());
        let moe = Glm5NextMoeNvfp4::load_rank(
            vb,
            &cfg,
            &comm,
            &quant,
            Glm5NextTpRank {
                rank: 0,
                world_size: 1,
            },
        )?;
        assert!(
            moe.router_shared_gate_up_f16.is_some(),
            "expected fused [router; shared_gate; shared_up] weight on SM70"
        );
        let x = Tensor::randn(0f32, 1.0, (ROWS, SYNTH_HIDDEN), &Device::Cpu)?
            .to_dtype(DType::F16)?
            .to_device(&dev)?;
        let (fused_w, fused_ids, shared_act) = moe
            .fused_route_and_shared_act(&x)?
            .expect("fused route+shared_act");
        let shared_from_fused = moe.shared_experts.down_proj().forward(&shared_act)?;
        let shared_ref = moe.shared_experts.forward_partial(&x)?;
        let sh_d = diff(
            &shared_from_fused.to_device(&Device::Cpu)?,
            &shared_ref.to_device(&Device::Cpu)?.to_dtype(DType::F32)?,
        )?;
        assert!(
            sh_d.rel_rms < REL_RMS_TOL,
            "fused shared_act -> down_proj mismatch: rel_rms {}",
            sh_d.rel_rms
        );

        let ds = moe
            .make_direct_shared_down(shared_act)?
            .expect("direct shared_down");
        let ref_call = crate::v100::glm5_moe_prefill::Glm5MoePrefill {
            gate: &*moe.experts.gate,
            up: &*moe.experts.up,
            down: &*moe.experts.down,
            x: &x,
            ids: &fused_ids,
            weights: &fused_w,
            shared: &shared_from_fused,
            swiglu_limit: moe.experts.swiglu_limit,
            expert_base: moe.experts.expert_base(),
            expert_stride: moe.experts.expert_stride(),
        };
        let want_full =
            crate::v100::glm5_moe_prefill::moe_prefill(&ref_call)?.expect("ref prefill");

        let direct_call = crate::v100::glm5_moe_prefill::Glm5MoePrefill {
            shared: &x,
            ..ref_call
        };
        let got_full = {
            let _guard = crate::v100::glm5_moe_prefill::SharedDownDirectGuard::enter(ds.clone());
            crate::v100::glm5_moe_prefill::moe_prefill(&direct_call)?.expect("direct prefill")
        };
        let full_d = diff(
            &got_full.to_device(&Device::Cpu)?,
            &want_full.to_device(&Device::Cpu)?.to_dtype(DType::F32)?,
        )?;
        assert!(
            full_d.rel_rms < REL_RMS_TOL,
            "direct shared_down full prefill mismatch: rel_rms {}",
            full_d.rel_rms
        );

        let half_cols = SYNTH_HIDDEN / 2;
        let pass = {
            let _guard = crate::v100::glm5_moe_prefill::SharedDownDirectGuard::enter(ds);
            crate::v100::glm5_moe_prefill::PrefillPass::new(&direct_call, None)?
                .expect("direct pass")
        };
        assert!(pass.has_direct_shared_down());
        pass.dispatch()?;
        let act = pass.gate_up()?;
        let mut band_parts = Vec::with_capacity(2);
        let mut band_shared_parts = Vec::with_capacity(2);
        for b in 0..2 {
            let col_base = b * half_cols;
            let io_a = Tensor::zeros((ROWS, half_cols), DType::F16, &dev)?;
            pass.down_band_into(&crate::v100::glm5_moe_prefill::DownBand {
                act: &act,
                band_io: &io_a,
                col_base,
                cols: half_cols,
            })?;
            band_parts.push(io_a);

            let io_b = Tensor::zeros((ROWS, half_cols), DType::F16, &dev)?;
            pass.down_band_from_shared_into(&crate::v100::glm5_moe_prefill::DownBand {
                act: &act,
                band_io: &io_b,
                col_base,
                cols: half_cols,
            })?;
            band_shared_parts.push(io_b);
        }
        let stitched_a = Tensor::cat(&band_parts, 1)?;
        let stitched_b = Tensor::cat(&band_shared_parts, 1)?;
        let band_a_d = diff(
            &stitched_a.to_device(&Device::Cpu)?,
            &want_full.to_device(&Device::Cpu)?.to_dtype(DType::F32)?,
        )?;
        let band_b_d = diff(
            &stitched_b.to_device(&Device::Cpu)?,
            &want_full.to_device(&Device::Cpu)?.to_dtype(DType::F32)?,
        )?;
        assert!(
            band_a_d.rel_rms < REL_RMS_TOL,
            "direct shared_down down_band_into mismatch: rel_rms {}",
            band_a_d.rel_rms
        );
        assert!(
            band_b_d.rel_rms < REL_RMS_TOL,
            "direct shared_down down_band_from_shared_into mismatch: rel_rms {}",
            band_b_d.rel_rms
        );
        Ok(())
    }
}
