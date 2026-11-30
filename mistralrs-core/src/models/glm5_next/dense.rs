//! Dense projections of the GLM-5.3 decode path: 8-bit weights and decode passes up to 64 rows.

use std::sync::{atomic::AtomicUsize, Arc};

use candle_core::{quantized::QTensor, DType, Device, Result, Tensor};
use mistralrs_quant::{
    ActivationQuantizationScheme, ActivationScaleLayout, AfqInner, DistributedKind, DummyLayerInfo,
    GluActivationType, IsqPlanParams, IsqRequest, IsqType, Nvfp4InputCalibration, QuantMethod,
    QuantMethodConfig, QuantizeOntoGuard, QuantizedActivation, QuantizedSerde, UqffTensor,
};

use super::tuning::glm5_next_tuning;

pub mod gate;
#[cfg(all(test, feature = "v100", feature = "nccl"))]
mod gate_tests;
pub mod policy;
#[cfg(all(test, feature = "v100"))]
mod tests;
pub mod w8;

#[cfg(feature = "v100")]
use policy::DensePass;
use policy::DensePlan;
pub use policy::{DenseMode, DenseRole};

/// A dense projection whose decode passes of up to 64 rows run on the GLM kernels its plan names; every other
/// pass, and everything else asked of it, goes to the layer it wraps.
#[derive(Debug)]
pub struct Glm5NextDense {
    inner: Option<Arc<dyn QuantMethod>>,
    role: DenseRole,
    plan: DensePlan,
    dtype: DType,
    device: Device,
    has_bias: bool,
    name: &'static str,
    #[cfg(feature = "v100")]
    out_features: usize,
    #[cfg(feature = "v100")]
    in_features: usize,
    #[cfg(feature = "v100")]
    weights: crate::v100::glm5_dense::DenseWeights,
}

/// `inner` as the declared tuning has a projection of `role` run. Call it where the projection is built.
pub(crate) fn wrap(inner: Arc<dyn QuantMethod>, role: DenseRole) -> Result<Arc<dyn QuantMethod>> {
    wrap_with(inner, role, glm5_next_tuning().into())
}

#[cfg_attr(not(feature = "v100"), allow(unused_variables))]
pub(crate) fn wrap_returning_w8(
    inner: Arc<dyn QuantMethod>,
    role: DenseRole,
) -> Result<(Arc<dyn QuantMethod>, Option<(Tensor, Tensor)>)> {
    #[cfg(feature = "v100")]
    if let Some(dense) = Glm5NextDense::build(&inner, role, glm5_next_tuning().into())? {
        let w8 = dense.weights.full_w8_pair();
        return Ok((Arc::new(dense), w8));
    }
    Ok((inner, None))
}

/// [`wrap`] under an explicit mode. The layer comes back as it is when no pass would leave it: weights that are not
/// plain f16 rows, a device without the kernels, or a mode that changes nothing for the role.
#[cfg_attr(not(feature = "v100"), allow(unused_variables))]
pub(crate) fn wrap_with(
    inner: Arc<dyn QuantMethod>,
    role: DenseRole,
    mode: DenseMode,
) -> Result<Arc<dyn QuantMethod>> {
    #[cfg(feature = "v100")]
    if let Some(dense) = Glm5NextDense::build(&inner, role, mode)? {
        return Ok(Arc::new(dense));
    }
    Ok(inner)
}

impl Glm5NextDense {
    pub fn role(&self) -> DenseRole {
        self.role
    }

    pub fn plan(&self) -> DensePlan {
        self.plan
    }

    pub fn has_fp16_inner(&self) -> bool {
        self.inner.is_some()
    }

    fn require_inner(&self) -> Result<&Arc<dyn QuantMethod>> {
        self.inner.as_ref().ok_or_else(|| {
            candle_core::Error::Msg(format!(
                "Glm5NextDense dropped fp16 weights for w8-only {:?}",
                self.role
            ))
        })
    }
}

#[cfg(feature = "v100")]
impl Glm5NextDense {
    fn build(
        inner: &Arc<dyn QuantMethod>,
        role: DenseRole,
        mode: DenseMode,
    ) -> Result<Option<Self>> {
        if inner.quantized_act_type().is_some() || inner.is_distributed().is_some() {
            return Ok(None);
        }
        let Some((w, bias)) = inner.unquant_weight_bias() else {
            return Ok(None);
        };
        let Ok((n, k)) = w.dims2() else {
            return Ok(None);
        };
        let plan = DensePlan::new(mode, role, n, k);
        if plan.is_passthrough() {
            return Ok(None);
        }
        let Some(mut weights) =
            crate::v100::glm5_dense::DenseWeights::new(&w, bias.as_ref(), plan.w8_rows)?
        else {
            return Ok(None);
        };
        let (dtype, device) = inner.dtype_and_device();
        let keep_inner = !policy::drops_fp16_copy(mode.w8, role, n, k);
        if !keep_inner {
            weights.drop_fp16();
        }
        Ok(Some(Self {
            inner: keep_inner.then(|| inner.clone()),
            role,
            plan,
            dtype,
            device,
            has_bias: inner.has_bias(),
            name: inner.name(),
            out_features: n,
            in_features: k,
            weights,
        }))
    }

    /// Device bytes of the 8-bit copy this projection holds beside its f16 weights.
    pub fn w8_bytes(&self) -> usize {
        self.weights.w8_bytes()
    }

    fn kernel_pass(&self, a: &Tensor) -> Result<Option<Tensor>> {
        match self.plan.pass(self.weights.pass_rows(a)) {
            DensePass::Inner => Ok(None),
            DensePass::Exact(kernel) => self.weights.exact(a, kernel),
            DensePass::W8 { kernel, tail } => self.weights.w8(a, kernel, tail),
        }
    }

    fn w8_chunked_forward(&self, a: &Tensor) -> Result<Tensor> {
        let orig_dtype = a.dtype();
        let mut out_shape = a.dims().to_vec();
        let Some(&k) = out_shape.last() else {
            candle_core::bail!("Glm5NextDense expects rank >= 1 input");
        };
        if k != self.in_features {
            candle_core::bail!(
                "Glm5NextDense input width {k} does not match {}",
                self.in_features
            );
        }
        *out_shape.last_mut().expect("checked non-empty") = self.out_features;
        let total_rows = a.elem_count() / k;
        if total_rows == 0 {
            return Tensor::zeros(out_shape, orig_dtype, a.device());
        }
        let flat = if orig_dtype == DType::F16 {
            a.reshape((total_rows, k))?.contiguous()?
        } else {
            a.to_dtype(DType::F16)?
                .reshape((total_rows, k))?
                .contiguous()?
        };
        let mut parts = Vec::with_capacity(total_rows.div_ceil(policy::MAX_PASS_ROWS));
        for start in (0..total_rows).step_by(policy::MAX_PASS_ROWS) {
            let len = policy::MAX_PASS_ROWS.min(total_rows - start);
            let chunk = flat.narrow(0, start, len)?.contiguous()?;
            let kernel = policy::W8Kernel::for_mode(self.plan.rows, len);
            let tail = policy::ExactKernel::for_mode(self.plan.rows, len);
            let out = self.weights.w8(&chunk, kernel, tail)?.ok_or_else(|| {
                candle_core::Error::Msg("Glm5NextDense w8-only chunk pass failed".into())
            })?;
            parts.push(out);
        }
        let cat = if parts.len() == 1 {
            parts.pop().expect("checked len")
        } else {
            Tensor::cat(&parts, 0)?
        };
        let reshaped = cat.reshape(out_shape)?;
        if orig_dtype == DType::F16 {
            Ok(reshaped)
        } else {
            reshaped.to_dtype(orig_dtype)
        }
    }
}

impl QuantMethod for Glm5NextDense {
    fn new(_: QuantMethodConfig) -> Result<Self> {
        candle_core::bail!("Glm5NextDense wraps a loaded projection; build it with `dense::wrap`")
    }

    fn dequantize_w(&self) -> Result<Tensor> {
        self.require_inner()?.dequantize_w()
    }

    fn forward_raw(&self, a: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "v100")]
        if let Some(out) = self.kernel_pass(a)? {
            return Ok(out);
        }
        if let Some(inner) = &self.inner {
            return inner.forward_raw(a);
        }
        #[cfg(feature = "v100")]
        {
            self.w8_chunked_forward(a)
        }
        #[cfg(not(feature = "v100"))]
        {
            candle_core::bail!("Glm5NextDense w8-only forward requires the v100 build")
        }
    }

    fn gather_forward_raw(&self, a: &Tensor, indices: &Tensor) -> Result<Tensor> {
        self.require_inner()?.gather_forward_raw(a, indices)
    }

    fn embedding_forward(&self, ids: &Tensor, output_dtype: DType) -> Result<Tensor> {
        self.require_inner()?.embedding_forward(ids, output_dtype)
    }

    fn embedding_forward_raw(&self, ids: &Tensor) -> Result<Tensor> {
        self.require_inner()?.embedding_forward_raw(ids)
    }

    fn get_qtensor(&self) -> Option<Arc<QTensor>> {
        self.inner.as_ref().and_then(|i| i.get_qtensor())
    }

    #[cfg(feature = "v100")]
    fn v100_gguf_f16(&self) -> bool {
        self.inner.as_ref().is_some_and(|i| i.v100_gguf_f16())
    }

    #[cfg(feature = "v100")]
    fn v100_gguf_forward_partial(&self, input: &Tensor) -> Result<Option<Tensor>> {
        match &self.inner {
            Some(i) => i.v100_gguf_forward_partial(input),
            None => Ok(None),
        }
    }

    fn afq_inner(&self) -> Option<AfqInner> {
        self.inner.as_ref().and_then(|i| i.afq_inner())
    }

    fn activation_quantization_scheme(&self) -> Option<ActivationQuantizationScheme> {
        self.inner
            .as_ref()
            .and_then(|i| i.activation_quantization_scheme())
    }

    fn activation_quantization_scheme_for(
        &self,
        a: &Tensor,
    ) -> Option<ActivationQuantizationScheme> {
        self.inner
            .as_ref()
            .and_then(|i| i.activation_quantization_scheme_for(a))
    }

    fn preferred_activation_scale_layout_for(&self, a: &Tensor) -> Option<ActivationScaleLayout> {
        self.inner
            .as_ref()
            .and_then(|i| i.preferred_activation_scale_layout_for(a))
    }

    fn nvfp4_input_calibration(&self) -> Option<Nvfp4InputCalibration<'_>> {
        self.inner
            .as_ref()
            .and_then(|i| i.nvfp4_input_calibration())
    }

    #[cfg(feature = "v100")]
    fn v100_nvfp4_experts(&self) -> Option<(&Tensor, &Tensor, &Tensor)> {
        self.inner.as_ref().and_then(|i| i.v100_nvfp4_experts())
    }

    #[cfg(feature = "v100")]
    fn v100_gguf_plane(&self) -> Option<mistralrs_quant::V100GgufPlane<'_>> {
        self.inner.as_ref().and_then(|i| i.v100_gguf_plane())
    }

    fn activation_quantization_global_scale(&self) -> Option<f32> {
        self.inner
            .as_ref()
            .and_then(|i| i.activation_quantization_global_scale())
    }

    fn quantize_activation(&self, a: &Tensor) -> Result<QuantizedActivation> {
        self.require_inner()?.quantize_activation(a)
    }

    fn forward_quantized(&self, a: &QuantizedActivation) -> Result<Tensor> {
        self.require_inner()?.forward_quantized(a)
    }

    fn try_quantize_glu(
        &self,
        gate: &Tensor,
        value: &Tensor,
        activation: GluActivationType,
    ) -> Result<Option<QuantizedActivation>> {
        match &self.inner {
            Some(i) => i.try_quantize_glu(gate, value, activation),
            None => Ok(None),
        }
    }

    #[cfg(feature = "cuda")]
    fn try_forward_fused_split_glu(
        &self,
        input: &Tensor,
        split_size: usize,
        activation: GluActivationType,
    ) -> Result<Option<Tensor>> {
        match &self.inner {
            Some(i) => i.try_forward_fused_split_glu(input, split_size, activation),
            None => Ok(None),
        }
    }

    fn quantized_act_type(&self) -> Option<DType> {
        self.inner.as_ref().and_then(|i| i.quantized_act_type())
    }

    fn dtype_and_device(&self) -> (DType, Device) {
        (self.dtype, self.device.clone())
    }

    fn plan_isq(&self, request: &IsqRequest) -> Result<IsqPlanParams> {
        self.require_inner()?.plan_isq(request)
    }

    fn add_delta_w(&self, delta: &Tensor) -> Result<Arc<dyn QuantMethod>> {
        self.require_inner()?.add_delta_w(delta)
    }

    fn apply_isq(
        self: Arc<Self>,
        dtype: Option<IsqType>,
        device: Device,
        n_quantized: &AtomicUsize,
        imatrix_weight: Option<Vec<f32>>,
        guard: QuantizeOntoGuard,
    ) -> Result<Arc<dyn QuantMethod>> {
        self.require_inner()?
            .clone()
            .apply_isq(dtype, device, n_quantized, imatrix_weight, guard)
    }

    fn unquant_weight_bias(&self) -> Option<(Tensor, Option<Tensor>)> {
        self.inner.as_ref().and_then(|i| i.unquant_weight_bias())
    }

    fn is_dynamic_lora_active(&self) -> bool {
        self.inner
            .as_ref()
            .is_some_and(|i| i.is_dynamic_lora_active())
    }

    fn preserve_dynamic_lora(&self, replacement: Arc<dyn QuantMethod>) -> Arc<dyn QuantMethod> {
        match &self.inner {
            Some(i) => i.preserve_dynamic_lora(replacement),
            None => replacement,
        }
    }

    fn has_bias(&self) -> bool {
        self.has_bias
    }

    fn begin_track_stats(&self) -> Result<()> {
        self.require_inner()?.begin_track_stats()
    }

    fn end_track_stats(&self) -> Result<Tensor> {
        self.require_inner()?.end_track_stats()
    }

    fn stats_snapshot(&self) -> Option<(usize, usize)> {
        self.inner.as_ref().and_then(|i| i.stats_snapshot())
    }

    fn process_routed_stats(&self, x: &Tensor, ids: &Tensor) -> Result<()> {
        self.require_inner()?.process_routed_stats(x, ids)
    }

    fn is_distributed(&self) -> Option<DistributedKind> {
        self.inner.as_ref().and_then(|i| i.is_distributed())
    }

    fn dummy_info(&self) -> Option<DummyLayerInfo> {
        self.inner.as_ref().and_then(|i| i.dummy_info())
    }
}

impl QuantizedSerde for Glm5NextDense {
    fn name(&self) -> &'static str {
        self.name
    }

    fn isq_serde_supported(&self) -> bool {
        self.inner.as_ref().is_some_and(|i| i.isq_serde_supported())
    }

    fn uqff_type(&self) -> Option<IsqType> {
        self.inner.as_ref().and_then(|i| i.uqff_type())
    }

    fn serialize_uqff(&self, prefix: &str, ty: IsqType) -> Result<Vec<UqffTensor>> {
        self.require_inner()?.serialize_uqff(prefix, ty)
    }
}

#[cfg(test)]
mod host_tests {
    use candle_nn::Linear;
    use mistralrs_quant::UnquantLinear;

    use super::*;
    use crate::models::glm5_next::tuning::{DecodeRows, DenseW8};

    const N: usize = 6;
    const K: usize = 64;

    fn host_layer(bias: bool) -> Result<Arc<dyn QuantMethod>> {
        let dev = Device::Cpu;
        let w = Tensor::randn(0f32, 0.1, (N, K), &dev)?;
        let b = if bias {
            Some(Tensor::randn(0f32, 0.1, N, &dev)?)
        } else {
            None
        };
        Ok(Arc::new(UnquantLinear::new(
            QuantMethodConfig::Unquantized(Linear::new(w, b)),
        )?))
    }

    // Off the SM70 kernels every mode hands the layer back, so nothing changes for other devices and builds.
    #[test]
    fn a_host_layer_comes_back_unwrapped_in_every_mode() -> Result<()> {
        for rows in [DecodeRows::Exact, DecodeRows::Fast] {
            for w8 in [DenseW8::Off, DenseW8::Head, DenseW8::All] {
                let inner = host_layer(false)?;
                let wrapped = wrap_with(inner.clone(), DenseRole::LmHead, DenseMode { rows, w8 })?;
                assert!(Arc::ptr_eq(&inner, &wrapped), "{rows} {w8}");
            }
        }
        let inner = host_layer(true)?;
        assert!(Arc::ptr_eq(
            &inner,
            &wrap(inner.clone(), DenseRole::KdaOut)?
        ));
        Ok(())
    }
}
