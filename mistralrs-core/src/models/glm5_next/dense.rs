//! Dense projections of the GLM-5.3 decode path: 8-bit weights and decode passes up to 64 rows.

#[cfg(feature = "v100")]
use std::collections::HashMap;
use std::sync::{atomic::AtomicUsize, Arc};
#[cfg(feature = "v100")]
use std::sync::{OnceLock, RwLock, Weak};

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

#[cfg(feature = "v100")]
static V100_DENSE_REGISTRY: OnceLock<RwLock<HashMap<usize, Weak<Glm5NextDense>>>> = OnceLock::new();

#[cfg(feature = "v100")]
fn v100_dense_registry() -> &'static RwLock<HashMap<usize, Weak<Glm5NextDense>>> {
    V100_DENSE_REGISTRY.get_or_init(|| RwLock::new(HashMap::new()))
}

#[cfg(feature = "v100")]
fn register_v100_dense(arc: &Arc<Glm5NextDense>) {
    let key = Arc::as_ptr(arc) as usize;
    if let Ok(mut map) = v100_dense_registry().write() {
        map.insert(key, Arc::downgrade(arc));
    }
}

/// Resolves a `&dyn QuantMethod` backed by a registered `Glm5NextDense` without requiring `Any` on `QuantMethod`.
#[cfg(feature = "v100")]
pub(crate) fn lookup_v100_dense(linear: &dyn QuantMethod) -> Option<Arc<Glm5NextDense>> {
    let key = (linear as *const dyn QuantMethod).cast::<()>() as usize;
    let guard = v100_dense_registry().read().ok()?;
    guard.get(&key).and_then(Weak::upgrade)
}

#[cfg(feature = "v100")]
impl Drop for Glm5NextDense {
    fn drop(&mut self) {
        let key = std::ptr::from_ref(self) as usize;
        if let Some(reg) = V100_DENSE_REGISTRY.get() {
            if let Ok(mut map) = reg.write() {
                if map.get(&key).is_some_and(|w| w.strong_count() == 0) {
                    map.remove(&key);
                }
            }
        }
    }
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
        let arc = Arc::new(dense);
        register_v100_dense(&arc);
        return Ok((arc, w8));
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
        let arc = Arc::new(dense);
        register_v100_dense(&arc);
        return Ok(arc);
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
        Self::build_with_drop_attn_fp16(inner, role, mode, policy::attn_tp4_drop_fp16_enabled())
    }

    fn build_with_drop_attn_fp16(
        inner: &Arc<dyn QuantMethod>,
        role: DenseRole,
        mode: DenseMode,
        drop_attn_fp16: bool,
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
        let keep_inner = !policy::drops_fp16_copy_for(mode.w8, role, n, k, drop_attn_fp16);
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

    pub(crate) fn out_features(&self) -> usize {
        self.out_features
    }

    pub(crate) fn in_features(&self) -> usize {
        self.in_features
    }

    pub(crate) fn supports_w8_dequant_gemm_no_bias(&self) -> bool {
        !self.has_bias && self.weights.has_full_w8()
    }

    /// Writes `x @ dequant(w8[col_start..col_start + cols]).T` into `dst_ptr` (`dst_ld` stride) when bias-free.
    ///
    /// # Safety
    /// `dst_ptr` must address `rows * dst_ld` 16-byte aligned `f16` elements on the weight device.
    pub(crate) unsafe fn w8_dequant_gemm_cols_into_ptr(
        &self,
        x: &Tensor,
        col_start: usize,
        cols: usize,
        dst_ptr: u64,
        dst_ld: usize,
    ) -> Result<bool> {
        let Some(&k) = x.dims().last() else {
            return Ok(false);
        };
        if self.has_bias || k != self.in_features || x.dtype() != DType::F16 {
            return Ok(false);
        }
        let rows = x.elem_count() / k;
        if rows == 0 {
            return Ok(false);
        }
        let flat = x.reshape((rows, k))?;
        self.weights
            .w8_dequant_gemm_cols_into_ptr(&flat, col_start, cols, dst_ptr, dst_ld)
    }

    /// Writes `x @ dequant(w8).T` directly into `dst_ptr` (`[rows, dst_cols]` f16) when bias-free.
    ///
    /// # Safety
    /// `dst_ptr` must address `rows * dst_cols` 16-byte aligned `f16` elements on the weight device.
    pub(crate) unsafe fn w8_dequant_gemm_into_ptr(
        &self,
        x: &Tensor,
        dst_ptr: u64,
        dst_cols: usize,
    ) -> Result<bool> {
        if dst_cols != self.out_features {
            return Ok(false);
        }
        self.w8_dequant_gemm_cols_into_ptr(x, 0, dst_cols, dst_ptr, dst_cols)
    }

    fn kernel_pass(&self, a: &Tensor) -> Result<Option<Tensor>> {
        match self.plan.pass(self.weights.pass_rows(a)) {
            DensePass::Inner => Ok(None),
            DensePass::Exact(kernel) => self.weights.exact(a, kernel),
            DensePass::W8 { kernel, tail } => self.weights.w8(a, kernel, tail),
        }
    }

    fn w8_prefill_forward(&self, a: &Tensor) -> Result<Option<Tensor>> {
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
            return Ok(Some(Tensor::zeros(out_shape, orig_dtype, a.device())?));
        }
        if total_rows <= policy::MAX_PASS_ROWS {
            return Ok(None);
        }
        let flat = if orig_dtype == DType::F16 {
            a.reshape((total_rows, k))?.contiguous()?
        } else {
            a.to_dtype(DType::F16)?
                .reshape((total_rows, k))?
                .contiguous()?
        };
        let Some(out) = self.weights.w8_dequant_gemm(&flat)? else {
            return Ok(None);
        };
        let reshaped = out.reshape(out_shape)?;
        if orig_dtype == DType::F16 {
            Ok(Some(reshaped))
        } else {
            Ok(Some(reshaped.to_dtype(orig_dtype)?))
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
        if let Some(inner) = &self.inner {
            return inner.dequantize_w();
        }
        #[cfg(feature = "v100")]
        if let Some(w) = self.weights.dequantize_w8_f16()? {
            return Ok(w);
        }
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
            if let Some(out) = self.w8_prefill_forward(a)? {
                return Ok(out);
            }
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

    #[test]
    fn tp4_attn_roles_stay_unwrapped_on_host_even_under_all() -> Result<()> {
        let mode = DenseMode {
            rows: DecodeRows::Fast,
            w8: DenseW8::All,
        };
        for role in [DenseRole::KdaIn, DenseRole::KdaOut, DenseRole::MlaOut] {
            let inner = host_layer(false)?;
            let wrapped = wrap_with(inner.clone(), role, mode)?;
            assert!(Arc::ptr_eq(&inner, &wrapped), "{role:?}");
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "v100"))]
mod w8_drop_gpu_tests {
    use candle_nn::Linear;
    use half::f16;
    use mistralrs_quant::UnquantLinear;

    use super::*;
    use crate::models::glm5_next::tuning::{DecodeRows, DenseW8};

    const SEED: u64 = 0x6c6d_3577_3864_726f;
    const PREFILL_REL_RMS: f32 = 3e-3;
    const F16_REF_REL_RMS: f32 = 1.5e-2;
    const WEIGHT_STD: f32 = 0.02;
    const BIAS_STD: f32 = 0.5;

    fn cuda_dev() -> Result<Device> {
        mistralrs_quant::v100_set_enabled(true);
        let dev = Device::new_cuda(0)?;
        dev.set_seed(SEED)?;
        Ok(dev)
    }

    fn rel_rms(got: &Tensor, want: &Tensor) -> Result<f32> {
        let got = got.to_dtype(DType::F32)?;
        let want = want.to_dtype(DType::F32)?;
        let err = (got - &want)?.sqr()?.sum_all()?.to_scalar::<f32>()?;
        let ref_sq = want.sqr()?.sum_all()?.to_scalar::<f32>()?;
        Ok((err / ref_sq.max(f32::MIN_POSITIVE)).sqrt())
    }

    #[test]
    fn w8_dequant_f16_matches_host_reference_bit_for_bit() -> Result<()> {
        let dev = cuda_dev()?;
        for (n, k) in [(13usize, 576usize), (64, 256), (128, 2048)] {
            let w = Tensor::randn(0f32, WEIGHT_STD, (n, k), &dev)?.to_dtype(DType::F16)?;
            let weights = crate::v100::glm5_dense::DenseWeights::new(&w, None, n)?
                .expect("SM70 dense weights");
            let deq = weights.dequantize_w8_f16()?.expect("full w8 dequant");
            let got_bits: Vec<u16> = deq
                .flatten_all()?
                .to_vec1::<f16>()?
                .into_iter()
                .map(f16::to_bits)
                .collect();
            let (q, scales) = weights.w8_host()?.expect("w8 host");
            let want = w8::dequantize(&w8::W8Rows { k, q, scales });
            let want_bits: Vec<u16> = want
                .into_iter()
                .map(|v| f16::from_f32(v).to_bits())
                .collect();
            assert_eq!(got_bits, want_bits, "{n}x{k}: dequant bits differ");
        }
        Ok(())
    }

    #[test]
    fn dropped_attn_roles_use_dequant_cublas_prefill_and_match_chunked_w8() -> Result<()> {
        let dev = cuda_dev()?;
        let mode = DenseMode {
            rows: DecodeRows::Fast,
            w8: DenseW8::All,
        };
        for (role, n, k, with_bias) in [
            (DenseRole::KdaIn, 256usize, 512usize, false),
            (DenseRole::KdaOut, 512, 256, false),
            (DenseRole::MlaOut, 512, 512, true),
        ] {
            let w = Tensor::randn(0f32, WEIGHT_STD, (n, k), &dev)?.to_dtype(DType::F16)?;
            let b = with_bias
                .then(|| Tensor::randn(0f32, BIAS_STD, n, &dev)?.to_dtype(DType::F16))
                .transpose()?;
            let inner: Arc<dyn QuantMethod> = Arc::new(UnquantLinear::new(
                QuantMethodConfig::Unquantized(Linear::new(w, b)),
            )?);

            let kept = Glm5NextDense::build_with_drop_attn_fp16(&inner, role, mode, false)?
                .expect("wrapped");
            assert!(kept.has_fp16_inner(), "{role:?} kept inner");
            assert!(kept.unquant_weight_bias().is_some());

            let dropped = Glm5NextDense::build_with_drop_attn_fp16(&inner, role, mode, true)?
                .expect("wrapped");
            assert!(!dropped.has_fp16_inner(), "{role:?} dropped inner");
            assert!(dropped.unquant_weight_bias().is_none());
            assert_eq!(dropped.dequantize_w()?.dims(), [n, k]);

            for rows in [1usize, 16, policy::MAX_PASS_ROWS + 1, 128] {
                let x = Tensor::randn(0f32, 1.0, (1, rows, k), &dev)?.to_dtype(DType::F16)?;
                let got = dropped.forward(&x)?;
                assert_eq!(got.dims(), [1, rows, n]);
                let want_w8 = dropped.w8_chunked_forward(&x)?;
                assert!(
                    rel_rms(&got, &want_w8)? < PREFILL_REL_RMS,
                    "{role:?} rows={rows}: prefill vs chunked w8"
                );
                let want_f16 = inner.forward(&x)?;
                assert!(
                    rel_rms(&got, &want_f16)? < F16_REF_REL_RMS,
                    "{role:?} rows={rows}: prefill vs f16"
                );
            }
        }
        crate::v100::glm5_dense::purge_dequant_scratch(&dev);
        Ok(())
    }

    #[test]
    fn w8_dequant_gemm_into_ptr_and_cols_match_forward() -> Result<()> {
        use candle_core::{cuda_backend::cudarc::driver::DevicePtr, Storage};

        let dev = cuda_dev()?;
        let (n, k, rows) = (512usize, 256usize, 96usize);
        let w = Tensor::randn(0f32, WEIGHT_STD, (n, k), &dev)?.to_dtype(DType::F16)?;
        let inner: Arc<dyn QuantMethod> = Arc::new(UnquantLinear::new(
            QuantMethodConfig::Unquantized(Linear::new(w, None)),
        )?);
        let mode = DenseMode {
            rows: DecodeRows::Fast,
            w8: DenseW8::All,
        };
        let dense = Arc::new(
            Glm5NextDense::build_with_drop_attn_fp16(&inner, DenseRole::KdaOut, mode, true)?
                .expect("wrapped"),
        );
        register_v100_dense(&dense);
        let qm: Arc<dyn QuantMethod> = dense.clone();
        assert!(lookup_v100_dense(&*qm).is_some());
        assert!(dense.supports_w8_dequant_gemm_no_bias());

        let x = Tensor::randn(0f32, 1.0, (rows, k), &dev)?.to_dtype(DType::F16)?;
        let want = dense.forward(&x)?;

        let ptr_of = |t: &Tensor| -> Result<u64> {
            let (s, l) = t.storage_and_layout();
            let Storage::Cuda(cs) = &*s else {
                unreachable!();
            };
            let sl = cs.as_cuda_slice::<f16>()?;
            let ptr = sl.slice(l.start_offset()..).device_ptr(sl.stream()).0;
            Ok(ptr)
        };
        let out = Tensor::zeros((rows, n), DType::F16, &dev)?;
        assert!(unsafe { dense.w8_dequant_gemm_into_ptr(&x, ptr_of(&out)?, n)? });
        assert!(rel_rms(&out, &want)? < PREFILL_REL_RMS);

        let half_n = n / 2;
        let b0 = Tensor::zeros((rows, half_n), DType::F16, &dev)?;
        let b1 = Tensor::zeros((rows, half_n), DType::F16, &dev)?;
        assert!(unsafe {
            dense.w8_dequant_gemm_cols_into_ptr(&x, 0, half_n, ptr_of(&b0)?, half_n)?
        });
        assert!(unsafe {
            dense.w8_dequant_gemm_cols_into_ptr(&x, half_n, half_n, ptr_of(&b1)?, half_n)?
        });
        let stitched = Tensor::cat(&[&b0, &b1], 1)?;
        assert!(rel_rms(&stitched, &want)? < PREFILL_REL_RMS);

        drop(qm);
        drop(dense);
        crate::v100::glm5_dense::purge_dequant_scratch(&dev);
        Ok(())
    }
}
