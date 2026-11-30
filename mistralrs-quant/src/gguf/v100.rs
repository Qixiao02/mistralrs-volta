use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex, Weak,
    },
};

use candle_core::{
    quantized::{GgmlDType, QMatMul, QTensor},
    DType, Device, Result, Tensor,
};

use super::{
    archive::{qtensor_from_gguf_data, GgufEndian},
    capability::Q8Backend,
    codecs::affine::Q8Matrix,
    GgufMatMul,
};
use crate::{
    v100::gguf::{
        runtime::{ExecutionLane, RuntimeQ8},
        PreparedQ8,
    },
    IsqType, QuantMethod, QuantMethodConfig, QuantizeOntoGuard, QuantizedSerde,
};

pub const Q8_MODE_ENV: &str = "MISTRALRS_V100_GGUF_Q8";

#[derive(Debug)]
pub(crate) struct LoadContext {
    backend: Option<Q8Backend>,
    state: Mutex<LoadState>,
}

#[derive(Debug, Default)]
struct LoadState {
    lanes: HashMap<(usize, usize), Weak<ExecutionLane>>,
    weights: Vec<Weak<RuntimeQ8>>,
}

#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct Memory {
    pub weights: usize,
    pub lanes: usize,
    pub prepared_gpu_bytes: usize,
    pub host_quantized_bytes: usize,
    pub workspace_gpu_bytes: usize,
    /// Split-K counters and partial sums of the DeepSeek-V4.1 wide Q8 kernel, kept apart from the bounded dequantization budget.
    pub split_gpu_bytes: usize,
    pub raw_gpu_bytes: usize,
    pub host_tensor_core_submissions: usize,
    pub host_reference_submissions: usize,
    pub host_auto_reference_submissions: usize,
    pub host_embedding_submissions: usize,
    pub host_f32_partial_submissions: usize,
}

impl LoadContext {
    pub(crate) fn from_env() -> Result<Self> {
        let backend = match std::env::var(Q8_MODE_ENV).as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("legacy") => None,
            Ok("auto") => Some(Q8Backend::Auto),
            Ok("reference") => Some(Q8Backend::Reference),
            _ => candle_core::bail!("{Q8_MODE_ENV} must be legacy, auto, or reference"),
        };
        Self::new(backend)
    }

    pub(crate) fn new(backend: Option<Q8Backend>) -> Result<Self> {
        if backend == Some(Q8Backend::TensorCore) {
            candle_core::bail!(
                "model Q8 execution requires Auto or Reference so prefill has a compatible route"
            );
        }
        Ok(Self {
            backend,
            state: Mutex::new(LoadState::default()),
        })
    }

    pub(crate) fn enabled(&self) -> bool {
        self.backend.is_some() && crate::v100::enabled()
    }

    /// The SM70 Q8_0 projection of these blocks; without `keep_host` the blocks live only in its device planes.
    pub(crate) fn try_linear(
        &self,
        bytes: &[u8],
        dims: &[usize],
        device: &Device,
        bias: &Option<Tensor>,
        keep_host: bool,
    ) -> Result<Option<Arc<dyn QuantMethod>>> {
        let Some(backend) = self.backend else {
            return Ok(None);
        };
        if !crate::v100::enabled() {
            return Ok(None);
        }
        if !crate::v100::sm70(device) {
            candle_core::bail!("the selected GGUF Q8 F16 backend requires an SM70 CUDA device; use legacy mode for other devices");
        }
        let [n, k] = dims else {
            candle_core::bail!("the SM70 Q8 F16 backend requires a rank-2 dense projection; routed expert stacks need their own backend");
        };
        let matrix = Q8Matrix::new(bytes, *n, *k, GgufEndian::Little)?;
        let weight = PreparedQ8::new(matrix, device)?;
        let host = keep_host
            .then(|| qtensor_from_gguf_data(GgmlDType::Q8_0, bytes, dims.to_vec(), &Device::Cpu))
            .transpose()?
            .map(Arc::new);
        let stream = device.as_cuda_device()?.cuda_stream();
        let key = (
            stream.context().cu_ctx() as usize,
            stream.cu_stream() as usize,
        );
        let mut state = self.state.lock().unwrap();
        let lane = match state.lanes.get(&key).and_then(Weak::upgrade) {
            Some(lane) => lane,
            None => {
                let lane = ExecutionLane::new(weight.clone())?;
                state.lanes.insert(key, Arc::downgrade(&lane));
                lane
            }
        };
        let runtime = RuntimeQ8::new(weight, host.clone(), lane, backend, bias.clone());
        state.weights.push(Arc::downgrade(&runtime));
        let Some(host) = host else {
            return Ok(Some(Arc::new(DeviceQ8 {
                runtime,
                bias: bias.clone(),
            })));
        };
        let mut layer = GgufMatMul::from_parts(
            QMatMul::QTensor(host),
            bias.clone(),
            crate::ImatrixLayerStats::empty(),
        );
        layer.v100_q8 = Some(runtime);
        Ok(Some(Arc::new(layer)))
    }

    pub(crate) fn memory(&self) -> Result<Memory> {
        let state = self.state.lock().unwrap();
        let mut report = Memory::default();
        for runtime in state.weights.iter().filter_map(Weak::upgrade) {
            report.weights += 1;
            report.prepared_gpu_bytes += runtime.weight.weight_bytes();
            if let Some(host) = &runtime.host {
                report.host_quantized_bytes += host.data()?.len();
            }
            report.host_tensor_core_submissions +=
                runtime.submissions.tensor_core.load(Ordering::Relaxed);
            report.host_reference_submissions +=
                runtime.submissions.reference.load(Ordering::Relaxed);
            report.host_auto_reference_submissions +=
                runtime.submissions.auto_reference.load(Ordering::Relaxed);
            report.host_embedding_submissions +=
                runtime.submissions.embedding.load(Ordering::Relaxed);
            report.host_f32_partial_submissions +=
                runtime.submissions.f32_partial.load(Ordering::Relaxed);
        }
        for lane in state.lanes.values().filter_map(Weak::upgrade) {
            report.lanes += 1;
            report.workspace_gpu_bytes += lane.workspace_bytes();
            report.split_gpu_bytes += lane.split_bytes();
        }
        Ok(report)
    }
}

impl GgufMatMul {
    pub(super) fn w_shape(&self) -> Vec<usize> {
        match &self.w {
            QMatMul::QTensor(weight) => weight.shape().dims().to_vec(),
            QMatMul::Tensor(weight) | QMatMul::TensorF16(weight) => weight.dims().to_vec(),
        }
    }

    pub(super) fn v100_add_delta(&self, delta: &Tensor) -> Result<Arc<dyn QuantMethod>> {
        let runtime = self.v100_q8.as_ref().unwrap();
        let dense = (self.dequantize_w()? + delta)?.to_device(&Device::Cpu)?;
        let host = Arc::new(QTensor::quantize(&dense, GgmlDType::Q8_0)?);
        let bytes = host.data()?;
        let (n, k) = host.shape().dims2()?;
        let weight = PreparedQ8::new(
            Q8Matrix::new(&bytes, n, k, GgufEndian::Little)?,
            runtime.device(),
        )?;
        let next = RuntimeQ8::new(
            weight,
            Some(host.clone()),
            runtime.lane.clone(),
            runtime.backend,
            self.b.clone(),
        );
        let mut layer =
            Self::from_parts(QMatMul::QTensor(host), self.b.clone(), self.stats.clone());
        layer.v100_q8 = Some(next);
        Ok(Arc::new(layer))
    }

    pub(super) fn v100_apply_isq(
        self: Arc<Self>,
        dtype: Option<IsqType>,
        device: Device,
        n_quantized: &AtomicUsize,
        imatrix: Option<Vec<f32>>,
        guard: QuantizeOntoGuard,
    ) -> Result<Arc<dyn QuantMethod>> {
        let runtime = self.v100_q8.as_ref().unwrap();
        if (dtype.is_none() || dtype == Some(IsqType::Q8_0))
            && imatrix.is_none()
            && runtime.device().same_device(&device)
        {
            return Ok(self);
        }
        if (dtype.is_none() || dtype == Some(IsqType::Q8_0)) && !crate::v100::sm70(&device) {
            candle_core::bail!("moving an F16-contract GGUF Q8 layer requires another SM70 device");
        }
        let base = Arc::new(Self::from_parts(
            self.w.clone(),
            self.b.clone(),
            self.stats.clone(),
        ));
        let result = base.apply_isq(dtype, device.clone(), n_quantized, imatrix, guard)?;
        if let Some(weight) = result.get_qtensor() {
            if weight.dtype() == GgmlDType::Q8_0
                && crate::v100::sm70(&device)
                && weight.shape().rank() == 2
            {
                device.synchronize()?;
                let context = LoadContext::new(Some(runtime.backend))?;
                let bias = self
                    .b
                    .as_ref()
                    .map(|bias| bias.to_device(&device))
                    .transpose()?;
                if let Some(layer) = context.try_linear(
                    &weight.data()?,
                    weight.shape().dims(),
                    &device,
                    &bias,
                    true,
                )? {
                    return Ok(layer);
                }
            }
        }
        Ok(result)
    }
}

/// An SM70 Q8_0 projection whose blocks live only in its device planes, so it cannot dequantize, merge a delta or move.
#[derive(Debug)]
struct DeviceQ8 {
    runtime: Arc<RuntimeQ8>,
    bias: Option<Tensor>,
}

impl DeviceQ8 {
    fn add_bias(&self, x: Tensor) -> Result<Tensor> {
        match &self.bias {
            Some(bias) => x.broadcast_add(bias),
            None => Ok(x),
        }
    }
}

impl QuantizedSerde for DeviceQ8 {
    fn name(&self) -> &'static str {
        "GGUF-Q8-device"
    }
}

impl QuantMethod for DeviceQ8 {
    fn new(_: QuantMethodConfig) -> Result<Self> {
        candle_core::bail!("device-only GGUF Q8 weights load through GgufWeightSource");
    }
    fn dequantize_w(&self) -> Result<Tensor> {
        candle_core::bail!("this GGUF Q8 weight keeps no host copy of its encoded blocks");
    }
    fn forward_raw(&self, a: &Tensor) -> Result<Tensor> {
        self.add_bias(self.runtime.forward(a)?)
    }
    fn embedding_forward_raw(&self, ids: &Tensor) -> Result<Tensor> {
        self.runtime.embedding(ids)
    }
    fn quantized_act_type(&self) -> Option<DType> {
        Some(DType::F16)
    }
    fn dtype_and_device(&self) -> (DType, Device) {
        (DType::F16, self.runtime.device().clone())
    }
    fn v100_gguf_f16(&self) -> bool {
        true
    }
    fn v100_gguf_forward_partial(&self, input: &Tensor) -> Result<Option<Tensor>> {
        self.runtime
            .forward_partial(&input.to_dtype(DType::F16)?)
            .map(Some)
    }
    fn plan_isq(&self, request: &crate::IsqRequest) -> Result<crate::IsqPlanParams> {
        let (n, k) = self.runtime.weight.shape();
        Ok(crate::plan_weight_isq(
            DType::F16,
            self.runtime.device().clone(),
            vec![n, k],
            request,
            true,
        ))
    }
    fn add_delta_w(&self, _: &Tensor) -> Result<Arc<dyn QuantMethod>> {
        candle_core::bail!("this GGUF Q8 weight keeps no host copy to merge a LoRA delta into");
    }
    fn apply_isq(
        self: Arc<Self>,
        dtype: Option<IsqType>,
        device: Device,
        _: &AtomicUsize,
        imatrix: Option<Vec<f32>>,
        _: QuantizeOntoGuard,
    ) -> Result<Arc<dyn QuantMethod>> {
        if dtype.is_none_or(|dtype| dtype == IsqType::Q8_0)
            && imatrix.is_none()
            && self.runtime.device().same_device(&device)
        {
            return Ok(self);
        }
        candle_core::bail!("this GGUF Q8 weight keeps no host copy to requantize or move");
    }
    fn has_bias(&self) -> bool {
        self.bias.is_some()
    }
}
