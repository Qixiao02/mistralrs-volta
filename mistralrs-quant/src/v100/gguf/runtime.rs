use std::{
    cell::RefCell,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    },
};

use candle_core::{
    cuda::cudarc::driver::{sys, CudaStream},
    quantized::QTensor,
    Device, Error, Result, Tensor,
};

use super::{PreparedQ8, Q8Executor};
use crate::gguf::capability::{Q8Backend, Q8Route, Q8_DEFAULT_DEQUANT_BYTES};

#[derive(Debug, Default)]
pub(crate) struct Submissions {
    pub(crate) tensor_core: AtomicUsize,
    pub(crate) reference: AtomicUsize,
    pub(crate) auto_reference: AtomicUsize,
    pub(crate) embedding: AtomicUsize,
    pub(crate) f32_partial: AtomicUsize,
}

const CAPTURE_WEIGHT_CAPACITY: usize = 8192;
const STABLE_PREFILL_ENV: &str = "MISTRALRS_V100_DSV41_STABLE_Q8_PREFILL";

pub(crate) struct ExecutionLane {
    pub(crate) stream: Arc<CudaStream>,
    executor: Mutex<Q8Executor>,
}

impl std::fmt::Debug for ExecutionLane {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExecutionLane")
            .field("stream", &self.stream.cu_stream())
            .finish()
    }
}

impl ExecutionLane {
    pub(crate) fn new(weight: Arc<PreparedQ8>) -> Result<Arc<Self>> {
        let stream = weight.codes.device().as_cuda_device()?.cuda_stream();
        let stable_prefill = std::env::var(STABLE_PREFILL_ENV).as_deref() == Ok("1");
        let mut executor = Q8Executor::reusable(
            weight,
            stream.clone(),
            Q8_DEFAULT_DEQUANT_BYTES,
            stable_prefill,
        )?;
        executor.clear_weight();
        Ok(Arc::new(Self {
            stream,
            executor: Mutex::new(executor),
        }))
    }

    pub(crate) fn workspace_bytes(&self) -> usize {
        self.executor.lock().unwrap().workspace_bytes()
    }

    pub(crate) fn split_bytes(&self) -> usize {
        self.executor.lock().unwrap().split_bytes()
    }
}

#[derive(Debug)]
pub(crate) struct RuntimeQ8 {
    pub(crate) weight: Arc<PreparedQ8>,
    /// The encoded blocks in host memory; `None` for a projection that lives on the device alone.
    pub(crate) host: Option<Arc<QTensor>>,
    pub(crate) lane: Arc<ExecutionLane>,
    pub(crate) backend: Q8Backend,
    _bias: Option<Tensor>,
    pub(crate) submissions: Submissions,
}

impl RuntimeQ8 {
    pub(crate) fn new(
        weight: Arc<PreparedQ8>,
        host: Option<Arc<QTensor>>,
        lane: Arc<ExecutionLane>,
        backend: Q8Backend,
        bias: Option<Tensor>,
    ) -> Arc<Self> {
        Arc::new(Self {
            weight,
            host,
            lane,
            backend,
            _bias: bias,
            submissions: Submissions::default(),
        })
    }

    pub(crate) fn device(&self) -> &Device {
        self.weight.codes.device()
    }

    fn retain_for_capture(self: &Arc<Self>) -> Result<bool> {
        let stream = &self.lane.stream;
        let capturing = stream.capture_status().map_err(Error::wrap)?
            != sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
        if capturing && stream.context().is_event_tracking() {
            candle_core::bail!("Q8 graph capture requires owner-managed event tracking and context synchronization");
        }
        CAPTURES.with(|captures| -> Result<()> {
            let mut captures = captures.borrow_mut();
            if let Some(scope) = captures.last_mut() {
                if scope.stream != stream.cu_stream() as usize
                    || scope.context != stream.context().cu_ctx() as usize
                {
                    candle_core::bail!(
                        "Q8 graph capture and execution lane use different CUDA streams"
                    );
                }
                if capturing && !scope.weights.iter().any(|weight| Arc::ptr_eq(weight, self)) {
                    if scope.weights.len() == scope.weights.capacity() {
                        candle_core::bail!("Q8 graph capture exceeds its prepared weight capacity");
                    }
                    scope.weights.push(self.clone());
                }
            } else if capturing {
                candle_core::bail!("Q8 graph capture requires a GGUF capture resource scope");
            }
            Ok(())
        })?;
        Ok(capturing)
    }

    pub(crate) fn forward(self: &Arc<Self>, input: &Tensor) -> Result<Tensor> {
        self.forward_output(input, false)
    }

    pub(crate) fn forward_partial(self: &Arc<Self>, input: &Tensor) -> Result<Tensor> {
        self.forward_output(input, true)
    }

    fn forward_output(self: &Arc<Self>, input: &Tensor, partial: bool) -> Result<Tensor> {
        let capturing = self.retain_for_capture()?;
        let mut execution = self.lane.executor.lock().unwrap();
        execution.select_weight(self.weight.clone())?;
        let input = input.contiguous()?;
        let output = if partial {
            execution.forward_partial(&input)
        } else {
            execution.forward_alloc(&input, self.backend)
        };
        let route = execution.last_route;
        execution.clear_weight();
        let output = output?;
        if capturing {
            retain_iq_tensor(&input)?;
            retain_iq_tensor(&output)?;
        }
        if partial {
            self.submissions.f32_partial.fetch_add(1, Ordering::Relaxed);
        }
        let counter = match route {
            Q8Route::TensorCore | Q8Route::Wide => &self.submissions.tensor_core,
            Q8Route::Reference => {
                if self.backend == Q8Backend::Auto {
                    self.submissions
                        .auto_reference
                        .fetch_add(1, Ordering::Relaxed);
                }
                &self.submissions.reference
            }
        };
        counter.fetch_add(1, Ordering::Relaxed);
        Ok(output)
    }

    pub(crate) fn embedding(self: &Arc<Self>, ids: &Tensor) -> Result<Tensor> {
        use candle_core::{
            cuda::cudarc::driver::{DevicePtr, DevicePtrMut},
            CudaStorage, DType, Shape, Storage,
        };
        use std::ffi::c_void;
        let capturing = self.retain_for_capture()?;
        if !crate::v100::enabled()
            || ids.dtype() != DType::U32
            || !ids.device().same_device(self.device())
            || ids.elem_count() == 0
            || ids.elem_count() > i32::MAX as usize
        {
            candle_core::bail!(
                "SM70 Q8 embedding requires nonempty U32 token ids on the weight device"
            );
        }
        let ids = ids.contiguous()?;
        let stream = &self.lane.stream;
        stream.context().bind_to_thread().map_err(Error::wrap)?;
        let mut out = unsafe { stream.alloc::<half::f16>(ids.elem_count() * self.weight.k) }
            .map_err(Error::wrap)?;
        {
            let (codes, _) = self.weight.codes.storage_and_layout();
            let (scales, _) = self.weight.scales.storage_and_layout();
            let (input, layout) = ids.storage_and_layout();
            let (Storage::Cuda(codes), Storage::Cuda(scales), Storage::Cuda(input)) =
                (&*codes, &*scales, &*input)
            else {
                unreachable!()
            };
            let (codes, _cg) = codes.as_cuda_slice::<u32>()?.device_ptr(stream);
            let (scales, _sg) = scales.as_cuda_slice::<u32>()?.device_ptr(stream);
            let (input, _ig) = input.as_cuda_slice::<u32>()?.device_ptr(stream);
            let (output, _og) = out.device_ptr_mut(stream);
            let args = super::ffi::Embedding {
                weight: super::ffi::Weights {
                    codes: codes as *const u32,
                    scales: scales as *const u32,
                    n: self.weight.n as i32,
                    k: self.weight.k as i32,
                },
                ids: (input + (layout.start_offset() * std::mem::size_of::<u32>()) as u64)
                    as *const u32,
                out: output as *mut c_void,
                count: ids.elem_count() as i32,
            };
            super::ffi::check(unsafe {
                super::ffi::mistralrs_v100_gguf_q8_embedding(&args, stream.cu_stream())
            })?;
        }
        let mut shape = ids.dims().to_vec();
        self.submissions.embedding.fetch_add(1, Ordering::Relaxed);
        shape.push(self.weight.k);
        let device = self.device().as_cuda_device()?;
        let out = Tensor::from((
            Storage::Cuda(CudaStorage::wrap_cuda_slice(out, device.clone())),
            Shape::from(shape),
        ));
        if capturing {
            retain_iq_tensor(&ids)?;
            retain_iq_tensor(&out)?;
        }
        Ok(out)
    }
}

impl Drop for RuntimeQ8 {
    fn drop(&mut self) {
        if let Err(error) = self.lane.stream.synchronize() {
            tracing::error!("Q8 runtime completion failed during drop: {error}");
        }
    }
}

struct CaptureState {
    id: usize,
    context: usize,
    stream: usize,
    weights: Vec<Arc<RuntimeQ8>>,
    iq_weights: Vec<Arc<super::iq::PackedGpu>>,
    iq_tensors: Vec<Tensor>,
}

pub(crate) fn retain_iq(weight: &Arc<super::iq::PackedGpu>, stream: &CudaStream) -> Result<bool> {
    let capturing = stream.capture_status().map_err(Error::wrap)?
        != sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
    if !capturing {
        return Ok(false);
    }
    if stream.context().is_event_tracking() {
        candle_core::bail!(
            "IQ graph capture requires owner-managed event tracking and context synchronization"
        );
    }
    CAPTURES.with(|captures| {
        let mut captures = captures.borrow_mut();
        let Some(scope) = captures.last_mut() else {
            candle_core::bail!("IQ graph capture requires a GGUF capture resource scope");
        };
        if scope.stream != stream.cu_stream() as usize
            || scope.context != stream.context().cu_ctx() as usize
        {
            candle_core::bail!("IQ graph capture and execution use different CUDA streams");
        }
        if !scope
            .iq_weights
            .iter()
            .any(|current| Arc::ptr_eq(current, weight))
        {
            if scope.iq_weights.len() == scope.iq_weights.capacity() {
                candle_core::bail!("IQ graph capture exceeds prepared weight capacity");
            }
            scope.iq_weights.push(weight.clone());
        }
        Ok(true)
    })
}

pub(crate) fn retain_iq_tensor(tensor: &Tensor) -> Result<()> {
    CAPTURES.with(|captures| {
        let mut captures = captures.borrow_mut();
        let scope = captures.last_mut().unwrap();
        if scope.iq_tensors.len() == scope.iq_tensors.capacity() {
            candle_core::bail!("IQ graph capture exceeds its prepared tensor capacity");
        }
        scope.iq_tensors.push(tensor.clone());
        Ok(())
    })
}

pub fn retain_graph_tensors<'a>(tensors: impl IntoIterator<Item = &'a Tensor>) -> Result<()> {
    CAPTURES.with(|captures| {
        let mut captures = captures.borrow_mut();
        let Some(scope) = captures.last_mut() else {
            return Ok(());
        };
        for tensor in tensors {
            if scope.iq_tensors.len() == scope.iq_tensors.capacity() {
                candle_core::bail!("graph capture exceeds its prepared tensor capacity");
            }
            scope.iq_tensors.push(tensor.clone());
        }
        Ok(())
    })
}

thread_local! {
    static CAPTURES: RefCell<Vec<CaptureState>> = const { RefCell::new(Vec::new()) };
}

#[derive(Debug, Default)]
pub struct GraphResources {
    weights: Vec<Arc<RuntimeQ8>>,
    iq_weights: Vec<Arc<super::iq::PackedGpu>>,
    _iq_tensors: Vec<Tensor>,
}

impl GraphResources {
    pub fn weight_count(&self) -> usize {
        self.weights.len() + self.iq_weights.len()
    }
}

pub struct CaptureScope {
    id: usize,
    _thread: std::marker::PhantomData<std::rc::Rc<()>>,
}

impl CaptureScope {
    pub fn new(stream: &CudaStream) -> Result<Self> {
        super::uncaptured(stream)?;
        CAPTURES.with(|captures| {
            let mut captures = captures.borrow_mut();
            let id = captures.last().map_or(0, |scope| scope.id + 1);
            captures.push(CaptureState {
                id,
                context: stream.context().cu_ctx() as usize,
                stream: stream.cu_stream() as usize,
                weights: Vec::with_capacity(CAPTURE_WEIGHT_CAPACITY),
                iq_weights: Vec::with_capacity(CAPTURE_WEIGHT_CAPACITY),
                iq_tensors: Vec::with_capacity(CAPTURE_WEIGHT_CAPACITY),
            });
            Ok(Self {
                id,
                _thread: std::marker::PhantomData,
            })
        })
    }

    pub fn take_resources(stream: &CudaStream) -> GraphResources {
        CAPTURES.with(|captures| {
            let mut captures = captures.borrow_mut();
            let scope = captures
                .iter_mut()
                .rev()
                .find(|scope| {
                    scope.stream == stream.cu_stream() as usize
                        && scope.context == stream.context().cu_ctx() as usize
                })
                .map(|scope| {
                    (
                        std::mem::take(&mut scope.weights),
                        std::mem::take(&mut scope.iq_weights),
                        std::mem::take(&mut scope.iq_tensors),
                    )
                })
                .unwrap_or_default();
            GraphResources {
                weights: scope.0,
                iq_weights: scope.1,
                _iq_tensors: scope.2,
            }
        })
    }
}

impl Drop for CaptureScope {
    fn drop(&mut self) {
        CAPTURES.with(|captures| {
            let mut captures = captures.borrow_mut();
            if let Some(index) = captures.iter().position(|scope| scope.id == self.id) {
                captures.remove(index);
            }
        });
    }
}
