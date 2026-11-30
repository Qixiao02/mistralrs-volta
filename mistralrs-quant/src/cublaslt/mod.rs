// https://github.com/huggingface/text-embeddings-inference/blob/cc1c510e8d8af8447c01e6b14c417473cf2dfda9/backends/candle/src/layers/cublaslt.rs

#![allow(unused_variables, unused_imports, dead_code)]

use candle_core::{Device, DeviceLocation, Result, Tensor};
use candle_nn::Activation as CandleActivation;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{LazyLock, Mutex};

pub struct CublasLtController {
    handles: Mutex<HashMap<DeviceLocation, &'static CublasLtWrapper>>,
    inhibit: AtomicBool,
}

impl CublasLtController {
    pub fn set_inhibit(&self, value: bool) {
        self.inhibit.store(value, Ordering::SeqCst);
    }

    // Check inhibit before locking handles to avoid TOCTOU races with set_inhibit(true).
    pub fn get(&self) -> Option<&'static CublasLtWrapper> {
        if self.inhibit.load(Ordering::SeqCst) {
            return None;
        }
        let handles = self.handles.lock().unwrap();
        handles.values().next().copied()
    }

    pub fn get_for_device(&self, device: &Device) -> Option<&'static CublasLtWrapper> {
        if self.inhibit.load(Ordering::SeqCst) || !device.is_cuda() {
            return None;
        }
        let loc = device.location();
        {
            let handles = self.handles.lock().unwrap();
            if let Some(&wrapper) = handles.get(&loc) {
                return Some(wrapper);
            }
        }
        #[cfg(feature = "cuda")]
        {
            let wrapper_ptr = init_wrapper_for_device(device)?;
            let mut handles = self.handles.lock().unwrap();
            let entry = *handles.entry(loc).or_insert(wrapper_ptr);
            if self.inhibit.load(Ordering::SeqCst) {
                return None;
            }
            Some(entry)
        }
        #[cfg(not(feature = "cuda"))]
        {
            None
        }
    }
}

pub static CUBLASLT_CONTROLLER: LazyLock<CublasLtController> =
    LazyLock::new(|| CublasLtController {
        handles: Mutex::new(HashMap::new()),
        inhibit: AtomicBool::new(false),
    });

#[cfg(feature = "cuda")]
mod api;
#[cfg(feature = "cuda")]
mod matmul;
#[cfg(test)]
#[cfg(feature = "cuda")]
mod tests;

#[cfg(feature = "cuda")]
pub use api::{fused_batch_matmul, fused_batch_matmul_f8, CublasLt};

#[cfg(feature = "cuda")]
fn init_wrapper_for_device(device: &Device) -> Option<&'static CublasLtWrapper> {
    if !device.is_cuda() {
        return None;
    }
    if let Ok(cuda) = device.as_cuda_device() {
        let capturing = unsafe {
            candle_core::cuda::cudarc::driver::result::stream::is_capturing(
                cuda.cuda_stream().cu_stream(),
            )
        };
        if !matches!(
            capturing,
            Ok(candle_core::cuda::cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE)
        ) {
            return None;
        }
    }
    let cublaslt = CublasLt::new(device).ok()?;
    let wrapper = Box::new(CublasLtWrapper { cublaslt });
    Some(Box::leak(wrapper))
}

pub fn maybe_init_cublas_lt_wrapper(device: Device) {
    #[cfg(feature = "cuda")]
    {
        if !device.is_cuda() {
            return;
        }
        let loc = device.location();
        {
            let handles = CUBLASLT_CONTROLLER.handles.lock().unwrap();
            if handles.contains_key(&loc) {
                return;
            }
        }
        if let Some(wrapper_ptr) = init_wrapper_for_device(&device) {
            let mut handles = CUBLASLT_CONTROLLER.handles.lock().unwrap();
            handles.entry(loc).or_insert(wrapper_ptr);
        }
    }
}

#[derive(Debug, Clone)]
pub struct CublasLtWrapper {
    #[cfg(feature = "cuda")]
    pub cublaslt: CublasLt,
}

impl CublasLtWrapper {
    /// Fused batch matmul + add + Relu/Gelu activation using CublasLt for F8 dtypes.
    ///
    /// # Arguments
    ///
    /// * `a` - Input tensor of size BxMxK
    /// * `b` - Input tensor of size BxNxK
    /// * `dequant_a_scale` - F32 scalar tensor, used to `a` the out tensor.
    /// * `dequant_b_scale` - F32 scalar tensor, used to `b` the out tensor.
    /// * `quantize_scale` - F32 scalar tensor, used to requantize.
    /// * `out` - Optional Output tensor of size BxNxK. If set and beta != 0, will be added to the end result of A*B before `act`
    /// * `alpha` - Optional scaling factor for A*B
    /// * `beta` - Optional scaling factor for C
    /// * `bias` - Optional bias tensor of size M
    /// * `act` - Optional Gelu or Relu activation. If set, will be added to the end result
    ///
    /// The resulting tensor is of shape NxM
    #[allow(clippy::too_many_arguments)]
    pub fn batch_matmul_f8(
        &self,
        a: &Tensor,
        b: &Tensor,
        dequant_a_scale: &Tensor,
        dequant_b_scale: &Tensor,
        quantize_scale: &Tensor,
        out: Option<&Tensor>,
        alpha: Option<f32>,
        beta: Option<f32>,
        bias: Option<&Tensor>,
        act: Option<CandleActivation>,
    ) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        {
            let inner_act = act.map(|a| match a {
                CandleActivation::Relu => matmul::Activation::Relu,
                CandleActivation::Gelu => matmul::Activation::Gelu,
                _ => unreachable!("Unsupported activation in cublaslt matmul"),
            });
            let mut result = fused_batch_matmul_f8(
                a,
                b,
                dequant_a_scale,
                dequant_b_scale,
                quantize_scale,
                out,
                alpha,
                beta,
                bias,
                inner_act,
                self.cublaslt.clone(),
            )?;

            if Some(CandleActivation::Swiglu) == act {
                result = candle_nn::ops::swiglu(&result)?;
            }
            Ok(result)
        }
        #[cfg(not(feature = "cuda"))]
        {
            candle_core::bail!("`cuda` feature is not enabled")
        }
    }

    /// Fused batch matmul + add + Relu/Gelu activation using CublasLt.
    ///
    /// # Arguments
    ///
    /// * `a` - Input tensor of size BxMxK
    /// * `b` - Input tensor of size BxNxK
    /// * `out` - Optional Output tensor of size BxNxK. If set and beta != 0, will be added to the end result of A*B before `act`
    /// * `alpha` - Optional scaling factor for A*B
    /// * `beta` - Optional scaling factor for C
    /// * `bias` - Optional bias tensor of size M
    /// * `act` - Optional Gelu or Relu activation. If set, will be added to the end result
    ///
    /// The resulting tensor is of shape NxM
    #[allow(clippy::too_many_arguments)]
    pub fn batch_matmul(
        &self,
        a: &Tensor,
        b: &Tensor,
        out: Option<&Tensor>,
        alpha: Option<f32>,
        beta: Option<f32>,
        bias: Option<&Tensor>,
        act: Option<CandleActivation>,
    ) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        {
            let inner_act = act.map(|a| match a {
                CandleActivation::Relu => matmul::Activation::Relu,
                CandleActivation::Gelu => matmul::Activation::Gelu,
                _ => unreachable!("Unsupported activation in cublaslt matmul"),
            });
            let mut result = fused_batch_matmul(
                a,
                b,
                out,
                alpha,
                beta,
                bias,
                inner_act,
                self.cublaslt.clone(),
            )?;

            if Some(CandleActivation::Swiglu) == act {
                result = candle_nn::ops::swiglu(&result)?;
            }
            Ok(result)
        }
        #[cfg(not(feature = "cuda"))]
        {
            candle_core::bail!("`cuda` feature is not enabled")
        }
    }
}
