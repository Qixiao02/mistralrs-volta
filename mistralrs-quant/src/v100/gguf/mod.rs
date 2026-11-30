pub(crate) mod dsv41_dense;
pub(crate) mod dsv41_moe;
mod ffi;
pub(crate) mod glm5_moe;
pub(crate) mod host_experts;
pub(crate) mod iq;
pub(crate) mod moe;
pub(crate) mod runtime;

#[cfg(test)]
mod tests;

use std::{borrow::Cow, ffi::c_void, sync::Arc};

use candle_core::{
    cuda::cudarc::{
        cublas::{result as blas_result, sys as blas_sys, CudaBlas},
        driver::{CudaSlice, CudaStream, DevicePtr, DevicePtrMut, DeviceRepr},
    },
    cuda_backend::CudaDType,
    CudaStorage, DType, Device, Error, Result, Shape, Storage, Tensor, WithDType,
};
use half::f16;

use crate::gguf::{
    capability::{q8_route, q8_slab_rows, Q8Backend, Q8Route, Q8_SMALL_MAX_ROWS},
    codecs::affine::{Q8Matrix, Q8Planes},
};

const BLAS_WORKSPACE_BYTES: usize = 4 * 1024 * 1024;
const INPUT_VECTOR_ALIGNMENT: u64 = 16;
const RUNTIME_REFERENCE_ROWS: usize = 256;
const STABLE_PREFILL_ROWS: usize = 256;

#[derive(Debug)]
pub struct PreparedQ8 {
    codes: Tensor,
    scales: Tensor,
    n: usize,
    k: usize,
}

impl PreparedQ8 {
    pub fn new(matrix: Q8Matrix<'_>, device: &Device) -> Result<Arc<Self>> {
        if !super::sm70(device) {
            candle_core::bail!("prepared GGUF Q8 requires enabled V100 support on an SM70 device");
        }
        let Device::Cuda(cuda) = device else {
            unreachable!()
        };
        uncaptured(&cuda.cuda_stream())?;
        q8_route(1, matrix.rows(), matrix.cols(), Q8Backend::Reference)?;
        let planes = Q8Planes::pack(matrix)?;
        let codes = Tensor::from_slice(planes.codes(), planes.codes().len(), device)?;
        let scales = Tensor::from_slice(planes.scales(), planes.scales().len(), device)?;
        Ok(Arc::new(Self {
            codes,
            scales,
            n: matrix.rows(),
            k: matrix.cols(),
        }))
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.n, self.k)
    }

    pub fn weight_bytes(&self) -> usize {
        (self.codes.elem_count() + self.scales.elem_count()) * std::mem::size_of::<u32>()
    }

    pub fn executor(
        self: &Arc<Self>,
        stream: Arc<CudaStream>,
        dequant_budget: usize,
    ) -> Result<Q8Executor> {
        Q8Executor::new(self.clone(), stream, dequant_budget)
    }
}

pub struct Q8Executor {
    weight: Option<Arc<PreparedQ8>>,
    stream: Arc<CudaStream>,
    blas: CudaBlas,
    dequant: CudaSlice<f16>,
    blas_workspace: CudaSlice<u8>,
    /// Zeroed counters and partial sums of the split-K wide kernel; it leaves them zeroed.
    split: CudaSlice<u32>,
    slab_rows: usize,
    slab_row_limit: usize,
    stable_prefill: bool,
    pub(crate) last_route: Q8Route,
}

impl Q8Executor {
    fn new(weight: Arc<PreparedQ8>, stream: Arc<CudaStream>, budget: usize) -> Result<Self> {
        Self::with_capacity(weight, stream, budget, false, false)
    }

    pub(crate) fn reusable(
        weight: Arc<PreparedQ8>,
        stream: Arc<CudaStream>,
        budget: usize,
        stable_prefill: bool,
    ) -> Result<Self> {
        Self::with_capacity(weight, stream, budget, true, stable_prefill)
    }

    fn with_capacity(
        weight: Arc<PreparedQ8>,
        stream: Arc<CudaStream>,
        budget: usize,
        reusable: bool,
        stable_prefill: bool,
    ) -> Result<Self> {
        uncaptured(&stream)?;
        let Device::Cuda(device) = weight.codes.device() else {
            unreachable!()
        };
        if stream.context().cu_ctx() != device.cuda_stream().context().cu_ctx() {
            candle_core::bail!("Q8 executor stream and weights belong to different CUDA contexts");
        }
        let slab_row_limit = if reusable {
            RUNTIME_REFERENCE_ROWS
        } else {
            usize::MAX
        };
        let slab_rows = q8_slab_rows(weight.n, weight.k, budget)?.min(slab_row_limit);
        let blas = CudaBlas::new(stream.clone()).map_err(Error::wrap)?;
        let capacity = if reusable {
            budget / std::mem::size_of::<f16>()
        } else {
            slab_rows * weight.k
        };
        let dequant = unsafe { stream.alloc::<f16>(capacity) }.map_err(Error::wrap)?;
        let mut blas_workspace =
            unsafe { stream.alloc::<u8>(BLAS_WORKSPACE_BYTES) }.map_err(Error::wrap)?;
        {
            let (ptr, _guard) = blas_workspace.device_ptr_mut(&stream);
            unsafe {
                blas_sys::cublasSetMathMode(
                    *blas.handle(),
                    blas_sys::cublasMath_t::CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION,
                )
                .result()
                .map_err(Error::wrap)?;
                blas_sys::cublasSetWorkspace_v2(
                    *blas.handle(),
                    ptr as *mut c_void,
                    BLAS_WORKSPACE_BYTES,
                )
                .result()
                .map_err(Error::wrap)?;
            }
        }
        let split = stream
            .alloc_zeros::<u32>(dsv41_dense::split_words())
            .map_err(Error::wrap)?;
        Ok(Self {
            weight: Some(weight),
            stream,
            blas,
            dequant,
            blas_workspace,
            split,
            slab_rows,
            slab_row_limit,
            stable_prefill,
            last_route: Q8Route::Reference,
        })
    }

    pub fn workspace_bytes(&self) -> usize {
        self.dequant.len() * std::mem::size_of::<f16>() + self.blas_workspace.len()
    }

    pub fn split_bytes(&self) -> usize {
        self.split.len() * std::mem::size_of::<u32>()
    }

    pub fn forward(&mut self, input: &Tensor, backend: Q8Backend) -> Result<Tensor> {
        uncaptured(&self.stream)?;
        self.forward_alloc(input, backend)
    }

    pub(crate) fn select_weight(&mut self, weight: Arc<PreparedQ8>) -> Result<()> {
        let device = weight.codes.device().as_cuda_device()?;
        if self.stream.context().cu_ctx() != device.cuda_stream().context().cu_ctx() {
            candle_core::bail!("Q8 execution lane cannot switch CUDA devices");
        }
        self.slab_rows = q8_slab_rows(
            weight.n,
            weight.k,
            self.dequant.len() * std::mem::size_of::<f16>(),
        )?
        .min(self.slab_row_limit);
        self.weight = Some(weight);
        Ok(())
    }

    pub(crate) fn clear_weight(&mut self) {
        self.weight = None;
    }

    pub(crate) fn forward_alloc(&mut self, input: &Tensor, backend: Q8Backend) -> Result<Tensor> {
        self.forward_alloc_typed::<f16>(input, backend)
    }

    pub(crate) fn forward_partial(&mut self, input: &Tensor) -> Result<Tensor> {
        self.forward_alloc_typed::<f32>(input, Q8Backend::Reference)
    }

    fn forward_alloc_typed<T: DeviceRepr + CudaDType + WithDType>(
        &mut self,
        input: &Tensor,
        backend: Q8Backend,
    ) -> Result<Tensor> {
        let weight = self.weight.as_ref().unwrap().clone();
        let m = self.input_rows(input)?;
        q8_route(m, weight.n, weight.k, backend)?;
        let mut shape = input.dims().to_vec();
        *shape.last_mut().unwrap() = weight.n;
        let stable = self.stable_prefill
            && m > Q8_SMALL_MAX_ROWS
            && self.stream.capture_status().map_err(Error::wrap)?
                == candle_core::cuda::cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
        let tile = stable.then_some(STABLE_PREFILL_ROWS);
        let padded = tile.map_or(m, |tile| m.next_multiple_of(tile));
        let input = if padded == m {
            Cow::Borrowed(input)
        } else {
            let pad = Tensor::zeros((padded - m, weight.k), DType::F16, input.device())?;
            Cow::Owned(Tensor::cat(&[input.reshape((m, weight.k))?, pad], 0)?)
        };
        let mut output =
            unsafe { self.stream.alloc::<T>(padded * weight.n) }.map_err(Error::wrap)?;
        self.forward_into_typed(&input, &mut output, backend, T::DTYPE, tile)?;
        let device = weight.codes.device().as_cuda_device()?;
        let storage = (
            Storage::Cuda(CudaStorage::wrap_cuda_slice(output, device.clone())),
            Shape::from((padded, weight.n)),
        );
        if padded == m {
            Ok(Tensor::from((storage.0, Shape::from(shape))))
        } else {
            Tensor::from(storage)
                .narrow(0, 0, m)?
                .force_contiguous()?
                .reshape(shape)
        }
    }

    fn input_rows(&self, input: &Tensor) -> Result<usize> {
        let weight = self.weight.as_ref().unwrap();
        if !super::enabled()
            || input.dtype() != DType::F16
            || !input.is_contiguous()
            || !input.device().same_device(weight.codes.device())
            || input.dims().last().copied() != Some(weight.k)
        {
            candle_core::bail!("V100 GGUF Q8 requires enabled support and contiguous F16 input on the weight device with K={}", weight.k);
        }
        Ok(input.elem_count() / weight.k)
    }

    /// Capture owners must retain all operands and manage context event tracking and synchronization.
    pub fn forward_into(
        &mut self,
        input: &Tensor,
        output: &mut CudaSlice<f16>,
        backend: Q8Backend,
    ) -> Result<Q8Route> {
        self.forward_into_typed(input, output, backend, DType::F16, None)
    }

    fn forward_into_typed<T: DeviceRepr>(
        &mut self,
        input: &Tensor,
        output: &mut CudaSlice<T>,
        backend: Q8Backend,
        output_dtype: DType,
        tile: Option<usize>,
    ) -> Result<Q8Route> {
        let weight = self.weight.as_ref().unwrap().clone();
        let m = self.input_rows(input)?;
        let mut route = q8_route(m, weight.n, weight.k, backend)?;
        if self.stream.capture_status().map_err(Error::wrap)?
            != candle_core::cuda::cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
            && self.stream.context().is_event_tracking()
        {
            candle_core::bail!(
                "Q8 capture requires the capture owner to disable event tracking and serialize context access"
            );
        }
        if output.len() != m * weight.n
            || output.stream().context().cu_ctx() != self.stream.context().cu_ctx()
        {
            candle_core::bail!(
                "Q8 output capacity or CUDA context does not match the execution plan"
            );
        }
        self.stream
            .context()
            .bind_to_thread()
            .map_err(Error::wrap)?;
        let (codes, _) = weight.codes.storage_and_layout();
        let (scales, _) = weight.scales.storage_and_layout();
        let (xs, layout) = input.storage_and_layout();
        let (Storage::Cuda(codes), Storage::Cuda(scales), Storage::Cuda(xs)) =
            (&*codes, &*scales, &*xs)
        else {
            unreachable!()
        };
        let (codes_ptr, _codes_guard) = codes.as_cuda_slice::<u32>()?.device_ptr(&self.stream);
        let (scales_ptr, _scales_guard) = scales.as_cuda_slice::<u32>()?.device_ptr(&self.stream);
        let (input_ptr, _input_guard) = xs.as_cuda_slice::<f16>()?.device_ptr(&self.stream);
        let input_ptr = input_ptr + (layout.start_offset() * std::mem::size_of::<f16>()) as u64;
        if !input_ptr.is_multiple_of(INPUT_VECTOR_ALIGNMENT) {
            if backend == Q8Backend::TensorCore {
                candle_core::bail!("Q8 Tensor Core input must be 16-byte aligned");
            }
            route = Q8Route::Reference;
        }
        let (output_ptr, _output_guard) = output.device_ptr_mut(&self.stream);
        let descriptor = ffi::Weights {
            codes: codes_ptr as *const u32,
            scales: scales_ptr as *const u32,
            n: weight.n as i32,
            k: weight.k as i32,
        };
        self.last_route = route;
        if route == Q8Route::TensorCore {
            let args = ffi::Matmul {
                weight: descriptor,
                x: input_ptr as *const c_void,
                y: output_ptr as *mut c_void,
                m: m as i32,
            };
            ffi::check(unsafe {
                ffi::mistralrs_v100_gguf_q8_small(&args, self.stream.cu_stream())
            })?;
            return Ok(route);
        }
        if route == Q8Route::Wide {
            let (split_ptr, _split_guard) = self.split.device_ptr_mut(&self.stream);
            let call = dsv41_dense::Q8Call {
                codes: codes_ptr as *const u32,
                scales: scales_ptr as *const u32,
                split: split_ptr as *mut u32,
                input: input_ptr as *const c_void,
                output: output_ptr as *mut c_void,
                n: weight.n,
                k: weight.k,
                tokens: m,
                f32_output: output_dtype == DType::F32,
            };
            ffi::check(dsv41_dense::q8_dense(&call, self.stream.cu_stream()))?;
            return Ok(route);
        }
        let (decoded_ptr, _decoded_guard) = self.dequant.device_ptr_mut(&self.stream);
        let (_blas_ptr, _blas_guard) = self.blas_workspace.device_ptr_mut(&self.stream);
        let tile = tile.unwrap_or(m);
        for start in (0..weight.n).step_by(self.slab_rows) {
            let rows = self.slab_rows.min(weight.n - start);
            let args = ffi::Dequant {
                weight: descriptor,
                out: decoded_ptr as *mut c_void,
                start: start as i32,
                rows: rows as i32,
            };
            ffi::check(unsafe {
                ffi::mistralrs_v100_gguf_q8_dequant(&args, self.stream.cu_stream())
            })?;
            let alpha = 1.0f32;
            let beta = 0.0f32;
            for row in (0..m).step_by(tile) {
                let input_ptr = input_ptr + (row * weight.k * std::mem::size_of::<f16>()) as u64;
                let output_ptr =
                    output_ptr + ((row * weight.n + start) * std::mem::size_of::<T>()) as u64;
                unsafe {
                    blas_result::gemm_ex(
                        *self.blas.handle(),
                        blas_sys::cublasOperation_t::CUBLAS_OP_T,
                        blas_sys::cublasOperation_t::CUBLAS_OP_N,
                        rows as i32,
                        tile as i32,
                        weight.k as i32,
                        &alpha as *const f32 as *const c_void,
                        decoded_ptr as *const c_void,
                        blas_sys::cudaDataType::CUDA_R_16F,
                        weight.k as i32,
                        input_ptr as *const c_void,
                        blas_sys::cudaDataType::CUDA_R_16F,
                        weight.k as i32,
                        &beta as *const f32 as *const c_void,
                        output_ptr as *mut c_void,
                        if output_dtype == DType::F32 {
                            blas_sys::cudaDataType::CUDA_R_32F
                        } else {
                            blas_sys::cudaDataType::CUDA_R_16F
                        },
                        weight.n as i32,
                        blas_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                        blas_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                    )
                    .map_err(Error::wrap)?;
                }
            }
        }
        Ok(route)
    }
}

fn uncaptured(stream: &CudaStream) -> Result<()> {
    use candle_core::cuda::cudarc::driver::sys::CUstreamCaptureStatus;
    if stream.capture_status().map_err(Error::wrap)?
        != CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
    {
        candle_core::bail!("prepare Q8 weights, workspace, and outputs before CUDA graph capture");
    }
    Ok(())
}

impl Drop for Q8Executor {
    fn drop(&mut self) {
        if let Err(error) = self.stream.synchronize() {
            tracing::error!("Q8 executor completion failed during drop: {error}");
        }
    }
}
