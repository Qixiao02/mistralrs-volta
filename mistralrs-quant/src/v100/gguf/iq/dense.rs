use std::{ffi::c_void, sync::Arc};

use candle_core::{
    cuda::cudarc::{
        cublas::{result as blas_result, sys as blas_sys, CudaBlas},
        driver::{
            result as driver_result, sys, CudaGraph, CudaSlice, CudaStream, DevicePtr, DevicePtrMut,
        },
    },
    CudaStorage, DType, Error, Result, Shape, Storage, Tensor,
};
use half::f16;

use super::{
    mistralrs_v100_gguf_iq_dequant, mistralrs_v100_gguf_iq_dequant_tiled, Args, DenseLane,
    DenseState, PackedGpu, BLAS_BYTES, PACKED_ROWS as TILE_ROWS, SLAB_ROWS,
};
use crate::{gguf::capability::IqReplay, v100::gguf::host_experts::Plane};

const WIDE_ROWS: usize = 1024;
const WIDE_BYTES: usize = 16 * 1024 * 1024;

pub(super) struct CaptureLane {
    blas: CudaBlas,
    stream: CaptureStream,
}

struct CaptureStream(Arc<CudaStream>);

impl Drop for CaptureStream {
    fn drop(&mut self) {
        if let Err(error) = self.0.synchronize() {
            tracing::error!("IQ capture stream completion failed: {error}");
        }
        if let Err(error) = unsafe { driver_result::stream::destroy(self.0.cu_stream()) } {
            tracing::error!("IQ capture stream destruction failed: {error}");
        }
    }
}

impl CaptureLane {
    fn new(main: &Arc<CudaStream>, workspace: &mut CudaSlice<u8>) -> Result<Self> {
        main.context().bind_to_thread().map_err(Error::wrap)?;
        let raw = driver_result::stream::create(driver_result::stream::StreamKind::NonBlocking)
            .map_err(Error::wrap)?;
        // Explicit fences keep capture from enabling event tracking for every Candle operation.
        let stream = CaptureStream(unsafe { main.context().wrap_borrowed_stream(raw) });
        let blas = CudaBlas::new(stream.0.clone()).map_err(Error::wrap)?;
        {
            let (pointer, _guard) = workspace.device_ptr_mut(&stream.0);
            unsafe {
                blas_sys::cublasSetMathMode(
                    *blas.handle(),
                    blas_sys::cublasMath_t::CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION,
                )
                .result()
                .map_err(Error::wrap)?;
                blas_sys::cublasSetWorkspace_v2(*blas.handle(), pointer as *mut c_void, BLAS_BYTES)
                    .result()
                    .map_err(Error::wrap)?;
            }
        }
        Ok(Self { stream, blas })
    }
}

pub(super) struct Dispatch {
    pub(super) args: Args,
    pub(super) input: u64,
    pub(super) output: u64,
    pub(super) max_rows: usize,
    pub(super) decoded_len: usize,
    pub(super) split_k: bool,
    /// The GEMM stores F16 (one rounding of the FP32 accumulator) instead of FP32 rows.
    pub(super) half_output: bool,
    pub(super) token_tile: Option<usize>,
    /// Slabs are decoded by the format-templated kernel, which starts them on 32-row tile boundaries.
    pub(super) tiled_dequant: bool,
}

impl Dispatch {
    pub(super) fn enqueue(&self, blas: &CudaBlas, stream: &CudaStream) -> Result<()> {
        let n = self.args.n;
        let k = self.args.k;
        let tensorcore = self.args.f32_output == 0;
        let (output_type, output_size) = if self.half_output {
            (
                blas_sys::cudaDataType::CUDA_R_16F,
                std::mem::size_of::<f16>(),
            )
        } else {
            (
                blas_sys::cudaDataType::CUDA_R_32F,
                std::mem::size_of::<f32>(),
            )
        };
        let mut slab = (self.decoded_len / k as usize).min(self.max_rows);
        if self.tiled_dequant && slab < n as usize {
            slab = (slab / TILE_ROWS * TILE_ROWS).max(TILE_ROWS);
        }
        let tokens = self.args.tokens as usize;
        let tile = self.token_tile.unwrap_or(tokens);
        let input_size = if tensorcore {
            std::mem::size_of::<f16>()
        } else {
            std::mem::size_of::<f32>()
        };
        for start in (0..n as usize).step_by(slab) {
            let rows = slab.min(n as usize - start);
            let status = unsafe {
                if self.tiled_dequant {
                    mistralrs_v100_gguf_iq_dequant_tiled(
                        &self.args,
                        start as i32,
                        rows as i32,
                        stream.cu_stream(),
                    )
                } else {
                    mistralrs_v100_gguf_iq_dequant(
                        &self.args,
                        start as i32,
                        rows as i32,
                        stream.cu_stream(),
                    )
                }
            };
            if status != 0 {
                candle_core::bail!("IQ bounded dequantization failed with CUDA status {status}");
            }
            let alpha = 1f32;
            // FP32 rows only: two K halves accumulate through beta, an exact reorder of the same sum.
            let split = [(0, k / 2, 0f32), (k / 2, k - k / 2, 1f32)];
            let whole = [(0, k, 0f32)];
            let parts: &[(i32, i32, f32)] = if self.split_k && !tensorcore {
                &split
            } else {
                &whole
            };
            for token in (0..tokens).step_by(tile) {
                let input = self.input + (token * k as usize * input_size) as u64;
                let output = self.output + ((token * n as usize + start) * output_size) as u64;
                for &(k_start, k_len, beta) in parts {
                    let k_bytes = (k_start as usize * std::mem::size_of::<f32>()) as u64;
                    unsafe {
                        blas_result::gemm_ex(
                            *blas.handle(),
                            if tensorcore {
                                blas_sys::cublasOperation_t::CUBLAS_OP_N
                            } else {
                                blas_sys::cublasOperation_t::CUBLAS_OP_T
                            },
                            blas_sys::cublasOperation_t::CUBLAS_OP_N,
                            rows as i32,
                            tile as i32,
                            k_len,
                            &alpha as *const f32 as *const c_void,
                            (self.args.output as u64 + k_bytes) as *const c_void,
                            if tensorcore {
                                blas_sys::cudaDataType::CUDA_R_16F
                            } else {
                                blas_sys::cudaDataType::CUDA_R_32F
                            },
                            if tensorcore { rows as i32 } else { k },
                            (input + k_bytes) as *const c_void,
                            if tensorcore {
                                blas_sys::cudaDataType::CUDA_R_16F
                            } else {
                                blas_sys::cudaDataType::CUDA_R_32F
                            },
                            k,
                            &beta as *const f32 as *const c_void,
                            output as *mut c_void,
                            output_type,
                            n,
                            blas_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                            blas_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                        )
                        .map_err(Error::wrap)?;
                    }
                }
            }
        }
        Ok(())
    }
}

pub(super) struct Replay {
    graph: CudaGraph,
    input: CudaSlice<f16>,
    _converted: CudaSlice<f32>,
    output: Tensor,
    _weight: Plane,
    lane: Arc<DenseLane>,
}

// PackedGpu's mutex serializes graph APIs; lane events order buffer reuse across threads.
unsafe impl Send for Replay {}

impl std::fmt::Debug for Replay {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StrictIqDecodeReplay")
            .finish_non_exhaustive()
    }
}

impl Drop for Replay {
    fn drop(&mut self) {
        let _state = self.lane.state.lock().unwrap();
        if let Err(error) = self.lane.completion.synchronize() {
            tracing::error!("IQ decode replay completion failed: {error}");
        }
    }
}

impl Replay {
    pub(super) fn prepare(weight: &PackedGpu, replay: IqReplay) -> Result<Self> {
        let wide = replay == IqReplay::Wide;
        let stream = &weight.lane.stream;
        let n = weight.shape[0];
        let k = weight.shape[1];
        let input = stream.alloc_zeros::<f16>(k).map_err(Error::wrap)?;
        let mut converted = unsafe { stream.alloc::<f32>(k) }.map_err(Error::wrap)?;
        let mut output = unsafe { stream.alloc::<f32>(n) }.map_err(Error::wrap)?;
        let graph = {
            let mut state = weight.lane.state.lock().unwrap();
            if state.capture.is_none() {
                state.capture = Some(CaptureLane::new(stream, &mut state.workspace)?);
            }
            if wide && state.wide_decoded.is_none() {
                state.wide_decoded = Some(
                    unsafe { stream.alloc::<f32>(WIDE_BYTES / std::mem::size_of::<f32>()) }
                        .map_err(Error::wrap)?,
                );
            }
            let DenseState {
                decoded,
                workspace,
                capture,
                wide_decoded,
                ..
            } = &mut *state;
            let decoded = if wide {
                wide_decoded.as_mut().unwrap()
            } else {
                decoded
            };
            let decoded_len = decoded.len();
            let capture = capture.as_ref().unwrap();
            let completion = stream
                .record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))
                .map_err(Error::wrap)?;
            let stream = &capture.stream.0;
            stream.wait(&weight.lane.completion).map_err(Error::wrap)?;
            stream.wait(&completion).map_err(Error::wrap)?;
            let blas = &capture.blas;
            let Some(raw) = weight.raw.tensor() else {
                candle_core::bail!("dense GGUF kernels read device planes only");
            };
            let (storage, _) = raw.storage_and_layout();
            let Storage::Cuda(storage) = &*storage else {
                unreachable!()
            };
            let (weights, _wg) = storage.as_cuda_slice::<u8>()?.device_ptr(stream);
            let (half_x, _ig) = input.device_ptr(stream);
            let (x, _cg) = converted.device_ptr_mut(stream);
            let (y, _og) = output.device_ptr_mut(stream);
            let (scratch, _dg) = decoded.device_ptr_mut(stream);
            let (_workspace, _bg) = workspace.device_ptr_mut(stream);
            let dispatch = Dispatch {
                args: Args {
                    weight: weights as *const u8,
                    input: half_x as *const c_void,
                    ids: std::ptr::null(),
                    output: scratch as *mut c_void,
                    scratch: x as *mut f32,
                    split: std::ptr::null_mut(),
                    row_bytes: weight.row_bytes as u64,
                    dtype: weight.dtype,
                    n: n as i32,
                    k: k as i32,
                    column_offset: weight.column_offset as i32,
                    experts: 1,
                    tokens: 1,
                    topk: 1,
                    input_slots: 1,
                    f32_output: 1,
                    tiled: i32::from(weight.tiled),
                    splits: 1,
                },
                input: x,
                output: y,
                max_rows: if wide { WIDE_ROWS } else { SLAB_ROWS },
                decoded_len,
                split_k: replay == IqReplay::SplitK,
                half_output: false,
                token_tile: None,
                tiled_dequant: false,
            };
            let replay = ReplayDispatch {
                dense: dispatch,
                blas,
                stream,
            };
            let graph = replay.capture()?;
            weight.lane.completion.record(stream).map_err(Error::wrap)?;
            graph
        };
        let output = Tensor::from((
            Storage::Cuda(CudaStorage::wrap_cuda_slice(
                output,
                weight.raw.device().as_cuda_device()?.clone(),
            )),
            Shape::from((1, n)),
        ));
        Ok(Self {
            graph,
            input,
            _converted: converted,
            output,
            _weight: weight.raw.clone(),
            lane: weight.lane.clone(),
        })
    }

    pub(super) fn forward(
        &mut self,
        input: &Tensor,
        shape: Shape,
        partial: bool,
    ) -> Result<Tensor> {
        let _state = self.lane.state.lock().unwrap();
        // Per-thread default stream handles can alias across host threads.
        self.lane
            .stream
            .wait(&self.lane.completion)
            .map_err(Error::wrap)?;
        {
            let (storage, layout) = input.storage_and_layout();
            let Storage::Cuda(storage) = &*storage else {
                unreachable!()
            };
            let data = storage.as_cuda_slice::<f16>()?;
            let start = layout.start_offset();
            let view = data.slice(start..start + self.input.len());
            self.lane
                .stream
                .memcpy_dtod(&view, &mut self.input)
                .map_err(Error::wrap)?;
        }
        unsafe {
            driver_result::graph::launch(self.graph.cu_graph_exec(), self.lane.stream.cu_stream())
        }
        .map_err(Error::wrap)?;
        let output = if partial {
            self.output.copy()?
        } else {
            self.output.to_dtype(DType::F16)?
        };
        self.lane
            .completion
            .record(&self.lane.stream)
            .map_err(Error::wrap)?;
        output.reshape(shape)
    }
}

struct ReplayDispatch<'a> {
    dense: Dispatch,
    blas: &'a CudaBlas,
    stream: &'a Arc<CudaStream>,
}

impl ReplayDispatch<'_> {
    fn capture(&self) -> Result<CudaGraph> {
        self.dense.enqueue(self.blas, self.stream)?;
        self.stream.synchronize().map_err(Error::wrap)?;
        self.stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .map_err(Error::wrap)?;
        let captured = self.dense.enqueue(self.blas, self.stream);
        let ended = self.stream.end_capture(
            sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
        );
        captured?;
        let graph = ended.map_err(Error::wrap)?.unwrap();
        graph.launch().map_err(Error::wrap)?;
        self.stream.synchronize().map_err(Error::wrap)?;
        Ok(graph)
    }
}
