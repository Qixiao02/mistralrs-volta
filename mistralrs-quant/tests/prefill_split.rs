#![cfg(all(feature = "cuda", feature = "v100"))]

use std::{ffi::c_void, mem::size_of, sync::Arc};

use candle_core::{
    cuda::cudarc::{
        cublas::{result as blas_result, sys as blas_sys, CudaBlas},
        driver::{sys::CUdevice_attribute, CudaSlice, CudaStream, DevicePtr, DevicePtrMut},
    },
    CudaStorage, DType, Device, Error, Result, Shape, Storage, Tensor,
};
use half::f16;
use mistralrs_quant::{
    gguf_iq_decode_block, GgufDType, GgufIqPolicy, GgufIqProfile, GgufPackedWeight,
    GgufPrefillGemm, PackedGguf, QuantMethod,
};

const N: usize = 4352;
const K: usize = 5120;
const M: usize = 251;
const SPLITS: [usize; 2] = [128, 160];
const MAX_INPUT_ROWS: usize = 8192;
const INVARIANCE_ROWS: [usize; 2] = [512, MAX_INPUT_ROWS];
const WEIGHT_SCALE_BITS: u16 = 0x1400;
const Q4_MIN_SCALE_BITS: u16 = 0x1000;
const INPUT_SEED: u32 = 0x7e14_c2a9;
const WEIGHT_SEED: u32 = 0xc067_9e35;
const INPUT_MIN_EXPONENT: u16 = 5;
const INPUT_EXPONENTS: u16 = 13;
const Q4_CHUNK_BUDGET_ENV: &str = "MISTRALRS_V100_GGUF_Q4_CHUNKS_MB";
const FIXED_TAIL_ROWS: usize = 256;
const BLAS_WORKSPACE_BYTES: usize = 4 * 1024 * 1024;
const ROW_PARALLEL_SHAPES: [(&str, usize, usize); 2] = [
    ("mlp_down", 5120, 4352),
    ("attention_or_gdn_out", 5120, 1536),
];
const BLAS_ALGORITHMS: [blas_sys::cublasGemmAlgo_t; 4] = [
    blas_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
    blas_sys::cublasGemmAlgo_t::CUBLAS_GEMM_ALGO0_TENSOR_OP,
    blas_sys::cublasGemmAlgo_t::CUBLAS_GEMM_ALGO1_TENSOR_OP,
    blas_sys::cublasGemmAlgo_t::CUBLAS_GEMM_ALGO0,
];

fn random_word(state: &mut u32) -> u32 {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    *state
}

fn weight(dtype: GgufDType) -> Result<GgufPackedWeight> {
    weight_for_shape(dtype, N, K)
}

fn weight_for_shape(dtype: GgufDType, n: usize, k: usize) -> Result<GgufPackedWeight> {
    let block_values = dtype.block_size().unwrap();
    let block_bytes = dtype.type_size().unwrap();
    let mut bytes = vec![0; n * k / block_values * block_bytes];
    let mut state = WEIGHT_SEED ^ dtype.raw();
    let mut decoded = vec![f16::ZERO; block_values];
    let mut max_abs = 0f32;
    for block in bytes.chunks_exact_mut(block_bytes) {
        for byte in block.iter_mut() {
            *byte = random_word(&mut state) as u8;
        }
        block[..2].copy_from_slice(&WEIGHT_SCALE_BITS.to_le_bytes());
        if dtype == GgufDType::Q4_K {
            block[2..4].copy_from_slice(&Q4_MIN_SCALE_BITS.to_le_bytes());
        }
        gguf_iq_decode_block(dtype, block, &mut decoded)?;
        for value in &decoded {
            assert!(value.is_finite(), "{} nonfinite fixture", dtype.name());
            max_abs = max_abs.max(value.to_f32().abs());
        }
    }
    println!(
        "{}",
        serde_json::json!({
            "mode": "prefill_split_fixture", "dtype": dtype.name(), "n": n, "k": k,
            "blocks": n * k / block_values, "seed": WEIGHT_SEED ^ dtype.raw(),
            "d_bits": WEIGHT_SCALE_BITS, "q4_dmin_bits": Q4_MIN_SCALE_BITS,
            "max_abs": max_abs, "finite": true,
        })
    );
    GgufPackedWeight::new(dtype, vec![n, k], bytes)
}

fn forward(layer: &PackedGguf, input: &Tensor, partial: bool) -> Result<Tensor> {
    if partial {
        Ok(layer.v100_gguf_forward_partial(input)?.unwrap())
    } else {
        layer.forward(input)
    }
}

fn values(tensor: &Tensor) -> Result<Vec<f32>> {
    let values = tensor
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    assert!(values.iter().all(|value| value.is_finite()));
    Ok(values)
}

fn report(dtype: GgufDType, shape: &[usize], reference: &Tensor, actual: &Tensor) -> Result<()> {
    assert_eq!(reference.dims(), actual.dims());
    assert_eq!(reference.dtype(), actual.dtype());
    let output_dtype = reference.dtype();
    let reference = values(reference)?;
    let actual = values(actual)?;
    let mut different_bits = 0usize;
    let mut max_abs = 0f64;
    let mut error_squared = 0f64;
    let mut reference_squared = 0f64;
    for (&expected, actual) in reference.iter().zip(actual) {
        different_bits += usize::from(expected.to_bits() != actual.to_bits());
        let error = f64::from(expected) - f64::from(actual);
        max_abs = max_abs.max(error.abs());
        error_squared += error * error;
        reference_squared += f64::from(expected).powi(2);
    }
    assert!(reference_squared > 0.);
    println!(
        "{}",
        serde_json::json!({
            "mode": "prefill_split_diagnostic", "dtype": dtype.name(), "n": N, "k": K,
            "reference_m": M, "actual_m_segments": shape, "compared_rows": M,
            "output_dtype": format!("{output_dtype:?}"), "elements": reference.len(),
            "different_bits": different_bits, "max_abs": max_abs,
            "relative_l2": (error_squared / reference_squared).sqrt(),
            "finite": true, "bitwise_equal": different_bits == 0, "diagnostic_only": true,
        })
    );
    Ok(())
}

#[test]
#[ignore = "requires a reserved SM70 device and GemvAll/PrefillTile with Q4 chunk budget zero"]
fn sm70_gguf_prefill_split_and_m_invariance_diagnostic() -> Result<()> {
    let policy =
        GgufIqPolicy::new(GgufIqProfile::TensorCoreGemvAll).with_prefill(GgufPrefillGemm::Tile);
    assert_eq!(
        GgufIqPolicy::from_env()?, policy,
        "set MISTRALRS_V100_GGUF_IQ=tensorcore-gemv-all and MISTRALRS_V100_GGUF_PREFILL=tile; clear other policy overrides"
    );
    let budget = match std::env::var(Q4_CHUNK_BUDGET_ENV) {
        Ok(value) => value.parse::<usize>().map_err(candle_core::Error::wrap)?,
        Err(std::env::VarError::NotPresent) => 0,
        Err(error) => return Err(candle_core::Error::wrap(error)),
    };
    assert_eq!(budget, 0, "set {Q4_CHUNK_BUDGET_ENV}=0");
    let device = Device::new_cuda(0)?;
    let context = device.as_cuda_device()?.cuda_stream().context().clone();
    let major = context
        .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
        .map_err(candle_core::Error::wrap)?;
    let minor = context
        .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
        .map_err(candle_core::Error::wrap)?;
    assert_eq!((major, minor), (7, 0));
    let mut state = INPUT_SEED;
    let input = Tensor::from_vec(
        (0..MAX_INPUT_ROWS * K)
            .map(|_| {
                let bits = random_word(&mut state);
                let sign = ((bits >> 16) & 0x8000) as u16;
                let exponent = INPUT_MIN_EXPONENT + ((bits >> 10) as u16 % INPUT_EXPONENTS);
                f16::from_bits(sign | (exponent << 10) | (bits as u16 & 0x03ff))
            })
            .collect::<Vec<_>>(),
        (MAX_INPUT_ROWS, K),
        &device,
    )?;
    println!(
        "{}",
        serde_json::json!({
            "mode": "prefill_split_identity", "policy": format!("{policy:?}"),
            "q4_chunk_budget_mib": budget, "input_seed": INPUT_SEED,
            "input_dtype": "F16", "n": N, "k": K, "max_m": MAX_INPUT_ROWS,
            "path": "GGUF F16 dequant plus cuBLAS; all M >= 91", "diagnostic_only": true,
        })
    );
    for dtype in [GgufDType::Q4_K, GgufDType::IQ3_S, GgufDType::IQ4_XS] {
        let layer = PackedGguf::new(weight(dtype)?, None, &device)?;
        let full_input = input.narrow(0, 0, M)?;
        for partial in [false, true] {
            let reference = forward(&layer, &full_input, partial)?;
            assert_eq!(
                reference.dtype(),
                if partial { DType::F32 } else { DType::F16 }
            );
            let _ = values(&reference)?;
            for split in SPLITS {
                let first = forward(&layer, &input.narrow(0, 0, split)?, partial)?;
                let second = forward(&layer, &input.narrow(0, split, M - split)?, partial)?;
                let split_output = Tensor::cat(&[first, second], 0)?;
                report(dtype, &[split, M - split], &reference, &split_output)?;
            }
            for rows in INVARIANCE_ROWS {
                let output = forward(&layer, &input.narrow(0, 0, rows)?, partial)?;
                let _ = values(&output)?;
                report(dtype, &[rows], &reference, &output.narrow(0, 0, M)?)?;
            }
        }
    }
    device.synchronize()?;
    Ok(())
}

struct BlasProbe {
    stream: Arc<CudaStream>,
    blas: CudaBlas,
    _workspace: CudaSlice<u8>,
    weight: Tensor,
    role: &'static str,
    n: usize,
    k: usize,
}

impl BlasProbe {
    fn new(weight: Tensor, role: &'static str) -> Result<Self> {
        let (k, n) = weight.dims2()?;
        let stream = weight.device().as_cuda_device()?.cuda_stream();
        let blas = CudaBlas::new(stream.clone()).map_err(Error::wrap)?;
        let mut workspace =
            unsafe { stream.alloc::<u8>(BLAS_WORKSPACE_BYTES) }.map_err(Error::wrap)?;
        {
            let (pointer, _guard) = workspace.device_ptr_mut(&stream);
            unsafe {
                blas_sys::cublasSetMathMode(
                    *blas.handle(),
                    blas_sys::cublasMath_t::CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION,
                )
                .result()
                .map_err(Error::wrap)?;
                blas_sys::cublasSetWorkspace_v2(
                    *blas.handle(),
                    pointer as *mut c_void,
                    BLAS_WORKSPACE_BYTES,
                )
                .result()
                .map_err(Error::wrap)?;
            }
        }
        let mut version = 0;
        let mut math = blas_sys::cublasMath_t::CUBLAS_DEFAULT_MATH;
        unsafe {
            blas_sys::cublasGetVersion_v2(*blas.handle(), &mut version)
                .result()
                .map_err(Error::wrap)?;
            blas_sys::cublasGetMathMode(*blas.handle(), &mut math)
                .result()
                .map_err(Error::wrap)?;
        }
        println!(
            "{}",
            serde_json::json!({
                "mode": "prefill_blas_identity", "role": role, "n": n, "k": k,
                "cublas_version": version, "math_mode": math as i32,
                "workspace_bytes": BLAS_WORKSPACE_BYTES, "api": "cublasGemmEx",
                "operands": "F16", "output": "F32", "compute": "32F", "op": "NN",
                "fixed_tail_rows": FIXED_TAIL_ROWS, "diagnostic_only": true,
            })
        );
        Ok(Self {
            stream,
            blas,
            _workspace: workspace,
            weight,
            role,
            n,
            k,
        })
    }

    fn run(&self, input: &Tensor, algo: blas_sys::cublasGemmAlgo_t) -> Result<Option<Tensor>> {
        let (m, k) = input.dims2()?;
        assert_eq!(k, self.k);
        assert!(input.is_contiguous() && self.weight.is_contiguous());
        let (weight_storage, weight_layout) = self.weight.storage_and_layout();
        let (input_storage, input_layout) = input.storage_and_layout();
        let (Storage::Cuda(weight), Storage::Cuda(input)) = (&*weight_storage, &*input_storage)
        else {
            unreachable!()
        };
        let (weight, _wg) = weight.as_cuda_slice::<f16>()?.device_ptr(&self.stream);
        let (input, _ig) = input.as_cuda_slice::<f16>()?.device_ptr(&self.stream);
        let mut output = unsafe { self.stream.alloc::<f32>(m * self.n) }.map_err(Error::wrap)?;
        let (output_ptr, _og) = output.device_ptr_mut(&self.stream);
        let alpha = 1f32;
        let beta = 0f32;
        let status = unsafe {
            blas_result::gemm_ex(
                *self.blas.handle(),
                blas_sys::cublasOperation_t::CUBLAS_OP_N,
                blas_sys::cublasOperation_t::CUBLAS_OP_N,
                self.n as i32,
                m as i32,
                self.k as i32,
                &alpha as *const f32 as *const c_void,
                (weight + (weight_layout.start_offset() * size_of::<f16>()) as u64)
                    as *const c_void,
                blas_sys::cudaDataType::CUDA_R_16F,
                self.n as i32,
                (input + (input_layout.start_offset() * size_of::<f16>()) as u64) as *const c_void,
                blas_sys::cudaDataType::CUDA_R_16F,
                self.k as i32,
                &beta as *const f32 as *const c_void,
                output_ptr as *mut c_void,
                blas_sys::cudaDataType::CUDA_R_32F,
                self.n as i32,
                blas_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                algo,
            )
        };
        drop(_og);
        match status {
            Err(error) if error.0 == blas_sys::cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED => {
                println!(
                    "{}",
                    serde_json::json!({
                        "mode": "prefill_blas_unsupported", "role": self.role,
                        "n": self.n, "k": self.k, "m": m, "algo": algo as i32,
                        "diagnostic_only": true,
                    })
                );
                Ok(None)
            }
            Err(error) => Err(Error::wrap(error)),
            Ok(()) => Ok(Some(Tensor::from((
                Storage::Cuda(CudaStorage::wrap_cuda_slice(
                    output,
                    self.weight.device().as_cuda_device()?.clone(),
                )),
                Shape::from((m, self.n)),
            )))),
        }
    }
}

fn padded_tail(input: &Tensor) -> Result<Tensor> {
    let (m, k) = input.dims2()?;
    assert!(m <= FIXED_TAIL_ROWS);
    let zeros = Tensor::zeros((FIXED_TAIL_ROWS - m, k), input.dtype(), input.device())?;
    Tensor::cat(&[input, &zeros], 0)
}

fn split_probe(
    probe: &BlasProbe,
    input: &Tensor,
    split: usize,
    padded: bool,
    algo: blas_sys::cublasGemmAlgo_t,
) -> Result<Option<Tensor>> {
    let mut outputs = Vec::with_capacity(SPLITS.len());
    for (start, len) in [(0, split), (split, M - split)] {
        let mut part = input.narrow(0, start, len)?;
        if padded {
            part = padded_tail(&part)?;
        }
        let Some(output) = probe.run(&part, algo)? else {
            return Ok(None);
        };
        outputs.push(output.narrow(0, 0, len)?);
    }
    Ok(Some(Tensor::cat(&outputs, 0)?))
}

fn probe_difference(reference: &Tensor, actual: &Tensor) -> Result<serde_json::Value> {
    assert_eq!(reference.dims(), actual.dims());
    let expected = values(reference)?;
    let actual = values(actual)?;
    let mut different_bits = 0usize;
    let mut half_different_bits = 0usize;
    let mut max_abs = 0f64;
    let mut error_squared = 0f64;
    let mut reference_squared = 0f64;
    for (&expected, actual) in expected.iter().zip(actual) {
        different_bits += usize::from(expected.to_bits() != actual.to_bits());
        half_different_bits +=
            usize::from(f16::from_f32(expected).to_bits() != f16::from_f32(actual).to_bits());
        let error = f64::from(expected) - f64::from(actual);
        max_abs = max_abs.max(error.abs());
        error_squared += error * error;
        reference_squared += f64::from(expected).powi(2);
    }
    assert!(reference_squared > 0.);
    Ok(serde_json::json!({
        "elements": expected.len(), "different_bits": different_bits,
        "rounded_f16_different_bits": half_different_bits, "max_abs": max_abs,
        "relative_l2": (error_squared / reference_squared).sqrt(),
        "finite": true, "bitwise_equal": different_bits == 0,
    }))
}

struct ProbeReport<'a> {
    probe: &'a BlasProbe,
    dtype: GgufDType,
    algo: blas_sys::cublasGemmAlgo_t,
    production: &'a Tensor,
}

impl ProbeReport<'_> {
    fn report(
        &self,
        logical: &[usize],
        submitted: &[usize],
        reference: &Tensor,
        actual: &Tensor,
    ) -> Result<()> {
        println!(
            "{}",
            serde_json::json!({
                "mode": "prefill_blas_shape_diagnostic", "role": self.probe.role,
                "dtype": self.dtype.name(), "n": self.probe.n, "k": self.probe.k,
                "algo": self.algo as i32, "logical_m_segments": logical,
                "submitted_m_segments": submitted, "output_dtype": "F32", "compute_type": "32F",
                "reference_submitted_m": if logical == submitted { M } else { FIXED_TAIL_ROWS },
                "same_algorithm_full_call": probe_difference(reference, actual)?,
                "production_default_m251": probe_difference(self.production, actual)?,
                "diagnostic_only": true, "includes_timing": false, "includes_all_reduce": false,
            })
        );
        Ok(())
    }
}

#[test]
#[ignore = "requires a reserved SM70 device and GemvAll/PrefillTile with Q4 chunk budget zero"]
fn sm70_gguf_prefill_row_parallel_shape_and_algo_diagnostic() -> Result<()> {
    let policy =
        GgufIqPolicy::new(GgufIqProfile::TensorCoreGemvAll).with_prefill(GgufPrefillGemm::Tile);
    assert_eq!(GgufIqPolicy::from_env()?, policy);
    assert_eq!(
        std::env::var(Q4_CHUNK_BUDGET_ENV).unwrap_or_else(|_| "0".into()),
        "0"
    );
    let device = Device::new_cuda(0)?;
    let context = device.as_cuda_device()?.cuda_stream().context().clone();
    assert_eq!(
        (
            context
                .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
                .map_err(Error::wrap)?,
            context
                .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
                .map_err(Error::wrap)?,
        ),
        (7, 0)
    );
    for (role, n, k) in ROW_PARALLEL_SHAPES {
        let mut state = INPUT_SEED;
        let input = Tensor::from_vec(
            (0..M * k)
                .map(|_| {
                    let bits = random_word(&mut state);
                    let sign = ((bits >> 16) & 0x8000) as u16;
                    let exponent = INPUT_MIN_EXPONENT + ((bits >> 10) as u16 % INPUT_EXPONENTS);
                    f16::from_bits(sign | (exponent << 10) | (bits as u16 & 0x03ff))
                })
                .collect::<Vec<_>>(),
            (M, k),
            &device,
        )?;
        for dtype in [GgufDType::Q4_K, GgufDType::IQ3_S, GgufDType::IQ4_XS] {
            let packed = weight_for_shape(dtype, n, k)?;
            let decoded = packed.decode(&device)?.t()?.contiguous()?;
            let layer = PackedGguf::new(packed, None, &device)?;
            let production = forward(&layer, &input, true)?;
            let probe = BlasProbe::new(decoded, role)?;
            let anchor = probe
                .run(
                    &input,
                    blas_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                )?
                .ok_or_else(|| Error::msg("production default algorithm is unsupported"))?;
            assert_eq!(
                probe_difference(&production, &anchor)?["different_bits"],
                0,
                "raw GEMM must reproduce the production baseline before interpreting the probe"
            );
            for algo in BLAS_ALGORITHMS {
                let reference = if algo == blas_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP
                {
                    anchor.clone()
                } else {
                    let Some(reference) = probe.run(&input, algo)? else {
                        continue;
                    };
                    reference
                };
                let report = ProbeReport {
                    probe: &probe,
                    dtype,
                    algo,
                    production: &production,
                };
                report.report(&[M], &[M], &reference, &reference)?;
                for split in SPLITS {
                    if let Some(actual) = split_probe(&probe, &input, split, false, algo)? {
                        report.report(
                            &[split, M - split],
                            &[split, M - split],
                            &reference,
                            &actual,
                        )?;
                    }
                }
                let Some(fixed) = probe.run(&padded_tail(&input)?, algo)? else {
                    continue;
                };
                let fixed = fixed.narrow(0, 0, M)?;
                report.report(&[M], &[FIXED_TAIL_ROWS], &fixed, &fixed)?;
                for split in SPLITS {
                    if let Some(actual) = split_probe(&probe, &input, split, true, algo)? {
                        report.report(
                            &[split, M - split],
                            &[FIXED_TAIL_ROWS, FIXED_TAIL_ROWS],
                            &fixed,
                            &actual,
                        )?;
                    }
                }
            }
        }
    }
    device.synchronize()?;
    Ok(())
}
