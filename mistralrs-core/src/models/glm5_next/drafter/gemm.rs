use candle_core::{DType, Result, Tensor};

use super::DrafterPrecision;

// Rows of an fp16 GEMM input whose absmax passes this are divided by a power of two (1Cat's SM70 row limit).
const F16_ROW_LIMIT: f64 = 32_752.0;

/// A GEMM input in the precision's input dtype, with the per-row factor the fp32 output is multiplied by.
pub(super) struct GemmIn {
    x: Tensor,
    scale: Option<Tensor>,
}

impl DrafterPrecision {
    pub(super) fn weight_dtype(self) -> DType {
        match self {
            Self::F16Scaled => DType::F16,
            Self::F32Reference => DType::F32,
        }
    }

    /// `x` is f32 `[rows, k]` with values the fp16 range holds (normed rows, attention outputs).
    pub(super) fn gemm_in(self, x: &Tensor) -> Result<GemmIn> {
        Ok(GemmIn {
            x: x.to_dtype(self.weight_dtype())?.contiguous()?,
            scale: None,
        })
    }

    /// `x` is f32 `[rows, k]` of any magnitude: fp16 rows over the limit are scaled down by a power of two.
    pub(super) fn gemm_in_scaled(self, x: &Tensor) -> Result<GemmIn> {
        if self == Self::F32Reference {
            return self.gemm_in(x);
        }
        let over = (x.abs()?.max_keepdim(1)? / F16_ROW_LIMIT)?;
        let at_least_one = (over.affine(1.0, -1.0)?.relu()? + 1.0)?;
        let scale = (at_least_one.log()? / std::f64::consts::LN_2)?
            .ceil()?
            .affine(std::f64::consts::LN_2, 0.0)?
            .exp()?;
        Ok(GemmIn {
            x: x.broadcast_div(&scale)?
                .to_dtype(DType::F16)?
                .contiguous()?,
            scale: Some(scale),
        })
    }
}

/// A bias-free linear layer `[out, in]` in the precision's weight dtype.
pub(super) struct Linear {
    w: Tensor,
}

impl Linear {
    pub fn new(w: Tensor) -> Result<Self> {
        Ok(Self { w: w.contiguous()? })
    }

    pub fn weight(&self) -> &Tensor {
        &self.w
    }

    /// The rows `start..start + len` of the output features as their own layer (a view, no copy).
    pub fn rows(&self, start: usize, len: usize) -> Result<Self> {
        Ok(Self {
            w: self.w.narrow(0, start, len)?,
        })
    }

    pub fn bytes(&self) -> usize {
        self.w.elem_count() * self.w.dtype().size_in_bytes()
    }

    /// f32 `[rows, out]`, accumulated in fp32.
    pub fn forward(&self, input: &GemmIn) -> Result<Tensor> {
        let y = match self.w.dtype() {
            DType::F32 => input.x.matmul(&self.w.t()?)?,
            _ => gemm_f16(&input.x, &self.w, DType::F32)?,
        };
        match &input.scale {
            Some(scale) => y.broadcast_mul(scale),
            None => Ok(y),
        }
    }

    /// f16 `[rows, out]`, accumulated in fp32 for bounded context inputs.
    pub fn forward_f16(&self, x: &Tensor) -> Result<Tensor> {
        match self.w.dtype() {
            DType::F32 => x
                .to_dtype(DType::F32)?
                .matmul(&self.w.t()?)?
                .to_dtype(DType::F16),
            _ => gemm_f16(x, &self.w, DType::F16),
        }
    }
}

/// Row-major `y [m, n] = x [m, k] . w [n, k]^T` from f16 on tensor cores with fp32 accumulation; cuBLAS sees the
/// column-major transpose `y^T = w . x^T`.
#[cfg(feature = "v100")]
fn gemm_f16(x: &Tensor, w: &Tensor, out_dtype: DType) -> Result<Tensor> {
    use std::ffi::c_void;

    use candle_core::cuda_backend::{
        cudarc::cublas::{result::gemm_ex, sys},
        WrapErr,
    };

    use crate::cuda::qwen4_exp::dev_ptr;

    const ALPHA: f32 = 1.0;
    const BETA: f32 = 0.0;
    let c_type = match out_dtype {
        DType::F16 => sys::cudaDataType_t::CUDA_R_16F,
        DType::F32 => sys::cudaDataType_t::CUDA_R_32F,
        other => candle_core::bail!("drafter gemm supports f16 or f32 output, got {other:?}"),
    };
    let (m, k) = x.dims2()?;
    let (n, wk) = w.dims2()?;
    if wk != k
        || x.dtype() != DType::F16
        || w.dtype() != DType::F16
        || !x.is_contiguous()
        || !w.is_contiguous()
    {
        candle_core::bail!(
            "drafter gemm takes contiguous f16 x [m, k] and w [n, k], got {:?} {:?} and {:?} {:?}",
            x.dtype(),
            x.dims(),
            w.dtype(),
            w.dims()
        );
    }
    let c_int = |v: usize| i32::try_from(v).map_err(candle_core::Error::wrap);
    let blas = x.device().as_cuda_device()?.cublas_handle();
    // Safety: cuBLAS writes all m * n outputs (beta is 0).
    let y = unsafe { Tensor::empty((m, n), out_dtype, x.device())? };
    unsafe {
        gemm_ex(
            *blas.handle(),
            sys::cublasOperation_t::CUBLAS_OP_T,
            sys::cublasOperation_t::CUBLAS_OP_N,
            c_int(n)?,
            c_int(m)?,
            c_int(k)?,
            std::ptr::from_ref(&ALPHA).cast::<c_void>(),
            dev_ptr(w)? as *const c_void,
            sys::cudaDataType_t::CUDA_R_16F,
            c_int(k)?,
            dev_ptr(x)? as *const c_void,
            sys::cudaDataType_t::CUDA_R_16F,
            c_int(k)?,
            std::ptr::from_ref(&BETA).cast::<c_void>(),
            dev_ptr(&y)? as *mut c_void,
            c_type,
            c_int(n)?,
            sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
        )
    }
    .w()?;
    Ok(y)
}

#[cfg(not(feature = "v100"))]
fn gemm_f16(_x: &Tensor, _w: &Tensor, _out_dtype: DType) -> Result<Tensor> {
    candle_core::bail!("the fp16 drafter needs the v100 feature")
}
