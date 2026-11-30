//! SM70 launches of the GLM-5.3 dense decode kernels (`cuda/v100/glm5_dense.cu`): passes of 1..=64 rows over f16 and
//! 8-bit weights, using SIMT dot8 GEMV at 1..=3 rows (and in row-exact mode) and `mma.m8n8k4` tensor cores at 4..=64.

use std::{
    collections::HashMap,
    ffi::c_void,
    sync::{Mutex, OnceLock},
};

use candle_core::{
    cuda_backend::cudarc::driver::{sys::CUdevice_attribute, DevicePtr},
    DType, Device, Result, Storage, Tensor,
};

use crate::models::glm5_next::dense::policy::{
    ExactKernel, W8Kernel, F16_VEC, MAX_PASS_ROWS, W8_GROUP,
};

const VEC_ALIGN_BYTES: u64 = 16;
const F16_BYTES: usize = 2;
const SM70: (i32, i32) = (7, 0);
const KERNEL_LANES: i32 = 0;
const KERNEL_TILED: i32 = 1;
const KERNEL_TC: i32 = 2;
const W8_KERNEL_GEMV: i32 = 0;
const W8_KERNEL_TC: i32 = 1;

mod ffi {
    use std::ffi::c_void;

    #[repr(C)]
    pub(super) struct DenseParams {
        pub x: u64,
        pub w: u64,
        pub bias: u64,
        pub y: u64,
        pub x_ld: i32,
        pub y_ld: i32,
        pub n: i32,
        pub k: i32,
        pub tokens: i32,
    }

    #[repr(C)]
    pub(super) struct W8Params {
        pub x: u64,
        pub q: u64,
        pub scales: u64,
        pub bias: u64,
        pub y: u64,
        pub x_ld: i32,
        pub y_ld: i32,
        pub n: i32,
        pub k: i32,
        pub tokens: i32,
    }

    extern "C" {
        #[cfg(test)]
        pub(super) fn mistralrs_v100_glm5_dense_max_rows() -> i32;
        #[cfg(test)]
        pub(super) fn mistralrs_v100_glm5_dense_w8_group() -> i32;
        pub(super) fn mistralrs_v100_glm5_dense_exact(
            params: *const DenseParams,
            kernel: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_dense_w8(
            params: *const W8Params,
            kernel: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_dense_w8_quantize(
            w: u64,
            q: u64,
            scales: u64,
            n: i32,
            k: i32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_silu_mul_clamped(
            gate: *const c_void,
            up: *const c_void,
            out: *mut c_void,
            count: usize,
            limit: f32,
            stream: i64,
        ) -> i32;
        pub(super) fn mistralrs_v100_glm5_silu_mul_clamped_packed(
            gate_up: *const c_void,
            out: *mut c_void,
            rows: usize,
            inter: usize,
            limit: f32,
            stream: i64,
        ) -> i32;
    }
}

fn ptr(t: &Tensor) -> Result<u64> {
    mistralrs_quant::v100_retain_capture_tensors([t])?;
    let (storage, layout) = t.storage_and_layout();
    let Storage::Cuda(storage) = &*storage else {
        candle_core::bail!("glm5 dense kernels expect CUDA tensors");
    };
    macro_rules! ptr {
        ($ty:ty) => {{
            let slice = storage.as_cuda_slice::<$ty>()?;
            slice
                .slice(layout.start_offset()..)
                .device_ptr(slice.stream())
                .0
        }};
    }
    Ok(match t.dtype() {
        DType::F16 => ptr!(half::f16),
        DType::U8 => ptr!(u8),
        other => candle_core::bail!("glm5 dense kernels have no pointer for {other:?}"),
    })
}

fn stream(device: &Device) -> Result<i64> {
    let s = device.as_cuda_device()?.cuda_stream();
    s.context()
        .bind_to_thread()
        .map_err(candle_core::Error::wrap)?;
    Ok(s.cu_stream() as i64)
}

fn status(op: &str, code: i32) -> Result<()> {
    if code != 0 {
        candle_core::bail!("glm5 dense {op} failed with status {code}");
    }
    Ok(())
}

fn int(v: usize) -> Result<i32> {
    i32::try_from(v).map_err(candle_core::Error::wrap)
}

fn sm70(device: &Device) -> Result<bool> {
    let Device::Cuda(cuda) = device else {
        return Ok(false);
    };
    static CACHE: OnceLock<Mutex<HashMap<usize, bool>>> = OnceLock::new();
    let stream = cuda.cuda_stream();
    let context = stream.context();
    let ordinal = context.ordinal();
    {
        let cache = CACHE
            .get_or_init(|| Mutex::new(HashMap::new()))
            .lock()
            .unwrap();
        if let Some(&cached) = cache.get(&ordinal) {
            return Ok(cached);
        }
    }
    let major = context
        .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
        .map_err(candle_core::Error::wrap)?;
    let minor = context
        .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
        .map_err(candle_core::Error::wrap)?;
    let is_sm70 = (major, minor) == SM70;
    CACHE
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap()
        .insert(ordinal, is_sm70);
    Ok(is_sm70)
}

pub fn v100_silu_mul_clamped(gate: &Tensor, up: &Tensor, limit: f32) -> Result<Option<Tensor>> {
    if !super::enabled()
        || !gate.device().is_cuda()
        || !gate.device().same_device(up.device())
        || gate.dtype() != DType::F16
        || up.dtype() != DType::F16
        || gate.dims() != up.dims()
        || limit.is_nan()
        || (limit.is_infinite() && limit.is_sign_negative())
    {
        return Ok(None);
    }
    let gate = gate.contiguous()?;
    let up = up.contiguous()?;
    let count = gate.elem_count();
    if count == 0 {
        return gate.copy().map(Some);
    }
    let out = unsafe { Tensor::empty(gate.dims(), DType::F16, gate.device())? };
    status("clamped SwiGLU", unsafe {
        ffi::mistralrs_v100_glm5_silu_mul_clamped(
            ptr(&gate)? as *const c_void,
            ptr(&up)? as *const c_void,
            ptr(&out)? as *mut c_void,
            count,
            limit,
            stream(gate.device())?,
        )
    })?;
    Ok(Some(out))
}

pub fn v100_silu_mul_clamped_packed(gate_up: &Tensor, limit: f32) -> Result<Option<Tensor>> {
    if !super::enabled()
        || !gate_up.device().is_cuda()
        || gate_up.dtype() != DType::F16
        || limit.is_nan()
        || (limit.is_infinite() && limit.is_sign_negative())
    {
        return Ok(None);
    }
    let mut shape = gate_up.dims().to_vec();
    let Some(&width) = shape.last() else {
        return Ok(None);
    };
    if width == 0 || !width.is_multiple_of(2) {
        return Ok(None);
    }
    let inter = width / 2;
    *shape.last_mut().expect("non-empty shape") = inter;
    let gate_up = gate_up.contiguous()?;
    let rows = gate_up.elem_count() / width;
    let out = unsafe { Tensor::empty(shape, DType::F16, gate_up.device())? };
    if rows == 0 {
        return Ok(Some(out));
    }
    status("packed clamped SwiGLU", unsafe {
        ffi::mistralrs_v100_glm5_silu_mul_clamped_packed(
            ptr(&gate_up)? as *const c_void,
            ptr(&out)? as *mut c_void,
            rows,
            inter,
            limit,
            stream(gate_up.device())?,
        )
    })?;
    Ok(Some(out))
}

const fn kernel_code(kernel: ExactKernel) -> i32 {
    match kernel {
        ExactKernel::Lanes => KERNEL_LANES,
        ExactKernel::Tiled => KERNEL_TILED,
        ExactKernel::TensorCore => KERNEL_TC,
    }
}

const fn w8_kernel_code(kernel: W8Kernel) -> i32 {
    match kernel {
        W8Kernel::Gemv => W8_KERNEL_GEMV,
        W8Kernel::TensorCore => W8_KERNEL_TC,
    }
}

/// The row limit and the scale group the device code was built with, as `(max rows, group)`.
#[cfg(test)]
pub(crate) fn kernel_limits() -> (usize, usize) {
    // Safety: both return a compile-time constant.
    unsafe {
        (
            ffi::mistralrs_v100_glm5_dense_max_rows() as usize,
            ffi::mistralrs_v100_glm5_dense_w8_group() as usize,
        )
    }
}

// The leading `rows` rows of a projection as int8 `[rows, k]` (stored as u8) and f16 scales `[rows, k / W8_GROUP]`.
#[derive(Debug)]
struct W8Weights {
    q: Tensor,
    scales: Tensor,
    rows: usize,
}

// The activation rows of one pass: contiguous f16 `[.., k]`, 16-byte aligned.
struct Pass {
    x: Tensor,
    x_ptr: u64,
    tokens: usize,
}

/// The weights the dense kernels read for one `[n, k]` projection: the f16 rows, their bias, and the 8-bit copy of the
/// leading rows when the projection has one.
#[derive(Debug)]
pub(crate) struct DenseWeights {
    w: Option<Tensor>,
    bias: Option<Tensor>,
    w8: Option<W8Weights>,
    n: usize,
    k: usize,
}

impl DenseWeights {
    /// The kernels' view of `w` `[n, k]` and `bias` `[n]`, with the first `w8_rows` rows also quantized to 8 bits; `None`
    /// when the kernels cannot take them (no SM70 device with the V100 paths on, not contiguous aligned f16).
    pub(crate) fn new(w: &Tensor, bias: Option<&Tensor>, w8_rows: usize) -> Result<Option<Self>> {
        if !crate::v100::enabled()
            || !sm70(w.device())?
            || w.dtype() != DType::F16
            || !w.is_contiguous()
        {
            return Ok(None);
        }
        let Ok((n, k)) = w.dims2() else {
            return Ok(None);
        };
        if n == 0
            || k == 0
            || !k.is_multiple_of(F16_VEC)
            || bias.is_some_and(|b| b.dtype() != DType::F16 || b.dims() != [n])
            || !ptr(w)?.is_multiple_of(VEC_ALIGN_BYTES)
        {
            return Ok(None);
        }
        let w8 = if w8_rows > 0 {
            Some(Self::quantize(w, w8_rows, k)?)
        } else {
            None
        };
        Ok(Some(Self {
            w: Some(w.clone()),
            bias: bias.map(Tensor::contiguous).transpose()?,
            w8,
            n,
            k,
        }))
    }

    pub(crate) fn drop_fp16(&mut self) {
        if self.w8.as_ref().is_some_and(|w8| w8.rows == self.n) {
            self.w = None;
        }
    }

    fn quantize(w: &Tensor, rows: usize, k: usize) -> Result<W8Weights> {
        let device = w.device();
        // Safety: the kernel writes every element of both.
        let (q, scales) = unsafe {
            (
                Tensor::empty((rows, k), DType::U8, device)?,
                Tensor::empty((rows, k / W8_GROUP), DType::F16, device)?,
            )
        };
        status("8-bit quantization", unsafe {
            ffi::mistralrs_v100_glm5_dense_w8_quantize(
                ptr(w)?,
                ptr(&q)?,
                ptr(&scales)?,
                int(rows)?,
                int(k)?,
                stream(device)?,
            )
        })?;
        Ok(W8Weights { q, scales, rows })
    }

    /// Rows of `x` when it is an f16 `[.., k]` pass, else 0.
    pub(crate) fn pass_rows(&self, x: &Tensor) -> usize {
        if x.dtype() != DType::F16 || x.dims().last() != Some(&self.k) {
            return 0;
        }
        x.elem_count() / self.k
    }

    /// Leading rows held as 8-bit weights.
    #[cfg(test)]
    pub(crate) fn w8_rows(&self) -> usize {
        self.w8.as_ref().map_or(0, |w8| w8.rows)
    }

    /// Device bytes of the 8-bit copy.
    pub(crate) fn w8_bytes(&self) -> usize {
        self.w8.as_ref().map_or(0, |w8| {
            w8.q.elem_count() + w8.scales.elem_count() * F16_BYTES
        })
    }

    pub(crate) fn full_w8_pair(&self) -> Option<(Tensor, Tensor)> {
        let w8 = self.w8.as_ref()?;
        (w8.rows == self.n).then(|| (w8.q.clone(), w8.scales.clone()))
    }

    fn pass(&self, x: &Tensor) -> Result<Option<Pass>> {
        let tokens = self.pass_rows(x);
        if tokens == 0 || tokens > MAX_PASS_ROWS {
            return Ok(None);
        }
        let x = x.contiguous()?;
        let x_ptr = ptr(&x)?;
        if !x_ptr.is_multiple_of(VEC_ALIGN_BYTES) {
            return Ok(None);
        }
        Ok(Some(Pass { x, x_ptr, tokens }))
    }

    fn output(&self, x: &Tensor) -> Result<Tensor> {
        let mut shape = x.dims().to_vec();
        *shape.last_mut().expect("rank >= 1") = self.n;
        // Safety: the launches of a pass write every element.
        unsafe { Tensor::empty(shape, DType::F16, x.device()) }
    }

    fn bias_ptr(&self, first: usize) -> Result<u64> {
        match &self.bias {
            Some(bias) => Ok(ptr(bias)? + (first * F16_BYTES) as u64),
            None => Ok(0),
        }
    }

    // Output rows `first..n` of `pass` into the same columns of `y` `[tokens, n]`.
    fn launch_exact(
        &self,
        w: &Tensor,
        pass: &Pass,
        y: &Tensor,
        first: usize,
        kernel: ExactKernel,
    ) -> Result<()> {
        let params = ffi::DenseParams {
            x: pass.x_ptr,
            w: ptr(w)? + (first * self.k * F16_BYTES) as u64,
            bias: self.bias_ptr(first)?,
            y: ptr(y)? + (first * F16_BYTES) as u64,
            x_ld: int(self.k)?,
            y_ld: int(self.n)?,
            n: int(self.n - first)?,
            k: int(self.k)?,
            tokens: int(pass.tokens)?,
        };
        status("exact GEMV", unsafe {
            ffi::mistralrs_v100_glm5_dense_exact(
                &params,
                kernel_code(kernel),
                stream(pass.x.device())?,
            )
        })
    }

    fn launch_w8(&self, pass: &Pass, y: &Tensor, w8: &W8Weights, kernel: W8Kernel) -> Result<()> {
        let params = ffi::W8Params {
            x: pass.x_ptr,
            q: ptr(&w8.q)?,
            scales: ptr(&w8.scales)?,
            bias: self.bias_ptr(0)?,
            y: ptr(y)?,
            x_ld: int(self.k)?,
            y_ld: int(self.n)?,
            n: int(w8.rows)?,
            k: int(self.k)?,
            tokens: int(pass.tokens)?,
        };
        status("8-bit GEMV", unsafe {
            ffi::mistralrs_v100_glm5_dense_w8(
                &params,
                w8_kernel_code(kernel),
                stream(pass.x.device())?,
            )
        })
    }

    /// `x @ w.T + bias` for `x` f16 `[.., k]` of `1..=MAX_PASS_ROWS` rows; `None` when `x` is no such pass.
    pub(crate) fn exact(&self, x: &Tensor, kernel: ExactKernel) -> Result<Option<Tensor>> {
        let Some(w) = &self.w else {
            return Ok(None);
        };
        let Some(pass) = self.pass(x)? else {
            return Ok(None);
        };
        let y = self.output(&pass.x)?;
        self.launch_exact(w, &pass, &y, 0, kernel)?;
        Ok(Some(y))
    }

    /// The same product with the leading rows from the 8-bit weights on `kernel` and the rows kept f16 from `tail`;
    /// `None` when `x` is no such pass or the projection has no 8-bit rows.
    pub(crate) fn w8(
        &self,
        x: &Tensor,
        kernel: W8Kernel,
        tail: ExactKernel,
    ) -> Result<Option<Tensor>> {
        let Some(w8) = &self.w8 else {
            return Ok(None);
        };
        if w8.rows < self.n && self.w.is_none() {
            return Ok(None);
        }
        let Some(pass) = self.pass(x)? else {
            return Ok(None);
        };
        let y = self.output(&pass.x)?;
        self.launch_w8(&pass, &y, w8, kernel)?;
        if w8.rows < self.n {
            if let Some(w) = &self.w {
                self.launch_exact(w, &pass, &y, w8.rows, tail)?;
            }
        }
        Ok(Some(y))
    }

    /// The 8-bit rows as stored: the int8 values `[rows, k]` and their scales `[rows, k / W8_GROUP]`.
    #[cfg(test)]
    pub(crate) fn w8_host(&self) -> Result<Option<(Vec<i8>, Vec<half::f16>)>> {
        let Some(w8) = &self.w8 else {
            return Ok(None);
        };
        let q = w8.q.flatten_all()?.to_vec1::<u8>()?;
        let scales = w8.scales.flatten_all()?.to_vec1::<half::f16>()?;
        Ok(Some((q.into_iter().map(|v| v as i8).collect(), scales)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_device_code_shares_the_host_limits() {
        assert_eq!(kernel_limits(), (MAX_PASS_ROWS, W8_GROUP));
    }
}
