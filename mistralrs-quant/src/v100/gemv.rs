//! SM70 f16 and per-channel W8A16 projections for decode and verify batches.

use std::sync::{atomic::AtomicUsize, Arc, OnceLock};

use candle_core::{DType, Device, Result, Tensor, D};
use half::f16;

use super::device_ptr;
use super::gguf::runtime::retain_graph_tensors;
use crate::{
    IsqPlanParams, IsqRequest, IsqType, QuantMethod, QuantMethodConfig, QuantizeOntoGuard,
    QuantizedSerde, UnquantLinear,
};

pub const V100_DENSE_MAX_TOKENS: usize = 64;
pub const V100_W8_KERNEL_MAX_TOKENS: usize = 512;
pub const V100_DENSE_W8_ENV: &str = "MISTRALRS_V100_DENSE_W8";

const VEC_HALVES: usize = 8;
const VEC_ALIGN_BYTES: u64 = 16;
const W8_ALIGN_BYTES: u64 = 8;

mod ffi {
    use candle_core::cuda::cudarc::driver::sys::CUstream;

    pub(super) const MAX_PARTS: usize = 8;

    #[repr(C)]
    pub(super) struct SplitOut {
        pub(super) ptr: [*mut core::ffi::c_void; MAX_PARTS],
        pub(super) start: [i32; MAX_PARTS + 1],
        pub(super) parts: i32,
    }

    extern "C" {
        pub(super) fn mistralrs_v100_dense_tc_max_tokens() -> i32;
        pub(super) fn mistralrs_v100_dense_gemv(
            x: *const core::ffi::c_void,
            w: *const core::ffi::c_void,
            bias: *const core::ffi::c_void,
            out: *const SplitOut,
            tokens: i32,
            n: i32,
            k: i32,
            stream: CUstream,
        ) -> i32;
        pub(super) fn mistralrs_v100_glu_gemv(
            x: *const core::ffi::c_void,
            ld: i32,
            w: *const core::ffi::c_void,
            y: *mut core::ffi::c_void,
            tokens: i32,
            n: i32,
            k: i32,
            stream: CUstream,
        ) -> i32;
        pub(super) fn mistralrs_v100_glu_tc(
            x: *const core::ffi::c_void,
            ld: i32,
            w: *const core::ffi::c_void,
            y: *mut core::ffi::c_void,
            tokens: i32,
            n: i32,
            k: i32,
            stream: CUstream,
        ) -> i32;
        pub(super) fn mistralrs_v100_w8_quantize(
            w_f16: *const core::ffi::c_void,
            w_i8: *mut i8,
            scales: *mut f32,
            n: i32,
            k: i32,
            stream: CUstream,
        ) -> i32;
        pub(super) fn mistralrs_v100_w8_dequantize(
            w_i8: *const i8,
            scales: *const f32,
            w_f16: *mut core::ffi::c_void,
            n: i32,
            k: i32,
            stream: CUstream,
        ) -> i32;
        pub(super) fn mistralrs_v100_w8_dense(
            x: *const core::ffi::c_void,
            w_i8: *const i8,
            scales: *const f32,
            bias: *const core::ffi::c_void,
            out: *const SplitOut,
            tokens: i32,
            n: i32,
            k: i32,
            stream: CUstream,
        ) -> i32;
        pub(super) fn mistralrs_v100_w8_glu_gemv(
            x: *const core::ffi::c_void,
            ld: i32,
            w_i8: *const i8,
            scales: *const f32,
            y: *mut core::ffi::c_void,
            tokens: i32,
            n: i32,
            k: i32,
            stream: CUstream,
        ) -> i32;
    }
}

fn vec_aligned_f16(t: &Tensor) -> Result<bool> {
    Ok(device_ptr::<f16>(t)?.is_multiple_of(VEC_ALIGN_BYTES))
}

fn vec_aligned_w8(t: &Tensor) -> Result<bool> {
    Ok(device_ptr::<u8>(t)?.is_multiple_of(W8_ALIGN_BYTES))
}

pub fn w8_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    super::enabled()
        && *ENABLED.get_or_init(|| {
            !matches!(
                std::env::var(V100_DENSE_W8_ENV).as_deref(),
                Ok("0" | "off" | "false")
            )
        })
}

fn build_split_outputs(
    x: &Tensor,
    n: usize,
    part_rows: &[usize],
    op_name: &str,
) -> Result<(ffi::SplitOut, Vec<Tensor>)> {
    if part_rows.is_empty()
        || part_rows.len() > ffi::MAX_PARTS
        || part_rows.contains(&0)
        || part_rows.iter().sum::<usize>() != n
    {
        candle_core::bail!("{op_name} cannot split {n} rows into {part_rows:?}");
    }
    let mut out = ffi::SplitOut {
        ptr: [std::ptr::null_mut(); ffi::MAX_PARTS],
        start: [0; ffi::MAX_PARTS + 1],
        parts: part_rows.len() as i32,
    };
    let mut parts = Vec::with_capacity(part_rows.len());
    let mut start = 0;
    for (i, &rows) in part_rows.iter().enumerate() {
        let mut shape = x.dims().to_vec();
        *shape.last_mut().expect("rank >= 1") = rows;
        let y = unsafe { Tensor::empty(shape, DType::F16, x.device())? };
        out.ptr[i] = device_ptr::<f16>(&y)? as *mut core::ffi::c_void;
        out.start[i] = start as i32;
        start += rows;
        parts.push(y);
    }
    out.start[part_rows.len()] = start as i32;
    Ok((out, parts))
}

/// `x @ w.T + bias` for `x: [.., k]` with up to [`V100_DENSE_MAX_TOKENS`] rows on SM70.
pub fn forward(x: &Tensor, w: &Tensor, bias: Option<&Tensor>) -> Result<Option<Tensor>> {
    let Ok(n) = w.dim(0) else {
        return Ok(None);
    };
    Ok(forward_split(x, w, bias, &[n])?.map(|mut parts| parts.remove(0)))
}

/// [`forward`] writing contiguous `[.., rows]` tensors per block of `part_rows`.
pub fn forward_split(
    x: &Tensor,
    w: &Tensor,
    bias: Option<&Tensor>,
    part_rows: &[usize],
) -> Result<Option<Vec<Tensor>>> {
    if x.dtype() != DType::F16
        || w.dtype() != DType::F16
        || bias.is_some_and(|b| b.dtype() != DType::F16)
        || !super::sm70(x.device())
        || !w.is_contiguous()
    {
        return Ok(None);
    }
    let Ok((n, k)) = w.dims2() else {
        return Ok(None);
    };
    if x.dim(D::Minus1)? != k || k == 0 || !k.is_multiple_of(VEC_HALVES) {
        return Ok(None);
    }
    let tokens = x.elem_count() / k;
    let max_tokens = unsafe { ffi::mistralrs_v100_dense_tc_max_tokens() } as usize;
    if tokens == 0 || tokens > max_tokens {
        return Ok(None);
    }
    let mut x = x.contiguous()?;
    if !vec_aligned_f16(&x)? {
        x = x.copy()?;
    }
    if !vec_aligned_f16(w)? {
        return Ok(None);
    }
    let bias = bias.map(Tensor::contiguous).transpose()?;
    let Device::Cuda(dev) = x.device() else {
        return Ok(None);
    };

    let (out, parts) = build_split_outputs(&x, n, part_rows, "v100 dense GEMV")?;
    retain_graph_tensors([&x, w])?;
    if let Some(b) = &bias {
        retain_graph_tensors([b])?;
    }
    retain_graph_tensors(&parts)?;

    let status = unsafe {
        ffi::mistralrs_v100_dense_gemv(
            device_ptr::<f16>(&x)? as *const core::ffi::c_void,
            device_ptr::<f16>(w)? as *const core::ffi::c_void,
            bias.as_ref().map_or(Ok(0), device_ptr::<f16>)? as *const core::ffi::c_void,
            &out,
            tokens as i32,
            n as i32,
            k as i32,
            dev.cuda_stream().cu_stream(),
        )
    };
    if status != 0 {
        candle_core::bail!("v100 dense GEMV failed with CUDA status {status}");
    }
    Ok(Some(parts))
}

pub(super) struct GluShape {
    pub(super) tokens: usize,
    pub(super) n: usize,
    pub(super) k: usize,
    pub(super) row_stride: usize,
}

pub(super) fn glu_shape(gate_up: &Tensor, w: &Tensor) -> Result<Option<GluShape>> {
    if gate_up.dtype() != DType::F16
        || w.dtype() != DType::F16
        || !super::sm70(gate_up.device())
        || !w.is_contiguous()
    {
        return Ok(None);
    }
    let (Ok((n, k)), Ok((tokens, width))) = (w.dims2(), gate_up.dims2()) else {
        return Ok(None);
    };
    let max_tokens = unsafe { ffi::mistralrs_v100_dense_tc_max_tokens() } as usize;
    let [row_stride, col_stride] = gate_up.stride() else {
        return Ok(None);
    };
    if width != 2 * k
        || k == 0
        || !k.is_multiple_of(VEC_HALVES)
        || tokens == 0
        || tokens > max_tokens
        || *col_stride != 1
        || !row_stride.is_multiple_of(VEC_HALVES)
        || !vec_aligned_f16(gate_up)?
        || !vec_aligned_f16(w)?
    {
        return Ok(None);
    }
    Ok(Some(GluShape {
        tokens,
        n,
        k,
        row_stride: *row_stride,
    }))
}

/// `(silu(gate) * up) @ w.T` for `gate_up: [tokens, 2k]` and `w: [n, k]` (`tokens <= 64`).
pub fn glu_forward(gate_up: &Tensor, w: &Tensor) -> Result<Option<Tensor>> {
    let Some(GluShape {
        tokens,
        n,
        k,
        row_stride,
    }) = glu_shape(gate_up, w)?
    else {
        return Ok(None);
    };
    let Device::Cuda(dev) = gate_up.device() else {
        return Ok(None);
    };
    let y = unsafe { Tensor::empty((tokens, n), DType::F16, gate_up.device())? };
    retain_graph_tensors([gate_up, w, &y])?;
    let status = unsafe {
        if tokens == 1 {
            ffi::mistralrs_v100_glu_gemv(
                device_ptr::<f16>(gate_up)? as *const core::ffi::c_void,
                row_stride as i32,
                device_ptr::<f16>(w)? as *const core::ffi::c_void,
                device_ptr::<f16>(&y)? as *mut core::ffi::c_void,
                tokens as i32,
                n as i32,
                k as i32,
                dev.cuda_stream().cu_stream(),
            )
        } else {
            ffi::mistralrs_v100_glu_tc(
                device_ptr::<f16>(gate_up)? as *const core::ffi::c_void,
                row_stride as i32,
                device_ptr::<f16>(w)? as *const core::ffi::c_void,
                device_ptr::<f16>(&y)? as *mut core::ffi::c_void,
                tokens as i32,
                n as i32,
                k as i32,
                dev.cuda_stream().cu_stream(),
            )
        }
    };
    if status != 0 {
        candle_core::bail!("v100 GLU GEMV failed with CUDA status {status}");
    }
    Ok(Some(y))
}

fn dequantize_w8_raw(w_i8: &Tensor, scales: &Tensor) -> Result<Tensor> {
    let (n, k) = w_i8.dims2()?;
    let Device::Cuda(dev) = w_i8.device() else {
        candle_core::bail!("V100W8Linear requires a CUDA device");
    };
    let w_i8 = w_i8.contiguous()?;
    let scales = scales.contiguous()?;
    let w_f16 = unsafe { Tensor::empty((n, k), DType::F16, w_i8.device())? };
    retain_graph_tensors([&w_i8, &scales, &w_f16])?;
    let status = unsafe {
        ffi::mistralrs_v100_w8_dequantize(
            device_ptr::<u8>(&w_i8)? as *const i8,
            device_ptr::<f32>(&scales)? as *const f32,
            device_ptr::<f16>(&w_f16)? as *mut core::ffi::c_void,
            n as i32,
            k as i32,
            dev.cuda_stream().cu_stream(),
        )
    };
    if status != 0 {
        candle_core::bail!("v100 W8 dequantize failed with CUDA status {status}");
    }
    Ok(w_f16)
}

pub fn w8_dense(
    x: &Tensor,
    w_i8: &Tensor,
    scales: &Tensor,
    bias: Option<&Tensor>,
) -> Result<Option<Tensor>> {
    let Ok(n) = w_i8.dim(0) else {
        return Ok(None);
    };
    Ok(w8_dense_split(x, w_i8, scales, bias, &[n])?.map(|mut parts| parts.remove(0)))
}

pub fn w8_dense_split(
    x: &Tensor,
    w_i8: &Tensor,
    scales: &Tensor,
    bias: Option<&Tensor>,
    part_rows: &[usize],
) -> Result<Option<Vec<Tensor>>> {
    if x.dtype() != DType::F16
        || w_i8.dtype() != DType::U8
        || scales.dtype() != DType::F32
        || bias.is_some_and(|b| b.dtype() != DType::F16)
        || !super::sm70(x.device())
        || !w_i8.is_contiguous()
    {
        return Ok(None);
    }
    let Ok((n, k)) = w_i8.dims2() else {
        return Ok(None);
    };
    if scales.dims() != [n] || x.dim(D::Minus1)? != k || k == 0 || !k.is_multiple_of(VEC_HALVES) {
        return Ok(None);
    }
    let tokens = x.elem_count() / k;
    if tokens == 0 || tokens > V100_W8_KERNEL_MAX_TOKENS {
        return Ok(None);
    }
    let mut x = x.contiguous()?;
    if !vec_aligned_f16(&x)? {
        x = x.copy()?;
    }
    if !vec_aligned_w8(w_i8)? {
        return Ok(None);
    }
    let scales = scales.contiguous()?;
    let bias = bias.map(Tensor::contiguous).transpose()?;
    let Device::Cuda(dev) = x.device() else {
        return Ok(None);
    };

    let (out, parts) = build_split_outputs(&x, n, part_rows, "v100 W8 dense")?;
    retain_graph_tensors([&x, w_i8, &scales])?;
    if let Some(b) = &bias {
        retain_graph_tensors([b])?;
    }
    retain_graph_tensors(&parts)?;

    let status = unsafe {
        ffi::mistralrs_v100_w8_dense(
            device_ptr::<f16>(&x)? as *const core::ffi::c_void,
            device_ptr::<u8>(w_i8)? as *const i8,
            device_ptr::<f32>(&scales)? as *const f32,
            bias.as_ref().map_or(Ok(0), device_ptr::<f16>)? as *const core::ffi::c_void,
            &out,
            tokens as i32,
            n as i32,
            k as i32,
            dev.cuda_stream().cu_stream(),
        )
    };
    if status != 0 {
        candle_core::bail!("v100 W8 dense failed with CUDA status {status}");
    }
    Ok(Some(parts))
}

pub fn w8_glu_gemv(gate_up: &Tensor, w_i8: &Tensor, scales: &Tensor) -> Result<Option<Tensor>> {
    if gate_up.dtype() != DType::F16
        || w_i8.dtype() != DType::U8
        || scales.dtype() != DType::F32
        || !super::sm70(gate_up.device())
        || !w_i8.is_contiguous()
    {
        return Ok(None);
    }
    let (Ok((n, k)), Ok((tokens, width))) = (w_i8.dims2(), gate_up.dims2()) else {
        return Ok(None);
    };
    let [row_stride, col_stride] = gate_up.stride() else {
        return Ok(None);
    };
    if scales.dims() != [n]
        || width != 2 * k
        || k == 0
        || !k.is_multiple_of(VEC_HALVES)
        || tokens == 0
        || tokens > V100_W8_KERNEL_MAX_TOKENS
        || *col_stride != 1
        || !row_stride.is_multiple_of(VEC_HALVES)
        || !vec_aligned_f16(gate_up)?
        || !vec_aligned_w8(w_i8)?
    {
        return Ok(None);
    }
    let scales = scales.contiguous()?;
    let Device::Cuda(dev) = gate_up.device() else {
        return Ok(None);
    };
    let y = unsafe { Tensor::empty((tokens, n), DType::F16, gate_up.device())? };
    retain_graph_tensors([gate_up, w_i8, &scales, &y])?;
    let status = unsafe {
        ffi::mistralrs_v100_w8_glu_gemv(
            device_ptr::<f16>(gate_up)? as *const core::ffi::c_void,
            *row_stride as i32,
            device_ptr::<u8>(w_i8)? as *const i8,
            device_ptr::<f32>(&scales)? as *const f32,
            device_ptr::<f16>(&y)? as *mut core::ffi::c_void,
            tokens as i32,
            n as i32,
            k as i32,
            dev.cuda_stream().cu_stream(),
        )
    };
    if status != 0 {
        candle_core::bail!("v100 W8 GLU GEMV failed with CUDA status {status}");
    }
    Ok(Some(y))
}

/// Online per-channel symmetric INT8 (`W8A16` / `QPN8`) linear layer for SM70.
#[derive(Clone, Debug)]
pub struct V100W8Linear {
    weight_i8: Tensor,
    scales: Tensor,
    bias: Option<Tensor>,
}

impl V100W8Linear {
    pub fn from_weight(weight: &Tensor, bias: Option<Tensor>) -> Result<Self> {
        let (n, k) = weight.dims2()?;
        if n == 0 || k == 0 || !k.is_multiple_of(VEC_HALVES) {
            candle_core::bail!(
                "V100W8Linear requires non-empty weight with k divisible by {VEC_HALVES}, got {:?}",
                weight.dims()
            );
        }
        let Device::Cuda(dev) = weight.device() else {
            candle_core::bail!("V100W8Linear requires a CUDA device");
        };
        let mut w_f16 = weight.to_dtype(DType::F16)?.contiguous()?;
        if !vec_aligned_f16(&w_f16)? {
            w_f16 = w_f16.copy()?;
        }
        let (weight_i8, scales) = unsafe {
            (
                Tensor::empty((n, k), DType::U8, weight.device())?,
                Tensor::empty(n, DType::F32, weight.device())?,
            )
        };
        let status = unsafe {
            ffi::mistralrs_v100_w8_quantize(
                device_ptr::<f16>(&w_f16)? as *const core::ffi::c_void,
                device_ptr::<u8>(&weight_i8)? as *mut i8,
                device_ptr::<f32>(&scales)? as *mut f32,
                n as i32,
                k as i32,
                dev.cuda_stream().cu_stream(),
            )
        };
        if status != 0 {
            candle_core::bail!("v100 W8 quantize failed with CUDA status {status}");
        }
        let bias = bias
            .map(|b| b.to_dtype(DType::F16)?.contiguous())
            .transpose()?;
        Ok(Self {
            weight_i8,
            scales,
            bias,
        })
    }

    pub fn narrow_rows(&self, offset: usize, rows: usize) -> Result<Self> {
        Ok(Self {
            weight_i8: self.weight_i8.narrow(0, offset, rows)?,
            scales: self.scales.narrow(0, offset, rows)?,
            bias: self
                .bias
                .as_ref()
                .map(|b| b.narrow(0, offset, rows))
                .transpose()?,
        })
    }

    pub fn weight_i8(&self) -> &Tensor {
        &self.weight_i8
    }

    pub fn scales(&self) -> &Tensor {
        &self.scales
    }

    pub fn bias(&self) -> Option<&Tensor> {
        self.bias.as_ref()
    }

    pub fn forward_w8(&self, x: &Tensor) -> Result<Option<Tensor>> {
        w8_dense(x, &self.weight_i8, &self.scales, self.bias.as_ref())
    }

    pub fn forward_split_w8(&self, x: &Tensor, part_rows: &[usize]) -> Result<Option<Vec<Tensor>>> {
        w8_dense_split(
            x,
            &self.weight_i8,
            &self.scales,
            self.bias.as_ref(),
            part_rows,
        )
    }

    pub fn glu_forward_w8(&self, gate_up: &Tensor) -> Result<Option<Tensor>> {
        w8_glu_gemv(gate_up, &self.weight_i8, &self.scales)
    }
}

impl QuantizedSerde for V100W8Linear {
    fn name(&self) -> &'static str {
        "v100-w8a16"
    }
}

impl QuantMethod for V100W8Linear {
    fn new(_method: QuantMethodConfig) -> Result<Self>
    where
        Self: Sized,
    {
        candle_core::bail!("V100W8Linear must be constructed via V100W8Linear::from_weight")
    }

    fn dequantize_w(&self) -> Result<Tensor> {
        dequantize_w8_raw(&self.weight_i8, &self.scales)
    }

    fn forward_raw(&self, a: &Tensor) -> Result<Tensor> {
        if let Some(out) = self.forward_w8(a)? {
            return Ok(out);
        }
        let k = a.dim(D::Minus1)?;
        let n = self.weight_i8.dim(0)?;
        let rows = a.elem_count() / k;
        let mut out_shape = a.dims().to_vec();
        *out_shape.last_mut().expect("rank >= 1") = n;
        let w_f16 = self.dequantize_w()?;
        let a_f16 = a.to_dtype(DType::F16)?.contiguous()?.reshape((rows, k))?;
        let mut y = a_f16.matmul(&w_f16.t()?)?;
        if let Some(bias) = &self.bias {
            y = y.broadcast_add(bias)?;
        }
        retain_graph_tensors([&a_f16, &w_f16, &y])?;
        y.to_dtype(a.dtype())?.reshape(out_shape)
    }

    fn embedding_forward_raw(&self, ids: &Tensor) -> Result<Tensor> {
        let k = self.weight_i8.dim(1)?;
        let mut out_dims = ids.dims().to_vec();
        out_dims.push(k);
        let flat = ids.flatten_all()?;
        let sub_w = self.weight_i8.index_select(&flat, 0)?;
        let sub_s = self.scales.index_select(&flat, 0)?;
        dequantize_w8_raw(&sub_w, &sub_s)?.reshape(out_dims)
    }

    fn v100_w8_linear(&self) -> Option<&V100W8Linear> {
        Some(self)
    }

    fn quantized_act_type(&self) -> Option<DType> {
        Some(DType::F16)
    }

    fn dtype_and_device(&self) -> (DType, Device) {
        (DType::F16, self.weight_i8.device().clone())
    }

    fn plan_isq(&self, request: &IsqRequest) -> Result<IsqPlanParams> {
        Ok(crate::plan_weight_isq(
            DType::F16,
            self.weight_i8.device().clone(),
            self.weight_i8.dims().to_vec(),
            request,
            self.bias.is_some(),
        ))
    }

    fn add_delta_w(&self, delta: &Tensor) -> Result<Arc<dyn QuantMethod>> {
        let updated = (self.dequantize_w()? + delta.to_dtype(DType::F16)?)?;
        Ok(Arc::new(Self::from_weight(&updated, self.bias.clone())?))
    }

    fn apply_isq(
        self: Arc<Self>,
        dtype: Option<IsqType>,
        device: Device,
        n_quantized: &AtomicUsize,
        imatrix_weight: Option<Vec<f32>>,
        guard: QuantizeOntoGuard,
    ) -> Result<Arc<dyn QuantMethod>> {
        if dtype.is_none() && self.weight_i8.device().same_device(&device) {
            return Ok(self);
        }
        let unquant = Arc::new(<UnquantLinear as QuantMethod>::new(
            QuantMethodConfig::Unquantized(candle_nn::Linear::new(
                self.dequantize_w()?,
                self.bias.clone(),
            )),
        )?);
        unquant.apply_isq(dtype, device, n_quantized, imatrix_weight, guard)
    }

    fn has_bias(&self) -> bool {
        self.bias.is_some()
    }
}

/// Quantizes an unquantized non-row-parallel linear layer online to [`V100W8Linear`] on SM70 when enabled.
pub fn quantize_linear_w8(layer: Arc<dyn QuantMethod>) -> Result<Arc<dyn QuantMethod>> {
    if !w8_enabled()
        || layer.v100_w8_linear().is_some()
        || layer.is_dynamic_lora_active()
        || matches!(
            layer.is_distributed(),
            Some(crate::DistributedKind::RowParallel)
        )
    {
        return Ok(layer);
    }
    let Some((weight, bias)) = layer.unquant_weight_bias() else {
        return Ok(layer);
    };
    if !super::sm70(weight.device())
        || !matches!(weight.dtype(), DType::F16 | DType::BF16)
        || !weight
            .dims2()
            .is_ok_and(|(n, k)| n > 0 && k > 0 && k.is_multiple_of(VEC_HALVES))
    {
        return Ok(layer);
    }
    Ok(Arc::new(V100W8Linear::from_weight(&weight, bias)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHAPES: [(usize, usize); 6] = [
        (4096, 2560),
        (2560, 1536),
        (2560, 160),
        (513, 2560),
        (37, 64),
        (62080, 2560),
    ];
    const TOLERANCE: f32 = 2e-2;
    const W8_TOLERANCE: f32 = 5e-2;

    #[test]
    fn dense_gemv_matches_matmul() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        if !crate::v100::sm70(&dev) {
            return Ok(());
        }
        for (n, k) in SHAPES {
            let w = (Tensor::randn(0f32, 1.0, (n, k), &dev)? / (k as f64).sqrt())?
                .to_dtype(DType::F16)?;
            let bias = Tensor::randn(0f32, 1.0, n, &dev)?.to_dtype(DType::F16)?;
            for tokens in [1, 3, 8, 9, 20, 33, 37, 40, 64] {
                let x = Tensor::randn(0f32, 1.0, (1, tokens, k), &dev)?.to_dtype(DType::F16)?;
                let want = x
                    .to_dtype(DType::F32)?
                    .broadcast_matmul(&w.to_dtype(DType::F32)?.t()?)?
                    .broadcast_add(&bias.to_dtype(DType::F32)?)?;
                let got = forward(&x, &w, Some(&bias))?.expect("shape is supported");
                assert_eq!(got.dims(), [1, tokens, n]);
                let err = (got.to_dtype(DType::F32)? - want)?
                    .abs()?
                    .flatten_all()?
                    .max(0)?
                    .to_scalar::<f32>()?;
                assert!(err < TOLERANCE, "n={n} k={k} tokens={tokens}: {err}");
            }
        }
        let x = Tensor::zeros((V100_DENSE_MAX_TOKENS + 1, 64), DType::F16, &dev)?;
        let w = Tensor::zeros((37, 64), DType::F16, &dev)?;
        assert!(forward(&x, &w, None)?.is_none());
        Ok(())
    }

    #[test]
    fn tensor_core_rows_match_single_row_results() -> Result<()> {
        const TENSOR_SHAPES: [(usize, usize); 4] =
            [(4120, 2560), (2560, 1536), (832, 2560), (37, 64)];
        const ROW_TOLERANCE: f32 = 3e-3;
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        if !crate::v100::sm70(&dev) {
            return Ok(());
        }
        for (n, k) in TENSOR_SHAPES {
            let w = (Tensor::randn(0f32, 1.0, (n, k), &dev)? / (k as f64).sqrt())?
                .to_dtype(DType::F16)?;
            let bias = Tensor::randn(0f32, 1.0, n, &dev)?.to_dtype(DType::F16)?;
            for tokens in [2, 5, 8, 16, 32, 33, 37, 40, 64] {
                let x = Tensor::randn(0f32, 1.0, (tokens, k), &dev)?.to_dtype(DType::F16)?;
                let batch = forward(&x, &w, Some(&bias))?.expect("shape is supported");
                for t in 0..tokens {
                    let single =
                        forward(&x.narrow(0, t, 1)?, &w, Some(&bias))?.expect("shape is supported");
                    let want = single.to_dtype(DType::F32)?;
                    let got = batch.narrow(0, t, 1)?.to_dtype(DType::F32)?;
                    let err = ((got - &want)?.abs()? / (want.abs()? + 1.0)?)?
                        .flatten_all()?
                        .max(0)?
                        .to_scalar::<f32>()?;
                    assert!(
                        err < ROW_TOLERANCE,
                        "n={n} k={k} tokens={tokens} row={t}: {err}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn split_outputs_and_w8_match_reference() -> Result<()> {
        const SPLITS: [&[usize]; 3] = [&[3072, 512, 512, 512, 128], &[512, 320], &[7, 1, 30]];
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        if !crate::v100::sm70(&dev) {
            return Ok(());
        }
        for part_rows in SPLITS {
            let n: usize = part_rows.iter().sum();
            let k = 2560;
            let w = (Tensor::randn(0f32, 1.0, (n, k), &dev)? / (k as f64).sqrt())?
                .to_dtype(DType::F16)?;
            let w8 = V100W8Linear::from_weight(&w, None)?;
            for tokens in [1, 5, 8, 16, 40, 64, 160] {
                let x = Tensor::randn(0f32, 1.0, (1, tokens, k), &dev)?.to_dtype(DType::F16)?;
                let want_all = x
                    .to_dtype(DType::F32)?
                    .broadcast_matmul(&w.to_dtype(DType::F32)?.t()?)?;
                if tokens <= V100_DENSE_MAX_TOKENS {
                    let whole = forward(&x, &w, None)?.expect("shape is supported");
                    let parts =
                        forward_split(&x, &w, None, part_rows)?.expect("shape is supported");
                    let mut offset = 0;
                    for (part, &rows) in parts.iter().zip(part_rows) {
                        assert_eq!(part.dims(), [1, tokens, rows]);
                        assert!(part.is_contiguous());
                        let want = whole.narrow(D::Minus1, offset, rows)?;
                        let diff = (part.to_dtype(DType::F32)? - want.to_dtype(DType::F32)?)?
                            .abs()?
                            .flatten_all()?
                            .max(0)?
                            .to_scalar::<f32>()?;
                        assert_eq!(diff, 0.0, "{part_rows:?} tokens={tokens} offset={offset}");
                        offset += rows;
                    }
                }
                let w8_parts = w8
                    .forward_split_w8(&x, part_rows)?
                    .expect("w8 split is supported");
                let mut offset = 0;
                for (part, &rows) in w8_parts.iter().zip(part_rows) {
                    assert_eq!(part.dims(), [1, tokens, rows]);
                    assert!(part.is_contiguous());
                    let want = want_all.narrow(D::Minus1, offset, rows)?;
                    let diff = (part.to_dtype(DType::F32)? - want)?
                        .abs()?
                        .flatten_all()?
                        .max(0)?
                        .to_scalar::<f32>()?;
                    assert!(
                        diff < W8_TOLERANCE,
                        "w8 {part_rows:?} tokens={tokens}: {diff}"
                    );
                    offset += rows;
                }
            }
        }
        Ok(())
    }

    #[test]
    fn glu_gemv_matches_silu_mul_matmul() -> Result<()> {
        const N: usize = 2560;
        const K: usize = 160;
        const LEAD: usize = 512;
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        if !crate::v100::sm70(&dev) {
            return Ok(());
        }
        let w =
            (Tensor::randn(0f32, 1.0, (N, K), &dev)? / (K as f64).sqrt())?.to_dtype(DType::F16)?;
        let w8 = V100W8Linear::from_weight(&w, None)?;
        for tokens in [1, 3, 8, 20, 33, 37, 40, 64] {
            let rows =
                Tensor::randn(0f32, 1.0, (tokens, LEAD + 2 * K), &dev)?.to_dtype(DType::F16)?;
            let gate_up = rows.narrow(1, LEAD, 2 * K)?;
            let act = (candle_nn::ops::silu(&gate_up.narrow(1, 0, K)?.to_dtype(DType::F32)?)?
                * gate_up.narrow(1, K, K)?.to_dtype(DType::F32)?)?
            .to_dtype(DType::F16)?;
            let want = act
                .to_dtype(DType::F32)?
                .matmul(&w.to_dtype(DType::F32)?.t()?)?;
            let got = glu_forward(&gate_up, &w)?.expect("shape is supported");
            let err = (got.to_dtype(DType::F32)? - want.clone())?
                .abs()?
                .flatten_all()?
                .max(0)?
                .to_scalar::<f32>()?;
            assert!(err < TOLERANCE, "tokens={tokens}: {err}");
            let got_w8 = w8.glu_forward_w8(&gate_up)?.expect("w8 glu is supported");
            let err_w8 = (got_w8.to_dtype(DType::F32)? - want)?
                .abs()?
                .flatten_all()?
                .max(0)?
                .to_scalar::<f32>()?;
            assert!(err_w8 < W8_TOLERANCE, "w8 tokens={tokens}: {err_w8}");
        }
        Ok(())
    }
}
